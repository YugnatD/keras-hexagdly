"""The hexagonal convolution on the torch backend: two dense convolutions, not many small ones.

``HexBase`` decomposes a hexagonal convolution into sub-kernels, each with its own padding,
dilation and stride: 3 convolutions for one ring, 4 for two (stride 1), and about twenty operations
with the permutations between channels-last and channels-first that ``keras.ops.conv`` does each
time. JAX and TensorFlow compile and fuse them; Keras runs torch eagerly, so there each one is
dispatched on its own, and that, not the arithmetic, was most of the time of a layer.

Seen from an output column of a given parity, the cells of the kernel are at fixed offsets. The
convolution is therefore two ordinary ones (even output columns, odd output columns), whose kernels
are the cells laid out in a dense rectangle with zeros where the hexagon has none, at a stride of
two columns; their outputs are interleaved. Same values up to the rounding of the sums, which are
not done in the same order, as long as the input is finite: a NaN or an infinity also reaches the
outputs that read it through one of these zeros (0 * NaN is NaN), 9 instead of 7 for one ring.

The decomposition in ``HexBase`` stays the reference: the offsets are computed from its own padding
and slicing arithmetic, and the tests compare the two.
"""

_GEOMETRY_CACHE = {}  # (size, stride) -> see _geometry
_INDEX_CACHE = {}  # (size, stride, parity, device) -> torch tensor


def _geometry(layer):
    """For the even then the odd output columns: ``(index, height, width, top, left)``.

    ``index``, a ``height`` x ``width`` rectangle row by row, numbers the cell (kernel0 row by row,
    then kernel1...) that reads the input at ``(stride * row + top + r, stride * column + left +
    c)`` for the output at ``(row, column)``, or is the number of cells where there is none. Plain
    integers and no arrays: torch.compile follows them without breaking its graph.
    """
    size, stride = layer.hexbase_size, layer.hexbase_stride
    key = (size, stride)
    if key not in _GEOMETRY_CACHE:
        result = []
        # HexBase calls "odd" the 1st, 3rd... output columns: those of even index. The top and left
        # shifts do not depend on the grid, only the bottom and right ones do: any size will do.
        for parity, shape_for in enumerate(
            (layer.shape_for_odd_columns, layer.shape_for_even_columns)
        ):
            offsets = []
            for i in range(size + 1):
                slices, pads = shape_for([4 * stride + 4, 4 * stride + 4], i)
                row_shift = (slices[0] or 0) - pads[2]
                col_shift = (slices[2] or 0) - pads[0] - parity * stride
                for r in range(2 * size + 1 - i):
                    for c in range(1 if i == 0 else 2):
                        offsets.append((row_shift + r, col_shift + 2 * i * c))
            top = min(row for row, _ in offsets)
            left = min(col for _, col in offsets)
            height = max(row for row, _ in offsets) - top + 1
            width = max(col for _, col in offsets) - left + 1
            index = [len(offsets)] * (height * width)
            for cell, (row, col) in enumerate(offsets):
                index[(row - top) * width + col - left] = cell
            result.append((index, height, width, top, left))
        _GEOMETRY_CACHE[key] = result
    return _GEOMETRY_CACHE[key]


def _index_tensor(layer, parity, device):
    """The cell numbers of one parity on ``device``.

    Kept from one call to the next, to save a transfer to the GPU each time; in this module and not
    on the layer, which stays free to be copied, pickled and moved.
    """
    import torch

    key = (layer.hexbase_size, layer.hexbase_stride, parity, str(device))
    index = _INDEX_CACHE.get(key)
    if index is None:
        with torch.inference_mode(False):  # an inference tensor could not be used in training later
            index = torch.tensor(_geometry(layer)[parity][0], device=device)
        # nothing symbolic is kept: not the meta tensors of a Keras symbolic call, nor the fake
        # ones of a torch.compile / torch.export trace
        if type(index) is torch.Tensor and index.device.type != "meta":
            if not torch.compiler.is_compiling():
                _INDEX_CACHE[key] = index
    return index


def dense_hex_conv(layer, input):
    """``layer``'s hexagonal convolution of a channels-last ``input`` (2D or 3D), bias included.

    Reads what the operations of ``HexBase`` read: the ``kernel{i}`` of this call and
    ``layer.kwargs["bias"]``.
    """
    import keras
    import torch
    import torch.nn.functional as F

    x = keras.ops.convert_to_tensor(input)
    volumetric = layer.dimensions == 3
    rows, cols = int(x.shape[-3]), int(x.shape[-2])
    stride = layer.hexbase_stride
    out_rows, out_cols = layer._hex_output_size(rows, cols)

    # every cell of the kernel, (cells, [depth,] in, out), and a zero one for the holes
    cells = []
    for i in range(layer.hexbase_size + 1):
        kernel = keras.ops.convert_to_tensor(getattr(layer, f"kernel{i}"))
        if volumetric:
            kernel = kernel.permute(1, 2, 0, 3, 4)
        cells.append(kernel.flatten(0, 1))
    cells.append(cells[0].new_zeros((1, *cells[0].shape[1:])))
    cells = torch.cat(cells)

    bias = layer.kwargs.get("bias")
    if bias is not None:
        bias = keras.ops.convert_to_tensor(bias)
        if bias.dtype != cells.dtype:
            bias = bias.to(cells.dtype)

    x = x.permute(0, 4, 1, 2, 3) if volumetric else x.permute(0, 3, 1, 2)
    outputs = []
    for parity, (_, height, width, top, left) in enumerate(_geometry(layer)):
        columns = (out_cols + 1 - parity) // 2
        if columns == 0:  # a grid no wider than the stride has a single output column
            continue
        kernel = cells.index_select(0, _index_tensor(layer, parity, cells.device))
        kernel = kernel.unflatten(0, (height, width))
        # -> (out, in, [depth,] height, width)
        kernel = kernel.permute(4, 3, 2, 0, 1) if volumetric else kernel.permute(3, 2, 0, 1)
        first_col = parity * stride + left
        pads = (  # negative: rows or columns no output reads
            -first_col,
            first_col + 2 * stride * (columns - 1) + width - cols,
            -top,
            top + stride * (out_rows - 1) + height - rows,
        )
        if volumetric:
            padded = F.pad(x, (*pads, 0, 0))
            y = F.conv3d(padded, kernel, bias, stride=(layer.depth_stride, stride, 2 * stride))
        else:
            y = F.conv2d(F.pad(x, pads), kernel, bias, stride=(stride, 2 * stride))
        outputs.append(y)

    # channels-last, and contiguous like the output of any Keras layer: ``y.view(...)`` works
    if len(outputs) == 2 and outputs[1].shape[-1] < outputs[0].shape[-1]:
        outputs[1] = F.pad(outputs[1], (0, 1))
    outputs = [y.movedim(1, -1) for y in outputs]
    if len(outputs) == 1:
        return outputs[0].contiguous()
    y = torch.stack(outputs, dim=-2).flatten(-3, -2)
    return y if y.shape[-2] == out_cols else y[..., :out_cols, :].contiguous()
