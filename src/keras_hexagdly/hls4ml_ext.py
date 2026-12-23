"""hls4ml export bridge for keras-hexagdly layers.

Usage
-----
    from keras_hexagdly.hls4ml_ext import (
        patch_model_for_hls, hex_reuse_config, check_hls_config,
    )
    from keras_hexagdly.hls4ml_handler import register_hex_gather_layers
    import hls4ml

    register_hex_gather_layers("Vitis")
    hls_model_input = patch_model_for_hls(trained_model)   # strategy="linebuffer"

    cfg = hls4ml.utils.config_from_keras_model(
        hls_model_input, granularity="name", backend="Vitis"
    )
    hex_reuse_config(cfg, hls_model_input)      # explicit per-layer ReuseFactor
    check_hls_config(cfg, hls_model_input, io_type="io_stream")

    hls_model = hls4ml.converters.convert_from_keras_model(
        hls_model_input, hls_config=cfg, io_type="io_stream", backend="Vitis",
    )

Supported scope
---------------
**io_stream is the validated path**, for the 2D layers (Conv2d, MaxPool2d) and
the 3D ones (Conv3d, MaxPool3d). It is covered by C-simulation and confirmed by
RTL co-simulation.

A 3D layer is exported as a depth stage followed by the 2D kernel: the depth
stage (a delay line of ``depth_size - 1`` frames) hands the 2D kernel the frames
of each depth window stacked as channels, or their max for a pooling, and the 2D
kernel runs over the output frames one after the other. Everything the 2D kernel
supports therefore holds in 3D: any hex stride, depth stride and depth padding,
weight sharing, ``Strategy``, ``ReuseFactor``, ``Dataflow``.

io_parallel has its own kernels for the same layers, 2D and 3D, checked the same
way on small networks. Every tensor is held in registers there, so it is for
small grids: ``check_hls_config`` warns above _MAX_PARALLEL_VALUES values in a
tensor. ``ParallelizationFactor`` output pixels are computed per iteration and
``ReuseFactor`` cycles are spent on each iteration, as for hls4ml's own Conv2D.

What it does
------------
keras-hexagdly layers operate on zig-zag (H, W) grid tensors and use the
HexBase sub-kernel decomposition internally.  hls4ml cannot synthesize that
decomposition.  This module builds an equivalent Keras model whose layers
hls4ml can convert, producing **bit-identical float32 results** to the original.

Export strategies
-----------------
Two strategies are available via the ``strategy`` argument to
``patch_model_for_hls``:

"linebuffer" (default -- the production path):
    One fused layer per op (HexConvLineBuffer / HexPoolLineBuffer, behind a
    HexDepthStack / HexDepthPool for a 3D layer), keeping the (H, W) grid, backed by
    custom hls4ml KerasV3LayerHandlers and HLS C++ kernels.  In io_stream the
    kernel slides a register window over shift-register line buffers, so only
    2*kernel_size + 1 image rows are ever resident instead of the whole frame
    plus the K× gathered tensor -- which is what makes FF/LUT tractable at full
    camera size.  In io_parallel the whole frame is in registers anyway, and
    another kernel reads the neighbors directly from it.

    Conv/pool support any hex stride: output pixel (oh, ow) maps to input base
    (stride*oh, stride*ow) with constant per-parity tap offsets.  A 3D layer keeps
    depth_size - 1 frames resident in its depth stage -- the streaming-3D memory
    floor (3D cannot reach O(rows) like 2D: depth taps are N=H*W tokens apart in
    the stream) -- and any depth stride or depth padding.

"folded" (cross-check only, not a deployment path):
    Conv2d/Conv3d become one EinsumDense with a (N_in, Cin, N_out, Cout) kernel
    where the gather is folded into the weight; MaxPool2d becomes a gather
    EinsumDense + MaxPooling1D (max is not linear, so it cannot be folded).
    This is the most direct transcription of the maths, which is exactly why the
    test suite keeps it: it validates "linebuffer" against an independent
    implementation.  The matrix is N_in*Cin*N_out*Cout entries -- 1.28M at
    20x20/8-filter -- and Vitis HLS clang segfaults elaborating it beyond ~9x9.

The "slotwise" and "gather" strategies were removed in 0.3.0.  See the
``patch_model_for_hls`` docstring for the measurements behind that.

The original model is NOT modified; a new Keras model is returned.
hls4ml is NOT imported here; the patched model is plain Keras.

Flat-index convention
---------------------
Spatial flat index m = h * W + w (raster scan).

Border behavior
---------------
Invalid neighbor slots (-1 in the table) contribute 0.0, matching hexagdly's
zero-padding at the grid border.
"""

import math
import re

import keras
import numpy as np

import keras_hexagdly as hgly
from keras_hexagdly.continual import FrameHistory
from keras_hexagdly.indexed import (
    build_neighbor_table,
    build_neighbor_table_3d,
    get_cell_weights,
    get_cell_weights_3d,
)
from keras_hexagdly.layers import _mapped_inputs

# ---------------------------------------------------------------------------
# Folded builders (strategy="folded")
# ---------------------------------------------------------------------------


def _conv2d_replacement(layer, x):
    """Conv2d -> Reshape + EinsumDense + Reshape.

    The (N_in, Cin, N_out, Cout) kernel A encodes the neighbor gather folded
    into the MAC: A[m, c, n, o] += W_k[k, c, o] for each slot k where
    nbr[n, k] == m.  Invalid slots (-1) are skipped so they contribute 0.
    """
    H, W = int(x.shape[1]), int(x.shape[2])
    Cin = int(x.shape[3])
    N_in = H * W
    Cout = layer.filters

    nbr, cells, (H_out, W_out) = build_neighbor_table(layer, H, W)
    W_k = get_cell_weights(layer, cells)  # (K, Cin, Cout)
    N_out = H_out * W_out
    K = len(cells)

    A = np.zeros((N_in, Cin, N_out, Cout), np.float32)
    for n in range(N_out):
        for k in range(K):
            m = int(nbr[n, k])
            if m >= 0:
                A[m, :, n, :] += W_k[k]

    x_flat = keras.layers.Reshape((N_in, Cin), name=f"{layer.name}_reshape_in")(x)

    use_bias = layer.use_bias
    einsum = keras.layers.EinsumDense(
        "amc,mcno->ano",
        output_shape=(N_out, Cout),
        bias_axes="o" if use_bias else None,
        name=f"{layer.name}_einsum",
    )
    y_flat = einsum(x_flat)
    if use_bias:
        einsum.set_weights([A, layer.bias_tensor.numpy()])
    else:
        einsum.set_weights([A])

    return keras.layers.Reshape((H_out, W_out, Cout), name=f"{layer.name}_reshape_out")(y_flat)


def _maxpool2d_replacement(layer, x):
    """MaxPool2d -> Reshape + EinsumDense (gather) + MaxPooling1D(K,K) + Reshape.

    The (N_out*K, N_in) selection matrix S gathers the K neighbors of every
    output pixel into a contiguous N_out*K-length sequence.  MaxPooling1D with
    pool_size=K and strides=K then reduces each K-block to a single max value.
    """
    H, W = int(x.shape[1]), int(x.shape[2])
    C = int(x.shape[3])
    N_in = H * W

    nbr, cells, (H_out, W_out) = build_neighbor_table(layer, H, W)
    N_out = H_out * W_out
    K = len(cells)

    S = np.zeros((N_out * K, N_in), np.float32)
    for n in range(N_out):
        for k in range(K):
            m = int(nbr[n, k])
            if m >= 0:
                S[n * K + k, m] = 1.0

    x_flat = keras.layers.Reshape((N_in, C), name=f"{layer.name}_reshape_in")(x)

    gather = keras.layers.EinsumDense(
        "amc,pm->apc",
        output_shape=(N_out * K, C),
        bias_axes=None,
        name=f"{layer.name}_gather",
    )
    gathered = gather(x_flat)
    gather.set_weights([S])

    pooled = keras.layers.MaxPooling1D(pool_size=K, strides=K, name=f"{layer.name}_pool1d")(
        gathered
    )

    return keras.layers.Reshape((H_out, W_out, C), name=f"{layer.name}_reshape_out")(pooled)


def _conv3d_replacement(layer, x):
    """Conv3d -> per-depth-tap (Crop1D + EinsumDense) + Add + Reshape.

    Only depth_stride=1 is supported; raises NotImplementedError otherwise.
    Both depth_padding='valid' and 'same' are handled.

    For each depth tap d the input slice x[:, d:D_out+d, :, :, :] is extracted
    via Cropping1D (after optional ZeroPadding1D for 'same'), then a spatial
    EinsumDense with equation 'abmc,mcno->abno' (a=batch, b=D_out, m=N_in,
    c=Cin, n=N_out, o=Cout) applies the gather+MAC.  The D_kernel taps are
    finally summed via Add.
    """
    D_in = int(x.shape[1])
    H, W = int(x.shape[2]), int(x.shape[3])
    Cin = int(x.shape[4])
    N_in = H * W
    D_kernel = layer.depth_size
    depth_stride = layer.depth_stride
    Cout = layer.filters

    if depth_stride != 1:
        raise NotImplementedError(
            f"Conv3d hls4ml export only supports depth_stride=1, got {depth_stride}. "
            "Layers with depth_stride > 1 require a custom temporal-unfold handler."
        )

    # Handle depth_padding: pad the depth axis before cropping per tap.
    if layer.depth_padding == "same":
        pad_top = (D_kernel - 1) // 2
        pad_bot = D_kernel - 1 - pad_top
        D_eff = D_in  # output depth == input depth for 'same'
    else:
        pad_top = 0
        pad_bot = 0
        D_eff = D_in - D_kernel + 1  # valid conv output depth

    nbr, cells, _ = build_neighbor_table_3d(layer, D_in, H, W)
    W_k = get_cell_weights_3d(layer, cells)  # (D_kernel, K, Cin, Cout)
    K = len(cells)

    # Get H_out, W_out from a proxy
    proxy = hgly.MaxPool2d(kernel_size=layer.hexbase_size, strides=layer.hexbase_stride)
    _, _, (H_out, W_out) = build_neighbor_table(proxy, H, W)
    N_out = H_out * W_out

    # Reshape to (B, D_padded, N_in*Cin) for Cropping1D / ZeroPadding1D.
    D_padded = D_in + pad_top + pad_bot
    x_seq = keras.layers.Reshape((D_in, N_in * Cin), name=f"{layer.name}_reshape_seq")(x)
    if pad_top > 0 or pad_bot > 0:
        x_seq = keras.layers.ZeroPadding1D(padding=(pad_top, pad_bot), name=f"{layer.name}_zpad")(
            x_seq
        )

    tap_outputs = []
    for d in range(D_kernel):
        # Crop to extract the D_eff frames for this tap.
        crop_start = d
        crop_end = D_padded - D_eff - d  # = D_kernel - 1 - d
        if crop_start == 0 and crop_end == 0:
            x_d_seq = x_seq
        else:
            x_d_seq = keras.layers.Cropping1D(
                cropping=(crop_start, crop_end),
                name=f"{layer.name}_crop_d{d}",
            )(x_seq)  # (B, D_eff, N_in*Cin)

        x_d = keras.layers.Reshape((D_eff, N_in, Cin), name=f"{layer.name}_reshape_d{d}")(x_d_seq)

        # Build folded spatial kernel for this depth tap: (N_in, Cin, N_out, Cout)
        A_d = np.zeros((N_in, Cin, N_out, Cout), np.float32)
        for n in range(N_out):
            for k in range(K):
                m = int(nbr[n, k])
                if m >= 0:
                    A_d[m, :, n, :] += W_k[d, k]

        # Bias only on the last depth tap to avoid adding it D_kernel times.
        use_bias = layer.use_bias and (d == D_kernel - 1)
        einsum = keras.layers.EinsumDense(
            "abmc,mcno->abno",
            output_shape=(D_eff, N_out, Cout),
            bias_axes="o" if use_bias else None,
            name=f"{layer.name}_einsum_d{d}",
        )
        y_d = einsum(x_d)
        if use_bias:
            einsum.set_weights([A_d, layer.bias_tensor.numpy()])
        else:
            einsum.set_weights([A_d])

        tap_outputs.append(y_d)

    # Sum over depth taps.
    if D_kernel == 1:
        y_flat = tap_outputs[0]
    else:
        y_flat = keras.layers.Add(name=f"{layer.name}_add")(tap_outputs)

    return keras.layers.Reshape((D_eff, H_out, W_out, Cout), name=f"{layer.name}_reshape_out")(
        y_flat
    )


def _maxpool3d_replacement(layer, x):
    raise NotImplementedError(
        "MaxPool3d export is not available for strategy='folded'. "
        "Max is not linear, so it cannot be folded into an EinsumDense kernel. "
        "Use patch_model_for_hls(model, strategy='linebuffer'), which maps "
        "MaxPool3d to HexDepthPool + HexPoolLineBuffer."
    )


# ---------------------------------------------------------------------------
# Weight-geometry helper (shared by both strategies)
# ---------------------------------------------------------------------------


def _get_ring_idx(layer, cells):
    """Return (K,) int32 array mapping each cell slot to its weight-group index.

    Only meaningful when share_neighbors is truthy. Uses weight_maps_2d (the
    same map already used by get_cell_weights, keyed by layer.share_neighbors'
    mode) so the group assignment is guaranteed consistent with the weight
    layout regardless of which sharing mode ("ring"/"diag"/"sym") is active.

    Keyed off hexbase_size (the spatial kernel size), not kernel_size: for
    Conv2d the two are identical, but Conv3d's kernel_size may be a (depth,
    spatial) tuple, so hexbase_size is the correct spatial ring geometry.
    """
    from keras_hexagdly.layers import weight_maps_2d

    ring_maps, _ = weight_maps_2d(layer.hexbase_size, layer.share_neighbors)
    return np.array([int(ring_maps[i][r, c]) for i, r, c in cells], dtype=np.int32)


# ---------------------------------------------------------------------------
# Line-buffer builders (strategy="linebuffer")
# ---------------------------------------------------------------------------


def _conv2d_linebuffer(layer, x):
    """Conv2d -> single fused HexConvLineBuffer (linebuffer strategy).

    Same neighbor table + weights as the folded builder, but gather and MAC are
    fused into ONE layer that keeps the (H, W) grid.  No Reshape / flatten and
    no intermediate gathered FIFO: in io_stream this lets the HLS kernel slide a
    line buffer over the image instead of materialising the whole frame + K×
    gathered tensor.  Any hex stride is supported: output pixel (oh, ow) maps to
    input base (stride*oh, stride*ow) and the per-parity tap offsets are constant
    (build_parity_offset_tables).
    """
    from keras_hexagdly.hex_gather import HexConvLineBuffer

    H, W = int(x.shape[1]), int(x.shape[2])
    nbr, cells, (H_out, W_out) = build_neighbor_table(layer, H, W)
    bias = layer.bias_tensor.numpy() if layer.use_bias else None

    if layer.share_neighbors:
        weights = layer.ring_weights.numpy()  # (num_rings, Cin, Cout)
        ring_idx = _get_ring_idx(layer, cells)  # (K,)
    else:
        weights = get_cell_weights(layer, cells)  # (K, Cin, Cout)
        ring_idx = None

    return HexConvLineBuffer(
        neighbor_idx=nbr,
        H=H,
        W=W,
        stride=layer.hexbase_stride,
        H_out=H_out,
        W_out=W_out,
        weights_array=weights,
        ring_idx=ring_idx,
        bias=bias,
        name=f"{layer.name}_linebuffer",
    )(x)


def _maxpool2d_linebuffer(layer, x):
    """MaxPool2d -> single fused HexPoolLineBuffer (linebuffer strategy).

    Line-buffer pooling: keeps the (H, W) grid and reduces
    the max over the K neighbor taps as the image streams, instead of
    materialising the gathered tensor.  Any hex stride is supported.
    """
    from keras_hexagdly.hex_gather import HexPoolLineBuffer

    H, W = int(x.shape[1]), int(x.shape[2])
    nbr, cells, (H_out, W_out) = build_neighbor_table(layer, H, W)

    return HexPoolLineBuffer(
        neighbor_idx=nbr,
        H=H,
        W=W,
        stride=layer.hexbase_stride,
        H_out=H_out,
        W_out=W_out,
        name=f"{layer.name}_linebuffer",
    )(x)


def _conv3d_linebuffer(layer, x, history=0):
    """Conv3d -> HexDepthStack + HexConvLineBuffer (linebuffer strategy).

    A 3D convolution over (depth window, hex neighbourhood) is a 2D hex convolution over
    the ``depth_size`` frames of the window stacked as channels. The depth stage
    (HexDepthStack) does the stacking -- in hardware a delay line of ``depth_size - 1``
    frames, the least a streamed 3D layer can store -- and the 2D layer, the same one a
    Conv2d exports to, runs on each output frame with the kernel laid out as
    (K or rings, depth_size*Cin, Cout). Hex stride, depth stride and depth padding are all
    supported: they belong to one stage or the other.

    ``history``: the frames of the stream that the depth stage keeps from one packet to the
    next, for a continual model (see continual.py). With shared weights, what it keeps is then
    not the frames but their ring sums (``_conv3d_from_ring_sums``).
    """
    from keras_hexagdly.hex_gather import HexConvLineBuffer, HexDepthStack

    H, W = int(x.shape[2]), int(x.shape[3])
    nbr, cells, (_, H_out, W_out) = build_neighbor_table_3d(layer, int(x.shape[1]) + history, H, W)
    bias = layer.bias_tensor.numpy() if layer.use_bias else None

    if layer.share_neighbors:
        weights = layer.ring_weights.numpy()  # (D_kernel, num_rings, Cin, Cout)
        ring_idx = _get_ring_idx(layer, cells)  # (K,)
    else:
        weights = get_cell_weights_3d(layer, cells)  # (D_kernel, K, Cin, Cout)
        ring_idx = None
    if history and layer.share_neighbors and len(cells) > weights.shape[1]:
        return _conv3d_from_ring_sums(
            layer, x, history, weights, bias, (nbr, ring_idx), (H, W), (H_out, W_out)
        )
    # (D_kernel, rows, Cin, Cout) -> (rows, D_kernel*Cin, Cout): channel d*Cin + c of the
    # stacked frames is channel c of depth tap d (the order HexDepthStack writes them in).
    dk, rows, cin, cout = weights.shape
    weights = np.transpose(weights, (1, 0, 2, 3)).reshape(rows, dk * cin, cout)

    pad_front = (layer.depth_size - 1) // 2 if layer.depth_padding == "same" else 0
    pad_back = layer.depth_size - 1 - pad_front if layer.depth_padding == "same" else 0
    stacked = HexDepthStack(
        depth_size=layer.depth_size,
        depth_stride=layer.depth_stride,
        pad_front=pad_front,
        pad_back=pad_back,
        history=history,
        name=f"{layer.name}_depth",
    )(x)
    return HexConvLineBuffer(
        neighbor_idx=nbr,
        H=H,
        W=W,
        stride=layer.hexbase_stride,
        H_out=H_out,
        W_out=W_out,
        weights_array=weights,
        ring_idx=ring_idx,
        bias=bias,
        name=f"{layer.name}_linebuffer",
    )(stacked)


def _conv3d_from_ring_sums(layer, x, history, weights, bias, table, grid_in, grid_out):
    """A Conv3d with shared weights, in a continual model: each frame is summed over the rings
    once, when it arrives, and it is the ring sums that are kept.

    A kernel of depth_size taps adds up the neighbors of each frame depth_size times, once per
    tap: the weights differ, the sums do not. Three layers:

      HexConvLineBuffer  ``_ringsum``    the sum over each ring, frame by frame (weights 0 and 1):
                                         channel g*Cin + c is ring g of input channel c
      HexDepthStack      ``_depth``      the history, and the depth_size taps side by side
      HexConvLineBuffer  ``_linebuffer`` one product per tap, ring and channel, on the pixel alone

    For the 7 pixels of one ring and 5 taps, that is 14 additions per output pixel instead of 34,
    for a history of (centre, sum of 6) instead of (centre).
    """
    from keras_hexagdly.hex_gather import HexConvLineBuffer, HexDepthStack

    nbr, ring_idx = table
    (H, W), (H_out, W_out) = grid_in, grid_out
    dk, rings, cin, cout = weights.shape
    pick = np.zeros((rings, cin, rings * cin), dtype=np.float32)
    for g in range(rings):
        for c in range(cin):
            pick[g, c, g * cin + c] = 1.0
    sums = HexConvLineBuffer(
        neighbor_idx=nbr,
        H=H,
        W=W,
        stride=layer.hexbase_stride,
        H_out=H_out,
        W_out=W_out,
        weights_array=pick,
        ring_idx=ring_idx,
        name=f"{layer.name}_ringsum",
    )(x)
    stacked = HexDepthStack(
        depth_size=layer.depth_size,
        depth_stride=layer.depth_stride,
        history=history,
        name=f"{layer.name}_depth",
    )(sums)
    return HexConvLineBuffer(
        neighbor_idx=np.arange(H_out * W_out, dtype=np.int32)[:, None],
        H=H_out,
        W=W_out,
        weights_array=np.asarray(weights).reshape(1, dk * rings * cin, cout),
        bias=bias,
        name=f"{layer.name}_linebuffer",
    )(stacked)


def _maxpool3d_linebuffer(layer, x, history=0):
    """MaxPool3d -> HexDepthPool + HexPoolLineBuffer (linebuffer strategy).

    The max over the depth window (HexDepthPool, per pixel) and the max over the hex
    neighbourhood (the 2D pooling layer, run on each output frame) commute. Any hex
    stride, depth size and depth stride. ``history``: see ``_conv3d_linebuffer``.
    """
    from keras_hexagdly.hex_gather import HexDepthPool, HexPoolLineBuffer

    H, W = int(x.shape[2]), int(x.shape[3])
    nbr, cells, (_, H_out, W_out) = build_neighbor_table_3d(layer, int(x.shape[1]) + history, H, W)

    pooled = HexDepthPool(
        depth_size=layer.depth_size,
        depth_stride=layer.depth_stride,
        history=history,
        name=f"{layer.name}_depth",
    )(x)
    return HexPoolLineBuffer(
        neighbor_idx=nbr,
        H=H,
        W=W,
        stride=layer.hexbase_stride,
        H_out=H_out,
        W_out=W_out,
        name=f"{layer.name}_linebuffer",
    )(pooled)


def _frame_history(layer, x):
    """FrameHistory -> a new one: the exported model keeps its own frames, or running it would
    advance the stream of the model it was made from."""
    return FrameHistory(layer.history, name=layer.name)(x)


_STRATEGIES = ("linebuffer", "folded")

# linebuffer: fused single-layer conv (line-buffer HLS kernel in io_stream),
# with matching line-buffer pooling. This is the production path.
_REPLACEMENTS_LINEBUFFER = {
    hgly.Conv2d: _conv2d_linebuffer,
    hgly.MaxPool2d: _maxpool2d_linebuffer,
    hgly.Conv3d: _conv3d_linebuffer,
    hgly.MaxPool3d: _maxpool3d_linebuffer,
    FrameHistory: _frame_history,
}

# folded: the most direct transcription of the maths, kept as an INDEPENDENT
# cross-check for the test suite. Not a deployment path -- Vitis HLS clang
# segfaults at synthesis on grids larger than ~9x9.
_REPLACEMENTS_FOLDED = {
    hgly.Conv2d: _conv2d_replacement,
    hgly.MaxPool2d: _maxpool2d_replacement,
    hgly.Conv3d: _conv3d_replacement,
    hgly.MaxPool3d: _maxpool3d_replacement,
    FrameHistory: _frame_history,
}


# Layers hls4ml 1.3.0 cannot apply to the (D, H, W, C) output of a 3D layer. BatchNormalization
# is the dangerous one: hls4ml only knows its channel count for (H, W, C) and (W, C) inputs, and
# the generated code then reads scale and bias out of bounds -- wrong values, no error.
# Concatenate stops at compile time on a missing nnet::concatenate4d.
_NOT_AFTER_3D = (keras.layers.BatchNormalization, keras.layers.Concatenate)


def _refuse_after_a_3d_layer(layer, x):
    tensors = x if isinstance(x, (list, tuple)) else [x]
    if isinstance(layer, _NOT_AFTER_3D) and any(len(t.shape) == 5 for t in tensors):
        raise NotImplementedError(
            f"{layer.name!r} ({type(layer).__name__}) is applied to the (D, H, W, C) output of a "
            "3D layer, which hls4ml cannot convert correctly (a BatchNormalization there gives "
            "wrong values without an error). Fold it into the weights of the layer before it, or "
            "move it after a Reshape to (D*H, W, C) or a Flatten."
        )


def _hls4ml_has_bit_exact_flow():
    """Whether this hls4ml propagates precisions model-wide (``optimizer/passes/bit_exact.py``)."""
    try:
        from hls4ml.model.optimizer.passes import bit_exact  # noqa: F401
    except ImportError:
        return False
    return True


def _is_hgq(layer):
    return type(layer).__module__.startswith("hgq")


def _check_inputs_are_quantized(model):
    """With HGQ2 layers or quantizers in the model, hls4ml's bit-exact flow needs a quantized input.

    That flow derives every type from the one of the input, which must therefore be fixed by an HGQ2
    quantizer (or a HGQ2 layer, which carries its own) right after the ``Input``; anything else
    stops hls4ml with ``unexpected input layer chain``.
    """
    layers = list(model.layers)
    if not any(_is_hgq(layer) for layer in layers):
        return  # a plain model: the usual precision flow
    for layer in layers:
        if _is_hgq(layer) or isinstance(layer, keras.layers.InputLayer):
            continue
        sources = layer.input if isinstance(layer.input, (list, tuple)) else [layer.input]
        for tensor in sources:
            producer = tensor._keras_history.operation
            if isinstance(producer, keras.layers.InputLayer):
                raise ValueError(
                    f"Layer {layer.name!r} reads the model input {producer.name!r} directly, but "
                    "the model contains HGQ2 layers or quantizers: hls4ml then derives every "
                    "type from the input, which must be quantized. Give the first hexagonal layer "
                    "an iq_conf (or start the model with an HGQ2 layer)."
                )


def _warn_about_double_quantization(model):
    """Warn when one tensor is quantized twice in a row (an output quantizer, then an input one).

    hls4ml's bit-exact flow merges two quantizers that follow each other into one type. Keras
    rounds twice, hls4ml once, and when the two grids differ the results can differ by a step
    (0.74 on a grid of 0.25 gives 0.75, then 1.0 on a grid of 0.5; rounded once on the 0.5 grid
    it is 0.5). One quantizer per tensor avoids it: the ``iq_conf`` of the consuming layer, no
    ``oq_conf`` on the producer.
    """
    layers = list(model.layers)
    consumers = {}
    for layer in layers:
        if isinstance(layer, keras.layers.InputLayer):
            continue
        sources = layer.input if isinstance(layer.input, (list, tuple)) else [layer.input]
        for tensor in sources:
            consumers.setdefault(tensor._keras_history.operation.name, []).append(layer)
    transparent = (keras.layers.Flatten, keras.layers.Reshape, hgly.MaxPool2d, hgly.MaxPool3d)

    def quantizes_its_input(layer):
        return (type(layer).__name__ == "Quantizer" and _is_hgq(layer)) or (
            _is_hgq(layer) and getattr(layer, "enable_iq", False)
        )

    pairs = []
    for first in layers:
        if not (type(first).__name__ == "Quantizer" and _is_hgq(first)):
            continue
        stack, seen = list(consumers.get(first.name, [])), set()
        while stack:
            layer = stack.pop()
            if layer.name in seen:
                continue
            seen.add(layer.name)
            if quantizes_its_input(layer):
                pairs.append((first.name, layer.name))
            elif isinstance(layer, transparent):
                stack.extend(consumers.get(layer.name, []))
    if pairs:
        import warnings

        listed = ", ".join(f"{a!r} then {b!r}" for a, b in pairs)
        warnings.warn(
            f"Some tensors are quantized twice in a row ({listed}). hls4ml merges the two "
            "quantizers into one type, so when their grids differ the C simulation can differ from "
            "the Keras model by a step. Use one quantizer per tensor: the iq_conf of the consuming "
            "layer and no oq_conf on the producer.",
            stacklevel=3,
        )


def _is_plain_relu(layer):
    """A ``keras.layers.ReLU`` that is just max(0, x) (no cap, no slope, no threshold)."""
    return (
        type(layer) is keras.layers.ReLU
        and layer.max_value is None
        and not float(layer.negative_slope)
        and not float(layer.threshold)
    )


def _histories_to_merge(model):
    """The ``FrameHistory`` layers read by one 3D layer only, and that layer: ``{id: frames}``."""
    readers = {}
    for layer, inputs, _ in _graph_nodes(model):
        for tensor in inputs:
            readers.setdefault(id(tensor), []).append(layer)
    exits = {id(t) for t in model.outputs}
    held = {}
    for layer in model.layers:
        if not isinstance(layer, FrameHistory) or id(layer.output) in exits:
            continue
        after = readers.get(id(layer.output), [])
        if len(after) == 1 and isinstance(after[0], (hgly.Conv3d, hgly.MaxPool3d)):
            if getattr(after[0], "depth_padding", "valid") == "valid":
                held[id(layer)] = held[id(after[0])] = layer.history
    return held


def _all_layers(model):
    """The layers of ``model`` and, recursively, those of the models nested in it."""
    for layer in model.layers:
        yield layer
        if isinstance(layer, keras.Model):
            yield from _all_layers(layer)


def patch_model_for_hls(model, strategy="linebuffer", allow_unvalidated=False):
    """Return a new Keras functional model with hex layers replaced by hls4ml-native ops.

    Walks the model's layer graph in topological order.  Every hex layer is
    replaced by its native equivalent (see module docstring); all other layers
    are re-applied unchanged so weights, activations, and topology are preserved.

    Args:
        model:    A built keras.Model whose hex layers have been trained.
        strategy: Export strategy for conv layers. One of:
                  - "linebuffer" (default): the production path. One fused node
                    per hex layer, keeping the (H, W, C) grid; in io_stream it
                    slides a register window over shift-register line buffers,
                    so only 2*kernel_size+1 image rows are ever resident. In
                    io_parallel the neighbors are read from the whole frame,
                    held in registers. Covers Conv2d, Conv3d, MaxPool2d and
                    MaxPool3d.
                  - "folded": one EinsumDense with the full
                    (N_in,Cin,N_out,Cout) kernel. This is the most direct
                    transcription of the maths, kept as an INDEPENDENT
                    CROSS-CHECK for the tests -- it is not a deployment path:
                    Vitis HLS clang segfaults at synthesis on grids larger than
                    ~9x9.

                  The "slotwise" and "gather" strategies were removed: in
                  io_stream, gather materialised the whole frame AND the
                  N_out*K*Cin gathered tensor in registers (measured 34378 FF
                  against 3077 for a native conv of comparable neighbourhood),
                  which is exactly what "linebuffer" was written to avoid, and
                  in io_parallel the two collapse to the same kernel.

    Returns:
        A new keras.Model — plain Keras, no hls4ml dependency.  Pass this to
        ``hls4ml.converters.convert_from_keras_model()``.

        allow_unvalidated: no longer needed and ignored. It used to opt in to the
                  export of the 3D layers, which is now a validated path.

    Raises:
        TypeError:           if ``model`` is not a keras.Model.
        ValueError:          if ``strategy`` is not a recognised value.
        NotImplementedError: with strategy="folded", for MaxPool3d layers or a Conv3d
                             with depth_stride > 1.
        NotImplementedError: for AvgPool2d layers.
        ValueError:          for a raw operation (``a + b``, ``keras.ops.*``) between the layers.

    A Conv2d/Conv3d ``activation`` is kept: it is re-applied as a separate
    ``keras.layers.Activation`` after the layer's replacement.
    """
    if not isinstance(model, keras.Model):
        raise TypeError(f"Expected a keras.Model, got {type(model).__name__}.")

    unfrozen = [
        layer.name  # also inside a wrapper (TimeDistributed...) or a layer made of layers
        for layer in model._flatten_layers(include_self=False)
        if getattr(layer, "_hexagdly_qat", False)
    ]
    if unfrozen:
        raise ValueError(
            f"The quantization-aware layers {unfrozen} would be left untouched in the exported "
            "model. Call keras_hexagdly.freeze(model) first and patch the frozen model it returns."
        )

    standalone = [
        layer.name
        for layer in _all_layers(model)
        if type(layer).__name__ == "Quantizer" and type(layer).__module__.startswith("hgq")
    ]
    if standalone and not _hls4ml_has_bit_exact_flow():
        raise ValueError(
            f"The HGQ2 quantizer layers {standalone} (kept by freeze(model), the default) can only "
            "be converted by hls4ml's bit-exact precision flow, which this hls4ml does not have: "
            "upgrade hls4ml, or freeze with activation_quantizers='types' (see "
            "apply_quantized_types)."
        )

    _check_inputs_are_quantized(model)
    _warn_about_double_quantization(model)

    # No replacement exists for these, so left alone they would reach hls4ml as
    # an unknown custom layer and fail there with an unrelated error.
    unsupported = [l.name for l in model.layers if isinstance(l, hgly.AvgPool2d)]
    if unsupported:
        raise NotImplementedError(f"AvgPool2d layers {unsupported} have no hls4ml export path yet.")

    if strategy not in _STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}. Choose from: {_STRATEGIES}.")

    replacements = _REPLACEMENTS_LINEBUFFER if strategy == "linebuffer" else _REPLACEMENTS_FOLDED

    # A `+` between two tensors or a keras.ops function is in the graph but is not a layer: it has
    # no place in model.layers, which is what this function walks (and what hls4ml converts).
    raw_ops = [
        type(op).__name__
        for op in getattr(model, "operations", [])
        if not isinstance(op, keras.layers.Layer)
    ]
    if raw_ops:
        raise ValueError(
            f"{model.name!r} has operations that are not layers between its layers: {raw_ops}. "
            "patch_model_for_hls only exports layers: write them as layers, for example "
            "keras.layers.Add()([a, b]) for a + b, keras.layers.Activation('relu')(x) for "
            "keras.ops.relu(x), keras.layers.GlobalAveragePooling2D()(x) for a mean over the grid."
        )

    # A continual model: the history in front of a 3D layer becomes part of its depth stage, which
    # stores the same frames (or their ring sums) and reads them side by side.
    held = _histories_to_merge(model) if strategy == "linebuffer" else {}

    # Map from original tensor id -> replacement tensor.
    tensor_map = {id(t): t for t in model.inputs}

    for layer in model.layers:
        if isinstance(layer, keras.layers.InputLayer):
            continue

        if isinstance(layer, keras.Model):
            raise NotImplementedError(
                f"{layer.name!r} is a model nested in {model.name!r}: patch_model_for_hls does "
                "not look inside nested models, and hls4ml would not see the hex layers in it. "
                "Build one flat functional model (call the inner layers on the outer tensors) "
                "and patch that."
            )

        # Resolve this layer's input tensor(s) through the map.
        x = _mapped_inputs(layer, tensor_map)

        # Apply replacement or pass-through. An exact type first (a quantized layer has its own
        # entry), then the first base class that has one: a user subclass of a hex layer used to
        # go through unpatched, without a word.
        fn = replacements.get(type(layer))
        if fn is None:
            fn = next((f for cls, f in replacements.items() if isinstance(layer, cls)), None)
        if id(layer) in held and isinstance(layer, FrameHistory):
            y = x  # done by the layer that reads it
        elif fn is not None:
            y = fn(layer, x, history=held[id(layer)]) if id(layer) in held else fn(layer, x)
            # Replacements are rebuilt from the layer's weights and geometry
            # only, so a fused activation has to be put back explicitly or it
            # would silently vanish from the exported model.
            activation = getattr(layer, "activation", None)
            if activation is not None and activation is not keras.activations.linear:
                y = keras.layers.Activation(activation, name=f"{layer.name}_activation")(y)
        elif _is_plain_relu(layer):
            # hls4ml 1.3 turns a keras.layers.ReLU into nnet::thresholded_relu, whose threshold
            # gets a useless type (ap_ufixed<2,32>) in the bit-exact flow; with an unsigned
            # wrapping result (a ReLU that no saturating quantizer follows) negative inputs then
            # wrap around instead of giving 0. An Activation("relu") is the same function and
            # converts well.
            y = keras.layers.Activation("relu", name=layer.name)(x)
        else:
            _refuse_after_a_3d_layer(layer, x)
            y = layer(x)

        # Store replacement output tensor(s).
        raw_out = layer.output
        if isinstance(raw_out, (list, tuple)):
            if not isinstance(y, (list, tuple)):
                y = [y]
            for orig, new_t in zip(raw_out, y):
                tensor_map[id(orig)] = new_t
        else:
            tensor_map[id(raw_out)] = y

    try:
        new_outputs = [tensor_map[id(t)] for t in model.outputs]
    except KeyError:
        raise ValueError(
            "An output of the model is the result of a layer that is called more than once (a "
            "shared layer): patch_model_for_hls follows each layer once. Build the model from "
            "fresh layers, one per call."
        ) from None
    return keras.Model(model.inputs, new_outputs, name=model.name + "_hls")


# -----------------------------------------------------------------------------
# hls4ml configuration helpers
# -----------------------------------------------------------------------------

# Largest MAC_BLOCK (parallel weight reads per cycle) the stream kernels stay
# well-behaved at. Past it Vitis stops splitting the weight array into small
# distributed ROMs and starts duplicating it instead: measured on a 19x16x32
# layer, MAC_BLOCK 512 costs 0 BRAM while 1216 costs 6080 (295% of a Virtex-7).
# See the sweep table in nnet_hex_conv_linebuffer_stream.h.
_MAX_MAC_BLOCK = 512

# Values in a tensor above which check_hls_config advises against io_parallel. A layer from 8 to 8
# channels on a 19x14 grid (2128 values), reuse_factor 7, takes about 12 minutes of C synthesis and,
# after logic synthesis, 77,000 LUT and 104,000 FF, mostly the registers that hold the tensors.
_MAX_PARALLEL_VALUES = 2048

_HEX_HLS_LAYERS = (
    "HexConvLineBuffer",
    "HexPoolLineBuffer",
    "HexDepthStack",
    "HexDepthPool",
    "FrameHistory",
)


def _hex_mac_shape(layer):
    """(num_weight_rows * n_chan, n_filt) for a patched hex layer, else None."""
    w = getattr(layer, "mac_weights", None)
    if w is None:
        return None
    shape = tuple(w.shape)
    if len(shape) == 3:  # (rows, Cin, Cout)
        return shape[0] * shape[1], shape[2]
    if len(shape) == 4:  # the earlier single-layer 3D export: (depth, rows, Cin, Cout)
        return shape[0] * shape[1] * shape[2], shape[3]
    return None


def recommended_reuse_factor(layer, max_mac_block=_MAX_MAC_BLOCK):
    """A ReuseFactor keeping this layer's MAC_BLOCK within budget.

    MAC_BLOCK = ceil(n_in / rf) * n_filt is how many multipliers the kernel
    instantiates, and also how many weights it reads per cycle. Returns 1 for
    layers that are already small enough.

    Not always the smallest such factor: when a divisor of n_in lies between it and
    twice it, the divisor is returned, so that no multiplier slot stays idle in the
    last cycle of the fold. That trades latency (up to 2x on this layer) for fewer
    multipliers; pass the result through ``min`` with your own value to refuse it.
    """
    shape = _hex_mac_shape(layer)
    if shape is None:
        return 1
    n_in, n_filt = shape
    if n_filt >= max_mac_block:  # a single output slice already exceeds it
        return n_in
    per_cycle = max(1, max_mac_block // n_filt)
    rf = max(1, -(-n_in // per_cycle))
    # Prefer a reuse factor that divides n_in when one is close (at most twice as
    # large): otherwise the last cycle of the fold has idle multiplier slots, and
    # the handler warns about them.
    for divisor in range(rf, min(2 * rf, n_in) + 1):
        if n_in % divisor == 0:
            return divisor
    return rf


def hex_reuse_config(config, model, max_mac_block=_MAX_MAC_BLOCK, verbose=True):
    """Give every hex layer in `model` an explicit per-layer ReuseFactor.

    Two problems this solves, both measured:

    1. `config_from_keras_model(granularity='name')` writes ReuseFactor=1 into
       the LayerName entry of every layer it RECOGNISES, and that per-layer
       value overrides Model.ReuseFactor. Hex layers are not recognised: their
       entry (hls4ml 1.3 gives them one, with Precision and Trace only) has no
       ReuseFactor, so they silently fall through to the model-level value
       instead -- a hex-vs-standard comparison then runs the two at different
       reuse factors without saying so.

    2. The kernels have a narrow viable window. Too low a reuse factor and the
       multiplier count explodes; in the middle, the weight ROM is duplicated
       and BRAM explodes (measured 906% of a Virtex-7 at MAC_BLOCK=2432); too
       high and latency explodes. This picks the low end of the safe range.

    Mutates and returns `config`.
    """
    import warnings

    layer_cfg = config.setdefault("LayerName", {})
    for layer in model.layers:
        if _hex_mac_shape(layer) is None:
            continue
        rf = recommended_reuse_factor(layer, max_mac_block)
        entry = layer_cfg.setdefault(layer.name, {})
        entry["ReuseFactor"] = rf
        entry.setdefault("Strategy", "Resource")
        if verbose:
            n_in, n_filt = _hex_mac_shape(layer)
            warnings.warn(
                f"hex_reuse_config: {layer.name} -> ReuseFactor={rf} "
                f"(MAC_BLOCK={-(-n_in // rf) * n_filt}, n_in={n_in}, n_filt={n_filt})",
                stacklevel=2,
            )
    return config


def loadable_weights(config, model, layers, values, bias=None):
    """Make the weights of hexagonal convolutions ports of the circuit, which can be changed while
    it runs, instead of constants.

    ``config`` is what ``config_from_keras_model(model, granularity="name", backend="Vitis")``
    returned, ``model`` the patched model, ``layers`` a name or a list of names (those of your
    layers, ``"hex"`` for ``hex_linebuffer``) and ``values`` what a port can be given:

    * ``PowerOfTwo(largest, smallest)``: 0 or a power of two. A product is then a shifter;
    * a signed or unsigned fixed-point type, ``"fixed<8,1>"``: a product is then a multiplier.

    ``bias`` is a type for the bias, which stays a constant when it is None. The accumulator and the
    result are sized for the largest sums that these values can give, not for the weights of the
    model: those are only the first ones, and what the C simulation computes with.

    It needs hls4ml 1.4, ``io_type="io_parallel"``, ``backend="Vitis"`` and ``ReuseFactor=1``.
    ``hls4ml.contrib.parameter_banks.package`` then puts the synthesized circuit behind banks of
    weights, one of which is selected (see the guide). Weights that are constants cost much less:
    each product is only wires and an addition.

    Mutates and returns ``config``.
    """
    exponents = getattr(values, "config", None)
    if isinstance(exponents, dict) and {"largest", "smallest"} <= set(exponents):
        largest, smallest = exponents["largest"], exponents["smallest"]
        integer = max(largest + 2, 1)  # -2**largest ... 2**largest, and at least the sign bit
        weights = {
            "precision": f"fixed<{integer - smallest},{integer}>",
            "power_of_two": [largest, smallest],
        }
    else:
        weights = {"precision": str(values)}
    declared = {"mac_weights": weights}
    if bias is not None:
        declared["mac_bias"] = {"precision": str(bias)}
    for entry in declared.values():
        if _parse_fixed(entry["precision"]) is None:
            raise ValueError(
                "loadable_weights takes a PowerOfTwo(largest, smallest) or a fixed-point type such "
                f"as 'fixed<8,1>', got {entry['precision']!r}."
            )
    convolutions = {
        layer.name: layer
        for layer in model.layers
        if getattr(layer, "mac_weights", None) is not None
    }
    for name in [layers] if isinstance(layers, str) else layers:
        found = next((n for n in (name, f"{name}_linebuffer") if n in convolutions), None)
        if found is None:
            raise ValueError(
                f"{name!r} is not a hexagonal convolution of this model, which has "
                f"{sorted(convolutions)}. The model is the one patch_model_for_hls returned."
            )
        entry = config.setdefault("LayerName", {}).setdefault(found, {})
        entry["LoadableWeights"] = {role: dict(one) for role, one in declared.items()}
        if not isinstance(entry.get("Precision"), dict):
            entry["Precision"] = {"result": entry.get("Precision", "auto")}
        entry["Precision"].update({role: one["precision"] for role, one in declared.items()})
    return config


def apply_quantized_types(config, model, types, accumulator="exact", wide="ap_fixed<32,12>"):
    """Put the ``ap_fixed`` types ``freeze`` computed into an hls4ml config.

    ``model`` is the patched model (``patch_model_for_hls(frozen)``), ``config`` what
    ``config_from_keras_model(model, granularity="name", backend="Vitis")`` returned and ``types``
    the second value of ``freeze(model, activation_quantizers="types")``. For each quantized layer:

    * ``weight`` / ``bias`` become ``mac_weights`` / ``mac_bias`` of ``<name>_linebuffer``;
    * ``result`` is the precision of the layer output: ``<name>_activation`` when the layer has a
      fused activation (the quantizer comes after it), else ``<name>_linebuffer``. What is
      not quantized, and the output of the MAC when an activation follows, get the ``accum`` type
      with ``accumulator="exact"`` (so nothing wraps around before the activation), else ``wide``,
      which must then hold the largest sum of your model;
    * ``input`` is the result precision of the layer that feeds it (the input layer, or the previous
      layer when that one has no ``result`` type of its own);
    * ``accum`` becomes the ``AccumPrecision`` of ``<name>_linebuffer`` when ``accumulator`` is
      ``"exact"`` (the default); ``"default"`` leaves hls4ml's accumulator alone. A layer without
      an ``iq_conf`` has no ``accum``, since its input type is not its own: it gets
      ``ExactAccumulator``, which starts from the type hls4ml gives its input.

    Mutates and returns ``config``. A layer of ``types`` that the model does not have is an error.
    """
    if accumulator not in ("exact", "default"):
        raise ValueError("accumulator must be 'exact' or 'default'.")
    import warnings

    layers = {layer.name: layer for layer in model.layers}
    layer_cfg = config.setdefault("LayerName", {})

    def precision(name):
        entry = layer_cfg.setdefault(name, {})
        current = entry.get("Precision")
        if not isinstance(current, dict):
            current = {} if current is None else {"result": current}
        entry["Precision"] = current
        return current

    inputs, chosen = [], {}  # chosen: layers whose result type a ``result`` of types decided
    for key, entry in types.items():
        name = key.rsplit("/", 1)[-1]  # the layer's own name (keys may carry a scope prefix)
        conv = f"{name}_linebuffer"
        if conv not in layers:
            raise ValueError(
                f"The layer {key!r} of types is not in the patched model (looked for {conv!r}): "
                "pass patch_model_for_hls(frozen) and the types of the same freeze() call."
            )
        mac = precision(conv)
        if "weight" in entry:
            mac["mac_weights"] = entry["weight"]
        if "bias" in entry:
            mac["mac_bias"] = entry["bias"]
        # what the MAC hands on before the activation (or as the layer output without a quantizer)
        # must hold the accumulator, else it wraps around before the activation sees it
        wide_result = entry["accum"] if accumulator == "exact" and "accum" in entry else wide
        activation = f"{name}_activation"
        if activation in layers:
            mac["result"] = wide_result
            if "result" in entry:
                precision(activation)["result"] = chosen[activation] = entry["result"]
        elif "result" in entry:
            mac["result"] = chosen[conv] = entry["result"]
        elif "weight" in entry:
            mac["result"] = wide_result
        elif not mac:
            # a max pooling without an output quantizer: it returns one of its inputs, so its
            # result is left to hls4ml, which gives it the type of its input. (It used to get
            # ``wide``: a stream, a FIFO and the next line buffers 32 bits wide for nothing.)
            del layer_cfg[conv]["Precision"]
        if accumulator == "exact" and "accum" in entry:
            layer_cfg[conv]["AccumPrecision"] = entry["accum"]
        elif accumulator == "exact" and "weight" in entry:
            layer_cfg[conv]["ExactAccumulator"] = True
        if "input" in entry:
            inputs.append((conv, entry["input"]))

    # the input type of a layer is the result type of its producer, unless that has its own
    wanted = {}  # producer -> (input type, the layer that asked for it)
    for conv, input_type in inputs:
        source = layers[conv].input._keras_history.operation
        if type(source).__name__ in ("HexDepthStack", "HexDepthPool"):
            # a 3D layer: the type goes on what feeds its depth stage, which hands it on. Put on
            # the depth stage itself, the frames were stored unquantized in its delay line.
            source = source.input._keras_history.operation
        if source.name == f"{conv.removesuffix('_linebuffer')}_ringsum":
            _exact_ring_sums(layer_cfg, precision(source.name), source, input_type)
            source = source.input._keras_history.operation
        if type(source).__name__ == "FrameHistory":  # passes its input on, like a depth stage
            source = source.input._keras_history.operation
        producer = source.name
        if producer in wanted and wanted[producer][0] != input_type:
            raise ValueError(
                f"{wanted[producer][1]!r} and {conv!r} both read the output of {producer!r} but "
                f"have different input types ({wanted[producer][0]} and {input_type}): hls4ml has "
                "one type per tensor. Give their input quantizers (iq_conf) the same configuration."
            )
        wanted[producer] = (input_type, conv)
        if producer not in chosen:
            precision(producer)["result"] = input_type
        elif chosen[producer] != input_type:
            warnings.warn(
                f"{producer!r} feeds {conv!r}: its result type {chosen[producer]} is kept over the "
                f"input type {input_type} of the next layer.",
                stacklevel=2,
            )
    return config


def _exact_ring_sums(layer_cfg, mac, layer, input_type):
    """The types of the ring sums of a continual layer (``_conv3d_from_ring_sums``): exact ones."""
    signed = not str(input_type).strip().startswith(("ap_u", "u"))
    integer, fraction = _parse_fixed(input_type)
    largest = int(np.bincount(np.asarray(layer._ring_idx_init)).max())
    integer += math.ceil(math.log2(largest))
    kind = "ap_fixed" if signed else "ap_ufixed"
    total = f"{kind}<{integer + fraction},{integer}>"
    mac.update(mac_weights="ap_ufixed<1,1>", mac_bias="ap_ufixed<1,1>", result=total)
    layer_cfg[layer.name]["AccumPrecision"] = total


def _parse_fixed(precision):
    """``(integer, fraction)`` bits of an ``ap_fixed<W,I>`` or ``fixed<W,I>`` type, else None."""
    match = re.match(r"\s*(?:ap_)?u?fixed<\s*(\d+)\s*,\s*(-?\d+)", str(precision))
    return (int(match[2]), int(match[1]) - int(match[2])) if match else None


def _graph_nodes(model):
    """``(layer, input tensors, output tensors)`` of the nodes of ``model``, inputs first.

    Read from the outputs back: ``patch_model_for_hls`` applies the layers it keeps a second time,
    and ``layer.input`` is then their input in the original model.
    """
    ordered, seen = [], set()
    pending = [(tensor, False) for tensor in reversed(model.outputs)]
    while pending:
        tensor, inputs_done = pending.pop()
        operation, index, _ = tensor._keras_history
        node = operation._inbound_nodes[index]
        if inputs_done:
            ordered.append((operation, list(node.input_tensors), list(node.output_tensors)))
        elif id(node) not in seen:
            seen.add(id(node))
            pending.append((tensor, True))
            pending.extend((source, False) for source in node.input_tensors)
    return ordered


def _accumulating_results(config, model):
    """The layers whose ``auto`` result types add up: ``[(layer name, width), ...]``, or [].

    A convolution or a ``Dense`` left to ``auto`` gives the width of its accumulator, which holds
    that of its input: the next one starts from there. This follows the types that hls4ml infers
    (its ``infer_precision_types`` pass, and ``_infer_conv_precision`` of ``hls4ml_handler`` for
    the hex layers) without converting the model. A layer that is not known here is taken to give
    the model default, as hls4ml does for most of them: nothing adds up beyond it.
    """
    model_cfg = config.get("Model") or {}
    model_types = model_cfg.get("Precision")
    if not isinstance(model_types, dict):
        model_types = {"default": model_types}
    default = _parse_fixed(model_types.get("default"))
    if default is None or model_types.get("maximum") is not None:
        return []  # no type to start from, or widths that are already limited
    if any(_is_hgq(layer) for layer in _all_layers(model)):
        return []  # the bit-exact flow computes the types from the quantizers

    def sections(name, ir_class):
        found = (
            (config.get("LayerName") or {}).get(name),
            (config.get("LayerType") or {}).get(ir_class),
        )
        return [section for section in found if section]

    def option(name, ir_class, key):
        values = [section.get(key) for section in [*sections(name, ir_class), model_cfg]]
        return next((value for value in values if value is not None), None)

    def chosen(name, ir_class, var):
        """The type set for ``var``, None if it is ``auto`` (hls4ml's order of lookup)."""
        levels = [section.get("Precision") for section in sections(name, ir_class)]
        for level in [*levels, model_types]:
            value = level.get(var, level.get("default")) if isinstance(level, dict) else level
            if value is not None:
                return None if str(value).lower() == "auto" else _parse_fixed(value) or default
        return default

    def hex_result(layer, ir_class, source):
        """The accumulator type of a hex convolution, see ``_accum_type_str``."""
        accum = option(layer.name, ir_class, "AccumPrecision")
        levels = [section.get("Precision") for section in sections(layer.name, ir_class)]
        for level in [*levels, model_types]:
            if not accum and isinstance(level, dict) and str(level.get("accum", "auto")) != "auto":
                accum = level["accum"]
        if accum:
            return _parse_fixed(accum) or default
        weight = chosen(layer.name, ir_class, "mac_weights")
        if weight is None:
            values = keras.ops.convert_to_numpy(layer.mac_weights)
            weight = (1, 0) if np.isin(values, (0, 1)).all() else default
        bias = chosen(layer.name, ir_class, "mac_bias") or default
        terms = int(layer.neighbor_idx.shape[1]) * int(layer.mac_weights.shape[1])
        integer = weight[0] + source[0] + math.ceil(math.log2(terms))
        has_bias = np.any(keras.ops.convert_to_numpy(layer.mac_bias))
        if has_bias:
            integer = max(integer, bias[0]) + 1
        exact = option(layer.name, ir_class, "ExactAccumulator")
        if str(exact).strip().lower() in ("true", "1", "yes", "on"):
            return integer + (not has_bias), max(weight[1] + source[1], bias[1] * has_bias)
        return integer, max(weight[1], source[1])

    def native_result(layer, ir_class, source):
        """hls4ml's own ``Dense``, ``Conv`` and batch normalization: every bit is kept."""
        normalizes = isinstance(layer, keras.layers.BatchNormalization)
        weight = chosen(layer.name, ir_class, "scale" if normalizes else "weight") or default
        bias = chosen(layer.name, ir_class, "bias") or default
        terms = 1 if normalizes else math.prod(int(n) for n in layer.kernel.shape[:-1])
        integer = max(weight[0] + source[0] + math.ceil(math.log2(terms)), bias[0]) + 1
        return integer, max(weight[1] + source[1], bias[1])

    # layers that move or select values: their result has the type of their input
    passing = (keras.layers.Flatten, keras.layers.Reshape, keras.layers.Permute)
    pooling = (keras.layers.MaxPooling1D, keras.layers.MaxPooling2D)
    hex_passing = (
        "HexPoolLineBuffer",
        "HexPoolLineBuffer3D",
        "HexDepthStack",
        "HexDepthPool",
        "FrameHistory",
    )
    native = (
        keras.layers.Dense,
        keras.layers.Conv1D,
        keras.layers.Conv2D,
        keras.layers.BatchNormalization,
    )

    known = {}  # id of a tensor -> its type, the (layer, width) it was built from, after a hex conv
    adding_up = {}
    for layer, inputs, outputs in _graph_nodes(model):
        source, chain, after_hex = (
            known.get(id(inputs[0]), (default, (), False)) if inputs else (default, (), False)
        )
        kind = type(layer).__name__
        is_hex = kind == "HexConvLineBuffer"
        ir_class = "H" + kind if kind.startswith("Hex") else kind
        types = chosen(layer.name, ir_class, "result")
        state = (types or default, (), False)
        if types is None and isinstance(layer, keras.layers.Dropout):  # hls4ml removes it
            state = (source, chain, after_hex)
        elif is_hex or isinstance(layer, native):
            if types is None:
                types = (hex_result if is_hex else native_result)(layer, ir_class, source)
                steps = (*chain, (layer.name, sum(types)))
                # a batch normalization widens too, but has one multiplier per channel only
                matters = not isinstance(layer, keras.layers.BatchNormalization)
                if matters and chain and sum(source) > sum(default):
                    adding_up.update(steps)
                state = (types, steps, is_hex)
            else:
                state = (types, (), is_hex)
            activation = getattr(layer, "activation", None)
            if activation not in (None, keras.activations.linear):  # a node of its own in hls4ml
                name = f"{layer.name}_{getattr(activation, '__name__', '')}"
                state = (chosen(name, "Activation", "result") or default, (), False)
        elif types is None and (isinstance(layer, passing + pooling) or kind in hex_passing):
            state = (source, chain, False)
        elif types is None and after_hex and isinstance(layer, keras.layers.Activation):
            if layer.activation in (keras.activations.relu, keras.activations.linear):
                state = (source, chain, False)
        for tensor in outputs:
            known[id(tensor)] = state
    return list(adding_up.items())


def _native_layers_without_accum(config, model):
    """hls4ml's own weighted layers whose entry in the config does not mention the accumulator:
    what ``config_from_keras_model(granularity="name")`` writes when it is not given the backend."""
    if any(_is_hgq(layer) for layer in _all_layers(model)):
        return []  # the bit-exact flow computes the types from the quantizers
    native = (keras.layers.Dense, keras.layers.Conv1D, keras.layers.Conv2D)
    entries = config.get("LayerName") or {}
    found = []
    for layer in model.layers:
        precision = (entries.get(layer.name) or {}).get("Precision")
        if isinstance(layer, native) and isinstance(precision, dict) and "accum" not in precision:
            found.append(layer.name)
    return found


def check_hls_config(config, model, io_type="io_stream", allow_unvalidated=False):
    """Check an hls4ml config against what these kernels actually support.

    Warns about settings that synthesise badly or give wrong values: accumulators
    without a type (a config made without its backend), result types left to
    ``auto`` whose widths add up from one layer to the next (models without HGQ2
    quantizers), and grids too large for io_parallel. Returns the list of warning
    strings (also issued via `warnings.warn`), so a caller can assert on it in tests.

    Args:
        io_type: pass the same value you will give `convert_from_keras_model`.
        allow_unvalidated: no longer needed and ignored. io_parallel used to be
                 refused without it.
    """
    import warnings

    if io_type not in ("io_stream", "io_parallel"):
        raise ValueError(f"io_type must be 'io_stream' or 'io_parallel', got {io_type!r}.")
    parallel = io_type == "io_parallel"

    issues = []
    model_cfg = config.get("Model", {})
    layer_cfg = config.get("LayerName", {})

    # RTL-correctness failure seen with earlier versions of the kernels, see
    # nnet_hex_conv_linebuffer_stream.h: Strategy='Latency' + ReuseFactor=1 + a
    # repack_stream-triggering layer downstream (Flatten/Reshape) gave a constant,
    # bias-only output in real cosim while C-simulation stayed correct. It no
    # longer reproduces (Conv -> MaxPool -> Flatten and Conv -> Flatten co-simulate
    # correctly), so the message asks for a co-simulation instead of calling the
    # RTL wrong. Strategy='Resource' with ReuseFactor=1 is not flagged: it is what
    # hex_reuse_config picks for small layers, and it co-simulates correctly.
    reshapes = any(
        isinstance(l, (keras.layers.Flatten, keras.layers.Reshape)) for l in model.layers
    )
    type_cfg = config.get("LayerType", {})

    def option(layer, key, default):
        """Per key: the layer's LayerName entry, else its LayerType entry, else Model."""
        for section in (
            layer_cfg.get(layer.name),
            type_cfg.get("H" + type(layer).__name__),  # the IR class of a patched hex layer
            model_cfg,
        ):
            if section and section.get(key) is not None:
                return section[key]
        return default

    continual = any(getattr(layer, "history", 0) for layer in model.layers)
    if parallel:
        sizes = {
            layer.name: max(math.prod(t.shape[1:]) for t in (layer.input, layer.output))
            for layer in model.layers
            if type(layer).__name__ in _HEX_HLS_LAYERS
        }
        large = {name: size for name, size in sizes.items() if size > _MAX_PARALLEL_VALUES}
        if large and not continual:
            issues.append(
                "io_parallel holds every tensor in registers, and these layers read or write "
                f"more than {_MAX_PARALLEL_VALUES} values: "
                + ", ".join(f"{name} {size}" for name, size in large.items())
                + ". The C synthesis takes very long or fails, and the logic that selects the "
                "neighbors grows with the grid: use io_type='io_stream'."
            )

    if parallel and continual:
        # a continual model: what matters is how often it takes a packet
        slow = {}
        for layer in model.layers:
            if _hex_mac_shape(layer) is None:
                continue
            pixels = math.prod(layer.output.shape[1:-1])
            factor = min(int(option(layer, "ParallelizationFactor", 1)), pixels)
            cycles = -(-pixels // factor) * int(option(layer, "ReuseFactor", 1))
            if cycles > 1:
                slow[layer.name] = (cycles, pixels)
        if slow:
            issues.append(
                "this continual model takes one packet of frames every "
                f"{max(cycles for cycles, _ in slow.values())} cycles or so, because of "
                + ", ".join(f"{name} ({cycles} cycles)" for name, (cycles, _) in slow.items())
                + ". For one packet per cycle, give them ReuseFactor=1 and a ParallelizationFactor "
                "equal to their number of output pixels ("
                + ", ".join(f"{name}: {pixels}" for name, (_, pixels) in slow.items())
                + ")."
            )
    if not parallel and continual:
        issues.append(
            "a continual model (to_continual) can only be exported with io_type='io_parallel'."
        )

    for layer in model.layers:
        # what follows is about the io_stream kernels
        if parallel or _hex_mac_shape(layer) is None:
            continue
        strat = str(option(layer, "Strategy", "Latency")).lower()
        rf = int(option(layer, "ReuseFactor", 1))
        dataflow = option(layer, "Dataflow", False)
        if isinstance(dataflow, str):
            dataflow = dataflow.strip().lower() in ("1", "true", "yes", "on")
        if reshapes and rf == 1 and strat == "latency":
            issues.append(
                f"{layer.name}: Strategy='Latency' with ReuseFactor=1 and a "
                "Flatten/Reshape downstream has produced wrong RTL (bias-only output) "
                "with earlier versions of these kernels while C-simulation passed. It "
                "has not been reproduced since, but run an RTL co-simulation before "
                "relying on it, or use Strategy='Resource'."
            )
        shape = _hex_mac_shape(layer)
        products = shape[0] * shape[1]
        mac_block = -(-shape[0] // max(rf, 1)) * shape[1]
        is_2d = len(tuple(layer.mac_weights.shape)) == 3  # not the earlier single-layer 3D export
        # the Dataflow kernel has one implementation: it does not read the strategy
        if is_2d and strat == "latency" and rf > 1 and not dataflow:
            issues.append(
                f"{layer.name}: Strategy='Latency' with ReuseFactor={rf} folds its {products} "
                f"products onto {mac_block} multipliers in one pipelined loop: {rf} cycles per "
                "output pixel (since 0.7.2; before, the folding was left to the HLS tool and did "
                "not meet timing after logic synthesis). Strategy='Resource' is slower (the loop "
                "waits for the "
                "multiply-accumulate) and smaller; 'Latency' is hls4ml's default: set "
                "Strategy='Resource' on this layer (hex_reuse_config does) for the smallest "
                "hardware."
            )
        if mac_block > _MAX_MAC_BLOCK:
            best = recommended_reuse_factor(layer)
            advice = (
                f"Use ReuseFactor>={best}."
                if shape[1] <= _MAX_MAC_BLOCK
                else f"No ReuseFactor is enough with {shape[1]} filters, all computed at once "
                f"({best} gives the fewest multipliers): split the layer."
            )
            issues.append(
                f"{layer.name}: ReuseFactor={rf} gives MAC_BLOCK={mac_block} "
                f"(> {_MAX_MAC_BLOCK}); the weight ROM is likely to be duplicated "
                f"into BRAM. {advice}"
            )
    unsized = _native_layers_without_accum(config, model)
    if unsized:
        issues.append(
            f"no accumulator type in the config of {', '.join(unsized)}: hls4ml then sums their "
            "products in the default type of the model, fixed<16,6> unless you set it, where they "
            "wrap around without a message. Give config_from_keras_model the backend "
            "(backend='Vitis'), which leaves the accumulators to 'auto', or set "
            "config['LayerName'][name]['Precision']['accum']."
        )
    widths = _accumulating_results(config, model)
    if widths:
        issues.append(
            "the result types left to 'auto' add up from one layer to the next: "
            + ", ".join(f"{name} {width} bits" for name, width in widths)
            + ". Each layer multiplies the whole width of the one before: a design that reached 91 "
            "bits took 368,000 LUT, against 54,000 with its results at 24 bits. Choose the width "
            "of these layers with config['LayerName'][name]['Precision']['result'], or limit all "
            "of them with config['Model']['Precision'] = {'default': ..., 'maximum': ...}; the "
            "integer bits must still hold the values, which wrap around otherwise."
        )
    for msg in issues:
        warnings.warn("check_hls_config: " + msg, stacklevel=2)
    return issues
