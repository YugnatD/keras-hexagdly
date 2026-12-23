"""keras-hexagdly: Keras 3 port of HexagDLy (https://github.com/ai4iacts/hexagdly).

HexagDLy is Copyright (c) 2018 ai4iacts (Tim Lukas Holch, Constantin Steppa),
MIT licensed; this file is a derivative work, see ../../LICENSE and
../../NOTICE.md at the package root.

A faithful re-implementation of the PyTorch hexagdly hexagonal convolution /
pooling, kept structurally identical to the original: the same ``HexBase``
sub-kernel decomposition, the same ``shape_for_*`` addressing arithmetic, and
the same ``operation_with_*`` orchestration. Only the *leaf* primitives and the
tensor layout are translated:

  * Tensor layout: PyTorch channels-first (NCHW / NCDHW) -> channels-last
    (NHWC / NDHWC). Every explicit axis index is shifted accordingly; in
    particular the W axis (PyTorch ``size(-1)``) becomes axis ``self.dimensions``.
  * Kernel layout: PyTorch ``(out, in, kH, kW)`` -> ``(kH, kW, in, out)`` (and the
    3D analogue), which is exactly the layout ``keras.ops.conv`` expects, so the
    stored weights feed it directly.
  * Padding: ``nn.ZeroPad2d`` / ``ConstantPad3d`` -> ``keras.ops.pad`` (with the
    pad 4-tuple reordered to the ``[[axis_before, axis_after], ...]`` form).
  * Dilation: hexagdly uses dilation *and* stride > 1 on the same axis, which the
    conv primitive forbids. We therefore pre-dilate the kernel by zero insertion
    (mathematically identical) and convolve with dilation = 1.

Backend-agnostic: built entirely on ``keras`` + ``keras.ops``, so the layers run
under any Keras 3 backend (tensorflow, jax, torch). The result is bit-for-bit
equivalent to the original PyTorch HexagDLy (validated against the upstream
``hexagdly`` PyPI package for random inputs/strides/kernel sizes; that
comparison needs the upstream package and is kept out of this repository's
tests).

Convolution layers (Conv2d, Conv3d and their *_CustomKernel variants) are the
primary target. MaxPool2d / MaxPool3d are also provided, implemented with a
dilation-capable windowed reduction (the pooling primitive can't combine
dilation+stride either, so pooling uses an explicit shifted-slice max -- see
_MaxPoolProcess).
"""

import math
import numbers
import operator
import random
import sys
import warnings

import keras
import numpy as np

# ----------------------------------------------------------------------------
# Leaf primitives (the per-framework "process" callables + kernel dilation)
# ----------------------------------------------------------------------------


def _dilate_kernel(kernel, dilation):
    """Zero-insert a conv kernel so a stride-only conv reproduces dilation.

    ``kernel`` is channels-last: ``(kH, kW, in, out)`` (2D) or
    ``(kD, kH, kW, in, out)`` (3D). ``dilation`` matches the spatial axes
    (``(dh, dw)`` or ``(dd, dh, dw)``). A dilated tap grid is built by inserting
    ``d-1`` zero rows between successive taps along each spatial axis -- so
    ``conv(stride=s, dilation=1)`` over it equals ``conv(stride=s, dilation=d)``
    over the original, sidestepping the "dilation and stride can't both be > 1"
    restriction.
    """
    for axis, d in enumerate(dilation):
        d = int(d)
        if d <= 1:
            continue
        shape = list(kernel.shape)
        k = shape[axis]
        # Insert a length-1 axis right after `axis`, pad it to `d`, then merge:
        # [k, ...] -> [k, 1, ...] -> [k, d, ...] -> [k*d, ...] -> trim trailing zeros.
        new_shape = shape[: axis + 1] + [1] + shape[axis + 1 :]
        kernel = keras.ops.reshape(kernel, new_shape)
        pad = [[0, 0]] * len(new_shape)
        pad[axis + 1] = [0, d - 1]
        kernel = keras.ops.pad(kernel, pad)
        merged = shape[:axis] + [k * d] + shape[axis + 1 :]
        kernel = keras.ops.reshape(kernel, merged)
        # Keep (k-1)*d + 1 rows; drop the d-1 trailing zeros after the last tap.
        kernel = kernel[(slice(None),) * axis + (slice(0, (k - 1) * d + 1),)]
    return kernel


# ----------------------------------------------------------------------------
# in_channels is always inferred in build() -- never a constructor argument.
# ----------------------------------------------------------------------------


def _plain_ints(value):
    """Turn NumPy (or any ``numbers.Integral``) integers into plain ``int``.

    ``kernel_size=np.int64(1)`` -- what an ``np.arange`` sweep or a value read from
    an array gives -- used to be rejected as "not an integer". Converted here,
    before validation, so the layer also stores (and serialises in get_config) a
    plain int. Works through a tuple/list (the 3D ``(depth, hex)`` pairs);
    anything else, bool included, is returned untouched for the validators to
    reject.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, (tuple, list)):
        return type(value)(_plain_ints(v) for v in value)
    if isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype.kind in "iu":
        return tuple(int(v) for v in value)  # np.array([2, 1]) as a (depth, hex) pair
    return value


def _require_positive_int(name, value):
    """Reject non-positive or non-integer kernel_size/stride up front.

    Without this, a bad value (0, negative, or a float) doesn't fail until
    deep inside the first call -- with an error that varies by backend and
    by *where* in the hex sub-kernel decomposition it happens to blow up
    (ZeroDivisionError, a backend-specific "stride must be > 0", a stray
    AttributeError...). Upstream PyTorch HexagDLy has the same gap; this is
    a deliberate improvement over just matching that, not a regression.
    """
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def _require_positive_int_or_pair(name, value):
    """Like _require_positive_int, but accepts a 2-tuple (depth, hex) too,
    matching the Conv3d/MaxPool3d kernel_size/stride call convention."""
    if isinstance(value, int):
        _require_positive_int(name, value)
        return
    try:
        a, b = value
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a positive integer or a 2-tuple of positive integers, got {value!r}."
        )
    _require_positive_int(f"{name}[0]", a)
    _require_positive_int(f"{name}[1]", b)


def _require_nonnegative_int(name, value):
    """Like _require_positive_int, but also accepts 0.

    kernel_size/pool_size=0 is the pointwise case: a plain per-cell channel
    projection, no neighbours at all (0 hexagonal rings). strides must stay
    strictly positive, so this is only used for kernel_size/pool_size.
    """
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")


_KERNEL_SIZE_UNITS = ("rings", "pixels")


def _require_kernel_size_unit(value):
    """Validate ``kernel_size_unit`` and return it.

    "rings" (default): kernel_size already is the hexagonal ring count --
    the number of hexagonal rings of neighbours around the centre cell, this
    port's and upstream HexagDLy's long-standing convention.

    "pixels": kernel_size is read as a square-kernel width instead, as in
    indexedconv's MaskedConv2d, so the same value means a comparable extent
    on both grids. See _hex_radius for the conversion.
    """
    if value not in _KERNEL_SIZE_UNITS:
        raise ValueError(f"kernel_size_unit must be one of {_KERNEL_SIZE_UNITS}, got {value!r}.")
    return value


def _mapped_inputs(layer, tensor_map):
    """The input tensor(s) of ``layer`` looked up in ``tensor_map`` (tensor id -> its replacement).

    ``layer.input`` is the input of the layer's FIRST graph node. A layer instance that already
    belongs to another model (or is called more than once) points into that other graph: say so,
    instead of a bare KeyError. Used by ``patch_model_for_hls`` (``freeze`` follows the graph
    itself and has no such limit)."""
    raw_in = layer.input
    try:
        if isinstance(raw_in, (list, tuple)):
            return [tensor_map[id(t)] for t in raw_in]
        return tensor_map[id(raw_in)]
    except KeyError:
        raise ValueError(
            f"Layer {layer.name!r} is not wired to this model's graph: its input is not one of "
            "this model's tensors. Either the layer was already used in another model, or it (or "
            "a layer upstream of it) is a layer that is called more than once, such as a shared "
            "layer. Build the model from fresh layers (for example "
            "layer.__class__.from_config(layer.get_config()) and set_weights, or "
            "keras.models.clone_model) and use that."
        ) from None


def _copy_layer(layer, built=True):
    """A new layer of the same class and config (through Keras serialization, which also handles
    HGQ2's own layers, whose ``get_config`` holds objects). Keras also writes the input shape there,
    and the copy has its variables at once; not with ``built=False``, for other input shapes."""
    try:
        serialized = keras.saving.serialize_keras_object(layer)
        if not built:
            serialized.pop("build_config", None)
        return keras.saving.deserialize_keras_object(serialized)
    except (ValueError, TypeError):
        if layer.weights:
            raise
        # a layer without weights that cannot be rebuilt from its config (a Lambda: the
        # deserialization refuses Python functions): nothing to copy, the layer is reused
        return layer


def _stacklevel_outside_package():
    """``stacklevel`` of the first caller that is not inside keras_hexagdly (the user's line).

    A fixed level breaks as soon as a layer subclasses another one (``QConv2d`` -> ``Conv2d``),
    since every ``__init__`` in the chain adds a frame."""
    level, frame = 2, sys._getframe(2)  # level 2 = the caller of _hex_radius
    while (
        frame is not None and frame.f_globals.get("__name__", "").split(".")[0] == "keras_hexagdly"
    ):
        frame, level = frame.f_back, level + 1
    return level


def _hex_radius(kernel_size, kernel_size_unit):
    """Convert a user-facing kernel_size to the ring count (hexbase_size)
    the hex machinery uses internally.

    unit="rings": kernel_size already is the ring count, unchanged.
    unit="pixels": kernel_size is a square-kernel width, radius = size // 2 --
    so 1 is pointwise (0 rings, a plain per-cell projection), 3 is the 7-cell
    hexagon (1 ring), 5 the 19-cell one (2 rings), matching a 3x3/5x5 square
    kernel's extent.

    A hexagonal window is centred on a cell, so it only exists for odd widths.
    An even width is rounded UP to the next odd one (2 gives the window of 3, 4
    that of 5; the identity is 1, not 2) rather than rejected, which keeps e.g. a
    default pool_size=2 usable, and a warning says so.
    """
    if kernel_size_unit == "rings":
        return kernel_size
    radius = kernel_size // 2
    if kernel_size > 0 and kernel_size % 2 == 0:
        warnings.warn(
            f"kernel_size_unit='pixels': a hexagonal window is centred on a cell, so it has "
            f"no even size; the size {kernel_size} is rounded up to {kernel_size + 1} (a window "
            f"of {1 + 3 * radius * (radius + 1)} cells). Use an odd size to silence this warning.",
            UserWarning,
            stacklevel=_stacklevel_outside_package(),  # the line that built the layer
        )
    return radius


def _require_depth_hex_kernel_size(name, value):
    """Validate the Conv3d/MaxPool3d ``kernel_size`` convention and return
    ``(depth, hex)``.

    A bare int sets both axes to the same value and must stay positive --
    there is no way to decouple them, and a 0-depth kernel is degenerate (no
    time frames at all), so a bare 0 is rejected even though 0 rings is
    otherwise valid. A 2-tuple sets the axes independently: the depth element
    must still be positive, but the hex element can be 0 (pointwise, e.g.
    ``(3, 0)``), using _hex_radius like the 2D layers.
    """
    if isinstance(value, int):
        _require_positive_int(name, value)
        return value, value
    try:
        depth, hexp = value
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a positive integer or a 2-tuple of (depth, hex), got {value!r}."
        )
    _require_positive_int(f"{name}[0]", depth)
    _require_nonnegative_int(f"{name}[1]", hexp)
    return depth, hexp


def _require_same_padding(padding):
    """Validate ``padding`` for the 2D hex layers.

    Hex layers always pad so the output size depends only on the stride, never
    on the kernel size -- the hexagonal analogue of Keras "same". The argument
    exists so they accept the same keywords as keras.layers.Conv2D /
    MaxPool2D; any other value is rejected rather than silently ignored.
    """
    if not isinstance(padding, str) or padding.lower() != "same":
        raise ValueError(
            f"padding={padding!r} is not supported: hexagonal layers always pad to "
            "keep the grid, the analogue of 'same'. Use padding='same'."
        )
    return "same"


def _require_bool(name, value):
    """Reject a non-boolean flag rather than reading it as truthy.

    Conv2d/Conv3d take ``use_bias`` in the fourth positional slot, where
    keras.layers.Conv2D takes ``padding``: without this check,
    ``Conv2d(8, 1, 1, "same")`` written the Keras way would silently mean
    ``use_bias="same"``, i.e. True. Returns a plain bool so the config stays
    serializable when a numpy bool is passed.
    """
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {value!r}.")
    return bool(value)


def _resolve_pool_size(pool_size, kernel_size):
    """Accept the Keras name ``pool_size`` and the HexagDLy name ``kernel_size``."""
    if pool_size is not None and kernel_size is not None:
        raise ValueError("Pass either pool_size or kernel_size, not both.")
    if pool_size is not None:
        return pool_size
    return 1 if kernel_size is None else kernel_size


class _CombinedFanInHeNormal(keras.initializers.Initializer):
    """He-normal initializer scaled by the fan-in of the WHOLE hex kernel.

    A hex convolution splits each output channel's receptive field across
    several separately-shaped tensors (kernel0, kernel1, ... -- or, with
    share_neighbors, one shared value per ring) whose contributions are
    SUMMED to produce the output. Calling a variance-scaling initializer
    (He-normal) on each piece with its own shape -- as upstream hexagdly,
    pytorch_hexagdly, and this port originally did -- calibrates each
    piece's variance as if it alone were the entire receptive field, so the
    summed output ends up with variance inflated by roughly the number of
    pieces (measured: ~sqrt(N) too much stddev per layer, N = number of
    sub-kernels, compounding across depth).

    Every piece is therefore drawn with the standard deviation of the TRUE
    combined fan-in (``total_fan_in``, all the taps times the input
    channels), whatever its own shape: the same truncated normal as
    keras.initializers.HeNormal, sqrt(2 / fan_in) before truncation.

    It is a real initializer, called by add_weight: the layer can be built
    anywhere Keras builds layers, including inside a traced function (a
    Sequential without an Input on its first fit, on TensorFlow and JAX).
    The values used to be drawn in build() and converted to NumPy there,
    which fails on a symbolic tensor.

    The seed is drawn from Python's ``random`` when the initializer is made,
    like the Keras initializers do: keras.utils.set_random_seed makes the
    weights reproducible, and each weight gets its own seed.

    debug=True gives all ones instead.
    """

    _TRUNCATION = 0.87962566103423978  # std of a unit normal truncated at +-2, as in Keras

    def __init__(self, total_fan_in, debug=False, seed=None):
        self.total_fan_in = int(total_fan_in)
        self.debug = bool(debug)
        self._init_seed = seed
        self.seed = random.randint(1, int(1e9)) if seed is None else seed

    def __call__(self, shape, dtype=None):
        if self.debug:
            return keras.ops.ones(shape, dtype=dtype)
        stddev = math.sqrt(2.0 / max(1, self.total_fan_in)) / self._TRUNCATION
        return keras.random.truncated_normal(
            shape, mean=0.0, stddev=stddev, dtype=dtype, seed=self.seed
        )

    def get_config(self):
        return {"total_fan_in": self.total_fan_in, "debug": self.debug, "seed": self._init_seed}


def _require_depth(input_shape, depth_size, what):
    """A 3D layer without depth padding needs at least `depth_size` frames: fewer gave an empty
    tensor on some backends and a backend error on the others."""
    depth = input_shape[1]
    if depth is not None and depth < depth_size:
        raise ValueError(
            f"{what} with a depth size of {depth_size} needs at least {depth_size} frames along "
            f"the depth axis, got input_shape={tuple(input_shape)}."
        )


def _infer_in_channels(input_shape):
    """Infer the input channel count from a channels-last input_shape[-1].

    Raises a clear error if the channel axis is undefined, rather than
    failing obscurely deep inside the hex sub-kernel decomposition.
    """
    in_channels = input_shape[-1]
    if in_channels is None:
        raise ValueError(
            "The channel axis of the input is undefined; hexagdly layers need a "
            "static channel dimension. Got input_shape={}.".format(tuple(input_shape))
        )
    return int(in_channels)


def _require_static_spatial(input_shape, dimensions):
    """Enforce that the spatial dims (H, W for 2D; D, H, W for 3D) are known.

    The hex addressing arithmetic in ``shape_for_odd/even_columns`` reads the
    height and width as Python ints (pad/slice amounts depend on the parity of the
    column count), so a dynamic/None spatial dim cannot work. Fail here with a
    readable message rather than crashing obscurely deep inside the conv.
    """
    if len(input_shape) != dimensions + 2:
        raise ValueError(
            f"A {dimensions}D hex layer takes a channels-last tensor of rank {dimensions + 2} "
            f"(batch, {'H, W' if dimensions == 2 else 'D, H, W'}, channels), "
            f"got input_shape={tuple(input_shape)}."
        )
    # channels-last: axis 0 = batch, last axis = channels; spatial axes in between.
    spatial = list(input_shape[1:-1])
    labels = ("H", "W") if dimensions == 2 else ("D", "H", "W")
    if any(s is None for s in spatial):
        named = ", ".join(f"{lbl}={s}" for lbl, s in zip(labels, spatial))
        raise ValueError(
            "hexagdly layers require statically-known spatial dimensions "
            "({}), but got input_shape={} ({}). The hex addressing arithmetic "
            "depends on the exact height/width (and on the parity of the column "
            "count), so they cannot be dynamic. Build the layer on a concrete "
            "shape (e.g. via keras.Input with fixed spatial sizes).".format(
                "/".join(labels), tuple(input_shape), named
            )
        )


# ----------------------------------------------------------------------------
# HexBase: structural twin of the PyTorch HexBase (channels-last)
# ----------------------------------------------------------------------------


class HexBase:
    def _check_bias(self, sub_kernels):
        """One bias per output channel. Any other length used to broadcast, silently, into a wrong
        number of channels or into one value for all of them."""
        channels = sub_kernels[0].shape[0]
        if self._bias_init is not None and self._bias_init.shape != (channels,):
            raise ValueError(
                f"{type(self).__name__}: bias must have one value per output channel, shape "
                f"({channels},), got shape {self._bias_init.shape}."
            )

    def _own_weight(self, name, value, dtype, trainable):
        """A weight that starts from ``value``, for the layers that are given theirs.

        Through ``add_weight`` and not ``keras.Variable``: its path then starts with the name of the
        layer. Keras' torch backend registers its parameters by path, so of two layers with a
        ``kernel0`` each it only knew the last one, and ``fit`` never reset the gradients of the
        other."""
        value = np.array(value, dtype=dtype)  # a copy: torch may share the memory of an array
        return self.add_weight(
            name=name,
            shape=value.shape,
            dtype=dtype,
            trainable=trainable,
            initializer=lambda shape, dtype=None: keras.ops.convert_to_tensor(value, dtype=dtype),
        )

    def __init__(self):
        self.hexbase_size = None
        self.depth_size = None
        self.hexbase_stride = None
        self.depth_stride = None
        # Cache key (the [..., H, W] shape the slices/pads below were computed
        # for), not a one-shot "computed yet?" flag: operation_with_arbitrary_
        # stride is reachable more than once with genuinely different spatial
        # shapes on the SAME layer instance (e.g. a diagnostic helper probing
        # an already-built/already-called layer with a different-sized input;
        # see notebooks/hexplot.py). A plain "computed once" flag would keep
        # serving the first shape's slices/pads forever, silently misindexing
        # -- or, when the odd/even column counts happen to differ, crashing
        # with a shape-mismatch inside keras.ops.concatenate/add.
        self._arbitrary_stride_shape_cache = None
        self.odd_columns_slices = []
        self.odd_columns_pads = []
        self.even_columns_slices = []
        self.even_columns_pads = []
        self.dimensions = None
        self.combine = None
        self.process = None
        self.kwargs = dict()

    # --- input_size: a PyTorch-size-like accessor on channels-last tensors -----
    # The original reads input.size()[-2] (H) and [-1] (W) on an NCHW/NCDHW
    # tensor. Channels-last puts W at axis `dimensions` and H at axis
    # `dimensions - 1`, so we expose a helper returning a NCHW-ordered shape
    # (..., H, W) and keep the original [-2]/[-1] indexing verbatim below.
    def _hw_ordered_size(self, input):
        s = list(input.shape)
        # channels-last: [..., H, W, C]; return [..., H, W] so [-2]=H, [-1]=W.
        return s[:-1]

    def shape_for_odd_columns(self, input_size, kernel_number):
        slices = [None, None, None, None]
        pads = [0, 0, 0, 0]
        # left
        pads[0] = kernel_number
        # right
        pads[1] = max(0, kernel_number - ((input_size[-1] - 1) % (2 * self.hexbase_stride)))
        # top
        pads[2] = self.hexbase_size - int(kernel_number / 2)
        # bottom
        constraint = (
            input_size[-2]
            - 1
            - int((input_size[-2] - 1 - int(self.hexbase_stride / 2)) / self.hexbase_stride)
            * self.hexbase_stride
        )
        bottom = (self.hexbase_size - int((kernel_number + 1) / 2)) - constraint
        if bottom >= 0:
            pads[3] = bottom
        else:
            slices[1] = bottom

        return slices, pads

    def shape_for_even_columns(self, input_size, kernel_number):
        slices = [None, None, None, None]
        pads = [0, 0, 0, 0]
        # left
        left = kernel_number - self.hexbase_stride
        if left >= 0:
            pads[0] = left
        else:
            slices[2] = -left
        # right
        pads[1] = max(
            0,
            kernel_number
            - ((input_size[-1] - 1 - self.hexbase_stride) % (2 * self.hexbase_stride)),
        )
        # top
        top_shift = -(kernel_number % 2) if (self.hexbase_stride % 2) == 1 else 0
        top = (
            (self.hexbase_size - int(kernel_number / 2)) + top_shift - int(self.hexbase_stride / 2)
        )
        if top >= 0:
            pads[2] = top
        else:
            slices[0] = -top
        # bottom
        bottom_shift = 0 if (self.hexbase_stride % 2) == 1 else -(kernel_number % 2)
        pads[3] = max(
            0,
            self.hexbase_size
            - int(kernel_number / 2)
            + bottom_shift
            - ((input_size[-2] - int(self.hexbase_stride / 2) - 1) % self.hexbase_stride),
        )

        return slices, pads

    # --- framework leaves: padding / slicing / dilation / stride / reorder -----

    def get_padded_input(self, input, pads):
        # pads = [left, right, top, bottom] (W then H), as built above.
        left, right, top, bottom = pads
        if self.dimensions == 2:
            # NHWC: pad H (axis 1) and W (axis 2).
            paddings = [[0, 0], [top, bottom], [left, right], [0, 0]]
        else:
            # NDHWC: pad H (axis 2) and W (axis 3); D (axis 1) unpadded.
            paddings = [[0, 0], [0, 0], [top, bottom], [left, right], [0, 0]]
        return keras.ops.pad(input, paddings, mode="constant", constant_values=0)

    def get_sliced_input(self, input, slices):
        # slices index the H (slices[0:2]) and W (slices[2:4]) axes.
        if self.dimensions == 2:
            return input[:, slices[0] : slices[1], slices[2] : slices[3], :]
        else:
            return input[:, :, slices[0] : slices[1], slices[2] : slices[3], :]

    def get_dilation(self, dilation_2d):
        # dilation_2d = (dh, dw) over the hex base; depth never dilated.
        if self.dimensions == 2:
            return tuple(dilation_2d)
        else:
            return tuple([1] + list(dilation_2d))

    def get_stride(self):
        if self.dimensions == 2:
            return (self.hexbase_stride, 2 * self.hexbase_stride)
        else:
            return (self.depth_stride, self.hexbase_stride, 2 * self.hexbase_stride)

    def get_ordered_output(self, input, order):
        # Reorder along the W axis (= self.dimensions in channels-last).
        return keras.ops.take(input, order, axis=self.dimensions)

    def _stabilize_3d_shape(self, input):
        """Launder a 3D input through a slice+concat identity so graph-mode shape
        inference stays consistent through the column-split convolution.

        keras.ops.conv can *trace* an odd/even column width one larger than it
        actually produces at run time when its input tensor was created by a pad
        op -- either the internal depth_padding='same' pad, or an upstream
        ZeroPadding3D in user code.  The stale trace-time width then makes the
        column-reorder gather (get_ordered_output) index out of bounds under
        tf.function / model.predict, e.g. ``indices[9] = 10 is not in [0, 10)``.
        Eager execution is unaffected, which is why it only surfaces in graph
        mode.  Rebuilding the tensor with a genuine concatenate resets that
        inference so trace-time and run-time widths agree.

        Identity operation.  Only the 3D path needs it (2D is unaffected); the
        depth axis (axis 1) always has length >= 1 so the split is safe.
        """
        if self.dimensions == 3:
            input = keras.ops.concatenate([input[:, :1], input[:, 1:]], axis=1)
        return input

    def _require_rows_for_stride(self, rows, cols):
        half = self.hexbase_stride // 2
        if rows < half or (rows == half and cols > self.hexbase_stride):
            # The even-column group starts stride // 2 rows down: with no row left
            # for it, the two groups come out with different heights and the
            # backend failed on their concatenation with an unreadable error (the
            # former assert tested >= 0, one row too lenient, and vanished under
            # python -O). With cols <= stride there is no even group at all, so
            # rows == stride // 2 is still fine there.
            raise ValueError(
                f"A hex layer with strides={self.hexbase_stride} needs more than "
                f"{self.hexbase_stride // 2} row(s) on a grid wider than the stride; "
                f"got {rows} row(s) and {cols} column(s)."
            )

    # --- output shape, without running the layer --------------------------------
    def _hex_output_size(self, rows, cols):
        """(rows, cols) of the output grid: the arithmetic of the two operations
        below, on sizes only."""
        stride, size = self.hexbase_stride, self.hexbase_size
        if stride == 1:
            return rows, cols
        self._require_rows_for_stride(rows, cols)

        def group(shape_for):  # sub-kernel 0: (2 * size + 1) rows, one column
            slices, pads = shape_for([rows, cols], 0)
            height = len(range(rows)[slices[0] : slices[1]]) + pads[2] + pads[3]
            width = len(range(cols)[slices[2] : slices[3]]) + pads[0] + pads[1]
            return (height - (2 * size + 1)) // stride + 1, (width - 1) // (2 * stride) + 1

        out_rows, out_cols = group(self.shape_for_odd_columns)
        if cols > stride:
            out_cols += group(self.shape_for_even_columns)[1]
        return out_rows, out_cols

    def compute_output_shape(self, input_shape):
        """Keras asks for it where it cannot call the layer (TimeDistributed, ...)."""
        input_shape = tuple(input_shape)
        _require_static_spatial(input_shape, self.dimensions)
        out_rows, out_cols = self._hex_output_size(input_shape[-3], input_shape[-2])
        channels = getattr(self, "filters", None) or getattr(self, "out_channels", None)
        shape = [input_shape[0]]
        if self.dimensions == 3:
            depth = input_shape[1]
            if getattr(self, "depth_padding", "valid") == "same":
                depth += self.depth_size - 1
            shape.append((depth - self.depth_size) // self.depth_stride + 1)
        return (*shape, out_rows, out_cols, channels or input_shape[-1])

    def _hex_convolution(self, input):
        """The convolution of a call, by the operations below or their equivalent on torch.

        Keras runs torch eagerly, where the many small operations of the sub-kernel decomposition
        cost far more than their arithmetic: see _torch_conv. A layer whose ``process`` or
        ``combine`` was replaced (the probes of build_neighbor_table) always takes the operations
        below, and so does a kernel without neighbours at stride 1, already a single convolution.
        """
        if (
            keras.backend.backend() == "torch"
            and type(self.process) is _ConvProcess
            and self.combine is keras.ops.add
            and (self.hexbase_size > 0 or self.hexbase_stride > 1)
        ):
            from keras_hexagdly._torch_conv import dense_hex_conv

            return dense_hex_conv(self, input)
        if self.hexbase_stride == 1:
            return self.operation_with_single_hexbase_stride(input)
        return self.operation_with_arbitrary_stride(input)

    # --- general operation with arbitrary stride (verbatim orchestration) ------
    def operation_with_arbitrary_stride(self, input):
        input = self._stabilize_3d_shape(input)
        rows, cols = self._hw_ordered_size(input)[-2:]
        self._require_rows_for_stride(rows, cols)
        odd_columns = None
        even_columns = None
        # With no more columns than the stride, the even-column group of the
        # output is empty and the odd group is the whole output. Computing the
        # empty group anyway runs an op on a zero-width input, which fails on
        # the TensorFlow and torch backends (and in upstream HexagDLy), so it
        # is skipped.
        has_even_columns = self._hw_ordered_size(input)[-1] > self.hexbase_stride

        # Recompute the per-sub-kernel slices/pads whenever the actual [..., H, W]
        # shape differs from the one they were last computed for -- not just
        # once ever. See the cache field's docstring in __init__ for why: this
        # method can be reached again with a genuinely different spatial shape
        # on the same layer instance, and reusing stale slices/pads silently
        # misindexes (or crashes on shape mismatch when the odd/even column
        # counts happen to differ between the two shapes).
        current_shape = tuple(self._hw_ordered_size(input))
        if current_shape != self._arbitrary_stride_shape_cache:
            self.odd_columns_slices = []
            self.odd_columns_pads = []
            self.even_columns_slices = []
            self.even_columns_pads = []
            for i in range(self.hexbase_size + 1):
                slices, pads = self.shape_for_odd_columns(self._hw_ordered_size(input), i)
                self.odd_columns_slices.append(slices)
                self.odd_columns_pads.append(pads)
                slices, pads = self.shape_for_even_columns(self._hw_ordered_size(input), i)
                self.even_columns_slices.append(slices)
                self.even_columns_pads.append(pads)
            self._arbitrary_stride_shape_cache = current_shape

        for i in range(self.hexbase_size + 1):
            dilation_base = (1, 1) if i == 0 else (1, 2 * i)

            if odd_columns is None:
                odd_columns = self.process(
                    self.get_padded_input(
                        self.get_sliced_input(input, self.odd_columns_slices[i]),
                        self.odd_columns_pads[i],
                    ),
                    getattr(self, "kernel" + str(i)),
                    dilation=self.get_dilation(dilation_base),
                    stride=self.get_stride(),
                    **self.kwargs,
                )
            else:
                odd_columns = self.combine(
                    odd_columns,
                    self.process(
                        self.get_padded_input(
                            self.get_sliced_input(input, self.odd_columns_slices[i]),
                            self.odd_columns_pads[i],
                        ),
                        getattr(self, "kernel" + str(i)),
                        dilation=self.get_dilation(dilation_base),
                        stride=self.get_stride(),
                    ),
                )

            if not has_even_columns:
                continue
            if even_columns is None:
                even_columns = self.process(
                    self.get_padded_input(
                        self.get_sliced_input(input, self.even_columns_slices[i]),
                        self.even_columns_pads[i],
                    ),
                    getattr(self, "kernel" + str(i)),
                    dilation=self.get_dilation(dilation_base),
                    stride=self.get_stride(),
                    **self.kwargs,
                )
            else:
                even_columns = self.combine(
                    even_columns,
                    self.process(
                        self.get_padded_input(
                            self.get_sliced_input(input, self.even_columns_slices[i]),
                            self.even_columns_pads[i],
                        ),
                        getattr(self, "kernel" + str(i)),
                        dilation=self.get_dilation(dilation_base),
                        stride=self.get_stride(),
                    ),
                )

        if not has_even_columns:
            return odd_columns

        concatenated_columns = keras.ops.concatenate((odd_columns, even_columns), self.dimensions)

        n_odd_columns = list(odd_columns.shape)[self.dimensions]
        n_even_columns = list(even_columns.shape)[self.dimensions]
        if n_odd_columns == n_even_columns:
            order = [int(i + x * n_even_columns) for i in range(n_even_columns) for x in range(2)]
        else:
            order = [int(i + x * n_odd_columns) for i in range(n_even_columns) for x in range(2)]
            order.append(n_even_columns)

        return self.get_ordered_output(concatenated_columns, order)

    # --- faster single-stride special case (verbatim orchestration) -----------
    def operation_with_single_hexbase_stride(self, input):
        input = self._stabilize_3d_shape(input)
        columns_mod2 = self._hw_ordered_size(input)[-1] % 2
        # A single-column grid has no even columns, so the odd-kernel
        # even-column group is empty -- skipped for the same reason as in
        # operation_with_arbitrary_stride.
        has_even_columns = self._hw_ordered_size(input)[-1] > 1
        odd_kernels_odd_columns = []
        odd_kernels_even_columns = []
        even_kernels_all_columns = []

        even_kernels_all_columns = self.process(
            self.get_padded_input(input, [0, 0, self.hexbase_size, self.hexbase_size]),
            self.kernel0,
            stride=(1, 1) if self.dimensions == 2 else (self.depth_stride, 1, 1),
            **self.kwargs,
        )
        # hexbase_size=0 (pointwise, no neighbours at all) has no kernel1+, so
        # kernel0 alone -- already a full-resolution per-cell op, no odd/even
        # column split needed -- is the entire output. Returning early avoids
        # falling into the concatenation below with the odd_kernels_* lists
        # still empty.
        if self.hexbase_size == 0:
            return even_kernels_all_columns
        if self.hexbase_size >= 1:
            odd_kernels_odd_columns = self.process(
                self.get_padded_input(
                    input, [1, columns_mod2, self.hexbase_size, self.hexbase_size - 1]
                ),
                self.kernel1,
                dilation=self.get_dilation((1, 2)),
                stride=self.get_stride(),
            )
            if has_even_columns:
                odd_kernels_even_columns = self.process(
                    self.get_padded_input(
                        input,
                        [0, 1 - columns_mod2, self.hexbase_size - 1, self.hexbase_size],
                    ),
                    self.kernel1,
                    dilation=self.get_dilation((1, 2)),
                    stride=self.get_stride(),
                )

        if self.hexbase_size > 1:
            for i in range(2, self.hexbase_size + 1):
                if i % 2 == 0:
                    even_kernels_all_columns = self.combine(
                        even_kernels_all_columns,
                        self.process(
                            self.get_padded_input(
                                input,
                                [
                                    i,
                                    i,
                                    self.hexbase_size - int(i / 2),
                                    self.hexbase_size - int(i / 2),
                                ],
                            ),
                            getattr(self, "kernel" + str(i)),
                            dilation=self.get_dilation((1, 2 * i)),
                            stride=(1, 1) if self.dimensions == 2 else (self.depth_stride, 1, 1),
                        ),
                    )
                else:
                    x = self.hexbase_size + int((1 - i) / 2)
                    odd_kernels_odd_columns = self.combine(
                        odd_kernels_odd_columns,
                        self.process(
                            self.get_padded_input(input, [i, i - 1 + columns_mod2, x, x - 1]),
                            getattr(self, "kernel" + str(i)),
                            dilation=self.get_dilation((1, 2 * i)),
                            stride=self.get_stride(),
                        ),
                    )
                    if has_even_columns:
                        odd_kernels_even_columns = self.combine(
                            odd_kernels_even_columns,
                            self.process(
                                self.get_padded_input(input, [i - 1, i - columns_mod2, x - 1, x]),
                                getattr(self, "kernel" + str(i)),
                                dilation=self.get_dilation((1, 2 * i)),
                                stride=self.get_stride(),
                            ),
                        )

        if not has_even_columns:
            return self.combine(even_kernels_all_columns, odd_kernels_odd_columns)

        odd_kernels_concatenated_columns = keras.ops.concatenate(
            (odd_kernels_odd_columns, odd_kernels_even_columns), self.dimensions
        )

        n_odd_columns = list(odd_kernels_odd_columns.shape)[self.dimensions]
        n_even_columns = list(odd_kernels_even_columns.shape)[self.dimensions]
        if n_odd_columns == n_even_columns:
            order = [int(i + x * n_even_columns) for i in range(n_even_columns) for x in range(2)]
        else:
            order = [int(i + x * n_odd_columns) for i in range(n_even_columns) for x in range(2)]
            order.append(n_even_columns)

        return self.combine(
            even_kernels_all_columns,
            self.get_ordered_output(odd_kernels_concatenated_columns, order),
        )


# ----------------------------------------------------------------------------
# Convolution process leaf
# ----------------------------------------------------------------------------


class _ConvProcess:
    """Callable mimicking F.conv2d/conv3d on channels-last tensors.

    Kernels are stored channels-last (``(kH, kW, in, out)`` / 3D analogue), the
    layout ``keras.ops.conv`` expects. Dilation is realised by pre-dilating the
    kernel (zero insertion), so the actual conv always runs with dilation 1 and
    'valid' padding (the explicit hexagdly padding is already applied upstream).
    """

    def __init__(self, dimensions):
        self.dimensions = dimensions

    def __call__(self, input, kernel, dilation=None, stride=None, bias=None):
        if self.dimensions == 2:
            if dilation is not None:
                kernel = _dilate_kernel(kernel, dilation)
            sh, sw = (1, 1) if stride is None else stride
            out = keras.ops.conv(
                input,
                kernel,
                strides=(sh, sw),
                padding="valid",
                data_format="channels_last",
            )
        else:
            if dilation is not None:
                kernel = _dilate_kernel(kernel, dilation)
            sd, sh, sw = (1, 1, 1) if stride is None else stride
            out = keras.ops.conv(
                input,
                kernel,
                strides=(sd, sh, sw),
                padding="valid",
                data_format="channels_last",
            )
        if bias is not None:
            # channels-last: bias shape (out_channels,) broadcasts over the last axis.
            out = keras.ops.add(out, bias)
        return out


# ----------------------------------------------------------------------------
# Max-pool process leaf (dilation + stride via shifted-slice reduction)
# ----------------------------------------------------------------------------


def _tie_sharing_maximum():
    """``maximum(a, b)`` whose gradient is shared equally between a and b where they are equal.

    That is what torch.maximum and jax.numpy.maximum do. tf.maximum gives the whole
    gradient to its first argument, so on TensorFlow a max pooling over a flat region
    (zeros after a ReLU, the zero padding of the border) trained differently from the
    two other backends. Same values everywhere; only the TensorFlow gradient changes.

    On torch, keras.ops.maximum of two float64 tensors returns float32 (Keras 3.12): a
    max pooling under a float64 policy lost its precision. torch.maximum keeps the dtype.
    """
    if keras.backend.backend() == "torch":
        import torch

        def same_dtype_maximum(a, b):
            if torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype:
                return torch.maximum(a, b)
            return keras.ops.maximum(a, b)

        return same_dtype_maximum
    if keras.backend.backend() != "tensorflow":
        return keras.ops.maximum
    import tensorflow as tf

    @tf.custom_gradient
    def maximum(a, b):
        def grad(upstream):
            half = tf.cast(0.5, upstream.dtype)
            one = tf.cast(1.0, upstream.dtype)
            to_a = tf.where(a > b, one, tf.where(tf.equal(a, b), half, one - one))
            return upstream * to_a, upstream * (one - to_a)

        return tf.maximum(a, b), grad

    def same_shape_maximum(a, b):
        a, b = tf.convert_to_tensor(a), tf.convert_to_tensor(b)
        if a.dtype != b.dtype or a.shape != b.shape:  # the gradient above assumes neither
            return keras.ops.maximum(a, b)
        return maximum(a, b)

    return same_shape_maximum


_maximum = _tie_sharing_maximum()


class _MaxPoolProcess:
    """Callable mimicking F.max_pool2d/3d on channels-last tensors.

    The pooling primitive can't combine dilation and stride, so we reduce over
    the window explicitly: for each tap offset in the (dilated) window we take a
    strided slice of the input and max them together. Exactly reproduces a hex
    max pool. The "kernel" here is a window *size* tuple, as in the original.
    """

    reduce = staticmethod(_maximum)

    def __init__(self, dimensions):
        self.dimensions = dimensions

    def __call__(self, input, window, dilation=None, stride=None, bias=None):
        if self.dimensions == 2:
            kh, kw = window
            dh, dw = (1, 1) if dilation is None else dilation
            sh, sw = (1, 1) if stride is None else stride
            # One strided slice per cell, on every backend. The vertical part of the
            # window could go through the backend's own max pooling (1.1x to 3.5x
            # faster on JAX and torch), but that one gives the whole gradient to a
            # single cell at ties where the maximum of slices shares it (see
            # _tie_sharing_maximum for TensorFlow), and TensorFlow's drops NaN: the
            # three backends must give the same values and the same gradients.
            taps = [input[:, a * dh :: sh, b * dw :: sw, :] for a in range(kh) for b in range(kw)]
            return _reduce_aligned(taps, (1, 2), self.reduce)
        else:
            kd, kh, kw = window
            dd, dh, dw = (1, 1, 1) if dilation is None else dilation
            sd, sh, sw = (1, 1, 1) if stride is None else stride
            taps = [
                input[:, c * dd :: sd, a * dh :: sh, b * dw :: sw, :]
                for c in range(kd)
                for a in range(kh)
                for b in range(kw)
            ]
            return _reduce_aligned(taps, (1, 2, 3), self.reduce)


class _SumPoolProcess(_MaxPoolProcess):
    """Same window walk as _MaxPoolProcess, summing the taps instead.

    Sums with ``+`` rather than keras.ops.add: on the TensorFlow backend
    keras.ops.add rewrites some additions as bias_add, which fails on the
    zero-width column group a narrow grid with a large stride produces.
    keras.ops.maximum, used by MaxPool2d, has no such rewrite.
    """

    reduce = staticmethod(operator.add)


def _reduce_aligned(taps, axes, op):
    """Element-wise ``op`` (max or sum) of window taps, each cropped to the
    common minimum size.

    Strided shifted slices differ in length by up to one along each axis; the
    last (most-shifted) tap is the shortest and its size equals the VALID-conv
    output size, so cropping every tap to the per-axis minimum matches the
    PyTorch pooling output exactly.
    """
    min_sizes = {}
    for ax in axes:
        min_sizes[ax] = min(int(t.shape[ax]) for t in taps)
    acc = None
    for t in taps:
        sl = [slice(None)] * len(t.shape)
        for ax in axes:
            sl[ax] = slice(0, min_sizes[ax])
        t = t[tuple(sl)]
        acc = t if acc is None else op(acc, t)
    return acc


# ----------------------------------------------------------------------------
# Weight sharing (share_neighbors): tie kernel cells together by physical
# offset, three ways -- ported from pytorch-hexagdly, which is the reference
# implementation for this feature (this port previously had only "ring", and
# had a real bug in it; see the note on _PROBE_ANCHOR_PARITY below).
#
#   "ring" -- one weight per hex ring (n+1 weights total): TDSCAN-style, all
#             cells equidistant from the center share a weight.
#   "diag" -- antipodal pairs: cells at offset (dr,dc) and (-dr,-dc) share.
#             1 + 3*n*(n+1)/2 weights.
#   "sym"  -- adjacent pairs along the outer boundary of each ring, grouped by
#             60-degree rotational symmetry. Same weight count as "diag".
#
# The hexagdly offset layout does not map cleanly to a textbook hex-coordinate
# distance formula (the per-column vertical shift is asymmetric). Rather than
# risk a silently-wrong closed form, "ring" is derived EMPIRICALLY: a
# single-tap impulse through the (validated) custom-kernel conv reveals each
# cell's physical (row, col) offset from the center, and the ring is the
# smallest kernel size whose support contains that offset. "diag"/"sym" reuse
# pytorch-hexagdly's own hand-verified tables (n=1,2 only -- neither this port
# nor upstream defines them for n>2).
# ----------------------------------------------------------------------------

_WEIGHT_MAP_CACHE = {}

# _tap_offset probes kernel size nn using a synthetic grid of size g = 6*nn+11,
# centered at cen = g//2. Since g grows with nn, cen's COLUMN PARITY flips
# between probes of different nn (g=17 -> cen=8, even; g=23 -> cen=11, odd) --
# and hexagdly's addressing is parity-dependent (the zig-zag itself), so two
# probes run at different nn were being read against inconsistent parity
# references. Concretely: ring_maps_2d(2) classified 4 of 19 taps in the wrong
# ring (the (+-1,+-1) diagonal cells), because support[1] (probed at nn=1,
# even column) and support[2] (probed at nn=2, odd column) don't describe the
# same physical geometry. Anchoring every probe to the SAME column parity,
# verified to reproduce pytorch-hexagdly's hand-checked ring map for n=2
# exactly (element-for-element), fixes it.
_PROBE_ANCHOR_PARITY = 0  # even column; arbitrary but must be probe-invariant


_TAP_OFFSET_CACHE = {}


def _tap_offsets(n):
    """Physical (dr, dc) offset of every sub-kernel cell (i, r, c) for kernel size n.

    One probe: a Conv2d_CustomKernel whose cells each carry a distinct integer
    weight, on a centered impulse. Every cell reaches a different pixel, so the
    value read at a pixel names the cell that put it there. Pure measurement, no
    coordinate assumptions -- except the probe's center column parity is pinned
    to _PROBE_ANCHOR_PARITY (see that constant for why). float32 throughout (the
    probe ignores the global dtype policy: these are small integers used as
    labels, and must stay exact).

    This used to fire one probe *per cell* (building and running a layer each
    time): 5 s for "ring" sharing at kernel size 5, in the layer's __init__.
    """
    if n in _TAP_OFFSET_CACHE:
        return _TAP_OFFSET_CACHE[n]
    g = 6 * n + 11
    cen = g // 2
    if cen % 2 != _PROBE_ANCHOR_PARITY:
        cen += 1
    imp = np.zeros((1, g, g, 1), np.float32)
    imp[0, cen, cen, 0] = 1.0
    subk, cells = [], []
    for k in range(n + 1):
        kh = 2 * n + 1 - k
        kw = 1 if k == 0 else 2
        a = np.zeros((1, 1, kh, kw), np.float32)
        for r in range(kh):
            for c in range(kw):
                cells.append((k, r, c))
                a[0, 0, r, c] = float(len(cells))  # label, from 1
        subk.append(a)
    out = keras.ops.convert_to_numpy(
        Conv2d_CustomKernel(sub_kernels=subk, strides=1, dtype="float32")(
            keras.ops.convert_to_tensor(imp, dtype="float32")
        )
    )[0, :, :, 0]
    offsets = {}
    for row, col in np.argwhere(out > 0.5):
        offsets[cells[int(round(float(out[row, col]))) - 1]] = (int(row - cen), int(col - cen))
    if len(offsets) != len(cells):
        raise RuntimeError(
            f"hex tap probe for kernel size {n}: {len(offsets)} cells found, {len(cells)} expected."
        )
    _TAP_OFFSET_CACHE[n] = offsets
    return offsets


def _tap_offset(n, i, r, c):
    """Physical (dr, dc) offset of sub-kernel cell (i, r, c) for kernel size n."""
    return _tap_offsets(n)[(i, r, c)]


def _ring_maps_2d_uncached(n):
    """Empirical ring derivation (see the module-level note above)."""
    support = {}
    for nn in range(1, n + 1):
        offs = set()
        for i in range(nn + 1):
            rows = 2 * nn + 1 - i
            cols = 1 if i == 0 else 2
            for r in range(rows):
                for c in range(cols):
                    offs.add(_tap_offset(nn, i, r, c))
        support[nn] = offs

    def ring_of(off):
        if off == (0, 0):
            return 0
        for nn in range(1, n + 1):
            if off in support[nn]:
                return nn
        raise ValueError(f"offset {off} not within kernel size {n}")

    ring_maps = []
    for i in range(n + 1):
        rows = 2 * n + 1 - i
        cols = 1 if i == 0 else 2
        m = np.zeros((rows, cols), dtype=np.int32)
        for r in range(rows):
            for c in range(cols):
                m[r, c] = ring_of(_tap_offset(n, i, r, c))
        ring_maps.append(m)
    return ring_maps, n + 1


# Hand-verified weight-group tables for "diag" and "sym", ported verbatim from
# pytorch-hexagdly's `_HARDCODED_MAPS` (the reference implementation for these
# two modes). Both modes are parity-independent at n=1,2 (upstream carries a
# per-parity variant purely for a "diag"/"sym" future beyond n=2 that neither
# port actually implements; the even- and odd-column tables it stores are
# identical, so only one copy is kept here). Sub-kernel shapes/ordering are
# identical between the two ports (both mirror hexagdly's own decomposition),
# so these arrays apply to keras-hexagdly's Conv2d_CustomKernel sub-kernels
# unchanged -- confirmed by cross-checking "ring" n=2 element-for-element
# against pytorch-hexagdly's own hardcoded ring table after the parity fix
# above.
_DIAG_SYM_MAPS = {
    ("diag", 1): ([np.array([[3], [0], [3]]), np.array([[1, 2], [2, 1]])], 4),
    ("diag", 2): (
        [
            np.array([[1], [5], [0], [5], [1]]),
            np.array([[3, 2], [8, 7], [7, 8], [2, 3]]),
            np.array([[6, 4], [9, 9], [4, 6]]),
        ],
        10,
    ),
    ("sym", 1): ([np.array([[2], [0], [3]]), np.array([[2, 1], [3, 1]])], 4),
    ("sym", 2): (
        [
            np.array([[4], [3], [0], [1], [7]]),
            np.array([[9, 4], [3, 2], [1, 2], [7, 6]]),
            np.array([[9, 5], [8, 5], [8, 6]]),
        ],
        10,
    ),
}

SHARE_NEIGHBORS_MODES = ("ring", "diag", "sym")


def weight_maps_2d(n, mode="ring"):
    """For kernel size ``n`` and sharing ``mode``, return ``(weight_maps, num_weights)``.

    ``weight_maps[i]`` is an int array of shape ``(rows_i, cols_i)`` giving the
    weight-group index of every cell of sub-kernel ``i``; ``num_weights`` is the
    number of distinct shared weights that mode produces for this kernel size.

    mode="ring": any kernel size (derived empirically, cached).
    mode="diag"/"sym": kernel_size 0 to 2 only (hand-verified tables, ported
    from pytorch-hexagdly, which does not define them beyond n=2 either).
    """
    if mode not in SHARE_NEIGHBORS_MODES:
        raise ValueError(
            f"share_neighbors mode must be one of {SHARE_NEIGHBORS_MODES}, got {mode!r}."
        )
    key = (mode, n)
    if key not in _WEIGHT_MAP_CACHE:
        _WEIGHT_MAP_CACHE[key] = _weight_maps_2d_uncached(n, mode)
    # Copies: the caller's arrays used to be the cached ones, so writing into
    # them changed the sharing of every layer built afterwards.
    maps, num = _WEIGHT_MAP_CACHE[key]
    return [m.copy() for m in maps], num


def _weight_maps_2d_uncached(n, mode):

    if mode == "ring" or n == 0:  # a single cell: there is nothing to share, in any mode
        result = _ring_maps_2d_uncached(n)
    else:
        if (mode, n) not in _DIAG_SYM_MAPS:
            raise NotImplementedError(
                f"share_neighbors={mode!r} is only implemented for kernel_size 0, 1 and 2, "
                f"got kernel_size={n}."
            )
        maps, num = _DIAG_SYM_MAPS[(mode, n)]
        result = ([m.copy() for m in maps], num)
    return result


def ring_maps_2d(n):
    """Back-compat alias: ``weight_maps_2d(n, "ring")``."""
    return weight_maps_2d(n, "ring")


def _normalize_share_neighbors(value):
    """False/None -> False (off); True -> "ring" (back-compat default mode);
    a mode string -> itself, validated."""
    if value is False or value is None:
        return False
    if value is True:
        return "ring"
    if value in SHARE_NEIGHBORS_MODES:
        return value
    raise ValueError(
        f"share_neighbors must be False, True, or one of {SHARE_NEIGHBORS_MODES}, got {value!r}."
    )


# ----------------------------------------------------------------------------
# Public layers
# ----------------------------------------------------------------------------


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class Conv2d(HexBase, keras.layers.Layer):
    """2D hexagonal convolution (Keras port of hexagdly.Conv2d).

    Input/output are channels-last: ``(N, H, W, C)``.

    Precondition: the spatial dimensions ``H`` and ``W`` must be statically known
    at build time. The hex addressing arithmetic computes pad/slice amounts from
    the exact height/width (and the parity of the column count), so neither can be
    dynamic (``None``); ``build`` raises a clear ``ValueError`` if either is. The
    channel dimension is always inferred from ``input_shape[-1]`` -- there is no
    constructor argument for it, matching standard Keras layers.

    ``padding`` and ``activation`` are accepted as keyword arguments like in
    ``keras.layers.Conv2D``, so either layer can be built from one set of
    keyword arguments. ``activation`` takes the same values; ``padding`` only
    accepts ``"same"``, since the hex grid is always padded and the output
    size depends only on the stride.

    ``kernel_size`` counts hexagonal rings by default (``kernel_size_unit=
    "rings"``): ``0`` is a plain per-cell projection (no neighbours), ``1``
    the 7-cell hexagon, and so on. ``kernel_size_unit="pixels"`` reads it as
    a square-kernel width instead -- see :func:`_hex_radius`.
    """

    def __init__(
        self,
        filters,
        kernel_size=1,
        strides=1,
        use_bias=True,
        debug=False,
        share_neighbors=False,
        name=None,
        padding="same",
        activation=None,
        kernel_size_unit="rings",
        **kwargs,
    ):
        keras.layers.Layer.__init__(self, name=name, **kwargs)
        HexBase.__init__(self)
        kernel_size = _plain_ints(kernel_size)
        _require_nonnegative_int("kernel_size", kernel_size)
        strides = _plain_ints(strides)
        _require_positive_int("strides", strides)
        self.in_channels = None
        self.filters = _plain_ints(filters)
        _require_positive_int("filters", self.filters)
        self.kernel_size = kernel_size
        self.kernel_size_unit = _require_kernel_size_unit(kernel_size_unit)
        self.strides = strides
        self.padding = _require_same_padding(padding)
        self.activation = keras.activations.get(activation)
        self.hexbase_size = _hex_radius(kernel_size, self.kernel_size_unit)
        self.hexbase_stride = strides
        self.debug = _require_bool("debug", debug)
        self.use_bias = _require_bool("use_bias", use_bias)
        self.share_neighbors = _normalize_share_neighbors(share_neighbors)
        self.dimensions = 2
        self.process = _ConvProcess(2)
        self.combine = keras.ops.add
        # Weight-group geometry depends only on kernel size + mode, so it can be
        # derived now.
        if self.share_neighbors:
            self._ring_maps, self.num_rings = weight_maps_2d(
                self.hexbase_size, self.share_neighbors
            )
        self.kwargs = {"bias": None}

    def build(self, input_shape):
        _require_static_spatial(input_shape, self.dimensions)
        in_channels = _infer_in_channels(input_shape)
        self.in_channels = in_channels
        # Like keras.layers.Conv2D: a later call on another channel count is an error. Without
        # it the backend ran a grouped convolution on the mismatched kernel, silently.
        self.input_spec = keras.layers.InputSpec(ndim=self.dimensions + 2, axes={-1: in_channels})
        out_channels = self.filters

        # Total physical taps across kernel0..kernel{hexbase_size} -- the TRUE
        # combined receptive field whose summed output needs variance-preserving
        # init. See _CombinedFanInHeNormal for why this must be combined, not
        # computed per sub-kernel.
        total_taps = sum(
            (1 + 2 * self.hexbase_size - i) * (1 if i == 0 else 2)
            for i in range(self.hexbase_size + 1)
        )
        fan_in = total_taps * in_channels

        # NOTE: trainable weights are created with self.add_weight (NOT a raw
        # Variable) so Keras tracks them in trainable_variables -- essential for
        # use inside a functional Model. They are kept under dedicated attribute
        # names; the kernel{i} attributes the forward pass reads are *derived*
        # tensors set per call (materialized below), never the source of truth.
        if self.share_neighbors:
            # One weight per hex ring, broadcast to every cell of that ring at
            # forward time (see _materialize_kernels). num_rings = n + 1.
            self.ring_weights = self.add_weight(
                name="ring_weights",
                shape=(self.num_rings, in_channels, out_channels),
                initializer=_CombinedFanInHeNormal(fan_in, self.debug),
                trainable=True,
            )
            # The ring maps stay NumPy arrays: a backend tensor made here belongs
            # to whatever graph build() runs in, and a layer built inside a traced
            # function (or shared between two models) then failed on it.
            self._ring_idx = [np.asarray(m, dtype=np.int32) for m in self._ring_maps]
        else:
            self._base_kernels = []
            for i in range(self.hexbase_size + 1):
                kh = 1 + 2 * self.hexbase_size - i
                kw = 1 if i == 0 else 2
                self._base_kernels.append(
                    self.add_weight(
                        name=f"base_kernel{i}",
                        shape=(kh, kw, in_channels, out_channels),
                        initializer=_CombinedFanInHeNormal(fan_in, self.debug),
                        trainable=True,
                    )
                )

        if self.use_bias:
            bval = keras.initializers.Ones() if self.debug else keras.initializers.Constant(0.01)
            self.bias_tensor = self.add_weight(
                name="bias", shape=(out_channels,), initializer=bval, trainable=True
            )
            self.kwargs = {"bias": self.bias_tensor}
        else:
            self.kwargs = {"bias": None}
        super().build(input_shape)

    def _materialize_kernels(self):
        """Set the kernel{i} tensors the forward pass reads.

        Non-shared: kernel{i} is just the tracked base weight. Shared: kernel{i}
        is gathered from ring_weights via the ring map (gradient flows back into
        ring_weights, so every cell of a ring shares one weight, like TDSCAN).
        Either way kernel{i} is a derived tensor, recomputed each call, never a
        tracked Variable -- the tracked weights are ring_weights / _base_kernels.
        """
        if self.share_neighbors:
            for i in range(self.hexbase_size + 1):
                setattr(
                    self,
                    "kernel" + str(i),
                    # Not on axis 0: there the gradient of tf.gather is an IndexedSlices with
                    # repeated indices, whose pieces Keras squares (Adam) or clips before their sum.
                    keras.ops.take(self.ring_weights[None], self._ring_idx[i], axis=1)[0],
                )
        else:
            for i in range(self.hexbase_size + 1):
                setattr(self, "kernel" + str(i), self._base_kernels[i])

    def call(self, input):
        self._materialize_kernels()
        return self.activation(self._hex_convolution(input))

    def get_config(self):
        # NOTE: no 'in_channels' key -- it's not a constructor argument (always
        # inferred in build()), so it must not appear here or from_config()
        # would pass it back in as an unrecognized kwarg.
        config = super().get_config()
        config.update(
            {
                "filters": self.filters,
                "kernel_size": self.kernel_size,
                "strides": self.strides,
                "padding": self.padding,
                "activation": keras.activations.serialize(self.activation),
                "use_bias": self.use_bias,
                "debug": self.debug,
                "share_neighbors": self.share_neighbors,
                "kernel_size_unit": self.kernel_size_unit,
            }
        )
        return config


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class Conv3d(HexBase, keras.layers.Layer):
    """3D hexagonal convolution (Keras port of hexagdly.Conv3d).

    Input/output are channels-last: ``(N, D, H, W, C)`` (D = depth/time).

    Precondition: the spatial dimensions ``D``, ``H`` and ``W`` must be statically
    known at build time. The hex addressing arithmetic computes pad/slice amounts
    from the exact height/width (and the parity of the column count), so they
    cannot be dynamic (``None``); ``build`` raises a clear ``ValueError`` if any
    is. The channel dimension is always inferred from ``input_shape[-1]`` -- there
    is no constructor argument for it, matching standard Keras layers.

    ``activation`` takes the same values as in ``keras.layers.Conv3D``. Border
    handling stays split as before: the hex plane is always padded, and the
    depth axis is controlled by ``depth_padding``.

    ``kernel_size``'s hex element follows ``kernel_size_unit`` like
    :class:`Conv2d` -- the depth element is never a hex radius, so it always
    stays the literal value regardless of the unit. See :func:`_hex_radius`.
    """

    def __init__(
        self,
        filters,
        kernel_size=1,
        strides=1,
        use_bias=True,
        debug=False,
        share_neighbors=False,
        depth_padding="valid",
        name=None,
        activation=None,
        kernel_size_unit="rings",
        **kwargs,
    ):
        keras.layers.Layer.__init__(self, name=name, **kwargs)
        HexBase.__init__(self)
        kernel_size = _plain_ints(kernel_size)
        depth_size, hex_kernel_size = _require_depth_hex_kernel_size("kernel_size", kernel_size)
        strides = _plain_ints(strides)
        _require_positive_int_or_pair("strides", strides)
        self.in_channels = None
        self.filters = _plain_ints(filters)
        _require_positive_int("filters", self.filters)
        self.kernel_size = kernel_size
        self.kernel_size_unit = _require_kernel_size_unit(kernel_size_unit)
        self.strides = strides
        self.activation = keras.activations.get(activation)
        self.depth_size = depth_size
        self.hexbase_size = _hex_radius(hex_kernel_size, self.kernel_size_unit)
        if isinstance(strides, int):
            self.hexbase_stride = strides
            self.depth_stride = strides
        else:
            assert len(strides) == 2, "Need a tuple of two ints to set strides"
            self.hexbase_stride = strides[1]
            self.depth_stride = strides[0]
        self.debug = _require_bool("debug", debug)
        self.use_bias = _require_bool("use_bias", use_bias)
        self.share_neighbors = _normalize_share_neighbors(share_neighbors)
        # Depth (time) border handling. "valid" (default) = no depth pad, output
        # depth = D - kernel + 1 (original hexagdly behaviour). "same" = zero-pad
        # (kernel-1)//2 on each side so output depth = input depth, kernel centred
        # on each time step -- this matches TDSCAN's temporal window (eps_t each
        # side, zero-padded borders). Only affects the depth axis; the hex base is
        # untouched.
        if depth_padding not in ("valid", "same"):
            raise ValueError("depth_padding must be 'valid' or 'same'.")
        self.depth_padding = depth_padding
        self.dimensions = 3
        self.process = _ConvProcess(3)
        self.combine = keras.ops.add
        if self.share_neighbors:
            self._ring_maps, self.num_rings = weight_maps_2d(
                self.hexbase_size, self.share_neighbors
            )
        self.kwargs = {"bias": None}

    def build(self, input_shape):
        _require_static_spatial(input_shape, self.dimensions)
        in_channels = _infer_in_channels(input_shape)
        self.in_channels = in_channels
        # Like keras.layers.Conv2D: a later call on another channel count is an error. Without
        # it the backend ran a grouped convolution on the mismatched kernel, silently.
        self.input_spec = keras.layers.InputSpec(ndim=self.dimensions + 2, axes={-1: in_channels})
        out_channels = self.filters

        if self.depth_padding == "valid":
            _require_depth(input_shape, self.depth_size, "A Conv3d (depth_padding='valid')")
        # Total physical taps across kernel0..kernel{hexbase_size} (including
        # the depth axis) -- see Conv2d.build / _CombinedFanInHeNormal.
        total_taps = self.depth_size * sum(
            (1 + 2 * self.hexbase_size - i) * (1 if i == 0 else 2)
            for i in range(self.hexbase_size + 1)
        )
        fan_in = total_taps * in_channels

        # Trainable weights via self.add_weight (Keras tracks them); kernel{i} the
        # forward pass reads are derived tensors set per call (see _materialize_kernels).
        if self.share_neighbors:
            # Share over the HEX axes only; the depth (time) axis stays fully
            # independent -- exactly TDSCAN's (L, num_rings, ...) layout. So
            # ring_weights is (depth, num_rings, in, out).
            self.ring_weights = self.add_weight(
                name="ring_weights",
                shape=(self.depth_size, self.num_rings, in_channels, out_channels),
                initializer=_CombinedFanInHeNormal(fan_in, self.debug),
                trainable=True,
            )
            # NumPy, not backend tensors: see Conv2d.build.
            self._ring_idx = [np.asarray(m, dtype=np.int32) for m in self._ring_maps]
        else:
            self._base_kernels = []
            for i in range(self.hexbase_size + 1):
                kh = 1 + 2 * self.hexbase_size - i
                kw = 1 if i == 0 else 2
                self._base_kernels.append(
                    self.add_weight(
                        name=f"base_kernel{i}",
                        shape=(self.depth_size, kh, kw, in_channels, out_channels),
                        initializer=_CombinedFanInHeNormal(fan_in, self.debug),
                        trainable=True,
                    )
                )

        if self.use_bias:
            bval = keras.initializers.Ones() if self.debug else keras.initializers.Constant(0.01)
            self.bias_tensor = self.add_weight(
                name="bias", shape=(out_channels,), initializer=bval, trainable=True
            )
            self.kwargs = {"bias": self.bias_tensor}
        else:
            self.kwargs = {"bias": None}
        super().build(input_shape)

    def _materialize_kernels(self):
        """Set kernel{i} for the forward pass: gathered from ring_weights along
        the ring axis (depth left independent) when shared, else the base weight."""
        if self.share_neighbors:
            for i in range(self.hexbase_size + 1):
                # ring_weights (depth, num_rings, in, out) gather axis=1 ->
                # (depth, rows, cols, in, out)
                setattr(
                    self,
                    "kernel" + str(i),
                    keras.ops.take(self.ring_weights, self._ring_idx[i], axis=1),
                )
        else:
            for i in range(self.hexbase_size + 1):
                setattr(self, "kernel" + str(i), self._base_kernels[i])

    def call(self, input):
        self._materialize_kernels()
        if self.depth_padding == "same":
            # Symmetric zero-pad the depth axis (NDHWC -> axis 1) so the temporal
            # kernel is centred and output depth == input depth, like TDSCAN.
            # The resulting pad-op tensor is laundered by _stabilize_3d_shape at
            # the entry of operation_with_*_hexbase_stride so it stays correct in
            # graph mode (see that method for why).
            pad = (self.depth_size - 1) // 2
            top = pad
            bot = self.depth_size - 1 - pad  # handles even kernels too
            input = keras.ops.pad(input, [[0, 0], [top, bot], [0, 0], [0, 0], [0, 0]])
        return self.activation(self._hex_convolution(input))

    def get_config(self):
        # NOTE: no 'in_channels' key -- see the matching note in Conv2d.get_config.
        config = super().get_config()
        config.update(
            {
                "filters": self.filters,
                "kernel_size": self.kernel_size,
                "strides": self.strides,
                "activation": keras.activations.serialize(self.activation),
                "use_bias": self.use_bias,
                "debug": self.debug,
                "share_neighbors": self.share_neighbors,
                "depth_padding": self.depth_padding,
                "kernel_size_unit": self.kernel_size_unit,
            }
        )
        return config


def _with_layer_trainable(from_config, config):
    """The layer ``from_config`` builds, frozen if the one the config comes from was.

    The ``trainable`` of the ``*_CustomKernel`` layers says whether their kernels are weights to
    train, which is fixed when they are created. ``layer.trainable = False`` is the usual Keras
    switch on top of it, and can be undone. The config used to hold one value for both: a layer
    frozen, saved and loaded had kernels that could no longer be trained."""
    config = dict(config)
    trainable = config.pop("layer_trainable", True)
    layer = from_config(config)
    if not trainable:
        layer.trainable = False
    return layer


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class Conv2d_CustomKernel(HexBase, keras.layers.Layer):
    """2D hexagonal convolution with caller-supplied sub-kernels.

    ``sub_kernels`` is a list of numpy arrays in the *PyTorch* hexagdly layout
    ``(out, in, rows, cols)`` (so existing hexagdly kernels drop in unchanged);
    they are transposed to channels-last layout internally.

    Precondition: the spatial dimensions (``H``, ``W``) must be statically known
    when the layer is called -- the hex addressing arithmetic reads them as ints.
    """

    def __init__(
        self,
        sub_kernels=None,
        strides=1,
        bias=None,
        trainable=False,
        debug=False,
        name=None,
        **kwargs,
    ):
        # Note: 'bias' here is the actual bias array (data), not a boolean
        # flag like Conv2d's -- it has no Keras-native rename, unlike stride.
        strides = _plain_ints(strides)
        _require_positive_int("strides", strides)
        keras.layers.Layer.__init__(self, name=name, **kwargs)
        HexBase.__init__(self)
        self.dimensions = 2
        self.process = _ConvProcess(2)
        self.combine = keras.ops.add
        self.strides = strides
        self.hexbase_stride = strides
        self._trainable_kernels = trainable
        self._debug = debug

        # np.asarray here (not just list(...)): get_config()/from_config() round-trips
        # sub_kernels through plain Python lists (via .tolist()), and _check_sub_kernels
        # below needs real arrays (.ndim, .shape).
        # The dtype of the layer (float64 under a float64 policy): the kernels used to be
        # float32 whatever it was, and a float64 layer then failed on its first call.
        dtype = self.variable_dtype
        sub_kernels = [np.asarray(sk, dtype=dtype) for sk in sub_kernels] if sub_kernels else []
        if debug or len(sub_kernels) == 0:
            sub_kernels = [
                np.array([[[[1], [1], [1]]]]),
                np.array([[[[1, 1], [1, 1]]]]),
            ]
        self.hexbase_size = len(sub_kernels) - 1
        self._check_sub_kernels(sub_kernels)
        # Keep the construction sub-kernels (PyTorch layout) + bias for get_config;
        # actual weight *values* are restored separately by Keras on load.
        self._sub_kernels_init = [np.asarray(sk, dtype=dtype) for sk in sub_kernels]
        self._bias_init = None if bias is None else np.asarray(bias, dtype=dtype)
        if not debug:  # the debug kernels replace those given, and the bias with them
            self._check_bias(sub_kernels)
        for i, sk in enumerate(sub_kernels):
            # (out, in, rows, cols) -> (rows, cols, in, out)
            tf_k = np.transpose(np.asarray(sk, dtype=dtype), (2, 3, 1, 0))
            setattr(self, f"kernel{i}", self._own_weight(f"kernel{i}", tf_k, dtype, trainable))

        if not debug and bias is not None:
            self.bias_tensor = self._own_weight("bias", self._bias_init, dtype, trainable)
            self.kwargs = {"bias": self.bias_tensor}
            self.use_bias = True
        else:
            self.use_bias = False
            self.kwargs = {"bias": None}

    def _check_sub_kernels(self, sub_kernels):
        for i, sk in enumerate(sub_kernels):
            assert sk.ndim == 4, "sub-kernels must be rank 4 for a 2d convolution"
            if i == 0:
                assert sk.shape[3] == 1, "first sub-kernel must have only 1 column"
                assert sk.shape[2] == 2 * self.hexbase_size + 1, (
                    "first sub-kernel must have 2*(kernel size)+1 rows"
                )
                self.out_channels = sk.shape[0]
                self.in_channels = sk.shape[1]
            else:
                if sk.shape[:2] != (self.out_channels, self.in_channels):
                    raise ValueError(
                        f"sub-kernel {i} has (out, in) channels {sk.shape[:2]}, sub-kernel 0 has "
                        f"{(self.out_channels, self.in_channels)}: they must agree."
                    )
                assert sk.shape[3] == 2, f"sub-kernel {i}: must have 2 columns"
                assert sk.shape[2] == 2 * self.hexbase_size + 1 - i, (
                    f"sub-kernel {i}: must have 2*(kernel size)+1-{i} rows"
                )

    def build(self, input_shape):
        # As Conv2d.build: a readable error on a wrong rank or an unknown grid size, and on
        # another channel count than the kernels' (the backend ran a grouped convolution on
        # the mismatched kernel, silently).
        _require_static_spatial(input_shape, self.dimensions)
        self.input_spec = keras.layers.InputSpec(
            ndim=self.dimensions + 2, axes={-1: self.in_channels}
        )

    def call(self, input):
        return self._hex_convolution(input)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "sub_kernels": [sk.tolist() for sk in self._sub_kernels_init],
                "strides": self.hexbase_stride,
                "bias": None if self._bias_init is None else self._bias_init.tolist(),
                # the constructor argument; the Keras flag of the layer goes apart (see
                # _with_layer_trainable), so that a frozen layer can be thawed after a round trip
                "trainable": bool(self._trainable_kernels),
                "debug": self._debug,
            }
        )
        if not self.trainable:
            config["layer_trainable"] = False
        return config

    @classmethod
    def from_config(cls, config):
        return _with_layer_trainable(super().from_config, config)


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class Conv3d_CustomKernel(HexBase, keras.layers.Layer):
    """3D hexagonal convolution with caller-supplied sub-kernels.

    ``sub_kernels`` use the PyTorch hexagdly layout ``(out, in, depth, rows,
    cols)``; transposed to ``(depth, rows, cols, in, out)`` internally.

    Precondition: the spatial dimensions (``D``, ``H``, ``W``) must be statically
    known when the layer is called -- the hex addressing arithmetic reads them as
    ints.
    """

    def __init__(
        self,
        sub_kernels=None,
        strides=1,
        bias=None,
        trainable=False,
        debug=False,
        name=None,
        **kwargs,
    ):
        # Note: 'bias' here is the actual bias array (data), not a boolean
        # flag like Conv3d's -- it has no Keras-native rename, unlike stride.
        strides = _plain_ints(strides)
        _require_positive_int_or_pair("strides", strides)
        keras.layers.Layer.__init__(self, name=name, **kwargs)
        HexBase.__init__(self)
        self.dimensions = 3
        self.process = _ConvProcess(3)
        self.combine = keras.ops.add
        self.strides = strides
        self._stride_init = strides
        self._trainable_kernels = trainable
        self._debug = debug
        if isinstance(strides, int):
            self.hexbase_stride = strides
            self.depth_stride = strides
        else:
            assert len(strides) == 2, "Need a tuple of two ints to set strides"
            self.hexbase_stride = strides[1]
            self.depth_stride = strides[0]

        # np.asarray here (not just list(...)): see the matching comment in
        # Conv2d_CustomKernel.__init__ -- config round-trips supply plain lists.
        # The dtype of the layer (float64 under a float64 policy): the kernels used to be
        # float32 whatever it was, and a float64 layer then failed on its first call.
        dtype = self.variable_dtype
        sub_kernels = [np.asarray(sk, dtype=dtype) for sk in sub_kernels] if sub_kernels else []
        if debug or len(sub_kernels) == 0:
            sub_kernels = [
                np.array([[[[[1], [1], [1]]]]]),
                np.array([[[[[1, 1], [1, 1]]]]]),
            ]
        self.hexbase_size = len(sub_kernels) - 1
        self._check_sub_kernels(sub_kernels)
        # Keep the construction sub-kernels (PyTorch layout) + bias for get_config;
        # actual weight *values* are restored separately by Keras on load.
        self._sub_kernels_init = [np.asarray(sk, dtype=dtype) for sk in sub_kernels]
        self._bias_init = None if bias is None else np.asarray(bias, dtype=dtype)
        if not debug:  # the debug kernels replace those given, and the bias with them
            self._check_bias(sub_kernels)
        for i, sk in enumerate(sub_kernels):
            # (out, in, depth, rows, cols) -> (depth, rows, cols, in, out)
            tf_k = np.transpose(np.asarray(sk, dtype=dtype), (2, 3, 4, 1, 0))
            setattr(self, f"kernel{i}", self._own_weight(f"kernel{i}", tf_k, dtype, trainable))

        if not debug and bias is not None:
            self.bias_tensor = self._own_weight("bias", self._bias_init, dtype, trainable)
            self.kwargs = {"bias": self.bias_tensor}
            self.use_bias = True
        else:
            self.use_bias = False
            self.kwargs = {"bias": None}

    def _check_sub_kernels(self, sub_kernels):
        for i, sk in enumerate(sub_kernels):
            assert sk.ndim == 5, "sub-kernels must be rank 5 for a 3d convolution"
            if i == 0:
                assert sk.shape[4] == 1, "first sub-kernel must have only 1 column"
                assert sk.shape[3] == 2 * self.hexbase_size + 1, (
                    "first sub-kernel must have 2*(kernel size)+1 rows"
                )
                self.out_channels = sk.shape[0]
                self.in_channels = sk.shape[1]
                self.depth_size = sk.shape[2]
            else:
                if sk.shape[:2] != (self.out_channels, self.in_channels):
                    raise ValueError(
                        f"sub-kernel {i} has (out, in) channels {sk.shape[:2]}, sub-kernel 0 has "
                        f"{(self.out_channels, self.in_channels)}: they must agree."
                    )
                assert sk.shape[4] == 2, f"sub-kernel {i}: must have 2 columns"
                assert sk.shape[3] == 2 * self.hexbase_size + 1 - i, (
                    f"sub-kernel {i}: must have 2*(kernel size)+1-{i} rows"
                )
                assert sk.shape[2] == self.depth_size, f"sub-kernel {i}: depths are not consistent"

    def build(self, input_shape):
        # As Conv3d.build: a readable error on a wrong rank or an unknown grid size, and on
        # another channel count than the kernels' (the backend ran a grouped convolution on
        # the mismatched kernel, silently).
        _require_static_spatial(input_shape, self.dimensions)
        self.input_spec = keras.layers.InputSpec(
            ndim=self.dimensions + 2, axes={-1: self.in_channels}
        )

    def call(self, input):
        return self._hex_convolution(input)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "sub_kernels": [sk.tolist() for sk in self._sub_kernels_init],
                "strides": self._stride_init,
                "bias": None if self._bias_init is None else self._bias_init.tolist(),
                # the constructor argument; the Keras flag of the layer goes apart (see
                # _with_layer_trainable), so that a frozen layer can be thawed after a round trip
                "trainable": bool(self._trainable_kernels),
                "debug": self._debug,
            }
        )
        if not self.trainable:
            config["layer_trainable"] = False
        return config

    @classmethod
    def from_config(cls, config):
        return _with_layer_trainable(super().from_config, config)


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class MaxPool2d(HexBase, keras.layers.Layer):
    """2D hexagonal max pooling (Keras port of hexagdly.MaxPool2d). Channels-last.

    Precondition: the spatial dimensions (``H``, ``W``) must be statically known
    when the layer is called -- the hex addressing arithmetic reads them as ints.

    The window size can be passed as ``pool_size`` (the keras.layers.MaxPool2D
    name) or ``kernel_size`` (the HexagDLy name). ``padding`` only accepts
    ``"same"``, as in :class:`Conv2d`. The arguments come in the
    keras.layers.MaxPool2D order -- ``pool_size, strides, padding, name`` --
    so Keras-style positional calls mean the same thing here.

    The border is padded with **zeros**, as in HexagDLy (and unlike
    keras.layers.MaxPool2D, which ignores the cells outside the grid): a window
    that overlaps the border never returns less than 0. It makes no difference
    after a ReLU; with inputs that can be negative, the border outputs are
    clamped at 0. The hls4ml export follows the same convention.

    ``pool_size`` follows ``kernel_size_unit`` like :class:`Conv2d`.
    """

    def __init__(
        self,
        pool_size=None,
        strides=1,
        padding="same",
        name=None,
        kernel_size=None,
        kernel_size_unit="rings",
        **kwargs,
    ):
        pool_size = _resolve_pool_size(pool_size, kernel_size)
        pool_size = _plain_ints(pool_size)
        _require_nonnegative_int("pool_size", pool_size)
        strides = _plain_ints(strides)
        _require_positive_int("strides", strides)
        keras.layers.Layer.__init__(self, name=name, **kwargs)
        HexBase.__init__(self)
        self.pool_size = pool_size
        self.kernel_size = pool_size
        self.kernel_size_unit = _require_kernel_size_unit(kernel_size_unit)
        self.strides = strides
        self.padding = _require_same_padding(padding)
        self.hexbase_size = _hex_radius(pool_size, self.kernel_size_unit)
        self.hexbase_stride = strides
        self.dimensions = 2
        self.process = _MaxPoolProcess(2)
        self.combine = _maximum
        for i in range(self.hexbase_size + 1):
            setattr(self, "kernel" + str(i), (1 + 2 * self.hexbase_size - i, 1 if i == 0 else 2))

    def build(self, input_shape):
        _require_static_spatial(input_shape, self.dimensions)

    def call(self, input):
        if self.hexbase_stride == 1:
            return self.operation_with_single_hexbase_stride(input)
        return self.operation_with_arbitrary_stride(input)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "pool_size": self.pool_size,
                "strides": self.strides,
                "padding": self.padding,
                "kernel_size_unit": self.kernel_size_unit,
            }
        )
        return config


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class AvgPool2d(HexBase, keras.layers.Layer):
    """2D hexagonal average pooling. Channels-last.

    Each output cell is the mean over the cells of its hexagonal window (the
    same window as :class:`MaxPool2d`) that lie inside the grid. Positions past
    the grid border count in neither the sum nor the divisor, like
    ``keras.layers.AveragePooling2D(padding="same")``. Cells inside the grid
    always count, including empty (zero) ones such as the cells around a
    mapped camera image -- the same convention :class:`Conv2d` and
    :class:`MaxPool2d` apply to them.

    Arguments match :class:`MaxPool2d`. Not exportable to hls4ml yet:
    ``patch_model_for_hls`` raises on it.

    ``pool_size`` follows ``kernel_size_unit`` like :class:`Conv2d`.
    """

    def __init__(
        self,
        pool_size=None,
        strides=1,
        padding="same",
        name=None,
        kernel_size=None,
        kernel_size_unit="rings",
        **kwargs,
    ):
        pool_size = _resolve_pool_size(pool_size, kernel_size)
        pool_size = _plain_ints(pool_size)
        _require_nonnegative_int("pool_size", pool_size)
        strides = _plain_ints(strides)
        _require_positive_int("strides", strides)
        keras.layers.Layer.__init__(self, name=name, **kwargs)
        HexBase.__init__(self)
        self.pool_size = pool_size
        self.kernel_size = pool_size
        self.kernel_size_unit = _require_kernel_size_unit(kernel_size_unit)
        self.strides = strides
        self.padding = _require_same_padding(padding)
        self.hexbase_size = _hex_radius(pool_size, self.kernel_size_unit)
        self.hexbase_stride = strides
        self.dimensions = 2
        self.process = _SumPoolProcess(2)
        self._count_cache = {}  # (H, W) -> window cell counts, see _window_count
        self.combine = operator.add  # see _SumPoolProcess for why not keras.ops.add
        for i in range(self.hexbase_size + 1):
            setattr(self, "kernel" + str(i), (1 + 2 * self.hexbase_size - i, 1 if i == 0 else 2))

    def _window_sum(self, input):
        if self.hexbase_stride == 1:
            return self.operation_with_single_hexbase_stride(input)
        return self.operation_with_arbitrary_stride(input)

    def build(self, input_shape):
        _require_static_spatial(input_shape, self.dimensions)
        self._window_count(input_shape[1], input_shape[2])

    def _window_count(self, height, width):
        """The number of in-grid cells of each window, (1, H_out, W_out, 1), or None.

        Summing a tensor of ones over the same windows counts them, since the hex
        padding is zeros. It only depends on the grid, so it is computed once per
        (H, W) and kept as a NumPy constant, instead of a second window sum at
        every call (+40 % on an eager forward pass). None when it cannot be
        evaluated here (first met inside a traced function): call() then counts
        in the graph, where the backend folds it into a constant anyway.
        """
        key = (height, width)
        if key not in self._count_cache:
            try:
                ones = keras.ops.ones((1, height, width, 1), dtype="float32")
                self._count_cache[key] = np.asarray(
                    keras.ops.convert_to_numpy(self._window_sum(ones)), dtype=np.float32
                )
            except Exception:
                return None
        return self._count_cache[key]

    def call(self, input):
        # integers: the sum of a window does not fit in the 8 bits of its pixels
        if not keras.backend.is_float_dtype(keras.backend.standardize_dtype(input.dtype)):
            input = keras.ops.cast(input, self.compute_dtype)
        # The window centre is always in the grid, so the count is never zero.
        total = self._window_sum(input)
        count = self._window_count(input.shape[1], input.shape[2])
        if count is None:
            count = self._window_sum(keras.ops.ones_like(input[..., :1]))
        else:
            count = keras.ops.convert_to_tensor(count, dtype=total.dtype)
        return total / count

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "pool_size": self.pool_size,
                "strides": self.strides,
                "padding": self.padding,
                "kernel_size_unit": self.kernel_size_unit,
            }
        )
        return config


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class MaxPool3d(HexBase, keras.layers.Layer):
    """3D hexagonal max pooling (Keras port of hexagdly.MaxPool3d). Channels-last.

    Precondition: the spatial dimensions (``D``, ``H``, ``W``) must be statically
    known when the layer is called -- the hex addressing arithmetic reads them as
    ints.

    The window size can be passed as ``pool_size`` (the Keras name) or
    ``kernel_size`` (the HexagDLy name). Its hex element follows
    ``kernel_size_unit`` like :class:`Conv3d` -- the depth element always
    stays the literal value.
    """

    def __init__(
        self,
        pool_size=None,
        strides=1,
        name=None,
        kernel_size=None,
        kernel_size_unit="rings",
        **kwargs,
    ):
        if name in ("same", "valid"):  # MaxPool3d(2, 2, "same"), written as for Keras' MaxPooling3D
            raise ValueError(
                f"MaxPool3d has no padding argument, and its third positional one is the name: got "
                f"{name!r}. The hexagonal grid is always padded, the depth never is."
            )
        kernel_size = _resolve_pool_size(pool_size, kernel_size)
        kernel_size = _plain_ints(kernel_size)
        depth_size, hex_kernel_size = _require_depth_hex_kernel_size("pool_size", kernel_size)
        strides = _plain_ints(strides)
        _require_positive_int_or_pair("strides", strides)
        keras.layers.Layer.__init__(self, name=name, **kwargs)
        HexBase.__init__(self)
        self.pool_size = kernel_size
        self.kernel_size = kernel_size
        self.kernel_size_unit = _require_kernel_size_unit(kernel_size_unit)
        self.strides = strides
        self.depth_size = depth_size
        self.hexbase_size = _hex_radius(hex_kernel_size, self.kernel_size_unit)
        if isinstance(strides, int):
            self.hexbase_stride = strides
            self.depth_stride = strides
        else:
            self.hexbase_stride = strides[1]
            self.depth_stride = strides[0]
        self.dimensions = 3
        self.process = _MaxPoolProcess(3)
        self.combine = _maximum
        for i in range(self.hexbase_size + 1):
            setattr(
                self,
                "kernel" + str(i),
                (self.depth_size, 1 + 2 * self.hexbase_size - i, 1 if i == 0 else 2),
            )

    def build(self, input_shape):
        _require_static_spatial(input_shape, self.dimensions)
        _require_depth(input_shape, self.depth_size, "A MaxPool3d")

    def call(self, input):
        if self.hexbase_stride == 1:
            return self.operation_with_single_hexbase_stride(input)
        return self.operation_with_arbitrary_stride(input)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "pool_size": self.pool_size,
                "strides": self.strides,
                "kernel_size_unit": self.kernel_size_unit,
            }
        )
        return config
