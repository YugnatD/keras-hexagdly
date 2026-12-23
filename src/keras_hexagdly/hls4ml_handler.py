"""hls4ml handler for the line-buffer hex layers.

Call ``register_hex_gather_layers()`` before converting a model that uses
strategy="linebuffer".  This registers:
  - KerasV3 layer handlers  (convert the HexConvLineBuffer / HexPoolLineBuffer
    Keras layers into hls4ml IR nodes)
  - hls4ml IR layer classes (HHexConvLineBuffer and friends)
  - HLS config + function templates for the Vivado backend
  - The nnet_hex_conv_linebuffer*.h / nnet_hex_pool_linebuffer*.h sources

Phase 4 (the HLS C++ kernels) must be present before synthesis.  The handler
wires them in via backend.register_source(); they are loaded from the same
directory as this file.

Usage::

    from keras_hexagdly.hls4ml_handler import register_hex_gather_layers
    register_hex_gather_layers()

    cfg = hls4ml.utils.config_from_keras_model(patched, ...)
    hls_model = hls4ml.converters.convert_from_keras_model(patched, ...)
"""

import copy
import warnings
from pathlib import Path

import hls4ml
import numpy as np
from hls4ml.backends.template import FunctionCallTemplate, LayerConfigTemplate
from hls4ml.converters.keras_v3._base import KerasV3LayerHandler
from hls4ml.model.attributes import Attribute, TypeAttribute, WeightAttribute
from hls4ml.model.layers import Layer


def _choose_parallelization(node, n_out):
    """Resolve ParallelizationFactor (n_pixels) for a hex MAC node.

    Mirrors hls4ml's Conv1D/2D handling: reads the per-layer (or model)
    'ParallelizationFactor' config value (default 1 = one output pixel per
    partition-loop iteration) and clamps it to the closest divisor of n_out
    so that n_partitions = n_out / n_pixels is exact.

    Pipeline-style interaction (same physics as hls4ml conv): when the model
    resolves to 'pipeline' style, myproject() carries a top-level
    `#pragma HLS PIPELINE`, which force-unrolls every loop in every layer —
    including the MAC partition loop.  A rolled partition (PF < n_out) cannot
    exist in that regime, and a per-partition multiplier cap would strangle
    the scheduler (II explosion).  So under 'pipeline' style we emit
    n_pixels = n_out (one partition, fully unrolled — the multiplier cap
    then spans the whole layer, matching hls4ml's Latency-strategy conv).
    A rolled partition loop requires dataflow style: set
    cfg['Model']['Strategy'] = 'Resource' or cfg['Model']['PipelineStyle'] =
    'dataflow' — exactly as with stock hls4ml conv layers.
    """
    style = getattr(node.model.config, "pipeline_style", None)
    pf = _layer_option(node, "ParallelizationFactor", 1)
    try:
        pf = int(pf)
    except (TypeError, ValueError):
        pf = 1

    if style == "pipeline":
        if pf not in (1, int(n_out)):
            print(
                f'WARNING: ParallelizationFactor={pf} in layer "{node.name}" is ignored: '
                "the model resolved to pipeline style (top-level PIPELINE unrolls the "
                "partition loop). Set Strategy=Resource or PipelineStyle=dataflow to "
                "use a rolled partition loop."
            )
        return int(n_out)

    pf = max(1, min(pf, int(n_out)))
    if n_out % pf != 0:
        valid = [d for d in range(1, n_out + 1) if n_out % d == 0]
        closest = min(valid, key=lambda d: (abs(d - pf), d))
        print(
            f'WARNING: Invalid ParallelizationFactor={pf} in layer "{node.name}". '
            f"Using ParallelizationFactor={closest} instead (must divide n_out={n_out})."
        )
        pf = closest
    return pf


def _int_csv(values):
    """Render an int array as a C initializer list body."""
    return ", ".join(str(int(v)) for v in np.asarray(values).reshape(-1))


def _int_pairs_csv(values):
    """Render an (N, 2) int array as a C initializer body of {a, b} pairs."""
    arr = np.asarray(values).reshape(-1, 2)
    return ", ".join(f"{{{int(a)}, {int(b)}}}" for a, b in arr)


def _col_span(off_even, off_odd):
    """Column extent of the tap footprint: max(dc) - min(dc) + 1 over both parities.

    The io_stream line-buffer kernel banks the row buffer's column axis by this
    value so that the K taps of one output pixel always land in distinct banks
    (two taps sharing a row differ in dc by less than the span, hence differ mod
    the span as well). Derived from the measured offset tables rather than from
    kernel_size, so it stays correct for any geometry those tables encode.
    """
    dcs = [int(dc) for _, dc in np.asarray(off_even).reshape(-1, 2)]
    dcs += [int(dc) for _, dc in np.asarray(off_odd).reshape(-1, 2)]
    return max(dcs) - min(dcs) + 1


def _warn_reuse_factor(node, n_in, n_out):
    """Warn when the ReuseFactor cannot be honoured exactly.

    The io_stream MAC folds n_in ring sums over reuse_factor cycles, handling
    ceil(n_in / RF) of them per cycle. Unlike hls4ml's dense kernels -- which
    assert on RF values they cannot express -- we accept any RF and simply round
    up, so nothing breaks; but a factor that does not divide n_in leaves idle
    multiplier slots and silently costs area for no throughput gain. hls4ml
    surfaces the same class of problem through get_valid_reuse_factors(); we
    only warn, since the rounding is safe.
    """
    if n_in <= 0:
        return
    rf = int(node.model.config.get_reuse_factor(node) or 1)
    if rf <= 1 or n_in % rf == 0:
        return
    in_per = -(-n_in // rf)  # ceil
    used, slots = n_in, in_per * rf
    print(
        f'WARNING: layer "{node.name}": ReuseFactor={rf} does not divide the '
        f"{n_in} ring sums; the MAC will process {in_per} per cycle, leaving "
        f"{slots - used} of {slots} multiplier slots idle "
        f"({n_out * (slots - used)} wasted products). Pick a divisor of {n_in} "
        f"for an exact fold."
    )


def _product_type(node, weight_name="mac_weights"):
    """Pick the nnet::product:: kernel for this layer's data/weight precisions.

    Defers to the backend's own product_type() so hex layers follow exactly the
    same rule as hls4ml's built-in layers: plain 'mult' for fixed-point, but
    weight_binary / weight_ternary / weight_exponential when the weights are
    quantized. That last one matters for correctness, not just speed -- an
    exponential ("power of 2") weight product is a shift, so computing it as a
    plain a*w would be numerically wrong.

    Ring sharing remains valid for every one of these: they are all distributive
    in the data operand, so folding taps into ring sums before the product does
    not change the result.
    """
    try:
        from hls4ml.backends import get_backend

        data_prec = node.get_input_variable().type.precision
        weight_prec = node.get_weights(weight_name).type.precision
        return get_backend("Vivado").product_type(data_prec, weight_prec)
    except Exception:
        # Never fail codegen over this: 'mult' is what every non-quantized model
        # resolves to anyway, and it is what the kernels did unconditionally
        # before this was wired up.
        return "mult"


def _dc_max(off_even, off_odd):
    """Largest tap column offset over both parities.

    The io_stream kernel emits an output pixel dc_max input columns after the
    read head passes it, so that every tap column it needs has already been
    shifted into the register window (the hex analogue of hls4ml's lShiftX).
    """
    dcs = [int(dc) for _, dc in np.asarray(off_even).reshape(-1, 2)]
    dcs += [int(dc) for _, dc in np.asarray(off_odd).reshape(-1, 2)]
    return max(dcs)


def _strategy_enum(node):
    """Map hls4ml's Strategy attribute onto the nnet:: enum our kernels branch on.

    Only latency and resource are emitted: those are the two code paths the hex
    kernels implement. resource_unrolled and distributed_arithmetic (which needs
    da4ml) have no hex equivalent, so they fall back to the resource path, which
    is always functionally correct -- just not their intended optimisation.

    Read through model.config.get_strategy(), NOT node.get_attr('strategy'):
    the latter is only populated by the backend's per-layer-type init_* hooks
    (init_dense, init_conv2d, ...), which never run for custom layers, so it is
    silently None here and every layer would look like 'latency' no matter what
    the user configured. get_strategy() resolves LayerName -> LayerType -> Model
    exactly as hls4ml does for its own layers.
    """
    strategy = None
    model = getattr(node, "model", None)
    if model is not None:
        strategy = model.config.get_strategy(node)
    if strategy is None:
        strategy = node.get_attr("strategy")
    strategy = (strategy or "latency").lower()
    return "latency" if strategy == "latency" else "resource"


def _input_precision(node):
    """(integer, fractional) bits of the layer's input type, or (0, 0) if it is not fixed point."""
    try:
        prec = node.get_input_variable().type.precision
    except Exception:  # not a node with an input variable (e.g. a stand-alone call)
        return 0, 0
    width, integer = getattr(prec, "width", None), getattr(prec, "integer", None)
    if width is None or integer is None:
        return 0, 0
    return int(integer), int(width) - int(integer)


def _input_signed(node):
    """Whether the layer's input type is signed, or None when it cannot be read."""
    try:
        prec = node.get_input_variable().type.precision
    except Exception:
        return None
    if getattr(prec, "width", None) is None:
        return None
    return bool(getattr(prec, "signed", True))


def _bias_precision(node):
    """The fixed-point precision of the layer's bias, or None when there is nothing to hold: the
    type cannot be read, or the bias is all zeros (``use_bias=False`` still gives hls4ml a zero
    bias array, typed with the model default precision, which must not widen the accumulator)."""
    try:
        bias = node.get_weights("mac_bias")
        if not np.any(bias.data):
            return None
        return bias.type.precision
    except Exception:
        return None


def _bias_integer_bits(node):
    """Integer bits of the layer's bias type, or 0 if it is not fixed point."""
    prec = _bias_precision(node)
    if prec is None:
        return 0
    integer = getattr(prec, "integer", None)
    return int(integer) if integer is not None else 0


def _bias_fraction_bits(node):
    """Fractional bits of the layer's bias type, or 0 if it is not fixed point."""
    prec = _bias_precision(node)
    try:
        return int(prec.width) - int(prec.integer)
    except Exception:
        return 0


def _layer_option(node, key, default=None):
    """A key of the hex layers' own (``Dataflow``, ``AccumPrecision``, ``ExactAccumulator``) or
    ``ParallelizationFactor``, read from the layer's ``LayerName`` entry, else its ``LayerType``
    entry, else ``Model``.

    Read from the configuration itself: hls4ml 1.3 has a function that stops at the first section
    with an entry for the layer, so that a key of ``LayerType`` or ``Model`` was ignored without a
    word (``config_from_keras_model(granularity="name")`` gives every layer a ``LayerName`` entry),
    and hls4ml 1.4 has none.
    """
    model = getattr(node, "model", None)
    if model is None:
        return default
    hls_config = model.config.get_config_value("HLSConfig", None) or {}
    for section in (
        hls_config.get("LayerName", {}).get(getattr(node, "name", None)),
        hls_config.get("LayerType", {}).get(getattr(node, "class_name", None)),
        hls_config.get("Model"),
    ):
        if section and section.get(key) is not None:
            return section[key]
    return default


def _accum_override(node):
    """The accumulator type the user set in the layer config, or None.

    ``config["LayerName"][name]["AccumPrecision"] = "ap_fixed<W,I>"``, or the same key in the
    layer's ``LayerType`` entry or in ``Model`` (see ``_layer_option``); else hls4ml's own key,
    ``config["LayerName"][name]["Precision"]["accum"]``, unless it is ``auto``. Nodes without a
    model (stand-alone calls) have none.
    """
    value = _layer_option(node, "AccumPrecision")
    return _definition_cpp(value, node.model.config) if value else _precision_accum(node)


def _definition_cpp(precision, config):
    """The C++ type of a precision given as ``ap_fixed<16,6>``, in hls4ml's own spelling
    (``fixed<16,6>``, ``ufixed<8,0,RND,SAT>``...) or as a type object."""
    if str(precision).startswith("ap_"):
        return str(precision)
    from hls4ml.backends.fpga.fpga_types import APTypeConverter

    precision = config.backend.convert_precision_string(precision)
    return APTypeConverter().convert(precision).definition_cpp()


def _precision_accum(node):
    """The ``accum`` key of the ``Precision`` of the layer, its type or the model, or None.

    Only that key: a single type given for the whole layer (or the model default) is not a request
    for a narrow accumulator, which is sized from the types that enter it. ``auto`` is what
    ``config_from_keras_model(granularity="name")`` writes for every layer; it used to be the only
    value that did what it said, any other was ignored without a word.
    """
    config = getattr(getattr(node, "model", None), "config", None)
    for table, key in (
        ("layer_name_precision", str(getattr(node, "name", "")).lower() + "_accum"),
        ("layer_type_precision", str(getattr(node, "class_name", "")).lower() + "_accum"),
        ("model_precision", "accum"),
    ):
        value = (getattr(config, table, None) or {}).get(key)
        if value is None or str(value).lower() == "auto":
            continue
        return _definition_cpp(value, config)
    return None


def _exact_accumulator(node):
    """Whether the accumulator must keep every bit of each product (``ExactAccumulator``).

    ``config["Model"]["ExactAccumulator"] = True`` turns it on for the whole model, and a layer
    can set it itself (``config["LayerName"][name]["ExactAccumulator"]``), which then wins. Both are
    read here because a layer that has a ``LayerName`` entry does not fall back to the ``Model``
    section for the keys read through ``get_layer_config_value``.
    """
    value = _layer_option(node, "ExactAccumulator", False)
    if isinstance(value, str):  # a config read from text: "False" must not switch it on
        return value.strip().lower() in ("true", "1", "yes", "on")
    return bool(value)


def _bit_exact_accum(node):
    """The accumulator type hls4ml's bit-exact flow computed for the node (ap_fixed), or None.

    That flow (taken when the model has HGQ2 quantizers) propagates the exact range of every value
    by interval arithmetic, so its accumulator holds the sum of the products and the bias without
    rounding: what ``ExactAccumulator`` builds by hand, and tighter (the real range, not a bound).
    """
    attributes = getattr(node, "attributes", None) or {}
    if not attributes.get("bit_exact_transformed"):
        return None
    accum = attributes.get("accum_t")
    precision = getattr(accum, "precision", None)
    if precision is None or getattr(precision, "width", None) is None:
        return None
    unsigned = "" if precision.signed else "u"
    return f"ap_{unsigned}fixed<{precision.width}, {precision.integer}>"


def _accum_type_str(node, n_terms):
    """Return an ap_fixed<> string for the ring-MAC accumulator.

    The accumulator is seeded with the bias and sums ``n_terms`` products ``weight * input``:

    * sign: signed unless the weights, the input and the (non-zero) bias are all unsigned;
    * integer bits: those of the weights, plus those of the input (a product of a weight below 4
      and an activation up to 800 reaches 3200, whatever the weight type says), plus
      ceil(log2(n_terms)) for the sum -- or those of the bias if it is wider than that, and one
      more for the carry when a non-zero bias is added;
    * fractional bits: the finer of the weights and the input (the product has the sum of the
      two; what is beyond the finer one is dropped when it enters the accumulator).

    Before 0.6.0 the accumulator was sized from the weight type alone. It overflowed silently as
    soon as the activations were larger than about 1 (the accumulator wraps around, C simulation
    included), dropped the fractional bits of an input finer than the weights, and wrapped a bias
    wider than the sum of the products.

    Falls back to the plain weight-type name if the precision can't be read
    (e.g. a non-FixedPrecision type), which preserves the old behavior.

    The fractional bits stay those of the finer operand, so the low bits of each product are
    dropped; with narrow quantized inputs that is a visible difference from the exact Keras
    computation. Two settings change that, neither on by default:

    * ``ExactAccumulator`` (``config["Model"]`` for the whole model, or one layer): the fractional
      bits are those of the exact product, ``f_weight + f_input`` (or the bias's, if finer), so
      nothing is dropped. It costs accumulator width, hence logic;
    * ``AccumPrecision`` (a layer), or ``accum`` in its ``Precision``: the type itself, which
      replaces all of this (see ``QConv2d.accum_type`` for the exact one).
    """
    import math

    override = _accum_override(node)
    if override:
        return override
    exact = _bit_exact_accum(node)
    if exact:
        return exact
    prec = node.get_weights("mac_weights").type.precision
    width = getattr(prec, "width", None)
    integer = getattr(prec, "integer", None)
    signed = getattr(prec, "signed", True)
    if width is None or integer is None:
        return node.get_weights("mac_weights").type.name
    input_integer, input_fraction = _input_precision(node)
    growth = int(math.ceil(math.log2(max(1, n_terms))))
    # Signed as soon as one operand is: the weights, the input (assumed signed when its type cannot
    # be read) or a non-zero bias. The sign used to be that of the weights alone, and unsigned
    # weights on signed data gave an ap_ufixed accumulator in which every negative sum wrapped.
    input_signed = _input_signed(node)
    bias_precision = _bias_precision(node)
    bias_signed = bias_precision is not None and bool(getattr(bias_precision, "signed", True))
    signed = bool(signed) or input_signed is not False or bias_signed
    # weights and input both without a sign bit: the signed accumulator needs one of its own
    sign_bit = 1 if signed and not getattr(prec, "signed", True) and input_signed is not True else 0
    products_integer = integer + input_integer + growth + sign_bit
    # an unsigned bias in a signed accumulator needs a sign bit on top of its own integer bits
    bias_unsigned = bias_precision is not None and not bias_signed
    bias_integer = _bias_integer_bits(node) + (1 if signed and bias_unsigned else 0)
    if _exact_accumulator(node):
        # every bit of the products and of the bias is kept, and the bias addition has a carry
        accum_integer = max(products_integer, bias_integer) + 1
        accum_fraction = max((width - integer) + input_fraction, _bias_fraction_bits(node))
    else:
        # a carry for the addition of the bias, as in hls4ml's own convolutions: the sum of two
        # values that fill the type wrapped around without it
        carry = 0 if bias_precision is None else 1
        accum_integer = max(products_integer, bias_integer) + carry
        accum_fraction = max(width - integer, input_fraction)
    u = "" if signed else "u"
    return f"ap_{u}fixed<{accum_integer + accum_fraction}, {accum_integer}>"


def _ringsum_type_str(node, accum_t_str):
    """Return the type of a tap and of a ring sum of taps, as they enter the product.

    The input type, widened by ceil(log2(largest ring)) integer bits so that the sum of the taps
    sharing a weight is exact (no widening without ``share_neighbors``: a ring is then one tap).
    The kernels used to form these sums in the accumulator type; but that one is sized for the sum
    of the products, and with small weights (HGQ2's bit-exact flow, ``ExactAccumulator``,
    ``AccumPrecision``) it is narrower than the data: the taps wrapped before the product and the
    C simulation differed from Keras.

    Falls back to the accumulator type (the previous behaviour) when the input precision cannot be
    read, e.g. a type that is not fixed point.
    """
    import math

    try:
        prec = node.get_input_variable().type.precision
    except Exception:
        return accum_t_str
    width, integer = getattr(prec, "width", None), getattr(prec, "integer", None)
    if width is None or integer is None:
        return accum_t_str
    row_map = np.asarray(node.get_attr("row_map_data")).reshape(-1)
    largest = int(np.bincount(row_map).max()) if row_map.size else 1
    growth = int(math.ceil(math.log2(max(1, largest))))
    u = "" if getattr(prec, "signed", True) else "u"
    return f"ap_{u}fixed<{int(width) + growth}, {int(integer) + growth}>"


# ---------------------------------------------------------------------------
# hls4ml IR layers
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# KerasV3 handlers
# ---------------------------------------------------------------------------


def keras_ops_to_numpy(var):
    """Convert a Keras variable / tensor to numpy safely."""
    import keras

    try:
        return keras.ops.convert_to_numpy(var)
    except Exception:
        return np.asarray(var)


def _is_stream(node):
    """Return True when the model is configured for io_stream."""
    return node.model.config.get_config_value("IOType") == "io_stream"


def _dataflow(node):
    """True when the layer's hls4ml config asks for the dataflow kernel (key ``Dataflow``).

    Read from ``config["LayerName"][<layer name>]["Dataflow"]``, else the layer's ``LayerType``
    entry, else ``config["Model"]["Dataflow"]`` (see ``_layer_option``). The dataflow kernel
    splits the line buffer and the MAC into two concurrent processes: much lower latency, more
    LUT. It exists for io_stream only, so the flag is ignored (with a warning) under io_parallel.
    """
    value = _layer_option(node, "Dataflow", False)
    if isinstance(value, str):
        value = value.strip().lower() in ("1", "true", "yes", "on")
    if value and not _is_stream(node):
        import warnings

        warnings.warn(
            f'layer "{node.name}": Dataflow only exists for io_stream and is ignored under '
            "io_parallel.",
            stacklevel=2,
        )
        return False
    return bool(value)


def _split_frames(shape):
    """(n_frames, [H, W, C]) of a layer shape: (H, W, C), or (D, H, W, C) for a 3D layer."""
    shape = [int(v) for v in shape]
    if len(shape) == 4:
        return shape[0], shape[1:]
    return 1, shape


def _grid_shape(n_frames, height, width, channels):
    """The hls4ml shape of a hex layer output: the frame axis only when there are several."""
    if n_frames > 1:
        return [n_frames, height, width, channels]
    return [height, width, channels]


def _n_output_pixels(node):
    a = node.attributes
    return a.get("n_frames", 1) * a["out_height"] * a["out_width"]


def _partition_params(node, params):
    """The output pixels computed per iteration, and the number of iterations (io_parallel)."""
    n_out = _n_output_pixels(node)
    params["n_pixels"] = _choose_parallelization(node, n_out)
    params["n_partitions"] = n_out // params["n_pixels"]


def _indices_params(node, params):
    """The neighbor table as a C initializer, and its length.

    The frames of a 3D layer follow one another in the array that the io_parallel kernels read: one
    table per frame, each on its own pixels. The io_stream kernels do not read it."""
    table = np.asarray(node.get_attr("indices_data")).reshape(-1)
    n_in = node.attributes["in_height"] * node.attributes["in_width"]
    n_tables = 1 if _is_stream(node) else node.attributes.get("n_frames", 1)
    tables = [np.where(table < 0, -1, table + frame * n_in) for frame in range(n_tables)]
    params["indices_vals"] = _int_csv(np.concatenate(tables))
    params["n_indices"] = n_tables * table.size


def _shifting_window(table, n_pixels):
    """The window of registers of ``hex_lb_gather``, or None if the taps do not move that way.

    ``table`` is the (output pixels, k) neighbor table, -1 on the border. Partition ``p`` computes
    the output pixels ``p * n_pixels`` and following. Relative to the input pixel ``p * n_pixels``,
    each of its taps must come from two places at most (one per column parity), as with stride 1.
    Returns the first place, the number of places, the two positions of each tap in the window, and
    which of them each partition reads (1 or 2, 0 on the border).
    """
    n_out, k = table.shape
    taps = table.reshape(n_out // n_pixels, n_pixels * k)
    inside = taps >= 0
    if not inside.any():
        return None
    places = taps - n_pixels * np.arange(len(taps))[:, None]
    first = int(places[inside].min())
    length = int(places[inside].max()) - first + 1
    positions = np.zeros((taps.shape[1], 2), dtype=np.int64)
    select = np.zeros(taps.shape, dtype=np.int64)
    for tap in range(taps.shape[1]):
        found = np.unique(places[inside[:, tap], tap])
        if len(found) > 2:
            return None
        for i, place in enumerate(found):
            positions[tap, i:] = place - first
            select[inside[:, tap] & (places[:, tap] == place), tap] = i + 1
    return first, length, positions, select


# Below this number of partitions, a multiplexer per tap is about as small as the window.
_MIN_WINDOW_PARTITIONS = 4


def _window_params(node, params):
    """The declarations and tables of the shifting window (io_parallel, stride 1), or nothing."""
    params["window_members"] = params["window_tables"] = ""
    if _is_stream(node) or params["stride"] != 1:
        return
    if params["n_partitions"] < _MIN_WINDOW_PARTITIONS:
        return
    table = np.array(params["indices_vals"].split(","), dtype=np.int64).reshape(-1, params["k"])
    window = _shifting_window(table, params["n_pixels"])
    if window is None:
        return
    first, length, positions, select = window
    params["window_members"] = f"""
    static const bool     shift_window  = true;
    static const unsigned window_length = {length};
    static const int      window_min    = {first};
    static const int      tap_position[{len(positions)}][2];
    static const unsigned char tap_select[{select.size}];"""
    name = f"config{node.index}"
    params["window_tables"] = (
        f"\nconst int {name}::tap_position[][2] = {{{_int_pairs_csv(positions)}}};"
        f"\nconst unsigned char {name}::tap_select[] = {{{_int_csv(select)}}};"
    )


# ---------------------------------------------------------------------------
# Line-buffer strategy — fused HexConvLineBuffer (Conv2d, stride 1)
#
# One IR node fuses gather + ring-MAC and keeps the (H, W) grid.  Two HLS
# variants selected by IOType:
#   io_stream   -> nnet_hex_conv_linebuffer_stream.h  (real line buffer: only
#                  rows_resident+1 image rows resident; the memory win).
#   io_parallel -> nnet_hex_conv_linebuffer.h         (the whole frame is in registers;
#                  ParallelizationFactor output pixels per iteration).
# ---------------------------------------------------------------------------


def _loadable(node, name):
    """What ``loadable_weights`` declared for a weight variable that is a port, else None."""
    if name not in (node.attributes.get("external_parameters") or ()):
        return None
    return (_layer_option(node, "LoadableWeights") or {}).get(name)


def _loadable_type(node, name):
    """The type of a weight variable that is a port, whatever its values are now, or None."""
    declared = _loadable(node, name)
    if declared is None:
        return None
    return node.model.config.backend.convert_precision_string(declared["precision"])


def _loadable_range(node, name):
    """The smallest value, the largest one and the step of a weight variable that is a port."""
    declared, precision = _loadable(node, name), _loadable_type(node, name)
    if declared.get("power_of_two"):
        largest, smallest = declared["power_of_two"]
        return -(2.0**largest), 2.0**largest, 2.0**smallest
    step = 2.0 ** (precision.integer - precision.width)
    signed = bool(precision.signed)
    top = 2.0 ** (precision.integer - signed)
    return -top if signed else 0.0, top - step, step


def _init_loadable(node):
    """Read what ``loadable_weights`` wrote in the config, and refuse what the kernels cannot do."""
    declared = _layer_option(node, "LoadableWeights")
    if not declared:
        return
    get = node.model.config.get_config_value
    if (_hls4ml_version() or _MIN_HLS4ML) < (1, 4):
        raise NotImplementedError(
            f"{node.name}: weights that can be loaded need hls4ml 1.4 (found {hls4ml.__version__})."
        )
    if get("IOType") != "io_parallel" or get("Backend") != "Vitis":
        raise NotImplementedError(
            f"{node.name}: weights that can be loaded need io_type='io_parallel' and "
            f"backend='Vitis', got {get('IOType')!r} and {get('Backend')!r}."
        )
    if node.model.config.get_reuse_factor(node) != 1:
        raise NotImplementedError(
            f"{node.name}: weights that can be loaded need ReuseFactor=1, every product at once."
        )
    node.set_attr("external_parameters", tuple(declared))
    for name in declared:
        low, high, step = _loadable_range(node, name)
        values = np.asarray(node.get_weights(name).data, dtype=np.float64)
        fits = (values >= low) & (values <= high) & (values / step == np.round(values / step))
        if declared[name].get("power_of_two"):
            exponents = np.log2(np.abs(np.where(values == 0, 1, values)))
            fits &= exponents == np.round(exponents)
        if not fits.all():
            raise ValueError(
                f"{node.name}: {name} has values that its declared type cannot hold, "
                f"{values[~fits][:4].tolist()}: they would change without a word. Declare a wider "
                "type in loadable_weights, or round the weights of the model first."
            )
        precision = _loadable_type(node, name)
        node.get_weights(name).type.precision = precision
        node.get_weights(name).update_precision(precision)


def _describe_loadable(node, role, var):
    """The ports of a weight variable for ``hls4ml.contrib.parameter_banks``: one for each value."""
    from hls4ml.model.external_parameters import CompleteLayout, ExternalParameter, FlatOrder

    return ExternalParameter(
        name=var.name,
        layer=node.name,
        layer_class=node.class_name,
        role=role,
        tensor_shape=[var.data_length],
        n_scalars=var.data_length,
        precision=var.type.precision,
        reuse_factor=node.get_attr("reuse_factor"),
        strategy=str(node.get_attr("strategy")),
        interface_kind="scalar_bundle",
        data_width=var.type.precision.width,
        flat_order=FlatOrder(["value"], ["value"], [var.data_length]),
        layout=CompleteLayout(),
    )


def _register_loadable():
    """Tell hls4ml 1.4 how the kernels read weights that are ports, for its parameter banks."""
    try:
        from hls4ml.backends.vitis.passes import external_parameters

        layouts = external_parameters._LAYOUTS
    except (ImportError, AttributeError):  # hls4ml 1.3
        return
    for strategy in ("latency", "resource"):
        for role in ("mac_weights", "mac_bias"):
            layouts["io_parallel", strategy, "HHexConvLineBuffer", role] = _describe_loadable


class HHexConvLineBuffer(Layer):
    """hls4ml IR node for HexConvLineBuffer (fused hex conv, stride 1)."""

    _expected_attributes = [
        Attribute("in_height"),
        Attribute("in_width"),
        Attribute("out_height"),
        Attribute("out_width"),
        Attribute("stride"),
        Attribute("n_frames", default=1),  # > 1: the frames of a 3D layer, one after the other
        Attribute("dr_max"),
        Attribute("n_chan"),
        Attribute("n_filt"),
        Attribute("k"),
        Attribute("num_weight_rows"),
        Attribute("rows_resident"),
        Attribute("share_neighbors", value_type=bool),
        WeightAttribute("mac_weights"),
        TypeAttribute("mac_weights"),
        WeightAttribute("mac_bias"),
        TypeAttribute("mac_bias"),
        TypeAttribute("accum"),  # filled in by hls4ml's bit-exact flow (see _bit_exact_accum)
        Attribute("external_parameters", value_type=tuple, default=()),  # see _loadable
    ]

    def initialize(self):
        _require_registered_backend(self)
        # (H, W, C) like hls4ml's own convolutions: io_stream packs C per token (depth H * W), and
        # the layers after this one (a pooling, HGQ2's quantizers) read the image shape from it.
        a = self.attributes
        self.add_output_variable(
            shape=_grid_shape(a.get("n_frames", 1), a["out_height"], a["out_width"], a["n_filt"])
        )
        self.add_weights_variable(name="mac_weights", var_name="w{index}")
        self.add_weights_variable(name="mac_bias", var_name="b{index}")
        _init_loadable(self)


class HexConvLineBufferHandler(KerasV3LayerHandler):
    handles = ("keras_hexagdly.hex_gather.HexConvLineBuffer",)

    def handle(self, layer, in_tensors, out_tensors):
        from keras_hexagdly.indexed import build_parity_offset_tables

        # (H_in, W_in, Cin) -> (H_out, W_out, Cout), with the frames of a 3D layer in front
        n_frames, in_shape = _split_frames(in_tensors[0].shape[1:])
        _, out_shape = _split_frames(out_tensors[0].shape[1:])
        H = int(in_shape[0])
        W = int(in_shape[1])
        n_chan = int(in_shape[2])
        H_out = int(out_shape[0])
        W_out = int(out_shape[1])
        n_filt = int(out_shape[2])
        stride = int(layer.stride)

        nbr = np.asarray(keras_ops_to_numpy(layer.neighbor_idx), dtype=np.int32)
        k = int(nbr.shape[1])
        off_even, off_odd, rows_resident = build_parity_offset_tables(
            nbr, W, H_out, W_out, stride, H_in=H
        )
        dr_max = int(max(off_even[:, 0].max(), off_odd[:, 0].max()))

        w = keras_ops_to_numpy(layer.mac_weights).astype(np.float32).reshape(-1)
        num_weight_rows = int(layer.mac_weights.shape[0])
        if layer.share_neighbors:
            ring_idx = keras_ops_to_numpy(layer.ring_idx).astype(np.int32).reshape(-1)
        else:
            ring_idx = np.arange(k, dtype=np.int32)  # identity slot -> row
        bias = keras_ops_to_numpy(layer.mac_bias).astype(np.float32).reshape(-1)

        return {
            "class_name": "HHexConvLineBuffer",
            "in_height": H,
            "in_width": W,
            "out_height": H_out,
            "out_width": W_out,
            "stride": stride,
            "n_frames": n_frames,
            "dr_max": dr_max,
            "n_chan": n_chan,
            "n_filt": n_filt,
            "k": k,
            "num_weight_rows": num_weight_rows,
            "rows_resident": int(rows_resident),
            "share_neighbors": bool(layer.share_neighbors),
            "indices_data": nbr.reshape(-1),
            "off_even_data": np.asarray(off_even, dtype=np.int32).reshape(-1),
            "off_odd_data": np.asarray(off_odd, dtype=np.int32).reshape(-1),
            "row_map_data": ring_idx,
            "mac_weights_data": w,
            "mac_bias_data": bias,
        }


hex_conv_linebuffer_config_template = """\
struct config{index} : nnet::hex_conv_linebuffer_config {{
    static const unsigned in_height  = {in_height};
    static const unsigned in_width   = {in_width};
    static const unsigned out_height = {out_height};
    static const unsigned out_width  = {out_width};
    static const unsigned stride     = {stride};
    static const unsigned n_frames   = {n_frames};
    static const int      dr_max     = {dr_max};
    static const unsigned n_chan    = {n_chan};
    static const unsigned n_filt    = {n_filt};
    static const unsigned k         = {k};
    static const unsigned num_weight_rows = {num_weight_rows};
    static const unsigned rows_resident   = {rows_resident};
    static const unsigned col_span     = {col_span};
    static const int      dc_max       = {dc_max};
    static const unsigned strategy     = nnet::{strategy};
    static const bool     dataflow     = {dataflow};
    static const unsigned n_pixels     = {n_pixels};
    static const unsigned n_partitions = {n_partitions};{window_members}{history_members}
    static const bool     folded       = {folded};
    static const unsigned reuse_factor = {reuse};
    // io_parallel multiplier budget: n_pixels output pixels are computed per
    // partition-loop iteration, hence the n_pixels factor. The io_stream kernel
    // emits exactly one pixel per iteration and uses mult_config below instead.
    static const unsigned multiplier_limit =
        DIV_ROUNDUP(n_pixels * num_weight_rows * n_chan * n_filt, reuse_factor);
    static const unsigned row_map[k];
    static const int indices[{n_indices}];
    static const int off_even[k][2];
    static const int off_odd[k][2];
    typedef {mac_weights_t.name} weight_t;
    typedef {mac_bias_t.name}    bias_t;
    typedef {accum_t_str} accum_t;
    typedef {ringsum_t_str} ringsum_t;
    // Product kernel chosen from the data/weight precisions, exactly as
    // hls4ml does for its own layers (see _product_type).
    template<class x_T, class y_T> using product = nnet::product::{product_type}<x_T, y_T>;
{shift_member}}};
const unsigned config{index}::row_map[] = {{{row_map_vals}}};
const int config{index}::indices[] = {{{indices_vals}}};
const int config{index}::off_even[][2] = {{{off_even_vals}}};
const int config{index}::off_odd[][2] = {{{off_odd_vals}}};{window_tables}\n"""

hex_conv_linebuffer_function_template = (
    "nnet::hex_conv_linebuffer<{input_t}, {mac_weights_t}, {mac_bias_t}, "
    "{output_t}, {config}>({input}, w{index}, b{index}, {output});"
)
hex_conv_linebuffer_stream_function_template = (
    "nnet::hex_conv_linebuffer_stream<{input_t}, {mac_weights_t}, {mac_bias_t}, "
    "{output_t}, {config}>({input}, w{index}, b{index}, {output});"
)

hex_conv_history_function_template = (  # with the depth stage that _register_history_fusion took in
    "nnet::hex_conv_history<{input_t}, {mac_weights_t}, {mac_bias_t}, "
    "{output_t}, {config}>({input}, w{index}, b{index}, {output});"
)

hex_conv_linebuffer_include_list = ["nnet_utils/nnet_hex_conv_linebuffer.h"]
hex_conv_linebuffer_stream_include_list = ["nnet_utils/nnet_hex_conv_linebuffer_stream.h"]


class HexConvLineBufferConfigTemplate(LayerConfigTemplate):
    def __init__(self):
        super().__init__(HHexConvLineBuffer)
        self.template = hex_conv_linebuffer_config_template

    def format(self, node):
        params = self._default_config_params(node)  # provides params['reuse']
        for a in (
            "in_height",
            "in_width",
            "out_height",
            "out_width",
            "stride",
            "dr_max",
            "n_chan",
            "n_filt",
            "k",
            "num_weight_rows",
            "rows_resident",
        ):
            params[a] = node.attributes[a]
        params["n_frames"] = node.attributes.get("n_frames", 1)
        _partition_params(node, params)
        style = getattr(node.model.config, "pipeline_style", None)
        params["folded"] = "true" if style != "pipeline" and int(params["reuse"]) > 1 else "false"
        params["row_map_vals"] = _int_csv(node.get_attr("row_map_data"))
        _indices_params(node, params)
        _window_params(node, params)
        params["history_members"] = "".join(
            f"\n    static const unsigned {key:<12} = {node.attributes[key]};"
            for key in ("n_history", "n_depth_in", "depth_size", "depth_stride")
            if node.attributes.get("n_history", 0)
        )
        off_even = node.get_attr("off_even_data")
        off_odd = node.get_attr("off_odd_data")
        params["off_even_vals"] = _int_pairs_csv(off_even)
        params["off_odd_vals"] = _int_pairs_csv(off_odd)
        params["col_span"] = _col_span(off_even, off_odd)
        params["dc_max"] = _dc_max(off_even, off_odd)
        params["strategy"] = _strategy_enum(node)
        params["dataflow"] = "true" if _dataflow(node) else "false"
        if _is_stream(node):
            _warn_reuse_factor(
                node,
                node.attributes["num_weight_rows"] * node.attributes["n_chan"],
                node.attributes["n_filt"],
            )
        n_terms = node.attributes["k"] * node.attributes["n_chan"]
        params["accum_t_str"] = _accum_type_str(node, n_terms)
        params["ringsum_t_str"] = _ringsum_type_str(node, params["accum_t_str"])
        params["product_type"] = _product_type(node)
        shifts = (_loadable(node, "mac_weights") or {}).get("power_of_two")
        params["shift_member"] = (
            "    static const bool     shift_weights = true;\n" if shifts else ""
        )
        return self.template.format(**params)


class HexConvLineBufferFunctionTemplate(FunctionCallTemplate):
    def __init__(self):
        super().__init__(
            HHexConvLineBuffer,
            include_header=hex_conv_linebuffer_include_list
            + hex_conv_linebuffer_stream_include_list
            + ["nnet_utils/nnet_hex_conv_history.h"],
        )
        self.template = hex_conv_linebuffer_function_template
        self.template_stream = hex_conv_linebuffer_stream_function_template

    def format(self, node):
        params = {}
        params["config"] = f"config{node.index}"
        params["index"] = node.index
        params["input_t"] = node.get_input_variable(node.inputs[0]).type.name
        params["mac_weights_t"] = node.get_weights("mac_weights").type.name
        params["mac_bias_t"] = node.get_weights("mac_bias").type.name
        params["output_t"] = node.get_output_variable().type.name
        params["input"] = node.get_input_variable(node.inputs[0]).name
        params["output"] = node.get_output_variable().name
        if _is_stream(node):
            return self.template_stream.format(**params)
        if node.attributes.get("n_history", 0):
            return hex_conv_history_function_template.format(**params)
        return self.template.format(**params)


class HHexPoolLineBuffer(Layer):
    """hls4ml IR node for HexPoolLineBuffer (fused hex max-pool)."""

    _expected_attributes = [
        Attribute("in_height"),
        Attribute("in_width"),
        Attribute("out_height"),
        Attribute("out_width"),
        Attribute("stride"),
        Attribute("n_frames", default=1),  # > 1: the frames of a 3D layer, one after the other
        Attribute("dr_max"),
        Attribute("n_chan"),
        Attribute("k"),
        Attribute("rows_resident"),
    ]

    def initialize(self):
        _require_registered_backend(self)
        a = self.attributes
        self.add_output_variable(
            shape=_grid_shape(a.get("n_frames", 1), a["out_height"], a["out_width"], a["n_chan"])
        )


class HexPoolLineBufferHandler(KerasV3LayerHandler):
    handles = ("keras_hexagdly.hex_gather.HexPoolLineBuffer",)

    def handle(self, layer, in_tensors, out_tensors):
        from keras_hexagdly.indexed import build_parity_offset_tables

        # (H_in, W_in, C) -> (H_out, W_out, C), with the frames of a 3D layer in front
        n_frames, in_shape = _split_frames(in_tensors[0].shape[1:])
        _, out_shape = _split_frames(out_tensors[0].shape[1:])
        H = int(in_shape[0])
        W = int(in_shape[1])
        n_chan = int(in_shape[2])
        H_out = int(out_shape[0])
        W_out = int(out_shape[1])
        stride = int(layer.stride)

        nbr = np.asarray(keras_ops_to_numpy(layer.neighbor_idx), dtype=np.int32)
        k = int(nbr.shape[1])
        off_even, off_odd, rows_resident = build_parity_offset_tables(
            nbr, W, H_out, W_out, stride, H_in=H
        )
        dr_max = int(max(off_even[:, 0].max(), off_odd[:, 0].max()))

        return {
            "class_name": "HHexPoolLineBuffer",
            "in_height": H,
            "in_width": W,
            "out_height": H_out,
            "out_width": W_out,
            "stride": stride,
            "n_frames": n_frames,
            "dr_max": dr_max,
            "n_chan": n_chan,
            "k": k,
            "rows_resident": int(rows_resident),
            "indices_data": nbr.reshape(-1),
            "off_even_data": np.asarray(off_even, dtype=np.int32).reshape(-1),
            "off_odd_data": np.asarray(off_odd, dtype=np.int32).reshape(-1),
        }


hex_pool_linebuffer_config_template = """\
struct config{index} : nnet::hex_pool_linebuffer_config {{
    static const unsigned in_height  = {in_height};
    static const unsigned in_width   = {in_width};
    static const unsigned out_height = {out_height};
    static const unsigned out_width  = {out_width};
    static const unsigned stride     = {stride};
    static const unsigned n_frames   = {n_frames};
    static const int      dr_max     = {dr_max};
    static const unsigned n_chan     = {n_chan};
    static const unsigned k          = {k};
    static const unsigned rows_resident = {rows_resident};
    static const unsigned col_span      = {col_span};
    static const int      dc_max        = {dc_max};
    static const unsigned reuse_factor  = {reuse};
    static const unsigned n_pixels      = {n_pixels};
    static const unsigned n_partitions  = {n_partitions};{window_members}
    static const int indices[{n_indices}];
    static const int off_even[k][2];
    static const int off_odd[k][2];
}};
const int config{index}::indices[] = {{{indices_vals}}};
const int config{index}::off_even[][2] = {{{off_even_vals}}};
const int config{index}::off_odd[][2] = {{{off_odd_vals}}};{window_tables}\n"""

hex_pool_linebuffer_function_template = (
    "nnet::hex_pool_linebuffer<{input_t}, {output_t}, {config}>({input}, {output});"
)
hex_pool_linebuffer_stream_function_template = (
    "nnet::hex_pool_linebuffer_stream<{input_t}, {output_t}, {config}>({input}, {output});"
)
hex_pool_linebuffer_include_list = ["nnet_utils/nnet_hex_pool_linebuffer.h"]
hex_pool_linebuffer_stream_include_list = ["nnet_utils/nnet_hex_pool_linebuffer_stream.h"]


class HexPoolLineBufferConfigTemplate(LayerConfigTemplate):
    def __init__(self):
        super().__init__(HHexPoolLineBuffer)
        self.template = hex_pool_linebuffer_config_template

    def format(self, node):
        params = self._default_config_params(node)
        for a in (
            "in_height",
            "in_width",
            "out_height",
            "out_width",
            "stride",
            "dr_max",
            "n_chan",
            "k",
            "rows_resident",
        ):
            params[a] = node.attributes[a]
        params["n_frames"] = node.attributes.get("n_frames", 1)
        _partition_params(node, params)
        _indices_params(node, params)
        _window_params(node, params)
        off_even = node.get_attr("off_even_data")
        off_odd = node.get_attr("off_odd_data")
        params["off_even_vals"] = _int_pairs_csv(off_even)
        params["off_odd_vals"] = _int_pairs_csv(off_odd)
        params["col_span"] = _col_span(off_even, off_odd)
        params["dc_max"] = _dc_max(off_even, off_odd)
        return self.template.format(**params)


class HexPoolLineBufferFunctionTemplate(FunctionCallTemplate):
    def __init__(self):
        super().__init__(
            HHexPoolLineBuffer,
            include_header=hex_pool_linebuffer_include_list
            + hex_pool_linebuffer_stream_include_list,
        )
        self.template = hex_pool_linebuffer_function_template
        self.template_stream = hex_pool_linebuffer_stream_function_template

    def format(self, node):
        params = {}
        params["config"] = f"config{node.index}"
        params["input_t"] = node.get_input_variable(node.inputs[0]).type.name
        params["output_t"] = node.get_output_variable().type.name
        params["input"] = node.get_input_variable(node.inputs[0]).name
        params["output"] = node.get_output_variable().name
        if _is_stream(node):
            return self.template_stream.format(**params)
        return self.template.format(**params)


# ---------------------------------------------------------------------------
# Depth stage of the 3D layers (HexDepthStack / HexDepthPool).
# See nnet_hex_depth_stream.h: a delay line of depth_size - 1 frames in front of
# the 2D kernel, which then runs on n_frames = n_depth_out frames.
#
# In a continual model (keras_hexagdly.to_continual), the depth stage keeps n_history frames
# from one call to the next (nnet_hex_depth.h, io_parallel only); FrameHistory is that memory
# alone, in front of a layer that reads the whole clip.
# ---------------------------------------------------------------------------


class _HHexDepth(Layer):
    _expected_attributes = [
        Attribute("n_depth_in"),
        Attribute("n_depth_out"),
        Attribute("depth_size"),
        Attribute("depth_stride"),
        Attribute("pad_front"),
        Attribute("in_height"),
        Attribute("in_width"),
        Attribute("n_chan"),
        Attribute("n_history", default=0),
    ]
    _stacks = True  # output channels: depth_size * n_chan (stack) or n_chan (pool)

    def initialize(self):
        _require_registered_backend(self)
        a = self.attributes
        if a["n_history"] and self.model.config.get_config_value("IOType") == "io_stream":
            raise NotImplementedError(
                f"{self.name}: a continual model (to_continual) is only exported with "
                "io_type='io_parallel', where a packet is read in one cycle. In io_stream, export "
                "the clip model: its depth stage already keeps the frames of the clip."
            )
        n_out = a["n_chan"] * (a["depth_size"] if self._stacks else 1)
        self.add_output_variable(shape=[a["n_depth_out"], a["in_height"], a["in_width"], n_out])


class HHexDepthStack(_HHexDepth):
    """hls4ml IR node for HexDepthStack (depth stage of a Conv3d)."""


class HHexDepthPool(_HHexDepth):
    """hls4ml IR node for HexDepthPool (depth stage of a MaxPool3d)."""

    _stacks = False


class HHexFrameHistory(_HHexDepth):
    """hls4ml IR node for FrameHistory: every frame of the history and of the packet."""

    _stacks = False


class HexDepthStackHandler(KerasV3LayerHandler):
    handles = ("keras_hexagdly.hex_gather.HexDepthStack",)
    _class_name = "HHexDepthStack"

    def handle(self, layer, in_tensors, out_tensors):
        if len(in_tensors[0].shape) != 5:
            raise NotImplementedError(
                f"{layer.name}: only a (frames, height, width, channels) tensor can be exported, "
                f"got {tuple(in_tensors[0].shape[1:])}."
            )
        d_in, height, width, n_chan = (int(v) for v in in_tensors[0].shape[1:])
        return {
            "class_name": self._class_name,
            "n_depth_in": d_in,
            "n_depth_out": int(out_tensors[0].shape[1]),
            "depth_size": int(getattr(layer, "depth_size", 1)),
            "depth_stride": int(getattr(layer, "depth_stride", 1)),
            "pad_front": int(getattr(layer, "pad_front", 0)),
            "n_history": int(getattr(layer, "history", 0)),
            "in_height": height,
            "in_width": width,
            "n_chan": n_chan,
        }


class HexDepthPoolHandler(HexDepthStackHandler):
    handles = ("keras_hexagdly.hex_gather.HexDepthPool",)
    _class_name = "HHexDepthPool"


class FrameHistoryHandler(HexDepthStackHandler):
    handles = ("keras_hexagdly.continual.FrameHistory",)
    _class_name = "HHexFrameHistory"


hex_depth_config_template = """\
struct config{index} : nnet::hex_depth_config {{
    static const unsigned n_depth_in   = {n_depth_in};
    static const unsigned n_depth_out  = {n_depth_out};
    static const unsigned depth_size   = {depth_size};
    static const unsigned depth_stride = {depth_stride};
    static const unsigned pad_front    = {pad_front};
    static const unsigned n_history    = {n_history};
    static const unsigned n_pix        = {n_pix};
    static const unsigned n_chan       = {n_chan};
}};\n"""

hex_depth_function_template = (
    "nnet::hex_{kind}<{input_t}, {output_t}, {config}>({input}, {output});"
)
hex_depth_include_list = ["nnet_utils/nnet_hex_depth.h", "nnet_utils/nnet_hex_depth_stream.h"]


class _HexDepthConfigTemplate(LayerConfigTemplate):
    _node_class = None

    def __init__(self):
        super().__init__(self._node_class)
        self.template = hex_depth_config_template

    def format(self, node):
        params = self._default_config_params(node)
        for a in ("n_depth_in", "n_depth_out", "depth_size", "depth_stride", "pad_front", "n_chan"):
            params[a] = node.attributes[a]
        params["n_history"] = node.attributes["n_history"]
        params["n_pix"] = node.attributes["in_height"] * node.attributes["in_width"]
        return self.template.format(**params)


class _HexDepthFunctionTemplate(FunctionCallTemplate):
    _node_class = None
    _kind = None

    def __init__(self):
        super().__init__(self._node_class, include_header=hex_depth_include_list)
        self.template = hex_depth_function_template

    def format(self, node):
        kind = self._kind
        if _is_stream(node):
            kind += "_stream"
        elif node.attributes["n_history"] and kind != "frame_history":
            kind += "_history"
        return self.template.format(
            kind=kind,
            config=f"config{node.index}",
            input_t=node.get_input_variable(node.inputs[0]).type.name,
            output_t=node.get_output_variable().type.name,
            input=node.get_input_variable(node.inputs[0]).name,
            output=node.get_output_variable().name,
        )


class HexDepthStackConfigTemplate(_HexDepthConfigTemplate):
    _node_class = HHexDepthStack


class HexDepthPoolConfigTemplate(_HexDepthConfigTemplate):
    _node_class = HHexDepthPool


class FrameHistoryConfigTemplate(_HexDepthConfigTemplate):
    _node_class = HHexFrameHistory


class HexDepthStackFunctionTemplate(_HexDepthFunctionTemplate):
    _node_class = HHexDepthStack
    _kind = "depth_stack"


class HexDepthPoolFunctionTemplate(_HexDepthFunctionTemplate):
    _node_class = HHexDepthPool
    _kind = "depth_pool"


class FrameHistoryFunctionTemplate(_HexDepthFunctionTemplate):
    _node_class = HHexFrameHistory
    _kind = "frame_history"


class HHexPoolLineBuffer3D(Layer):
    """hls4ml IR node for HexPoolLineBuffer3D (fused depth-aware hex max-pool)."""

    _expected_attributes = [
        Attribute("n_depth_in"),
        Attribute("n_depth_out"),
        Attribute("depth_size"),
        Attribute("depth_stride"),
        Attribute("in_height"),
        Attribute("in_width"),
        Attribute("dr_max"),
        Attribute("n_chan"),
        Attribute("k"),
        Attribute("rows_resident"),
    ]

    def initialize(self):
        n_out = (
            self.attributes["n_depth_out"]
            * self.attributes["in_height"]
            * self.attributes["in_width"]
        )
        self.add_output_variable(shape=[n_out, self.attributes["n_chan"]])


class HexPoolLineBuffer3DHandler(KerasV3LayerHandler):
    handles = ("keras_hexagdly.hex_gather.HexPoolLineBuffer3D",)

    def handle(self, layer, in_tensors, out_tensors):
        raise NotImplementedError(
            "HexPoolLineBuffer3D is the single-layer 3D export of the first versions. It is no "
            "longer produced by patch_model_for_hls, was never validated by a synthesis and its "
            "kernel leaves the folding of the reuse factor to the HLS tool, which does not meet "
            "timing (see the 0.7.2 changelog). Convert the Keras 3D layer with "
            "patch_model_for_hls instead: it exports a depth stage followed by the 2D kernel."
        )
        from keras_hexagdly.indexed import build_parity_offset_tables

        in_shape = list(in_tensors[0].shape[1:])  # (D_in, H, W, C)
        out_shape = list(out_tensors[0].shape[1:])  # (D_out, H, W, C)
        D_in = int(in_shape[0])
        H = int(in_shape[1])
        W = int(in_shape[2])
        n_chan = int(in_shape[3])
        D_out = int(out_shape[0])

        nbr = np.asarray(keras_ops_to_numpy(layer.neighbor_idx), dtype=np.int32)
        k = int(nbr.shape[1])
        off_even, off_odd, rows_resident = build_parity_offset_tables(nbr, W, H, W, 1, H_in=H)
        dr_max = int(max(off_even[:, 0].max(), off_odd[:, 0].max()))

        return {
            "class_name": "HHexPoolLineBuffer3D",
            "n_depth_in": D_in,
            "n_depth_out": D_out,
            "depth_size": int(layer.depth_size),
            "depth_stride": int(layer.depth_stride),
            "in_height": H,
            "in_width": W,
            "dr_max": dr_max,
            "n_chan": n_chan,
            "k": k,
            "rows_resident": int(rows_resident),
            "indices_data": nbr.reshape(-1),
            "off_even_data": np.asarray(off_even, dtype=np.int32).reshape(-1),
            "off_odd_data": np.asarray(off_odd, dtype=np.int32).reshape(-1),
        }


hex_pool_linebuffer_3d_config_template = """\
struct config{index} : nnet::hex_pool_linebuffer_3d_config {{
    static const unsigned n_depth_in   = {n_depth_in};
    static const unsigned n_depth_out  = {n_depth_out};
    static const unsigned depth_size   = {depth_size};
    static const unsigned depth_stride = {depth_stride};
    static const unsigned in_height  = {in_height};
    static const unsigned in_width   = {in_width};
    static const unsigned out_height = {in_height};
    static const unsigned out_width  = {in_width};
    static const unsigned stride     = 1;
    static const int      dr_max     = {dr_max};
    static const unsigned n_chan     = {n_chan};
    static const unsigned k          = {k};
    static const unsigned rows_resident = {rows_resident};
    static const unsigned reuse_factor  = {reuse};
    static const int indices[in_height * in_width * k];
    static const int off_even[k][2];
    static const int off_odd[k][2];
}};
const int config{index}::indices[] = {{{indices_vals}}};
const int config{index}::off_even[][2] = {{{off_even_vals}}};
const int config{index}::off_odd[][2] = {{{off_odd_vals}}};\n"""

hex_pool_linebuffer_3d_function_template = (
    "nnet::hex_pool_linebuffer_3d<{input_t}, {output_t}, {config}>({input}, {output});"
)
hex_pool_linebuffer_3d_stream_function_template = (
    "nnet::hex_pool_linebuffer_3d_stream<{input_t}, {output_t}, {config}>({input}, {output});"
)
hex_pool_linebuffer_3d_include_list = ["nnet_utils/nnet_hex_pool_linebuffer_3d.h"]
hex_pool_linebuffer_3d_stream_include_list = ["nnet_utils/nnet_hex_pool_linebuffer_3d_stream.h"]


class HexPoolLineBuffer3DConfigTemplate(LayerConfigTemplate):
    def __init__(self):
        super().__init__(HHexPoolLineBuffer3D)
        self.template = hex_pool_linebuffer_3d_config_template

    def format(self, node):
        params = self._default_config_params(node)
        for a in (
            "n_depth_in",
            "n_depth_out",
            "depth_size",
            "depth_stride",
            "in_height",
            "in_width",
            "dr_max",
            "n_chan",
            "k",
            "rows_resident",
        ):
            params[a] = node.attributes[a]
        params["indices_vals"] = _int_csv(node.get_attr("indices_data"))
        params["off_even_vals"] = _int_pairs_csv(node.get_attr("off_even_data"))
        params["off_odd_vals"] = _int_pairs_csv(node.get_attr("off_odd_data"))
        return self.template.format(**params)


class HexPoolLineBuffer3DFunctionTemplate(FunctionCallTemplate):
    def __init__(self):
        super().__init__(
            HHexPoolLineBuffer3D,
            include_header=hex_pool_linebuffer_3d_include_list
            + hex_pool_linebuffer_3d_stream_include_list,
        )
        self.template = hex_pool_linebuffer_3d_function_template
        self.template_stream = hex_pool_linebuffer_3d_stream_function_template

    def format(self, node):
        params = {}
        params["config"] = f"config{node.index}"
        params["input_t"] = node.get_input_variable(node.inputs[0]).type.name
        params["output_t"] = node.get_output_variable().type.name
        params["input"] = node.get_input_variable(node.inputs[0]).name
        params["output"] = node.get_output_variable().name
        if _is_stream(node):
            return self.template_stream.format(**params)
        print(
            f'WARNING: layer "{node.name}" uses the linebuffer strategy under '
            "io_parallel (no line-buffer benefit); using the frame-buffered pool "
            "kernel. Use io_type='io_stream' for the line-buffer win."
        )
        return self.template.format(**params)


class HHexConvLineBuffer3D(Layer):
    """hls4ml IR node for HexConvLineBuffer3D (fused depth-aware hex conv)."""

    _expected_attributes = [
        Attribute("n_depth_in"),
        Attribute("n_depth_out"),
        Attribute("depth_size"),
        Attribute("pad_top"),
        Attribute("pad_bot"),
        Attribute("in_height"),
        Attribute("in_width"),
        Attribute("n_chan"),
        Attribute("n_filt"),
        Attribute("k"),
        Attribute("num_weight_rows"),
        Attribute("rows_resident"),
        Attribute("share_neighbors", value_type=bool),
        WeightAttribute("mac_weights"),
        TypeAttribute("mac_weights"),
        WeightAttribute("mac_bias"),
        TypeAttribute("mac_bias"),
    ]

    def initialize(self):
        n_out = (
            self.attributes["n_depth_out"]
            * self.attributes["in_height"]
            * self.attributes["in_width"]
        )
        self.add_output_variable(shape=[n_out, self.attributes["n_filt"]])
        self.add_weights_variable(name="mac_weights", var_name="w{index}")
        self.add_weights_variable(name="mac_bias", var_name="b{index}")


class HexConvLineBuffer3DHandler(KerasV3LayerHandler):
    handles = ("keras_hexagdly.hex_gather.HexConvLineBuffer3D",)

    def handle(self, layer, in_tensors, out_tensors):
        raise NotImplementedError(
            "HexConvLineBuffer3D is the single-layer 3D export of the first versions. It is no "
            "longer produced by patch_model_for_hls, was never validated by a synthesis and its "
            "kernel leaves the folding of the reuse factor to the HLS tool, which does not meet "
            "timing (see the 0.7.2 changelog). Convert the Keras 3D layer with "
            "patch_model_for_hls instead: it exports a depth stage followed by the 2D kernel."
        )
        from keras_hexagdly.indexed import build_parity_offset_tables

        in_shape = list(in_tensors[0].shape[1:])  # (D_in, H, W, Cin)
        out_shape = list(out_tensors[0].shape[1:])  # (D_out, H, W, Cout)
        D_in = int(in_shape[0])
        H = int(in_shape[1])
        W = int(in_shape[2])
        n_chan = int(in_shape[3])
        D_out = int(out_shape[0])
        n_filt = int(out_shape[3])

        depth_size = int(layer.depth_size)
        if layer.depth_padding == "same":
            pad_top = (depth_size - 1) // 2
            pad_bot = depth_size - 1 - pad_top
        else:
            pad_top = 0
            pad_bot = 0

        nbr = np.asarray(keras_ops_to_numpy(layer.neighbor_idx), dtype=np.int32)
        k = int(nbr.shape[1])
        # 3D linebuffer is hex-stride 1 (spatial output grid == input grid).
        off_even, off_odd, rows_resident = build_parity_offset_tables(nbr, W, H, W, 1, H_in=H)

        w = keras_ops_to_numpy(layer.mac_weights).astype(np.float32).reshape(-1)
        num_weight_rows = int(layer.mac_weights.shape[1])  # (depth, rows, Cin, Cout)
        if layer.share_neighbors:
            ring_idx = keras_ops_to_numpy(layer.ring_idx).astype(np.int32).reshape(-1)
        else:
            ring_idx = np.arange(k, dtype=np.int32)
        bias = keras_ops_to_numpy(layer.mac_bias).astype(np.float32).reshape(-1)

        return {
            "class_name": "HHexConvLineBuffer3D",
            "n_depth_in": D_in,
            "n_depth_out": D_out,
            "depth_size": depth_size,
            "pad_top": pad_top,
            "pad_bot": pad_bot,
            "in_height": H,
            "in_width": W,
            "n_chan": n_chan,
            "n_filt": n_filt,
            "k": k,
            "num_weight_rows": num_weight_rows,
            "rows_resident": int(rows_resident),
            "share_neighbors": bool(layer.share_neighbors),
            "indices_data": nbr.reshape(-1),
            "off_even_data": np.asarray(off_even, dtype=np.int32).reshape(-1),
            "off_odd_data": np.asarray(off_odd, dtype=np.int32).reshape(-1),
            "row_map_data": ring_idx,
            "mac_weights_data": w,
            "mac_bias_data": bias,
        }


hex_conv_linebuffer_3d_config_template = """\
struct config{index} : nnet::hex_conv_linebuffer_3d_config {{
    static const unsigned n_depth_in  = {n_depth_in};
    static const unsigned n_depth_out = {n_depth_out};
    static const unsigned depth_size  = {depth_size};
    static const int      pad_top     = {pad_top};
    static const int      pad_bot     = {pad_bot};
    static const unsigned in_height = {in_height};
    static const unsigned in_width  = {in_width};
    static const unsigned n_chan    = {n_chan};
    static const unsigned n_filt    = {n_filt};
    static const unsigned k         = {k};
    static const unsigned num_weight_rows = {num_weight_rows};
    static const unsigned rows_resident   = {rows_resident};
    static const unsigned n_pixels     = {n_pixels};
    static const unsigned n_partitions = {n_partitions};
    static const unsigned reuse_factor = {reuse};
    static const unsigned multiplier_limit =
        DIV_ROUNDUP(n_pixels * depth_size * num_weight_rows * n_chan * n_filt, reuse_factor);
    static const unsigned row_map[k];
    static const int indices[in_height * in_width * k];
    static const int off_even[k][2];
    static const int off_odd[k][2];
    typedef {mac_weights_t.name} weight_t;
    typedef {mac_bias_t.name}    bias_t;
    typedef {accum_t_str} accum_t;
    typedef {ringsum_t_str} ringsum_t;
    // Product kernel chosen from the data/weight precisions, exactly as
    // hls4ml does for its own layers (see _product_type).
    template<class x_T, class y_T> using product = nnet::product::{product_type}<x_T, y_T>;
}};
const unsigned config{index}::row_map[] = {{{row_map_vals}}};
const int config{index}::indices[] = {{{indices_vals}}};
const int config{index}::off_even[][2] = {{{off_even_vals}}};
const int config{index}::off_odd[][2] = {{{off_odd_vals}}};\n"""

hex_conv_linebuffer_3d_function_template = (
    "nnet::hex_conv_linebuffer_3d<{input_t}, {mac_weights_t}, {mac_bias_t}, "
    "{output_t}, {config}>({input}, w{index}, b{index}, {output});"
)
hex_conv_linebuffer_3d_stream_function_template = (
    "nnet::hex_conv_linebuffer_3d_stream<{input_t}, {mac_weights_t}, {mac_bias_t}, "
    "{output_t}, {config}>({input}, w{index}, b{index}, {output});"
)

hex_conv_linebuffer_3d_include_list = ["nnet_utils/nnet_hex_conv_linebuffer_3d.h"]
hex_conv_linebuffer_3d_stream_include_list = ["nnet_utils/nnet_hex_conv_linebuffer_3d_stream.h"]


class HexConvLineBuffer3DConfigTemplate(LayerConfigTemplate):
    def __init__(self):
        super().__init__(HHexConvLineBuffer3D)
        self.template = hex_conv_linebuffer_3d_config_template

    def format(self, node):
        params = self._default_config_params(node)
        for a in (
            "n_depth_in",
            "n_depth_out",
            "depth_size",
            "pad_top",
            "pad_bot",
            "in_height",
            "in_width",
            "n_chan",
            "n_filt",
            "k",
            "num_weight_rows",
            "rows_resident",
        ):
            params[a] = node.attributes[a]
        n_out = (
            node.attributes["n_depth_out"]
            * node.attributes["in_height"]
            * node.attributes["in_width"]
        )
        pf = _choose_parallelization(node, n_out)
        params["n_pixels"] = pf
        params["n_partitions"] = n_out // pf
        params["row_map_vals"] = _int_csv(node.get_attr("row_map_data"))
        params["indices_vals"] = _int_csv(node.get_attr("indices_data"))
        params["off_even_vals"] = _int_pairs_csv(node.get_attr("off_even_data"))
        params["off_odd_vals"] = _int_pairs_csv(node.get_attr("off_odd_data"))
        n_terms = node.attributes["depth_size"] * node.attributes["k"] * node.attributes["n_chan"]
        params["accum_t_str"] = _accum_type_str(node, n_terms)
        params["ringsum_t_str"] = _ringsum_type_str(node, params["accum_t_str"])
        params["product_type"] = _product_type(node)
        return self.template.format(**params)


class HexConvLineBuffer3DFunctionTemplate(FunctionCallTemplate):
    def __init__(self):
        super().__init__(
            HHexConvLineBuffer3D,
            include_header=hex_conv_linebuffer_3d_include_list
            + hex_conv_linebuffer_3d_stream_include_list,
        )
        self.template = hex_conv_linebuffer_3d_function_template
        self.template_stream = hex_conv_linebuffer_3d_stream_function_template

    def format(self, node):
        params = {}
        params["config"] = f"config{node.index}"
        params["index"] = node.index
        params["input_t"] = node.get_input_variable(node.inputs[0]).type.name
        params["mac_weights_t"] = node.get_weights("mac_weights").type.name
        params["mac_bias_t"] = node.get_weights("mac_bias").type.name
        params["output_t"] = node.get_output_variable().type.name
        params["input"] = node.get_input_variable(node.inputs[0]).name
        params["output"] = node.get_output_variable().name
        if _is_stream(node):
            return self.template_stream.format(**params)
        print(
            f'WARNING: layer "{node.name}" uses the linebuffer strategy under '
            "io_parallel, where a line buffer gives no memory benefit. Falling back "
            "to the frame-buffered gather+MAC kernel. Use io_type='io_stream' for "
            "the line-buffer win."
        )
        return self.template.format(**params)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_registered = False
_registered_backends = set()


def _register_bit_exact_kif():
    """Teach hls4ml's bit-exact precision flow what the hex line-buffer layers produce.

    hls4ml switches to a model-wide precision propagation (``optimizer/passes/bit_exact.py``) as
    soon as a model contains HGQ2 quantizers or layers. Each layer class must say which values its
    output can take (``_produce_kif``: per element, the sign, integer and fractional bits) from
    those of its input, by quantized interval arithmetic. Done here for the hexagonal convolution
    (the neighbours gathered through the layer's own table, the kernel expanded from its rings) and
    for the max pooling. This uses a private function of hls4ml (``_produce_kif``): a missing one is
    not an error, the layers then simply stay unusable with HGQ2's own layers.
    """
    try:
        from hls4ml.model.optimizer.passes import bit_exact
        from hls4ml.utils.qinterval import QIntervalArray

        produce = bit_exact._produce_kif
    except (ImportError, AttributeError):  # an hls4ml without the bit-exact flow
        return

    def gathered(layer, arrays):
        """The input arrays (kif per input pixel and channel) laid out per output pixel and tap."""
        a = layer.attributes
        n_in, n_chan, k = a["in_height"] * a["in_width"], a["n_chan"], a["k"]
        frames = a.get("n_frames", 1)
        idx = np.asarray(layer.get_attr("indices_data")).reshape(-1, k)  # (N_out, K), -1 = outside
        valid = idx >= 0
        safe = np.where(valid, idx, 0)
        out = []
        for arr in arrays:
            # (frames * N_out, K, Cin): the frames of a 3D layer are independent images
            g = np.asarray(arr).reshape(frames, n_in, n_chan)[:, safe]
            g = np.where(valid[None, :, :, None], g, 0)  # outside = exact zero
            out.append(g.reshape(frames * idx.shape[0], k, n_chan).astype(np.int16))
        return out

    @produce.register(HHexConvLineBuffer)
    def _(layer):
        a = layer.attributes
        n_chan, n_filt, k = a["n_chan"], a["n_filt"], a["k"]
        k_in, i_in, f_in = (np.asarray(x) for x in bit_exact.get_input_kifs(layer)[0])
        kg, ig, fg = gathered(layer, (k_in, i_in, f_in))
        n_out = kg.shape[0]

        def values_or_range(name, shape):  # the values, or all those a port can be given
            if _loadable(layer, name) is None:
                return None
            return QIntervalArray(*(np.full(shape, x) for x in _loadable_range(layer, name)))

        weights = np.asarray(a["mac_weights"].data, dtype=np.float64)
        weights = weights.reshape(a["num_weight_rows"], n_chan, n_filt)
        if a["share_neighbors"]:
            weights = weights[np.asarray(layer.get_attr("row_map_data"))]  # slot -> its ring
        kernel = values_or_range("mac_weights", (k * n_chan, n_filt))
        if kernel is None:
            kernel = weights.reshape(k * n_chan, n_filt)
        qin = QIntervalArray.from_kif(
            kg.reshape(n_out, -1), ig.reshape(n_out, -1), fg.reshape(n_out, -1)
        )
        qout = qin @ kernel
        bias = a["mac_bias"]
        if bias is not None:
            any_bias = values_or_range("mac_bias", (n_filt,))
            qout = qout + (
                np.asarray(bias.data, dtype=np.float64) if any_bias is None else any_bias
            )
        shape = _grid_shape(a.get("n_frames", 1), a["out_height"], a["out_width"], n_filt)
        return tuple(x.astype(np.int16).reshape(shape) for x in qout.to_kif())

    @bit_exact.register_precision.register(HHexConvLineBuffer)
    def _(layer):
        bit_exact.default_register_precision(layer)  # types that hold the values of the weights...
        for name in ("mac_weights", "mac_bias"):
            precision = _loadable_type(layer, name)
            if precision is not None:  # ... and, for a port, all those it can be given
                layer.attributes[f"{name}_t"].precision = precision
                layer.get_weights(name).update_precision(precision)
                layer.model.config.layer_name_precision[f"{layer.name}_{name}"] = str(precision)

    # hls4ml 1.3.0 returns a (1, C) array for the output of a global 2D pooling, one rank too many
    # for the layers after it (an HGQ2 quantizer asserts equal ranks); it is a (C,) vector.
    from hls4ml.model.layers import GlobalPooling2D

    pooled = produce.dispatch(GlobalPooling2D)

    @produce.register(GlobalPooling2D)
    def _(layer):
        n_filt = layer.attributes["n_filt"]
        return tuple(np.asarray(x).reshape(n_filt) for x in pooled(layer))

    @produce.register(HHexPoolLineBuffer)
    def _(layer):
        k_in, i_in, f_in = (np.asarray(x) for x in bit_exact.get_input_kifs(layer)[0])
        kg, ig, fg = gathered(layer, (k_in, i_in, f_in))  # (N_out, K, C); outside taps count as 0
        a = layer.attributes
        shape = _grid_shape(a.get("n_frames", 1), a["out_height"], a["out_width"], a["n_chan"])
        return tuple(g.max(axis=1).astype(np.int16).reshape(shape) for g in (kg, ig, fg))

    def with_history(layer, arr):
        """(n_history + D_in, H, W, C): a frame of the history was an input frame of a packet
        before (or zero, which every type holds)."""
        a = layer.attributes
        d_in, history = a["n_depth_in"], a.get("n_history", 0)
        arr = np.asarray(arr).reshape(d_in, a["in_height"], a["in_width"], a["n_chan"])
        return arr[(np.arange(history + d_in) - history) % d_in]

    def depth_taps(layer, arr):
        """(depth_size, D_out, H, W, C): the frames each output frame is made of (0 outside)."""
        a = layer.attributes
        dk, ds, front = a["depth_size"], a["depth_stride"], a["pad_front"]
        d_out = a["n_depth_out"]
        arr = with_history(layer, arr)
        d_in = arr.shape[0]
        back = max(0, (d_out - 1) * ds + dk - front - d_in)
        padded = np.pad(arr, [(front, back), (0, 0), (0, 0), (0, 0)])
        span = (d_out - 1) * ds + 1
        return np.stack([padded[d : d + span : ds] for d in range(dk)])

    @produce.register(HHexDepthStack)
    def _(layer):
        kifs = bit_exact.get_input_kifs(layer)[0]
        return tuple(
            np.concatenate(list(depth_taps(layer, x)), axis=-1).astype(np.int16) for x in kifs
        )

    @produce.register(HHexDepthPool)
    def _(layer):
        kifs = bit_exact.get_input_kifs(layer)[0]
        return tuple(depth_taps(layer, x).max(axis=0).astype(np.int16) for x in kifs)

    @produce.register(HHexFrameHistory)
    def _(layer):
        kifs = bit_exact.get_input_kifs(layer)[0]
        return tuple(with_history(layer, x).astype(np.int16) for x in kifs)


_MIN_HLS4ML = (1, 3, 0)
_UNSUPPORTED_HLS4ML = (1, 5)  # the first version the export was not adapted to


def _hls4ml_version():
    """The version of hls4ml as numbers, ``(1, 4, 0)``, or None when it cannot be read."""
    parts = []
    for piece in str(getattr(hls4ml, "__version__", "")).split(".")[:3]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            return None
        parts.append(int(digits))
    return tuple(parts)


def _require_hls4ml_version():
    """The export needs hls4ml 1.3 or 1.4.

    Earlier versions do not register the Keras handlers of the hex layers by themselves (1.2: no
    metaclass), and the C simulations they give for these kernels were found to be all zeros. A
    later one can remove what the export goes through, as 1.4.0 did: each is to be validated first.
    """
    parts = _hls4ml_version()
    if parts is None:
        return  # a version string we cannot read: do not get in the way
    if parts < _MIN_HLS4ML:
        raise ImportError(
            "The hls4ml export of keras-hexagdly needs hls4ml >= "
            f"{'.'.join(map(str, _MIN_HLS4ML))} (found {hls4ml.__version__}): "
            "pip install -U 'hls4ml<1.5'"
        )
    if parts >= _UNSUPPORTED_HLS4ML:
        raise ImportError(
            "The hls4ml export of keras-hexagdly does not support hls4ml "
            f"{'.'.join(map(str, _UNSUPPORTED_HLS4ML))} and later yet "
            f"(found {hls4ml.__version__}): pip install 'hls4ml<1.5'"
        )


def _infer_conv_precision(opt, node, types_to_infer):
    """The types of a hex convolution left to ``auto``: its result gets the accumulator type.

    That is what hls4ml does for its own convolutions, whose accumulator and result share one type.
    The weights and the bias get the model default, as theirs do without a quantizer. Weights that
    are all 0 or 1 (the ring sums of a continual model) get one bit.
    """
    inferred = []
    to_precision = node.model.config.backend.convert_precision_string
    for name in ("mac_weights_t", "mac_bias_t"):  # first: the accumulator is sized from them
        if name in types_to_infer:
            opt._infer_default_type(node, name)
            if (
                name == "mac_weights_t"
                and np.isin(node.get_weights("mac_weights").data, (0, 1)).all()
            ):
                node.types[name].name = f"{node.name}_{name}"
                node.types[name].precision = to_precision("ap_ufixed<1,1>")
            inferred.append(name)
    wanted = [name for name in ("accum_t", "result_t") if name in types_to_infer]
    if not wanted:
        return inferred
    n_terms = node.get_attr("k") * node.get_attr("n_chan")
    try:
        precision = to_precision(_accum_type_str(node, n_terms))
    except Exception:
        precision = None
    if getattr(precision, "integer", None) is None:
        return inferred  # weights that are not fixed point: the model default, as before
    for name in wanted:
        chosen = copy.copy(precision)
        maximum = opt._get_maximum_precision(node)
        if name == "result_t" and maximum is not None:  # config["Model"]["Precision"]["maximum"]
            chosen.width = min(chosen.width, maximum.width)
            chosen.integer = min(chosen.integer, maximum.integer)
        node.types[name].name = f"{node.name}_{name}"
        node.types[name].precision = chosen
        inferred.append(name)
    return inferred


def _passes_a_hex_conv_on(node):
    """Whether the node is an activation that returns the values of a hex convolution, or zero."""
    if node.class_name != "Activation" or node.get_attr("activation") not in ("relu", "linear"):
        return False
    source = node.get_input_node()
    return source is not None and source.class_name == "HHexConvLineBuffer"


def _register_pipeline_style():
    """Let hls4ml see that a hex convolution computes its output pixels a few at a time.

    In ``io_parallel``, hls4ml picks the ``dataflow`` style when a model has a convolution with
    ``ParallelizationFactor`` below its number of output pixels (the default is 1), but it only
    looks at its own ``Conv1D`` / ``Conv2D``. A model whose convolutions are all hexagonal got the
    ``pipeline`` style, whose top-level PIPELINE unrolls every loop: the whole layer in parallel,
    3584 products instead of 56 for a 2 -> 4 channel layer on an 8x8 grid, whatever the factor.
    """
    try:
        from hls4ml.model.optimizer import get_optimizer

        opt = get_optimizer("vivado:set_pipeline_style")
        native, set_style = opt._maybe_set_dataflow_conv_layers, opt._set_pipeline_style
    except Exception:
        return
    if getattr(opt, "_hex_style_patched", False):
        return

    def _maybe_set_dataflow_conv_layers(model):
        if native(model):
            return True
        for node in model.get_layers():
            if node.class_name == "HHexConvLineBuffer":
                factor = _layer_option(node, "ParallelizationFactor", 1)
                if int(factor) < _n_output_pixels(node):
                    set_style(model, "dataflow")
                    return True
        return False

    opt._maybe_set_dataflow_conv_layers = _maybe_set_dataflow_conv_layers
    opt._hex_style_patched = True


def _register_result_precision():
    """Give the hex layers a result type that holds their output when it is left to ``auto``.

    hls4ml's ``infer_precision_types`` pass only knows its own layer classes: for any other it
    falls back to the model default precision, and the values beyond it wrapped silently.

    * A max pooling returns one of its inputs: it gets the type of its input, as hls4ml's own
      pooling layers do.
    * A convolution gets the type of its accumulator, as hls4ml's own do (see
      ``_infer_conv_precision``).
    * A ReLU right after a hex convolution (its ``activation="relu"`` is exported as a layer of its
      own) gets the type of the convolution. hls4ml leaves an activation at the model default,
      where the sums that the convolution now holds would wrap one layer later.

    Relies on private methods of that pass: if they are not there, nothing is changed.
    """
    try:
        from hls4ml.model.optimizer import get_optimizer

        opt = get_optimizer("infer_precision_types")
        infer, matching = opt._infer_precision, opt._infer_output_matching_precision
        opt._infer_default_type, opt._get_maximum_precision  # used by _infer_conv_precision
    except Exception:
        return
    if getattr(opt, "_hex_result_patched", False):
        return

    def _infer_precision(node, types_to_infer):
        if node.class_name == "HHexConvLineBuffer":
            return _infer_conv_precision(opt, node, types_to_infer)
        if types_to_infer == ["result_t"] and _passes_a_hex_conv_on(node):
            return matching(node, types_to_infer)
        # layers that only move or select input values: the result has the input type
        if node.class_name in (
            "HHexPoolLineBuffer",
            "HHexPoolLineBuffer3D",
            "HHexDepthStack",
            "HHexDepthPool",
            "HHexFrameHistory",
        ):
            if "result_t" in types_to_infer:
                matching(node, ["result_t"])
                return ["result_t"]
            return []
        return infer(node, types_to_infer)

    opt._infer_precision = _infer_precision
    opt._hex_result_patched = True


_KNOWN_BACKENDS = ("Vivado", "Vitis", "VivadoAccelerator", "VitisUnified")  # the last: hls4ml 1.4


def _register_quantizer_merge():
    """Merge the equal activation quantizers that read one tensor, before the bit-exact flow.

    In ``io_stream``, hls4ml 1.3 has no kernel for a quantizer: it must melt into the type of the
    layer before it, which hls4ml only does when that layer feeds nothing else. Two branches that
    each quantize their input (what the EBOPs need) therefore stop the conversion, with a message
    about heterogeneous quantization, even when the two quantizers are the same. Here the branches
    then read a single one, which melts as usual: same values, and the types hls4ml would give a
    model written with one shared quantizer. This holds for the quantizers of HGQ2's own layers as
    well as for those that ``freeze`` leaves in the model. Quantizers that differ are left alone,
    with a warning that says what stops the conversion. hls4ml 1.4 writes them as a copy of the
    tensor in another type: nothing to warn about, and equal ones still take one copy, not two.
    """
    try:
        from hls4ml.model.flow.flow import get_flow
        from hls4ml.model.optimizer import ModelOptimizerPass, register_pass
        from hls4ml.model.optimizer.passes.hgq_proxy_model import FixedPointQuantizer

        flow = get_flow("convert").optimizers
        position = flow.index("bit_exact")
    except (ImportError, AttributeError, ValueError):  # an hls4ml without the bit-exact flow
        return
    if "hex_merge_equal_quantizers" in flow:
        return
    needs_one_reader = (_hls4ml_version() or _MIN_HLS4ML) < (1, 4)

    def same(a, b):
        return (
            (a.SAT, a.RND) == (b.SAT, b.RND)
            and not a.overrides
            and not b.overrides
            and all(np.array_equal(x, y) for x, y in zip(a.mask_kbi, b.mask_kbi))
        )

    def readers_of(model, tensor):
        return [node for node in model.graph.values() if tensor in node.inputs]

    def merge(model):
        for tensor in [output for node in model.graph.values() for output in node.outputs]:
            kept = []
            for node in readers_of(model, tensor):
                if not isinstance(node, FixedPointQuantizer):
                    continue
                output = node.outputs[0]
                twin = next((other for other in kept if same(node, other)), None)
                if twin is None or output in model.outputs:
                    kept.append(node)
                    continue
                for reader in readers_of(model, output):
                    reader.inputs = [twin.outputs[0] if t == output else t for t in reader.inputs]
                model.remove_node(node)
            readers = readers_of(model, tensor)
            stops = needs_one_reader and model.config.get_config_value("IOType") == "io_stream"
            if kept and len(readers) > 1 and stops:
                warnings.warn(
                    f"{len(readers)} layers read the tensor {tensor!r}, and the quantizers among "
                    f"them ({', '.join(node.name for node in kept)}) cannot be merged into one. "
                    "hls4ml 1.3 has no io_stream kernel for them: expect it to stop with "
                    "'Heterogenous quantization for activations...'. Use hls4ml 1.4, or give every "
                    "branch the same input quantizer, with bit widths that are not trained apart "
                    "(trainable=False).",
                    stacklevel=2,
                )
        return True  # done: hls4ml does not run it again on this model

    name = "hex_merge_equal_quantizers"
    register_pass(name, ModelOptimizerPass(name, merge))
    flow.insert(position, name)


_MAX_AP_INT_BITS = 1024  # AP_INT_MAX_W of Vitis HLS, the widest ap_uint


def _register_history_fusion():
    """One node for the depth stage and the convolution of a continual ``Conv3d``.

    When every output pixel is computed at once, in one cycle, ``nnet_hex_conv_history.h`` keeps
    the frames of a pixel in one word instead of a variable per value: the time and the memory that
    Vitis HLS needs grow with the square of the number of variables. The types are settled by then,
    and the values the same. Left as two kernels: a convolution that takes several cycles, a depth
    stage whose values are read elsewhere or were given another type than its input, and a pixel
    whose frames do not fit in the widest ``ap_uint``.
    """
    try:
        from hls4ml.model.flow.flow import get_flow
        from hls4ml.model.optimizer import ModelOptimizerPass, register_pass

        flow = get_flow("vivado:optimize").optimizers  # Vitis and VivadoAccelerator run it too
        position = flow.index("infer_precision_types") + 1
    except (ImportError, AttributeError, ValueError, KeyError):
        return  # the two kernels do the same
    name = "hex_fuse_history"
    if name in flow:
        return

    def fuse(model):
        if model.config.get_config_value("IOType") != "io_parallel":
            return True
        for depth in list(model.graph.values()):
            if not isinstance(depth, HHexDepthStack) or not depth.attributes["n_history"]:
                continue
            tensor = depth.outputs[0]
            readers = [node for node in model.graph.values() if tensor in node.inputs]
            if len(readers) != 1 or tensor in model.outputs or depth.attributes["pad_front"]:
                continue
            [conv] = readers
            before = depth.get_input_variable().type.precision
            frames = depth.attributes["n_history"] + depth.attributes["n_depth_in"]
            if (
                not isinstance(conv, HHexConvLineBuffer)
                or before != depth.get_output_variable().type.precision
                or frames * depth.attributes["n_chan"] * before.width > _MAX_AP_INT_BITS
                or model.config.get_reuse_factor(conv) != 1
                or _choose_parallelization(conv, _n_output_pixels(conv)) != _n_output_pixels(conv)
            ):
                continue
            for key in ("n_history", "n_depth_in", "depth_size", "depth_stride"):
                conv.set_attr(key, depth.attributes[key])
            conv.inputs = [depth.inputs[0]]
            del model.output_vars[tensor]
            del model.graph[depth.name]
        return True  # done: hls4ml does not run it again on this model

    register_pass(name, ModelOptimizerPass(name, fuse))
    flow.insert(position, name)


def _require_registered_backend(node):
    """Stop the conversion for a backend that does not know the hex layers.

    hls4ml skips a layer without a function template: the layer was missing from the firmware,
    which compiled, and its output was whatever the memory held.
    """
    name = getattr(getattr(node.model.config, "backend", None), "name", None)
    if name is not None and name not in _registered_backends:
        raise ValueError(
            f"{node.name}: the hexagonal layers are not registered with the hls4ml backend "
            f"{name!r}. They can be exported with Vitis, Vivado and VivadoAccelerator (call "
            "register_hex_gather_layers() before the conversion)."
        )


def register_hex_gather_layers(backend_name=None):
    """Register the line-buffer hex layers with hls4ml.

    Call once before ``hls4ml.converters.convert_from_keras_model`` when the
    model went through ``patch_model_for_hls(..., strategy='linebuffer')`` (the
    default).  Idempotent — safe to call multiple times.

    ``backend_name``: ``"Vivado"``, ``"Vitis"``, ``"VivadoAccelerator"`` or nothing all do the same
    thing, and cover the three backends. The templates go to ``"Vivado"``, whose flow the two others
    run, and the kernel sources to each, since a backend only copies its own (without them, the
    conversion fails at compile time on a missing ``nnet_hex_conv_linebuffer.h``). The function
    calls go to ``"Vitis"`` as well: ``MultiModelGraph`` renames the input of each sub-graph, then
    applies the Vitis templates only. Another name must be that of a backend derived from hls4ml's
    ``VivadoBackend``, and gets the templates and the sources itself; the kernels do not compile
    with the others (Quartus, oneAPI, Catapult, Libero), which are refused.
    """
    global _registered
    if not _registered:
        _require_hls4ml_version()

        # Register hls4ml IR layer types
        for layer_class in _LAYER_CLASSES:
            hls4ml.model.layers.register_layer(layer_class.__name__, layer_class)

        _register_bit_exact_kif()
        _register_result_precision()
        _register_pipeline_style()
        _register_quantizer_merge()
        _register_history_fusion()
        _register_loadable()
        _registered = True

    known = {name.lower(): name for name in _KNOWN_BACKENDS}
    if backend_name is None or str(backend_name).lower() in known:
        template_name, source_names, strict = "Vivado", _KNOWN_BACKENDS, False
    else:
        template_name, source_names, strict = backend_name, (backend_name,), True

    for name in dict.fromkeys((template_name, *source_names)):
        if name in _registered_backends:
            continue
        try:
            backend = hls4ml.backends.get_backend(name)
        except Exception:
            if strict:
                raise
            continue  # only the backends this hls4ml has
        if not isinstance(backend, hls4ml.backends.VivadoBackend):
            raise ValueError(
                f"The hexagonal layers cannot be exported with the hls4ml backend {name!r}: their "
                "kernels are written for Vivado HLS and Vitis HLS. Use backend='Vitis', "
                "'VitisUnified', 'Vivado' or 'VivadoAccelerator'."
            )
        _register_sources(backend)
        _declare_layers(backend)
        if name == template_name:
            _register_templates(backend, _CONFIG_TEMPLATES + _FUNCTION_TEMPLATES)
        elif name == "Vitis":
            _register_templates(backend, _FUNCTION_TEMPLATES)
        _registered_backends.add(backend.name)


_LAYER_CLASSES = (
    HHexConvLineBuffer,
    HHexConvLineBuffer3D,
    HHexPoolLineBuffer,
    HHexPoolLineBuffer3D,
    HHexDepthStack,
    HHexDepthPool,
    HHexFrameHistory,
)
_CONFIG_TEMPLATES = (
    HexConvLineBufferConfigTemplate,
    HexConvLineBuffer3DConfigTemplate,
    HexPoolLineBufferConfigTemplate,
    HexPoolLineBuffer3DConfigTemplate,
    HexDepthStackConfigTemplate,
    HexDepthPoolConfigTemplate,
    FrameHistoryConfigTemplate,
)
_FUNCTION_TEMPLATES = (
    HexConvLineBufferFunctionTemplate,
    HexConvLineBuffer3DFunctionTemplate,
    HexPoolLineBufferFunctionTemplate,
    HexPoolLineBuffer3DFunctionTemplate,
    HexDepthStackFunctionTemplate,
    HexDepthPoolFunctionTemplate,
    FrameHistoryFunctionTemplate,
)


def _declare_layers(backend):
    """hls4ml 1.4 stops at a layer that is not in the list of what the backend supports."""
    if hasattr(backend, "register_feature"):
        for layer_class in _LAYER_CLASSES:
            backend.register_feature(layer_class)


def _register_templates(backend, templates):
    if hasattr(backend, "register_feature"):  # hls4ml 1.4, where register_template is deprecated
        for template in templates:
            backend.register_feature(template().layer_class[0], templates=[template])
        return
    for template in templates:
        backend.register_template(template)


def _register_sources(backend):
    """Register the kernel sources of the hex layers with a backend, which copies them."""
    here = Path(__file__).parent
    for fname in (
        "nnet_hex_conv_linebuffer.h",
        "nnet_hex_conv_linebuffer_stream.h",
        "nnet_hex_conv_linebuffer_3d.h",
        "nnet_hex_conv_linebuffer_3d_stream.h",
        "nnet_hex_pool_linebuffer.h",
        "nnet_hex_pool_linebuffer_stream.h",
        "nnet_hex_pool_linebuffer_3d.h",
        "nnet_hex_pool_linebuffer_3d_stream.h",
        "nnet_hex_depth.h",
        "nnet_hex_depth_stream.h",
        "nnet_hex_conv_history.h",
    ):
        p = here / fname
        if p.exists():
            backend.register_source(p)
