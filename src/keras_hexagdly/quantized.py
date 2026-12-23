"""Quantization-aware training (QAT) of the hexagonal layers, with HGQ2 quantizers.

Optional: needs ``hgq2`` (``pip install keras-hexagdly[qat]``). ``import keras_hexagdly`` imports
this module when hgq2 is installed (so that saved models load), and works without it.

Convolutions with an input quantizer also count EBOPs (HGQ2's cost measure, see ``_compute_ebops``)
and add ``beta * EBOPs`` to the loss while training, so HGQ2's FreeEBOPs / BetaPID callbacks work.
``parallelization_factor=1`` counts them for one output position, the hardware of the ``io_stream``
export; the default (-1) counts every position, as HGQ2 does.

Every quantized layer is the hexagonal layer it is named after, plus HGQ2 quantizers that you switch
on one by one with a ``QuantizerConfig``:

``kq_conf``  the kernel, one quantizer per sub-kernel (default: HGQ2's ``"weight"`` config)
``bq_conf``  the bias (default: off)
``iq_conf``  the input of the layer (default: off)
``oq_conf``  the output of the layer, after its activation (default: off)

====================== ========================= ============================================
quantized layer        hexagonal layer           notes
====================== ========================= ============================================
``QConv2d``            ``Conv2d``
``QConv3d``            ``Conv3d``
``QConv2d_CustomKernel`` ``Conv2d_CustomKernel`` kernels trained only with ``trainable=True``
``QConv3d_CustomKernel`` ``Conv3d_CustomKernel`` same
``QMaxPool2d``         ``MaxPool2d``             no weights: only ``iq_conf`` / ``oq_conf``
``QMaxPool3d``         ``MaxPool3d``             same
``QAvgPool2d``         ``AvgPool2d``             same; no hls4ml export
====================== ========================= ============================================

The config decides what is learned: fixed bit widths, or bit widths trained with a regulariser that
pushes them down (a weight that reaches 0 bit is removed)::

    from hgq.quantizer import QuantizerConfig
    from hgq.regularizers import MonoL1

    conf = QuantizerConfig("kbi", "weight", k0=1, b0=8, i0=2, br=MonoL1(1e-5))
    x = keras_hexagdly.QConv2d(16, kernel_size=1, kq_conf=conf)(x)

    model.fit(...)
    frozen, types = keras_hexagdly.freeze(model)   # plain layers + the ap_fixed types to use

``kq_conf=PowerOfTwo()`` trains weights that are 0 or a power of two instead: a shift in the FPGA,
no multiplier.

For an export to hls4ml (``io_stream``) the activation quantizers must be per layer, not per element
(hls4ml only handles per-element masks in ``io_parallel``): give them ``homogeneous_axis`` over
every axis, e.g. ``QuantizerConfig("kif", "datalane", homogeneous_axis=(0, 1, 2, 3),
overflow_mode="SAT")``. A per-element quantizer fixes the spatial shape of the layer at build time.

Mixed precision: the quantized kernels are cast to the compute dtype, which is enough on the torch
and jax backends; on TensorFlow HGQ2's own quantizers do not support ``mixed_float16``.
"""

import math
import re
import warnings

import keras
import numpy as np

from .layers import (
    AvgPool2d,
    Conv2d,
    Conv2d_CustomKernel,
    Conv3d,
    Conv3d_CustomKernel,
    MaxPool2d,
    MaxPool3d,
    _copy_layer,
    _require_static_spatial,
    _stacklevel_outside_package,
)

try:
    from hgq.config.layer import global_config
    from hgq.layers.core.base import QLayerBase
    from hgq.quantizer import Quantizer, QuantizerConfig
    from hgq.quantizer.internal.base import TrainableQuantizerBase
except ImportError as exc:  # pragma: no cover - exercised through the package __getattr__
    import importlib.util

    if importlib.util.find_spec("hgq") is not None:
        raise ImportError(f"hgq2 is installed but cannot be imported ({exc})") from exc
    raise ImportError(
        "keras_hexagdly quantized layers need the optional dependency hgq2 (Python >= 3.10): "
        "pip install 'keras-hexagdly[qat]'"
    ) from exc

__all__ = [
    "PowerOfTwo",
    "QAvgPool2d",
    "QConv2d",
    "QConv2d_CustomKernel",
    "QConv3d",
    "QConv3d_CustomKernel",
    "QMaxPool2d",
    "QMaxPool3d",
    "freeze",
]

_QUANTIZER_ARGS = ("kq_conf", "bq_conf", "iq_conf", "oq_conf")
_EBOPS_ARGS = ("enable_ebops", "beta0", "ebops_factor", "parallelization_factor")
_ADDER_EBOPS = 0.65  # what one bit of an addition costs, as in HGQ2's QSum
_PRUNED = "ap_fixed<2,1>"  # what is left to represent when every value was pruned away
# HGQ2 mode names that exist as AP_<name> in ap_types. The stochastic roundings (S_RND, S_RND_CONV)
# are for training only and have no hardware equivalent.
_ROUNDING = ("TRN", "TRN_ZERO", "RND", "RND_ZERO", "RND_INF", "RND_MIN_INF", "RND_CONV")
_OVERFLOW = ("WRAP", "SAT", "SAT_SYM")


def _to_numpy(x):
    """Tensor or variable of any backend (also on a GPU) -> numpy."""
    return keras.ops.convert_to_numpy(x)


def _parse_type(type_string):
    """``(width, integer bits, signed)`` of an ``ap_fixed<W,I...>`` / ``ap_ufixed<W,I...>`` string.

    The integer bits can be negative or larger than the width (``ap_fixed<4,-2>`` is a valid type),
    so the sign of the number is part of it."""
    width, integer = (int(v) for v in re.findall(r"-?\d+", type_string)[:2])
    return width, integer, not type_string.startswith("ap_ufixed")


def _exact_fixed_type(arrays):
    """The smallest signed ``ap_fixed<W,I>`` that holds every value of ``arrays`` exactly.

    Weights and biases are constants, so their type is read off their values (no assumption on how
    the quantizer produced them). Returns ``None`` when they are all zero."""
    values = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrays])
    values = values[values != 0]
    if values.size == 0:
        return None
    if not np.all(np.isfinite(values)):
        raise ValueError(
            "the weights contain NaN or infinite values: no fixed-point type holds them."
        )
    scaled = lambda f: values * 2.0**f  # noqa: E731 - exact: a power of two
    fractional = -128
    while not np.all(scaled(fractional) == np.round(scaled(fractional))):
        fractional += 1
    low, high = float(values.min()), float(values.max())
    integer = -128
    while not (-(2.0 ** (integer - 1)) <= low and high <= 2.0 ** (integer - 1) - 2.0**-fractional):
        integer += 1
    return f"ap_fixed<{integer + fractional},{integer}>"


def _activation_type(quantizer):
    """The ``ap_fixed`` / ``ap_ufixed`` type of what an activation quantizer can output.

    An element is alive when ``k + i + f > 0``, which is the mask HGQ2 itself applies at inference
    (a dead element outputs 0). The type carries the rounding and overflow modes
    (``ap_fixed<W,I,AP_RND,AP_SAT>``), and is an ``ap_ufixed`` when the quantizer is unsigned
    everywhere (the output of a ReLU). ``None`` when every element is dead.
    """
    inner = quantizer.quantizer
    if not hasattr(inner, "kif"):
        raise ValueError(
            f"A type can only be deduced from a fixed-point quantizer (kbi or kif), "
            f"not {type(inner).__name__}."
        )
    if (
        getattr(quantizer, "scaler", None) is not None
        or getattr(quantizer, "affine", None) is not None
    ):
        raise ValueError(
            "This quantizer has a scaler or an affine transform, which moves its output off the "
            "grid its bit widths describe: no ap_fixed type can be deduced from it."
        )
    k, i, f = (np.round(_to_numpy(v)) for v in inner.kif)
    shape = np.broadcast_shapes(k.shape, i.shape, f.shape)
    k, i, f = (np.broadcast_to(v, shape) for v in (k, i, f))
    alive = (k + i + f) > 0
    if not alive.any():
        return None
    rounding, overflow = inner.round_mode, inner.overflow_mode
    if rounding not in _ROUNDING or overflow not in _OVERFLOW:
        raise ValueError(
            f"The rounding mode {rounding!r} / overflow mode {overflow!r} of this quantizer has no "
            f"ap_fixed equivalent (supported: {', '.join(_ROUNDING)} / {', '.join(_OVERFLOW)}); "
            "the stochastic roundings S_RND and S_RND_CONV are for training only."
        )
    signed = bool((k[alive] > 0).any())
    integer = int(i[alive].max()) + (1 if signed else 0)
    fractional = int(f[alive].max())
    kind = "ap_fixed" if signed else "ap_ufixed"
    return f"{kind}<{integer + fractional},{integer},AP_{rounding},AP_{overflow}>"


class _PowerOfTwoQuantizer(TrainableQuantizerBase):
    """What a ``PowerOfTwo`` config builds inside the ``Quantizer`` of HGQ2. It has no variable."""

    def __init__(self, largest, smallest, **kwargs):
        super().__init__(**kwargs)
        powers = 2.0 ** np.arange(smallest, largest + 1)
        below = np.concatenate([[0.0], powers[:-1]])
        self._thresholds, self._steps = (powers + below) / 2, powers - below

    def call(self, inputs, training=None):
        ops = keras.ops
        # Each threshold passed adds the step to the next power. The sums are the powers themselves,
        # exactly, which log2 and exp2 do not give on every backend.
        size = ops.expand_dims(ops.abs(inputs), -1)
        dtype = keras.backend.standardize_dtype(size.dtype)
        passed = ops.cast(size >= ops.convert_to_tensor(self._thresholds, dtype), dtype)
        value = ops.sum(passed * ops.convert_to_tensor(self._steps, dtype), axis=-1)
        value = ops.stop_gradient(ops.where(inputs < 0, -value, value))
        return value + (inputs - ops.stop_gradient(inputs))  # adds 0, and the gradient of inputs

    def bits_of(self, values):
        """What each value costs in the EBOPs: 1 bit (a shift, then an addition as wide as the
        input), and 0 when it is rounded to 0."""
        return keras.ops.cast(keras.ops.abs(values) >= float(self._thresholds[0]), "float32")

    @property
    def bits(self):
        return keras.ops.convert_to_tensor(1.0, "float32")

    @property
    def fbits(self):
        return self.bits

    @property
    def max(self):
        return keras.ops.convert_to_tensor(float(self._steps.sum()), "float32")

    @property
    def min(self):
        return -self.max

    @property
    def epsilon(self):
        return keras.ops.convert_to_tensor(float(self._steps[0]), "float32")

    def __repr__(self):
        return f"{type(self).__name__}(max={self._steps.sum()}, min={self._steps[0]})"


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class PowerOfTwo(QuantizerConfig):
    """The ``kq_conf`` of weights that are 0 or a power of two: ``0, +-2**smallest, ...,
    +-2**largest``.

    A product by such a weight is a shift: Vitis HLS builds it without a DSP nor a multiplier in
    LUTs (with ``Strategy="Latency"``). ``largest`` and ``smallest`` are the exponents, not the
    values::

        QConv3d(4, (5, 1), kq_conf=PowerOfTwo(largest=-1, smallest=-7))   # 0, +-1/128 ... +-1/2

    The layer keeps a float weight and computes with the nearest value of the list (0 below half of
    the smallest one, ``2**largest`` above the largest one); the gradient goes to the float weight
    as if it had not been rounded. There is no bit width to learn. In the EBOPs a weight counts for
    one bit, and for none when it is 0.

    The steps between two powers are wide: train the plain float layer first, copy its weights, and
    compare the epochs that follow with the result of the rounding alone (see the guide). It is for
    weights (``kq_conf``, ``bq_conf``), not for the input or the output of a layer.
    """

    def __init__(self, largest=0, smallest=-7):
        for name, value in (("largest", largest), ("smallest", smallest)):
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(
                    f"{name} is the exponent of a power of two, hence an integer (-1 for 0.5), got "
                    f"{value!r}."
                )
        if smallest > largest:
            raise ValueError(
                f"smallest ({smallest}) must not be above largest ({largest}): the weights go from "
                "2**smallest to 2**largest."
            )
        # not the __init__ of QuantizerConfig, which only takes the quantizer types of HGQ2
        self.q_type, self.place = "power_of_two", "weight"
        self.scaler = self.affine = self.qnoise_factor = None
        self.config = {"largest": int(largest), "smallest": int(smallest)}

    def get_config(self):
        return dict(self.config)

    @classmethod
    def from_config(cls, config):
        return cls(**config)

    def get_quantizer(self):
        return _PowerOfTwoQuantizer(**self.config)


def _bits_of(quantizer, variable):
    """The bit width that ``quantizer`` gives to each value of ``variable``."""
    if isinstance(quantizer.quantizer, _PowerOfTwoQuantizer):
        return quantizer.quantizer.bits_of(variable)
    return quantizer.bits_(keras.ops.shape(variable))


class _Quantized:
    """What the quantized layers share. Goes before the hexagonal layer in the bases.

    ``_plain_class`` is the layer ``freeze`` turns it back into; ``_has_weights`` is False for
    pooling.
    """

    #: read by ``patch_model_for_hls`` to refuse a model that was not frozen
    _hexagdly_qat = True
    _plain_class = None
    _has_weights = True

    def __init__(
        self,
        *args,
        kq_conf=None,
        bq_conf=None,
        iq_conf=None,
        oq_conf=None,
        enable_ebops=None,
        beta0=None,
        ebops_factor=1.0,
        parallelization_factor=-1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        for label, conf in (
            ("kq_conf", kq_conf),
            ("bq_conf", bq_conf),
            ("iq_conf", iq_conf),
            ("oq_conf", oq_conf),
        ):
            if conf is not None and not isinstance(conf, QuantizerConfig):
                raise TypeError(
                    f"{label} must be an HGQ2 QuantizerConfig (or None), got {type(conf).__name__}."
                )
            if isinstance(conf, PowerOfTwo) and label in ("iq_conf", "oq_conf"):
                raise ValueError(
                    f"PowerOfTwo is for weights (kq_conf, bq_conf), not for {label}: the values of "
                    "a layer need a fixed-point type, QuantizerConfig('kif', 'datalane', ...)."
                )
        if keras.backend.backend() == "tensorflow" and self.compute_dtype != "float32":
            raise ValueError(
                f"HGQ2 quantizers only compute in float32 on the TensorFlow backend, not in "
                f"{self.compute_dtype}: use the torch or JAX backend for half precision "
                "(mixed_float16 / mixed_bfloat16), or float32."
            )
        if beta0 is not None and float(beta0) < 0:
            raise ValueError(f"beta0 must be >= 0, got {beta0}.")
        if not self._has_weights and (kq_conf is not None or bq_conf is not None):
            raise ValueError(
                f"{type(self).__name__} has no weights: only iq_conf and oq_conf apply to it."
            )
        if bq_conf is not None and not getattr(self, "use_bias", False):
            raise ValueError(
                "bq_conf needs a bias: build the layer with use_bias=True (for the custom-kernel "
                "layers, give a bias array)."
            )
        default = QuantizerConfig("default", "weight")
        self.kq_conf = (default if kq_conf is None else kq_conf) if self._has_weights else None
        self.bq_conf, self.iq_conf, self.oq_conf = bq_conf, iq_conf, oq_conf
        # the quantizers themselves exist once the layer is built
        self._kqs, self._bq, self._iq, self._oq = [], None, None, None
        # EBOPs (HGQ2's cost measure, read by its FreeEBOPs / BetaPID callbacks): need the bit
        # widths of the input, hence an input quantizer
        if enable_ebops is None:
            enable_ebops = global_config["enable_ebops"] and self._has_weights
            if enable_ebops and iq_conf is None:
                warnings.warn(
                    f"{type(self).__name__} {self.name!r} has no input quantizer (iq_conf): its "
                    "EBOPs are not counted, neither in the total of FreeEBOPs / BetaPID nor in the "
                    "loss. The quantizer of the layer before does not replace it. Give it an "
                    "iq_conf, or enable_ebops=False if this is what you want.",
                    stacklevel=_stacklevel_outside_package(),
                )
                enable_ebops = False
        elif enable_ebops and not (self._has_weights and iq_conf is not None):
            raise ValueError(
                "enable_ebops needs a layer with weights and an input quantizer (iq_conf): the "
                "EBOPs are the bit widths of the weights times those of the input."
            )
        self.enable_ebops = bool(enable_ebops)
        self._beta0 = float(global_config["beta0"] if beta0 is None else beta0)
        self.ebops_factor = float(ebops_factor)
        if isinstance(parallelization_factor, bool) or int(parallelization_factor) != (
            parallelization_factor
        ):
            raise ValueError(
                "parallelization_factor must be an integer (-1: every output position), got "
                f"{parallelization_factor!r}."
            )
        self.parallelization_factor = int(parallelization_factor)
        # _beta and _ebops only exist in a built layer that counts them: HGQ2's BetaPID reads
        # ``_beta`` of every layer that has the attribute, whatever it holds
        # "bits" / "taps" while the bit widths, not the values, go through the layer
        self._ebops_pass = False

    # -- the tensors that are quantized ---------------------------------------------------------
    def _kernel_sources(self):
        """The trainable kernel variables, in the order of their quantizers."""
        if not self._has_weights:
            return []
        return [self.ring_weights] if self.share_neighbors else list(self._base_kernels)

    def _ring_axis(self):
        return 0

    def _quantize(self, quantizer, variable):
        """The quantized variable, in the compute dtype of the layer (mixed precision). During the
        EBOPs pass, the bit widths of the quantizer for that variable."""
        if self._ebops_pass:  # float32: a half precision sum of bits overflows at 65504
            return keras.ops.cast(_bits_of(quantizer, variable), "float32")
        value = keras.ops.cast(quantizer(variable), self.compute_dtype)
        if keras.backend.backend() == "torch":
            # A quantizer that changes nothing ("dummy") returns the parameter itself. Torch would
            # register it under the name of the kernel, then refuse the plain tensors of the EBOPs
            # pass in its place: a view is not a parameter.
            value = value.view_as(value)
        return value

    def _materialize_kernels(self):
        """Same as the hexagonal layer's, but the kernels (and the bias) are the quantized ones."""
        if self._ebops_pass == "taps":  # one output per shared weight: the sum of its cells
            groups = self._kernel_sources()[0].shape[:-2]
            count = int(np.prod(groups))
            select = keras.ops.reshape(keras.ops.eye(count, dtype="float32"), (*groups, 1, count))
            for i in range(self.hexbase_size + 1):
                kernel = keras.ops.take(select, self._ring_idx[i], axis=self._ring_axis())
                setattr(self, "kernel" + str(i), kernel)
        elif self.share_neighbors:
            ring = self._quantize(self._kqs[0], self.ring_weights)
            for i in range(self.hexbase_size + 1):
                kernel = keras.ops.take(ring, self._ring_idx[i], axis=self._ring_axis())
                setattr(self, "kernel" + str(i), kernel)
        else:
            for i in range(self.hexbase_size + 1):
                setattr(
                    self, "kernel" + str(i), self._quantize(self._kqs[i], self._base_kernels[i])
                )
        if self._ebops_pass:
            self.kwargs = {"bias": None}  # the bias is counted apart
        elif self._bq is not None:
            self.kwargs = {"bias": self._quantize(self._bq, self.bias_tensor)}

    # -- build / call -----------------------------------------------------------------------------
    def build(self, input_shape):
        if self.iq_conf is not None or self.oq_conf is not None:
            _require_static_spatial(input_shape, self.dimensions)  # the pools do not check
        super().build(input_shape)
        sources = self._kernel_sources()
        self._kqs = [
            Quantizer(self.kq_conf, name=f"{self.name}_kq{i}") for i in range(len(sources))
        ]
        for quantizer, source in zip(self._kqs, sources):
            quantizer.build(keras.ops.shape(source))
        self._bq = None
        if self.bq_conf is not None:
            self._bq = Quantizer(self.bq_conf, name=f"{self.name}_bq")
            self._bq.build(keras.ops.shape(self.bias_tensor))
        self._iq = None
        if self.iq_conf is not None:
            self._iq = Quantizer(self.iq_conf, name=f"{self.name}_iq")
            self._iq.build(tuple(input_shape))
        self._oq = None
        if self.oq_conf is not None:
            self._oq = Quantizer(self.oq_conf, name=f"{self.name}_oq")
            self._oq.build(self._output_shape(input_shape))
        if self.enable_ebops:
            self._beta = self.add_weight(
                name="beta",
                shape=(),
                initializer=keras.initializers.Constant(self._beta0),
                trainable=False,
            )
            self._ebops = self.add_weight(
                name="ebops",
                shape=(),
                initializer=keras.initializers.Constant(0.0),
                trainable=False,
                dtype="uint32",
            )

    def _output_shape(self, input_shape):
        """The shape of the layer output (batch left open), found by running a one-sample probe."""
        self._materialize_kernels()
        probe = keras.ops.zeros((1,) + tuple(input_shape[1:]), dtype=self.compute_dtype)
        out = super().call(probe)
        return (None,) + tuple(out.shape[1:])

    def call(self, input, training=None):
        shape = input.shape
        # HGQ2 quantizers return float32: back to the compute dtype (mixed precision)
        if self._iq is not None:
            input = keras.ops.cast(self._iq(input), self.compute_dtype)
        out = super().call(input)
        if self._oq is not None:
            out = keras.ops.cast(self._oq(out), self.compute_dtype)
        if (training or training == "tracing") and self.enable_ebops:
            ebops = self._compute_ebops(shape) * self.ebops_factor
            # the variable is a uint32: a larger count saturates instead of wrapping around
            clipped = keras.ops.minimum(keras.ops.cast(ebops, "float32"), 4294967040.0)
            self._ebops.assign(keras.ops.cast(clipped, self._ebops.dtype))
            self.add_loss(ebops * self.beta)  # what HGQ2's own layers do: beta * EBOPs
        return out

    def _compute_ebops(self, shape):
        """The EBOPs of the layer for one sample: the bit widths of the input, convolved with those
        of the kernels the way the values are (so a pruned weight, at 0 bit, costs nothing and the
        zero padding of the border does not count), plus the bits of the bias for each output.
        With ``share_neighbors``, see ``_shared_ebops``.

        That is a layer that computes all its output positions at once. ``parallelization_factor``
        is, as in HGQ2, how many of them the hardware computes at once: the EBOPs are those of that
        many average positions. 1 is the exported io_stream kernel, one multiplier bank that every
        position goes through."""
        shape = (1,) + tuple(shape[1:])
        bits = keras.ops.cast(self._iq.bits_(shape), "float32")
        if self.share_neighbors:
            ebops, positions = self._shared_ebops(bits)
        else:
            out = self._run_ebops_pass(bits, "bits")
            ebops, positions = keras.ops.sum(out), int(np.prod(out.shape[1:-1]))
        if self._bq is not None:
            bias_bits = _bits_of(self._bq, self.bias_tensor)
            ebops = ebops + keras.ops.mean(keras.ops.cast(bias_bits, ebops.dtype)) * float(
                positions * np.prod(self.bias_tensor.shape)
            )
        if self.parallelization_factor > 0:
            ebops = ebops * (min(self.parallelization_factor, positions) / positions)
        return ebops

    def _run_ebops_pass(self, bits, kind):
        """``bits`` through the convolution of the layer alone, without bias nor activation, with
        the kernels of that pass (see ``_materialize_kernels``)."""
        activation, kwargs = getattr(self, "activation", None), self.kwargs
        if activation is not None:  # the custom-kernel layers have none
            self.activation = keras.activations.linear
        self._ebops_pass = kind
        try:
            self._materialize_kernels()  # the bit widths, for the layers whose call does not
            return super().call(bits)
        finally:
            if activation is not None:
                self.activation = activation
            self.kwargs, self._ebops_pass = kwargs, False

    def _shared_ebops(self, bits):
        """``(EBOPs without the bias, output positions)`` of a layer whose neighbours share weights.

        The exported kernel first adds the inputs that share a weight, then multiplies their sum
        once. So, per output position, input channel and shared weight:

        * one multiplication per filter, by a sum of ``log2(1 + sum(2**b - 1))`` bits: what holds
          the sum of unsigned values of ``b`` bits (``b + log2(n)`` or so for ``n`` equal ones);
        * the additions of that sum, once for all the filters, at the cost of HGQ2's ``QSum`` when
          the inputs have equal bit widths (it takes the narrowest one off the total, this the
          mean: a little less when they differ).
        """
        ops = keras.ops
        source = self._kernel_sources()[0]
        channels, groups = int(source.shape[-2]), int(np.prod(source.shape[:-2]))
        # each channel apart, as a batch of one-channel images: (channels, *grid, 1)
        x = ops.expand_dims(ops.moveaxis(bits[0], -1, 0), -1)
        stacked = ops.concatenate([ops.power(2.0, x) - 1.0, x, ops.cast(x > 0, x.dtype)], axis=0)
        out = self._run_ebops_pass(stacked, "taps")
        positions = int(np.prod(out.shape[1:-1]))
        levels, total, count = ops.unstack(
            ops.reshape(out, (3, channels, positions, groups)), 3, axis=0
        )
        sum_bits = ops.sum(ops.log2(1.0 + levels), axis=1)  # (channels, groups)
        adders = ops.sum(total * (1.0 - 1.0 / ops.maximum(count, 1.0)), axis=1)
        weight_bits = ops.cast(_bits_of(self._kqs[0], source), x.dtype)
        weight_bits = ops.sum(ops.reshape(weight_bits, (groups, channels, -1)), axis=-1)
        weight_bits = ops.transpose(weight_bits)
        added = ops.cast(weight_bits > 0, x.dtype)  # a sum that no weight reads is not built
        return ops.sum(sum_bits * weight_bits) + _ADDER_EBOPS * ops.sum(adders * added), positions

    @property
    def ebops(self):
        """EBOPs of the last training step (0 until one ran), as HGQ2's layers report it."""
        if getattr(self, "_ebops", None) is None:
            return keras.ops.cast(0, "uint32")
        return keras.ops.cast(self._ebops, self._ebops.dtype)

    @property
    def beta(self):
        """The weight of the EBOPs in the loss (set by HGQ2's BetaScheduler / BetaPID)."""
        if getattr(self, "_beta", None) is None:
            return keras.ops.cast(0, "float32")
        return keras.ops.cast(self._beta, self._beta.dtype)

    # -- the numbers a deployment needs ---------------------------------------------------
    def _require_built(self, what):
        if not self.built:
            raise ValueError(f"{what}() needs a built layer: call it on a tensor first.")

    def _as_in_a_call(self, variable):
        """What a quantizer reads of a variable during a call, where Keras casts the float32
        variables of a mixed precision layer to its compute dtype first: the weights are quantized
        after that rounding, here as well."""
        return keras.ops.cast(variable, self.compute_dtype)

    def quantized_weights(self):
        """The quantized kernel values, as numpy arrays: one per sub-kernel (or the ring
        weights)."""
        self._require_built("quantized_weights")
        return [
            _to_numpy(quantizer(self._as_in_a_call(source)))
            for quantizer, source in zip(self._kqs, self._kernel_sources())
        ]

    def quantized_bias(self):
        """The quantized bias as a numpy array (the float bias when ``bq_conf`` is not set)."""
        self._require_built("quantized_bias")
        if not self._has_weights or not self.use_bias:
            return None
        bias = self.bias_tensor
        return _to_numpy(self._bq(self._as_in_a_call(bias)) if self._bq is not None else bias)

    def weight_type(self):
        """The ``ap_fixed<W,I>`` type that holds every quantized kernel weight exactly (for hls4ml).

        It is read off the values: the smallest signed type that represents all of them (``I``
        integer bits including the sign, which can be negative for small weights), so it follows
        what the quantizers produced, pruned weights included. ``ap_fixed<2,1>`` when every
        weight was pruned. ``None`` for a pooling layer.
        """
        if not self._has_weights:
            return None
        self._require_built("weight_type")
        return _exact_fixed_type(self.quantized_weights()) or _PRUNED

    def bias_type(self):
        """The ``ap_fixed<W,I>`` type that holds the quantized bias exactly, or ``None`` without
        ``bq_conf``."""
        if self.bq_conf is None:
            return None
        self._require_built("bias_type")
        return _exact_fixed_type([self.quantized_bias()]) or _PRUNED

    def accum_type(self, input_type=None):
        """The accumulator type that holds the sum of the weight * input products plus the bias.

        For hls4ml: ``config["LayerName"][<patched layer>]["AccumPrecision"] = layer.accum_type()``
        (or ``config["Model"]["ExactAccumulator"] = True``, which builds the same type). The
        exported kernel otherwise keeps only the fractional bits of the finer of the weights and the
        input, which drops the low bits of each product: with narrow quantized inputs the C
        simulation then differs from the Keras model. Here the fractional bits are those of the
        exact product, ``f_weight + f_input`` (or the bias's, if finer), and the integer bits are
        ``max(I_weight + I_input + ceil(log2(terms)), I_bias) + 1``: the last bit is the carry of
        the bias addition.

        ``input_type`` is the ``ap_fixed`` type of the layer input; by default that of ``iq_conf``.
        Pass the result type of the previous layer when there is no input quantizer. The bias is
        part of the bound when ``bq_conf`` is set.
        """
        if not self._has_weights:
            return None
        self._require_built("accum_type")
        input_type = input_type or self.input_type()
        if input_type is None:
            raise ValueError(
                "accum_type() needs the type of the layer input: set iq_conf or pass input_type."
            )
        weight_width, weight_int, _ = _parse_type(self.weight_type())
        input_width, input_int, _ = _parse_type(input_type)
        radius = self.hexbase_size
        depth = getattr(self, "depth_size", None) or 1  # the 2D layers define it as None
        terms = (1 + 3 * radius * (radius + 1)) * self.in_channels * depth
        integer = weight_int + input_int + int(math.ceil(math.log2(max(1, terms))))
        fractional = (weight_width - weight_int) + (input_width - input_int)
        bias_type = self.bias_type()
        if bias_type is not None:
            bias_width, bias_int, _ = _parse_type(bias_type)
            integer = max(integer, bias_int)
            fractional = max(fractional, bias_width - bias_int)
        integer += 1  # the carry of the bias addition
        return f"ap_fixed<{integer + fractional},{integer}>"

    def input_type(self):
        """The ``ap_fixed<W,I,round,overflow>`` type of the input quantizer, or ``None``."""
        if self.iq_conf is None:
            return None
        self._require_built("input_type")
        return self._activation_type_of(self._iq)

    def result_type(self):
        """The ``ap_fixed<W,I,round,overflow>`` type of the output quantizer, or ``None``."""
        if self.oq_conf is None:
            return None
        self._require_built("result_type")
        return self._activation_type_of(self._oq)

    @staticmethod
    def _activation_type_of(quantizer):
        if quantizer is None:
            return None
        return _activation_type(quantizer) or _PRUNED

    # -- serialization --------------------------------------------------------------------
    def get_config(self):
        config = super().get_config()
        for name in _QUANTIZER_ARGS:
            conf = getattr(self, name)
            # serialized: JSON for h5, and from_config(get_config()) / clone_model work
            config[name] = None if conf is None else keras.saving.serialize_keras_object(conf)
        config.update(
            enable_ebops=self.enable_ebops,
            beta0=self._beta0,
            ebops_factor=self.ebops_factor,
            parallelization_factor=self.parallelization_factor,
        )
        return config

    @classmethod
    def from_config(cls, config):
        # a model saved before the EBOPs existed has none of their variables: they stay off
        config = {"enable_ebops": False, **config}
        # the quantizer configs are stored serialized: turn them back into HGQ2 QuantizerConfig
        # objects, as HGQ2's own layers do
        return super().from_config(keras.saving.deserialize_keras_object(config))


# HGQ2 finds the layers that count in the EBOPs with isinstance(layer, QLayerBase), as it does for
# its own layers that do not derive from it (QGRU): these ones follow the same protocol
# (enable_ebops, _ebops, _beta)
QLayerBase.register(_Quantized)


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class QConv2d(_Quantized, Conv2d):
    """:class:`~keras_hexagdly.Conv2d` with HGQ2 quantizers (see the module docstring).

    Takes every argument of ``Conv2d`` plus ``kq_conf`` (default: ``QuantizerConfig("default",
    "weight")``), ``bq_conf``, ``iq_conf`` and ``oq_conf``. With ``share_neighbors`` the shared
    weights (``ring_weights``) are quantized, then spread over the cells of their group. The
    quantizer variables and the configs are saved with the model, so ``model.save()`` /
    ``keras.models.load_model()`` keep the quantization.
    """

    _plain_class = Conv2d


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class QConv3d(_Quantized, Conv3d):
    """:class:`~keras_hexagdly.Conv3d` with HGQ2 quantizers (see :class:`QConv2d`).

    With ``share_neighbors`` the weights are shared over the hexagonal axes only: the quantized
    ``ring_weights`` keep an independent weight per depth (time) step.
    """

    _plain_class = Conv3d

    def _ring_axis(self):
        return 1


class _QuantizedCustomKernel(_Quantized):
    """The kernels of a ``*_CustomKernel`` layer are variables set once, named ``kernel0``,
    ``kernel1``... They are moved to ``_base_kernels``, which frees these names for the quantized
    tensors of each call (the base ``call`` does not derive its kernels, so it is done here)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.share_neighbors = False
        kernels = [getattr(self, f"kernel{i}") for i in range(self.hexbase_size + 1)]
        for i in range(self.hexbase_size + 1):
            delattr(self, f"kernel{i}")  # this also untracks the variable...
        self._base_kernels = kernels  # ...so it is tracked again here, once the names are free

    def call(self, input, training=None):
        self._materialize_kernels()
        return super().call(input, training=training)


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class QConv2d_CustomKernel(_QuantizedCustomKernel, Conv2d_CustomKernel):
    """:class:`~keras_hexagdly.Conv2d_CustomKernel` with HGQ2 quantizers.

    The kernels you supply are quantized at every call. They are only trained with
    ``trainable=True`` (the default of the layer is ``False``). That flag is about the kernels and
    the bias: the bit widths of the quantizers are trained whenever their ``QuantizerConfig`` says
    so, even with fixed kernels (give it ``trainable=False`` for plain rounding). The weights of
    the layer are ordered ``bias, kernel0, kernel1, ...`` and then the quantizers, which is not the
    order of the plain layer: copy them by name, or with ``freeze``.
    """

    _plain_class = Conv2d_CustomKernel


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class QConv3d_CustomKernel(_QuantizedCustomKernel, Conv3d_CustomKernel):
    """:class:`~keras_hexagdly.Conv3d_CustomKernel` with HGQ2 quantizers (see the 2D version)."""

    _plain_class = Conv3d_CustomKernel


class _QuantizedPool(_Quantized):
    """A pooling layer has no weights: only its input and output can be quantized."""

    _has_weights = False

    def _materialize_kernels(self):
        pass


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class QMaxPool2d(_QuantizedPool, MaxPool2d):
    """:class:`~keras_hexagdly.MaxPool2d` with quantizers on its input and output (``iq_conf``,
    ``oq_conf``). A max of quantized values is already on their grid: ``oq_conf`` only changes
    something when the input is not quantized or when its grid is coarser than the input's."""

    _plain_class = MaxPool2d


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class QMaxPool3d(_QuantizedPool, MaxPool3d):
    """:class:`~keras_hexagdly.MaxPool3d` with quantizers on its input and output."""

    _plain_class = MaxPool3d


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class QAvgPool2d(_QuantizedPool, AvgPool2d):
    """:class:`~keras_hexagdly.AvgPool2d` with quantizers on its input and output. A mean of
    quantized values needs more bits than they have, so ``oq_conf`` is what bounds it. Like the
    plain layer, it has no hls4ml export."""

    _plain_class = AvgPool2d


def _frozen_quantizer(quantizer, name):
    """A standalone, non-trainable copy of an activation quantizer; its learned bit widths are
    copied once it is built."""
    serialized = keras.saving.serialize_keras_object(quantizer)
    serialized["config"]["name"] = name
    copy = keras.saving.deserialize_keras_object(serialized)
    copy.trainable = False
    return copy


def freeze(model, activation_quantizers="keep"):
    """Turn the quantized layers of ``model`` into plain hexagonal layers holding the quantized
    values.

    Returns ``(frozen_model, types)``. ``types`` is ``{layer name: {...}}`` with, for each quantized
    layer, the ``ap_fixed`` type to give hls4ml for what was quantized: ``"weight"``
    (``mac_weights``), ``"bias"`` (``mac_bias``), ``"input"`` and ``"result"``, and ``"accum"``
    (the exact accumulator, only when the layer has an input quantizer, which fixes the input
    type). Layers of a nested model are listed as ``"<nested name>/<layer name>"``. The frozen model
    goes through ``patch_model_for_hls`` and hls4ml like any other. ``model`` is not modified.

    The quantized layers of the frozen model (and the quantizers it keeps) are not trainable: it is
    for checking and exporting, not for training.

    ``activation_quantizers`` decides what becomes of the input / output quantizers:

    * ``"keep"`` (default): they stay in the frozen model as standalone HGQ2 ``Quantizer`` layers,
      so it computes exactly what ``model`` computes -- the way to check the quantization in Keras.
      hls4ml's bit-exact flow converts them and derives every type of the export itself (see
      ``patch_model_for_hls``); nothing to set by hand.
    * ``"types"``: they are dropped; their precision is in ``types`` (``"input"`` / ``"result"``),
      to be set in the hls4ml config. The frozen model is then the float-activation model, and
      equals ``model`` only where the activations are already on their grid.

    Works on built Functional and Sequential models: nested ones, layers called more than once and
    raw operations (``+``, ``keras.ops.*``) between layers are followed through the graph, and the
    structure of the inputs and outputs (a dict, for instance) is kept.
    """
    if not isinstance(model, keras.Model):
        raise TypeError(f"freeze expects a Keras model, got {type(model).__name__}.")
    if activation_quantizers not in ("keep", "types"):
        raise ValueError("activation_quantizers must be 'keep' or 'types'.")
    return _freeze(model, activation_quantizers == "keep", "_frozen")


def _freeze(model, keep, suffix):
    if getattr(model, "inputs", None) is None:
        raise ValueError(
            f"freeze needs a built Functional or Sequential model ({model.name!r} has no inputs "
            "yet: give it an Input or call it once)."
        )
    if isinstance(model, keras.Sequential):
        # the graph of its layers: .inputs / .outputs, not the tensors of an outer call
        model = keras.Model(model.inputs, model.outputs, name=model.name)
    types, frozen = {}, {}  # frozen: id of an original layer -> (what replaces it)

    def frozen_call(operation):
        """What the new graph calls where the old one called ``operation``: a Keras operation
        (``+``, ``keras.ops.*``) is kept; a layer, a nested model or a quantized layer is replaced
        once, and reused when the old graph calls it again."""
        if not isinstance(operation, keras.layers.Layer):
            return operation
        if id(operation) not in frozen:
            frozen[id(operation)] = _FrozenLayer(operation, keep, types)
        return frozen[id(operation)]

    inputs = [
        keras.Input(
            batch_shape=tuple(t.shape),
            dtype=t.dtype,
            sparse=getattr(t, "sparse", False),
            ragged=getattr(t, "ragged", False),
            name=t._keras_history.operation.name,
        )
        for t in model.inputs
    ]
    outputs = model._run_through_graph(inputs, frozen_call)
    structure = keras.tree.pack_sequence_as(model.input, inputs)
    return keras.Model(structure, outputs, name=model.name + suffix), types


class _FrozenLayer:
    """The replacement of one layer of the graph in ``freeze``: built on its first call, since the
    quantized values can only be copied into a layer that has weights."""

    def __init__(self, layer, keep, types):
        self.layer, self.keep, self.types = layer, keep, types
        self.new = self.iq = self.oq = None

    def __call__(self, *args, **kwargs):
        layer = self.layer
        if self.new is not None:
            x = args[0]
            if self.iq is not None:
                x = self._to_compute_dtype(self.iq(self._to_compute_dtype(x)))
            y = self.new(x, *args[1:], **kwargs)
            return self._to_compute_dtype(self.oq(y)) if self.oq is not None else y
        if isinstance(layer, keras.Model):  # a nested model: freeze what it contains
            self.new, inner = _freeze(layer, self.keep, "")
            self.types.update({f"{layer.name}/{name}": entry for name, entry in inner.items()})
            return self.new(*args, **kwargs)
        if not isinstance(layer, _Quantized):
            inside = [
                inner.name
                for inner in layer._flatten_layers(include_self=False)
                if isinstance(inner, _Quantized)
            ]
            if inside:
                raise ValueError(
                    f"freeze cannot replace the quantized layers {inside}: they are inside "
                    f"{type(layer).__name__} {layer.name!r}, which is not a Functional or "
                    "Sequential model. Use them directly in the model (a TimeDistributed 2D layer "
                    "is a 3D one with a (1, k) kernel), or freeze what is inside apart."
                )
            self.new = _copy_layer(layer)
            y = self.new(*args, **kwargs)
            self.new.set_weights(layer.get_weights())
            return y
        x = args[0]
        if self.keep and layer._iq is not None:
            self.iq = _frozen_quantizer(layer._iq, f"{layer.name}_iq")
            # the layer casts its input before it quantizes it: rounded twice in half precision
            x = self._to_compute_dtype(self.iq(self._to_compute_dtype(x)))
            self.iq.set_weights(layer._iq.get_weights())
        config = layer.get_config()
        for name in _QUANTIZER_ARGS + _EBOPS_ARGS:
            config.pop(name)
        self.new = layer._plain_class.from_config(config)
        y = self.new(x, *args[1:], **kwargs)
        _copy_quantized_values(layer, self.new)
        self.new.trainable = False  # its weights are on the quantized grid: training would leave it
        if self.keep and layer._oq is not None:
            self.oq = _frozen_quantizer(layer._oq, f"{layer.name}_oq")
            y = self._to_compute_dtype(self.oq(y))
            self.oq.set_weights(layer._oq.get_weights())
        self.types[layer.name] = self._types()
        return y

    def _to_compute_dtype(self, tensor):
        """HGQ2 quantizers return float32; the layer they came from computed in its compute dtype
        (mixed precision), and so must the frozen model."""
        dtype = self.layer.compute_dtype
        return tensor if dtype == "float32" else keras.ops.cast(tensor, dtype)

    def _types(self):
        """The hls4ml types of the quantized layer. The activation types are left out, with the
        quantizers kept in the model, when they cannot be deduced (a scaler, say); they are
        required when the quantizers are dropped."""
        layer = self.layer

        def activation(getter):
            try:
                return getter()
            except ValueError:
                if not self.keep:
                    raise
                return None

        entry = {
            "weight": layer.weight_type(),
            "bias": layer.bias_type(),
            "input": activation(layer.input_type),
            "result": activation(layer.result_type),
        }
        if layer._has_weights and layer._iq is not None and entry["input"] is not None:
            entry["accum"] = layer.accum_type()
        return {k: v for k, v in entry.items() if v is not None}


def _copy_quantized_values(quantized, plain):
    """The quantized kernels and bias of ``quantized`` become the weights of ``plain``."""
    for target, value in zip(_plain_kernels(plain), quantized.quantized_weights()):
        target.assign(value)
    if quantized._has_weights and quantized.use_bias:
        plain.bias_tensor.assign(quantized.quantized_bias())


def _plain_kernels(plain):
    """The kernel variables of a plain hexagonal layer, in the order of the quantizers."""
    if getattr(plain, "share_neighbors", False):
        return [plain.ring_weights]
    if hasattr(plain, "_base_kernels"):
        return list(plain._base_kernels)
    if not hasattr(plain, "hexbase_size") or isinstance(plain, (MaxPool2d, MaxPool3d, AvgPool2d)):
        return []
    return [getattr(plain, f"kernel{i}") for i in range(plain.hexbase_size + 1)]
