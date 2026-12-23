# Quantization-aware training with HGQ2

Each hexagonal layer has a quantized version (`QConv2d` and friends) that puts
[HGQ2](https://github.com/calad0i/HGQ2) quantizers on what you ask for, so the network trains with the rounding it
will have in fixed point. A complete example, from data to a synthesised design (training with EBOPs, `freeze`, hls4ml,
C simulation, Vitis HLS against a uniform-precision design):
[keras_hexagdly_qat_hgq2_to_hls4ml.ipynb](../notebooks/keras_hexagdly_qat_hgq2_to_hls4ml.ipynb).

- [The layers](#the-layers)
- [Weights that are powers of two](#weights-that-are-powers-of-two)
- [Cost of a model: EBOPs](#cost-of-a-model-ebops)
- [Export to hls4ml, the types derived by hls4ml](#export-to-hls4ml-the-types-derived-by-hls4ml) (the usual way)
- [Export to hls4ml, the types set by hand](#export-to-hls4ml-the-types-set-by-hand)
- [Good to know](#good-to-know)

## The layers

`pip install keras-hexagdly[qat]` needs Python >= 3.10 and HGQ2 >= 0.1.6 (tested up to 0.2.0), and installs
Keras < 3.16, with which HGQ2 0.2.0 cannot be imported.

| quantized layer | hexagonal layer | quantizers |
|---|---|---|
| `QConv2d`, `QConv3d` | `Conv2d`, `Conv3d` | kernel, bias, input, output |
| `QConv2d_CustomKernel`, `QConv3d_CustomKernel` | `Conv2d_CustomKernel`, `Conv3d_CustomKernel` | same; the kernels are only trained with `trainable=True` |
| `QMaxPool2d`, `QMaxPool3d`, `QAvgPool2d` | `MaxPool2d`, `MaxPool3d`, `AvgPool2d` | input, output (no weights) |

`kq_conf` (kernel; HGQ2's default weight config if omitted), `bq_conf` (bias), `iq_conf` (input of the
layer) and `oq_conf` (output, after the activation) take an HGQ2 `QuantizerConfig`; all but `kq_conf` are
off unless given. Every sub-kernel of the hexagonal decomposition has its own quantizer (with
`share_neighbors` the shared weights are quantized, in every mode, then spread over their cells).

```python
import keras
import keras_hexagdly as hgly
from hgq.quantizer import QuantizerConfig
from hgq.regularizers import MonoL1

# start at 8 bits per weight; the bit widths are learned, the L1 term pushes them down
weights = QuantizerConfig("kbi", "weight", k0=1, b0=8, i0=2, br=MonoL1(1e-5))

inp = keras.Input((24, 24, 8))
# the L1 term does the work here, not the EBOPs (below), which need an input quantizer
options = dict(kernel_size=1, kq_conf=weights, enable_ebops=False)
x = keras.layers.ReLU()(hgly.QConv2d(16, name="hex0", **options)(inp))
x = keras.layers.ReLU()(hgly.QConv2d(32, strides=2, name="hex1", **options)(x))
model = keras.Model(inp, keras.layers.Dense(1)(keras.layers.GlobalAveragePooling2D()(x)))

model.compile("adam", "binary_crossentropy")
model.fit(...)                                   # a normal fit; the bit regulariser is in the loss

frozen, types = hgly.freeze(model)               # plain layers holding the quantized values
print(types["hex0"])                             # the ap_fixed types the training found, per tensor
```

With `trainable=False` in a `QuantizerConfig` the bit widths stay fixed (plain fixed-point QAT); with a
regulariser they are learned, and a weight that reaches 0 bit is removed. `model.save()` and
`load_model()` keep the quantizers and their configs. `freeze` returns a new model in which every
quantized layer is back to its plain hexagonal layer, with the same outputs (its default
`activation_quantizers="keep"` leaves the activation quantizers in the model as standalone layers, which
hls4ml's bit-exact flow turns into the types of the export; see the export below, and `"types"` for setting
them by hand), and, for each quantized layer, the `ap_fixed` types to give hls4ml: `weight`, `bias`, `input`, `result` (for what was quantized) and
`accum`. `patch_model_for_hls` refuses a model that still has quantized layers, and `freeze` one with a
quantized layer inside a wrapper (`TimeDistributed`...), which it cannot replace.

## Weights that are powers of two

With `kq_conf=hgly.PowerOfTwo(largest, smallest)`, each weight is 0 or ±2^k, `k` from `smallest` to `largest`. A product
is then a shift, and a convolution only additions: Vitis HLS uses no DSP for it (with `Strategy="Latency"`). Four filters
over 144 pixels took 40,000 LUT, instead of 70,000 and 288 DSP with 5-bit weights
([measurements](hls4ml.md#continual-mode-one-frame-at-a-time)).

```python
conf = hgly.PowerOfTwo(largest=-1, smallest=-7)  # exponents: 0, ±1/128, ±1/64 ... ±1/2
layer = hgly.QConv3d(4, (5, 1), share_neighbors="ring", kq_conf=conf, iq_conf=inputs, name="hex")
```

The layer keeps a float weight, computes with the nearest value of the list, and the gradient moves the float weight.
There is no bit width to learn: the range is yours to choose, and the largest value must cover the largest weight.
`freeze`, the export and `save` work as with the other quantizers. In the EBOPs a weight counts for one bit, and for none
when it is 0.

The values are far apart (a weight between 1/4 and 1/2 is off by up to a third), so **start from a trained float model,
and keep an epoch only if it does better than the rounding alone**:

```python
# plain: the trained model, with Conv3d; model: the same one with QConv3d(..., kq_conf=conf)
for source, target in zip(plain.get_layer("hex").weights, model.get_layer("hex").weights):
    target.assign(source)                         # the variables of the quantizers come after these
model.compile(keras.optimizers.Adam(1e-3), "mse")
rounded = model.evaluate(x_val, y_val)            # what the rounding alone gives
model.save_weights("best.weights.h5")
model.fit(x, y, validation_data=(x_val, y_val), epochs=50, callbacks=[keras.callbacks.ModelCheckpoint(
    "best.weights.h5", save_best_only=True, save_weights_only=True, initial_value_threshold=rounded)])
model.load_weights("best.weights.h5")
```

Four filters with random weights, imitated over six draws with ±1/64 to ±1, had a mean error of 4.4 % of the variance of
the output after the rounding alone, 4.9 % after the last epoch of a training that followed, and 5.3 % when they were
trained from scratch with these weights. A real task can gain more from the training: measure it.

## Cost of a model: EBOPs

A convolution with an input quantizer (`iq_conf`) counts its cost in EBOPs (effective bit
operations: the bits of each weight times the bits of the input it multiplies, over the hexagon, zero padding of
the border excluded) exactly like HGQ2's own layers. HGQ2 counts `i + f` bits for a quantizer, plus the sign
with `overflow_mode="SAT"` (not with `WRAP` nor `SAT_SYM`, the default of the weights, where a pruned weight costs
nothing);
during training the loss gets `beta * EBOPs` (`beta0=1e-5` by default, like HGQ2; `enable_ebops=False`
turns it off, `ebops_factor` scales it), `layer.ebops` holds the last value, and HGQ2's callbacks
work on a model that mixes these layers with HGQ2's: `FreeEBOPs`, `BetaPID` (aim at a target
EBOPs), `BetaScheduler`, `PBar`, `ParetoFront`, `EarlyStoppingWithEbopsThres`, and `trace_minmax` to
calibrate the integer bits of `WRAP` quantizers. A layer without `iq_conf` counts nothing, which it says
in a warning when it is built (`enable_ebops=False` silences it).

With `share_neighbors` the exported kernel adds the inputs that share a weight and multiplies their sum
once: that is what is counted, one product by the wider sum plus the additions.

### Counting one position instead of all of them

By default the EBOPs are those of a layer that computes every output position at once, HGQ2's convention.
The `io_stream` kernels have one multiplier bank that every position goes through, so the total says
little about the hardware when the layers have different grids. `parallelization_factor=1` counts one
average output position instead (`N` counts `N` of them; the bias follows, which it does not in HGQ2).
Logic synthesis of eight layers, each on its own (reuse factor 1, 8-bit inputs, Vivado 2024.2, Artix-7,
1 DSP taken as 55 LUT), before place and route:

| layer | EBOPs, all positions | EBOPs, one position | LUT | DSP | LUT per EBOP of one position |
|---|---|---|---|---|---|
| hex, 1 ring, 8 -> 16 | 6 567 680 | 45 609 | 28 971 | 0 | 0.64 |
| hex, 2 rings, stride 2, 8 -> 16 | 4 118 464 | 114 402 | 79 852 | 0 | 0.70 |
| the first, `share_neighbors="ring"` | 2 413 061 | 16 757 | 6 871 | 95 | 0.72 |
| the second, `share_neighbors="ring"` | 977 358 | 27 148 | 10 684 | 183 | 0.76 |
| `QConv3d`, `(5, 0)`, stride `(2, 1)`, 1 -> 8, 32 frames | 4 628 736 | 2 296 | 1 732 | 0 | 0.75 |
| `QConv3d`, `(3, 0)`, 8 -> 8, 14 frames | 18 676 224 | 10 808 | 6 883 | 0 | 0.64 |
| HGQ2 `QConv2D` 1x1, the first with its frames as channels | 4 628 736 | 32 144 | 17 624 | 0 | 0.55 |
| HGQ2 `QConv2D` 1x1, the second with its frames as channels | 18 676 224 | 129 696 | 69 980 | 0 | 0.54 |

Not measured with a reuse factor above 1. `beta` has to be set again after a change of
`parallelization_factor`: the totals are hundreds of times smaller.

### Layers applied pixel by pixel

HGQ2 counts one element of the batch. A `QConv1D` run on
`reshape(x, (-1, frames, channels))`, or in a `TimeDistributed`, is therefore counted for one pixel, while a
hexagonal layer next to it is counted for the whole grid: 576 times too little on a 24x24 grid, and its bit
widths hardly train. Count the hexagonal layers for one position too (`parallelization_factor=1`), and leave
the `QConv1D` at its default if the hardware computes all the frames of a pixel at once (the frames as
channels of a 1x1 convolution, last two rows of the table); 1 there means one frame at a time. Or write it
as a `QConv3d` with a `(depth, 0)` kernel, which is counted like the other hexagonal layers.

### Training cost, and aiming at a target

The extra pass that counts them costs a few percent of a training step with TensorFlow and 20-50 % with
torch on a small model (measured on a CPU); `enable_ebops=False` removes it. The pooling
layers have none. The two ways to shrink the bit widths,
`MonoL1` on the quantizer and `beta * EBOPs`, add up: use one of them.

```python
from hgq.utils.sugar import BetaPID, FreeEBOPs

pid = BetaPID(target_ebops=20_000, i=0.05, init_beta=1e-7)
model.fit(x, y, epochs=200, callbacks=[FreeEBOPs(), pid])
```

`BetaPID` works on logarithms: after `warmup` epochs (10), `beta` moves by about `i` decades per epoch for each
decade between the EBOPs and the target. With these gains, a small model of 890,000 EBOPs reached 20,000 after 144
epochs; with HGQ2's default `i=2e-3` it was still at 148,000 after 200.

## Export to hls4ml, the types derived by hls4ml

With the default `freeze(model)` the
activation quantizers stay in the frozen model as HGQ2 layers. hls4ml then runs its bit-exact precision
flow, which computes the exact range of every value from the input quantizer and the values of the weights
(interval arithmetic), and sets every type itself: result, weights, bias and accumulator. Nothing to
give by hand; the exported hex layers take part in it, so the model can also contain HGQ2's own layers
(`QDense`...):

```python
import hls4ml
from keras_hexagdly.hls4ml_ext import hex_reuse_config, patch_model_for_hls
from keras_hexagdly.hls4ml_handler import register_hex_gather_layers

frozen, _ = hgly.freeze(model)                       # the quantizers stay as layers
register_hex_gather_layers("Vitis")
patched = patch_model_for_hls(frozen)
config = hls4ml.utils.config_from_keras_model(patched, granularity="name", backend="Vitis")
hex_reuse_config(config, patched)                    # optional: an explicit reuse factor per hex layer
hls_model = hls4ml.converters.convert_from_keras_model(
    patched, hls_config=config, io_type="io_stream", backend="Vitis",
    output_dir="prj", part="xc7vx485tffg1927-2", clock_period=5)
hls_model.compile()                                  # C simulation: equal to the Keras model, bit for bit
```

**One quantizer per tensor.** An output quantizer (`oq_conf`) on a layer and the input quantizer (`iq_conf`) of the
next one quantize the same tensor twice, and hls4ml merges them into one type: with different grids Keras
rounds twice and hls4ml once, so the C simulation can differ by a step (`patch_model_for_hls` warns). Give
the `iq_conf` to the consuming layer and no `oq_conf` to the producer, except on the output of the model.
With that rule the C simulation of a trained model with learned bit widths equals Keras exactly.
What it needs:

- The model input must be quantized: give the first hex layer an `iq_conf`, or start with an HGQ2 layer
  (`patch_model_for_hls` says so otherwise).
- In `io_stream`, one bit width per tensor for the activation quantizers (`homogeneous_axis=(0, 1, 2, 3)`, and
  `(0, 1, 2, 3, 4)` for the 3D layers): hls4ml stops on a per-channel or per-element one with
  `Heterogenous quantization for activations is only supported with IOType=io_parallel`. In `io_parallel` they work,
  one bit width per pixel and channel included, and the C simulation equals Keras exactly. The weights may have a
  bit width per element in both.
- hls4ml 1.3 or 1.4: the export relies on one of its private functions (`_produce_kif`, in
  `optimizer/passes/bit_exact.py`).

`tests/test_hls_bit_exact_csim.py` compares the C simulation with Keras for a convolution, a max pooling, and a chain
with ring sharing, strides and a `QDense` head: exactly equal.

**Branches.** Several layers can read one tensor, each through its own input quantizer. With hls4ml 1.4 the quantizers
can differ. hls4ml 1.3 alone stops in `io_stream` on "Heterogenous quantization for activations":
`register_hex_gather_layers` makes it merge the quantizers that are equal, HGQ2's own layers included, and warns about
the others, which still stop the conversion. With 1.3, then, give the branches the same `iq_conf` with
`trainable=False`, so that they stay equal in training.

## Export to hls4ml, the types set by hand

To choose the types yourself, or when the rest
of the model is plain Keras layers (a `Dense` head, say): hls4ml only handles per-element activation
quantizers in `io_parallel`, so give `iq_conf` / `oq_conf` one bit width per layer
(`homogeneous_axis=(0, 1, 2, 3)`), freeze with `activation_quantizers="types"` (the activation
quantizers are dropped and their precision is in `types`), and put the types in the hls4ml config:

```python
import hls4ml
from hgq.quantizer import QuantizerConfig
from keras_hexagdly.hls4ml_ext import apply_quantized_types, patch_model_for_hls
from keras_hexagdly.hls4ml_handler import register_hex_gather_layers

register_hex_gather_layers("Vitis")

def per_layer(ints, fracs, k=1):   # one bit width for the whole layer
    return QuantizerConfig("kif", "datalane", k0=k, i0=ints, f0=fracs, overflow_mode="SAT",
                           homogeneous_axis=(0, 1, 2, 3), trainable=False)

inp = keras.Input((13, 11, 2), name="x")
model = keras.Model(inp, hgly.QConv2d(
    4, kernel_size=1, activation="relu", name="hex0",
    kq_conf=weights, bq_conf=weights, iq_conf=per_layer(2, 3), oq_conf=per_layer(3, 2, k=0))(inp))

frozen, types = hgly.freeze(model, activation_quantizers="types")
print(types["hex0"])   # weight, bias, input, result, accum
patched = patch_model_for_hls(frozen)
config = hls4ml.utils.config_from_keras_model(patched, granularity="name", backend="Vitis")
apply_quantized_types(config, patched, types)   # all the types below, in the right places
```

`apply_quantized_types` (from `keras_hexagdly.hls4ml_ext`, after `register_hex_gather_layers`) does
this, for each quantized layer:

* `weight` / `bias` become `mac_weights` / `mac_bias` of `hex0_linebuffer`, and `accum` its
  `AccumPrecision` (`accumulator="default"` leaves hls4ml's accumulator alone, see below);
* `input` becomes the result precision of the layer that feeds it (`x` here, the input layer);
* `result` is the output quantizer: `hex0_activation` exists because the layer has a fused
  `activation`, and the quantizer comes after it, so its type goes there (without an activation it
  goes on `hex0_linebuffer`).

With these types the C simulation gives, bit for bit, what the Keras model gives
(`tests/test_quantized_csim.py`). The one thing that is not a type of your model is the width of the
accumulator of an exported hex convolution. By default it keeps only the fractional bits of the finer of
the weights and the input, so with narrow quantized inputs each product loses its low bits and the
simulation differs from Keras by a few steps. Two settings, both off by default, make it exact:

* `config["Model"]["ExactAccumulator"] = True`: every accumulator keeps all the fractional bits of the
  product (`f_weight + f_input`, or those of the bias if finer). It can also be set on one layer
  (`config["LayerName"][name]["ExactAccumulator"]`), which then wins over the model. The accumulator is wider, so it costs logic:
  see the [measurement](hls4ml.md#accumulator-width).
* `config["LayerName"][name]["AccumPrecision"] = "ap_fixed<W,I>"`: the type itself. `types[...]
  ["accum"]` (also `layer.accum_type()`) is the exact one for a layer; it needs the type of the input,
  i.e. an `iq_conf`, or the `result` type of the previous layer passed to `accum_type(input_type)`.
  `apply_quantized_types` sets `ExactAccumulator` on a layer that has no `iq_conf`.
  `AccumPrecision` wins over `ExactAccumulator`. Both are read from the layer's `LayerName` entry, else
  its `LayerType` entry, else `Model`. hls4ml's own key, `config["LayerName"][name]["Precision"]["accum"]`,
  does the same as `AccumPrecision`, which wins if both are set. The typedef hls4ml generates equals
  `types[...]["accum"]` when the layer has a bias type (`bq_conf`); without one hls4ml's default bias
  type enters the computation and the typedef can differ.

## Good to know

- Only what you give a quantizer is quantized: the other layers of a model, the activations without an `oq_conf`, and
  the bias without a `bq_conf` stay in float. A model that also contains HGQ2's own layers (`QDense`, ...) trains fine,
  counts them in the EBOPs, and exports through the bit-exact flow.
- The weight and bias types in `types` are derived from the quantized values themselves (the smallest signed
  `ap_fixed` that holds them exactly, negative integer bits included), the activation types from the quantizer
  parameters. An activation quantizer with a `scaler` or `affine` has no `ap_fixed` type: `freeze(model)` leaves its
  type out of `types`, `freeze(model, activation_quantizers="types")` refuses it.
- `freeze` works on Sequential and Functional models, with raw operations (`+`, `keras.ops.*`), layers called more
  than once and nested models. `get_config` / `from_config` round-trip the quantizers, and the quantized layers are
  saved and cloned (`clone_model`, `.h5`) with them.
- `QAvgPool2d` has no hls4ml export.
- Mixed precision and half precision are not supported by HGQ2 on the TensorFlow backend. They work on torch and JAX:
  the quantizer outputs are cast back to the compute dtype.
- `import keras_hexagdly` imports the quantized layers when hgq2 is installed (a saved QAT model needs them registered
  to load). Without hgq2, `hasattr(keras_hexagdly, "QConv2d")` is simply False.
