# FPGA export via hls4ml

The hex layers can be synthesised to HLS C++ through [hls4ml](https://github.com/fastmachinelearning/hls4ml). They are
replaced by a fused line-buffer kernel that keeps only the resident rows of the frame in a shift register, rather than
the whole gathered tensor. A worked example, from training to RTL co-simulation:
[keras_hexagdly_hls4ml_export.ipynb](../notebooks/keras_hexagdly_hls4ml_export.ipynb).

- [Quick start](#quick-start)
- [Supported scope](#supported-scope)
- [`Strategy` and `ReuseFactor`](#strategy-and-reusefactor)
- [Width of the results in a model without quantizers](#width-of-the-results-in-a-model-without-quantizers)
- [Dataflow mode: lower latency, more LUT](#dataflow-mode-lower-latency-more-lut)
- [`io_parallel`, for small grids](#io_parallel-for-small-grids)
- [3D layers](#3d-layers)
- [Continual mode: one frame at a time](#continual-mode-one-frame-at-a-time)
- [Weights that change while the circuit runs](#weights-that-change-while-the-circuit-runs)
- [Accumulator width](#accumulator-width)
- [What hls4ml 1.4 adds](#what-hls4ml-14-adds)
- [Other backends and split models](#other-backends-and-split-models)
- [Checking the RTL](#checking-the-rtl)

## Quick start

Needs **hls4ml 1.3 or 1.4** (`pip install keras-hexagdly[hls]`; 1.3.0, 1.3.1 and 1.4.0 are the versions tested, and
`register_hex_gather_layers` stops with a message on any other: the export goes through internals of hls4ml that a new
version can change, and 1.2 does not register the Keras handlers of the hex layers by itself and its C simulations of
these kernels came out all zeros). Take 1.4 when you can: the circuits are the same, and it
[does more with these layers](#what-hls4ml-14-adds).

```python
import hls4ml
from keras_hexagdly.hls4ml_handler import register_hex_gather_layers
from keras_hexagdly.hls4ml_ext import patch_model_for_hls, hex_reuse_config, check_hls_config

register_hex_gather_layers("Vitis")
hls_ready = patch_model_for_hls(model)                 # strategy="linebuffer"

config = hls4ml.utils.config_from_keras_model(hls_ready, granularity="name", backend="Vitis")
hex_reuse_config(config, hls_ready)                    # per-layer ReuseFactor
check_hls_config(config, hls_ready, io_type="io_stream")

hls_model = hls4ml.converters.convert_from_keras_model(
    hls_ready, hls_config=config, io_type="io_stream", backend="Vitis",
)
```

A model trained with HGQ2 quantizers needs no types at all: see the [quantization guide](quantization.md).

## Supported scope

| | `io_stream` | `io_parallel` |
|---|---|---|
| `Conv2d`, `MaxPool2d` | **supported** | supported, small grids |
| `Conv3d`, `MaxPool3d` | **supported (experimental)** | experimental, small grids |
| `AvgPool2d` | not supported | not supported |

Both paths are covered by C simulation and were co-simulated in RTL on small networks. The 3D layers are
**experimental**, with the limits listed [below](#3d-layers). `AvgPool2d` has no export: `patch_model_for_hls`
refuses it.

- A `Conv2d` built with `activation=` keeps it: the activation becomes a separate `keras.layers.Activation` after the
  exported layer.
- Small feature maps (3x3, a single column...) are exported like the others.

## `Strategy` and `ReuseFactor`

In `io_stream`, for the default (fused) kernel:

- **`Latency`** pipelines the per-pixel loop at `II = ReuseFactor`. It is hls4ml's default strategy, so
  `check_hls_config` warns when a hex convolution is left on it with a `ReuseFactor` above 1.
- **`Resource`** (what `hex_reuse_config` sets) does not pipeline the loop, and the MAC folds its products over
  `ReuseFactor` cycles: the smallest hardware.

At `ReuseFactor=1` both give the same pipeline at II=1. Above 1, `Latency` is about three times faster and larger for
the same DSP count (measured at `ReuseFactor=4`: 1.75x the LUT on a 64-product layer, 2.7x on a 448-product one, not
measured beyond). A 3D layer follows the same rules: its hex part is the 2D kernel. The max pooling has no
multiplier: it always runs at II=1, whatever the reuse factor. Its result type, when left to hls4ml, is the type of its
input.

`hex_reuse_config` matters more than it looks: hls4ml's
`config_from_keras_model(granularity="name")` writes `ReuseFactor=1` into every
layer entry it recognises, which overrides the model-level value -- but the entry
of a custom layer has no `ReuseFactor` and inherits the model-level one instead. Without an explicit
per-layer setting, a single model ends up mixing two different reuse factors.

## Width of the results in a model without quantizers

With `granularity="name"`, every type is left to `auto`, and hls4ml gives each convolution and each
`Dense` a result as wide as its accumulator. The next layer starts from that width, so the widths add up:
42, 61, then 93 bits in the float design of the QAT notebook (`ap_fixed<24,12>`). With almost the same widths
(41, 59 and 91 bits) it took 368,000 LUT, instead of 54,000 with its results at 24 bits. `check_hls_config`
warns about it and lists the width of each layer. Choose the width yourself, with enough integer bits for the values (they wrap around beyond):

```python
for layer in ("conv1_linebuffer", "conv2_linebuffer", "fc1"):
    config["LayerName"][layer]["Precision"]["result"] = "ap_fixed<24,12>"
# or a limit for all the layers at once
config["Model"]["Precision"] = {"default": "ap_fixed<24,12>", "maximum": "ap_fixed<24,12>"}
```

Models with HGQ2 quantizers are not concerned: hls4ml computes their types from the quantizers.

## Dataflow mode: lower latency, more LUT

By default each hex convolution is one fused loop: a pixel waits for the previous
pixel's multiply, so the latency is dominated by the layer, whatever the reuse
factor. Set `Dataflow` on a hex layer to run its line buffer and its MAC as two
concurrent processes instead (`io_stream` only):

```python
for layer in ("conv1_linebuffer", "conv2_linebuffer"):
    config["LayerName"][layer]["Dataflow"] = True      # default False
```

On a 19x14 board grid with two hex layers this took a whole CNN from 6083 to 824
cycles (x7.4) for about +60 % LUT and +5 % FF (Vitis HLS 2024.2, VC707); it pays
when latency is the constraint and the LUT are available. The key is read from the
layer's `LayerName` entry, else its `LayerType` entry, else `Model`, and ignored with a
warning under `io_parallel`, whose kernels are others. It is validated in C
simulation, bit for bit against the fused kernel (`tests/test_hls_dataflow_csim.py`), and in
RTL co-simulation on a small network, with and without `share_neighbors="ring"`, where it matches the
C result like the fused kernel does (see [Checking the RTL](#checking-the-rtl)). A C simulation
only predicts the RTL while no type overflows: keep the types wide enough.
With `ReuseFactor` > 1 the MAC process folds its products explicitly over `ReuseFactor` cycles since 0.7.2; before, the
result did not meet timing after logic synthesis (see the changelog).

## `io_parallel`, for small grids

**Use `io_stream` unless the grid is small.** `io_parallel` holds every tensor in registers, so its cost follows the
size of the grid: an 8 -> 8 channel layer on a 19x14 grid with `ReuseFactor=7` takes 77,000 LUT and 104,000 FF
after logic synthesis, and about 12 minutes of C synthesis. `check_hls_config(..., io_type="io_parallel")` warns above
2048 values in a tensor.

What it brings is latency, set by two keys of the layer, as for hls4ml's own `Conv2D`: `ParallelizationFactor`
output pixels are computed at a time, and each group takes `ReuseFactor` cycles. A 2 -> 4 channel layer on an
8x8 grid, `ap_fixed<16,6>`, 5 ns clock (cycles, DSP: Vitis HLS 2024.2 on the VC707; LUT, FF and slack: Vivado logic
synthesis on an Artix-7):

| `ParallelizationFactor` | `ReuseFactor` | latency (cycles) | DSP | LUT | FF | slack |
|---|---|---|---|---|---|---|
| 1 | 1 | 71 | 50 | 7 285 | 8 673 | +0.76 ns |
| 1 | 7 | 453 | 8 | 5 309 | 9 648 | +1.79 ns |
| 8 | 7 | 61 | 64 | 6 796 | 12 159 | +1.93 ns |

(`Strategy` makes no difference to the hex layers there.)

**A fault of hls4ml 1.3.0 to know about in `io_parallel`**: its own `Conv2D` can give a wrong RTL while the C
simulation is right. A network without any hexagonal layer (1x1 `Conv2D`, ReLU, global average, `Dense`) shows it with
Vitis HLS 2024.2 as soon as events follow each other; removing `rewind` from the `PIPELINE` pragma of
`firmware/nnet_utils/nnet_conv2d_latency.h` in the generated project corrects it. Co-simulate a network that has
one, over several events.

## 3D layers

hls4ml has no 3D convolution or pooling of its own (its only route for a
`keras.layers.Conv3D` is the da4ml fallback, which turns the whole layer into one
block of combinational logic). The hexagonal 3D layers are exported as two
kernels in a row:

```
Conv3d    ->  HexDepthStack  ->  HexConvLineBuffer   (the 2D kernel, run on every output frame)
MaxPool3d ->  HexDepthPool   ->  HexPoolLineBuffer
```

A 3D convolution over a depth window and a hex neighbourhood is a 2D hex
convolution over the `depth_size` frames of the window stacked as channels. The
depth stage does the stacking: per pixel, it outputs that pixel in each of the
`depth_size` frames, side by side (or their max, for a pooling -- the max over
depth and the max over the neighbourhood commute). In hardware it is a delay
line of `depth_size - 1` frames, addressed by a pixel counter, with no
arithmetic: the frames a 3D layer combines are `H*W` tokens apart in the stream,
so this much storage is the least any streamed 3D layer can have. The 2D kernel
then runs over the output frames one after the other, with the 3D weights laid
out as `(k, depth_size * in_channels, filters)`.

Everything the 2D kernel does is therefore available in 3D without a line of
3D-specific arithmetic: any hex stride, depth stride and `depth_padding`,
`share_neighbors`, `Strategy`, `ReuseFactor`, `Dataflow`, `hex_reuse_config`, the
accumulator types and the HGQ2 bit-exact flow. The hardware of a 2D model is
unchanged (same latency, clock and resources, checked on three configurations).

Measured with Vitis HLS 2024.2 at a 4 ns clock, `ap_fixed<24,10>`:

| | latency (cycles) | clock | DSP | FF | LUT | BRAM |
|---|---|---|---|---|---|---|
| `Conv3d(4, (3, 1))` on 8 frames of 12x12x4, `Resource`, RF=4, `Dataflow` | 3480 | 3.03 ns | 84 | 33 117 | 21 814 | 22 |
| of which the depth stage (2 frames of delay) | | 3.03 ns | 0 | 1 635 | 960 | 6 |
| the same layer, `Resource`, RF=1 (fused kernel) | 1157 | 3.03 ns | 108 | 44 420 | 26 209 | 22 |
| `MaxPool3d((2, 1), strides=(2, 2))` on 8 frames of 12x12x4 | 1167 | 3.03 ns | 0 | 5 775 | 5 015 | 9 |

A network `Conv3d -> MaxPool3d -> Conv3d (ring-shared, depth_padding="same") ->
Flatten -> Dense` was co-simulated in RTL in four configurations (`Resource`
RF=1, `Resource` RF=4 with `Dataflow`, `Latency` RF=1, `Latency` RF=4): the RTL
gives the C simulation's values each time, and synthesis plus co-simulation take
about two minutes. (The earlier single-kernel 3D export never finished a
synthesis.) `tests/test_hex_3d_csim.py` compares the C simulation with Keras.

The depth stage has one memory per frame of delay, the channels of a pixel packed
in one word. The stream hls4ml puts after it is as deep as the whole output
(`D_out * H * W` tokens of `depth_size * C` values) and can take more block RAM
than the delay line itself: hls4ml's FIFO depth optimization (`fifo_opt`) shrinks
it.

What cannot follow a 3D layer directly, because hls4ml 1.3.0 has nothing for a
`(D, H, W, C)` tensor: `BatchNormalization` (hls4ml would read its scale and bias
out of bounds and give wrong values without an error) and `Concatenate`;
`patch_model_for_hls` refuses both. `Dense` and the global poolings on that
tensor are refused by hls4ml itself. Activations, `Add`, `Flatten` and `Reshape`
are fine: reshape to `(D*H, W, C)` or flatten first, or fold the normalization
into the convolution before it.

## Continual mode: one frame at a time

`to_continual(model)` turns a 3D model made for clips into one that reads a stream, one packet of frames (one frame by
default) per call. Its export is a firmware that keeps the older frames in registers from one call to the next, for a
trigger that has to take a frame per clock cycle. It is for **`io_parallel` only**, hence for small grids:

```python
frozen, types = hgly.freeze(model)  # a quantized model first: the frames are kept after the input quantizer
stream = hgly.to_continual(frozen)
hls_ready = patch_model_for_hls(stream)

config = hls4ml.utils.config_from_keras_model(hls_ready, granularity="name", backend="Vitis")
for layer in config["LayerName"].values():
    layer.update(ReuseFactor=1, ParallelizationFactor=24 * 24)  # every pixel at once: a frame per cycle
```

- **`ParallelizationFactor` at the number of output pixels or more, on every hex layer, gives one packet per cycle.**
  With less, a packet takes `ReuseFactor * pixels / ParallelizationFactor` cycles; `check_hls_config` says how many.
- **An event is a packet of the stream.** The state stays between two events, and between two calls of
  `hls_model.predict`: the C simulation goes on where it stopped. It starts at zero when the library is loaded, and in
  the FPGA when it is configured. No reset clears it: ignore the first `stream.warmup_packets` outputs after a
  break in the stream.
- **With `share_neighbors`, what is kept is the sum over each ring**, computed once when the frame arrives. The export
  of such a `Conv3d` is three layers: `<name>_ringsum`, `<name>_depth` (the frames) and `<name>_linebuffer` (the
  weights). Their types are exact in the HGQ2 flow; without quantizers, `check_hls_config` gives the widths that `auto`
  leads to, and the `result` type of `<name>_ringsum` is the one to limit first: it is the one kept for every frame.
- **At a packet per cycle, `<name>_depth` and `<name>_linebuffer` become one kernel** during the conversion, with the
  frames of a pixel in one word: `<name>_depth` is then not in the converted model. It is what makes a 24x24 grid
  possible: with a variable per value, Vitis HLS took more than 11 GB and had not begun to schedule after a
  quarter of an hour. The frames kept for a pixel, with those of the packet, must fit in 1024 bits; beyond, the two
  kernels stay apart.

Measured on `Conv3d(filters, (5, 1), share_neighbors="ring", use_bias=False)`, 4-bit input, one frame per cycle at
4 ns: counts of Vivado 2024.2 on an Artix-7 (`xc7a200tfbg676-3`), the core alone, routed unless said otherwise. The
RTL co-simulation gave the values of the Keras model on 40 consecutive frames, in every row:

| pixels | filters | weights | LUT | FF | DSP | latency (cycles) | slack (ns) |
|---|---|---|---|---|---|---|---|
| 144 | 1 | ±2^-k | 11 890 | 26 121 | 0 | 4 | +0.084 |
| 144 | 4 | ±2^-k | 40 162 | 75 381 | 0 | 6 | +0.095 |
| 144 | 4 | 5 bits | 69 891 | 120 238 | 288 | 7 | +0.038 (`clock_uncertainty="40%"`) |
| 432 | 1 | ±2^-k | 39 387 | 116 057 | 0 | 6 | +0.103 |
| 432 | 2 | ±2^-k | 62 644 | 98 740 | 0 | 4 | +0.046 |
| 432 | 4 | ±2^-k | 123 143 | 235 985 | 0 | 6 | synthesis only: too large for this part |

- **Weights that are powers of two cost no multiplier**, and take a little over half the LUTs of 5-bit ones.
  [`PowerOfTwo`](quantization.md#weights-that-are-powers-of-two) trains them.
- **The LUTs that Vitis HLS estimates are about three to four times what Vivado finds** for these designs: judge the
  size after Vivado.
- **The slowest paths are mostly wires.** The figures above need the stronger directives of Vivado (`place_design
  -directive ExtraNetDelay_high`, then `phys_opt_design` and `route_design -directive AggressiveExplore`), except the
  one with 2 filters. When the timing still fails, give `clock_uncertainty="40%"` to `convert_from_keras_model` (27% by
  default): Vitis HLS puts less logic between two registers, for some 20 % more registers here.
- The number of registers does not follow the number of filters: Vitis HLS chooses the depth of the pipeline.
- A co-simulation opens a file per port. Beyond 1024 ports, raise the limit first (`ulimit -n 65536`), or it stops on
  `Error on TV file`.

## Weights that change while the circuit runs

With hls4ml 1.4, the weights of a hexagonal convolution can be ports of the circuit instead of constants: the same
bitstream then runs other weights, for another field, another night or another training. `loadable_weights` declares
them, with **the values that a port can be given**:

```python
from keras_hexagdly.hls4ml_ext import loadable_weights

config = hls4ml.utils.config_from_keras_model(hls_ready, granularity="name", backend="Vitis")
for layer in config["LayerName"].values():
    layer.update(ReuseFactor=1, ParallelizationFactor=24 * 24)
loadable_weights(config, hls_ready, "conv", hgly.PowerOfTwo(largest=-1, smallest=-7))  # 0, or +-1/128 ... +-1/2
```

- **The values are `PowerOfTwo(largest, smallest)` or a type such as `"fixed<8,1>"`.** The accumulator and the result are
  sized for the largest sums that these values can give, not for those of the weights in the model, which are only the
  first ones: any weights of the declared range give the values of Keras. A model whose weights do not fit is refused.
- **`bias="fixed<...>"` makes the bias a port too.** Without it, the bias stays a constant.
- It needs `io_type="io_parallel"`, `backend="Vitis"` and `ReuseFactor=1`. Pooling and the other layers do not change.
- The C simulation computes with the weights of the model.

**The weights are kept in banks**, by the wrapper that hls4ml generates around the synthesized circuit:

```python
from hls4ml.contrib.parameter_banks import package

hls_a.build(csim=False, synth=True)         # hls_a, hls_b: two models, converted with the same settings
package(hls_a, n_banks=2, banks=[hls_a, hls_b])   # prj/parameter_banks: the Verilog to put in the design
```

Its input `bank_id` chooses the weights, and its ports `ld_*` write one weight per cycle in a bank. In RTL simulation, a
convolution of 2 filters on an 8x8 grid, one frame per cycle at 4 ns, gave the 7,680 values of Keras for three models:
two in the banks, and a third loaded in place of the first.

- **Weights are switched and loaded between frames only**: the wrapper waits until the circuit is empty. In that
  simulation a switch cost 17 cycles (68 ns), and loading the 20 weights, then switching, 37 (148 ns). A load asked for
  while the circuit runs is refused (`ld_reject`) and changes nothing. The frames that come in the meantime have to be
  kept in front of the circuit, or are lost.
- **A continual layer keeps its frames through a switch**: the first output after it already uses the new weights on
  every frame, without a warm-up.

**What it costs.** A constant ±2^-k is only wires; a loaded one is a shifter, and its sums cannot be simplified. For one
`(5, 1)` layer over 144 pixels, 4-bit input, one frame per cycle at 4 ns, on an Artix-7 (`xc7a200tfbg676-3`), with 0
wrong values in the RTL co-simulation of 40 frames:

| weights | LUT | FF | DSP | latency (cycles) | slack (ns) |
|---|---|---|---|---|---|
| constant, ±2^-k | 11 890 | 26 121 | 0 | 4 | +0.084 |
| loaded, `PowerOfTwo(-1, -4)` | 40 371 | 43 658 | 0 | 13 | +0.127 |
| loaded, `PowerOfTwo(-1, -7)` | 46 883 | 46 958 | 0 | 15 | +0.096 |
| loaded, 5 bits | 32 610 | 41 188 | 740 (all) | 9 | -1.890: too slow |

Four filters with `PowerOfTwo(-1, -7)` took 203 597 LUT in synthesis, against 40 162 with constants: more than this part
has. **Load the weights of the few filters that need it, and keep the others constant**, in a layer of their own.

## Accumulator width

The accumulator of an exported hex convolution keeps, by default, the fractional bits of the finer of the
weights and the input, and has the integer bits of the largest sum, the carry of a non-zero bias included;
`config["Model"]["ExactAccumulator"] = True` keeps all the fractional bits of each product
instead (`f_weight + f_input`), so the C simulation of a quantized model equals its Keras model bit for
bit. It makes the accumulator wider, and that costs logic.

Vitis HLS 2024.2 estimates for one 12x12 convolution, 8 channels to 16, the same on-grid random weights in
every run, `io_stream`, `Strategy='Latency'`, reuse factor 1, `xc7vx485tffg1927-2` (XC7VX485T-2FFG1927C),
5 ns. The square row is hls4ml's own `Conv2D` 3x3 (`padding="same"`, 9 taps instead of the hexagon's 7),
given the same accumulator type as the hex layer's default one, so that only the geometry and the kernel
differ. These figures were measured before version 0.7.3, which gives the default accumulator one more integer
bit for the carry of the bias (`<17,12>` instead of `<16,11>` in the first row):

| types (input / weight) | layer | accumulator | LUT | FF | DSP | BRAM_18K | latency (cycles) |
|---|---|---|---|---|---|---|---|
| `<6,3>` / `<7,2>` | hex, default | `<16,11>` | 38 989 | 40 018 | 0 | 14 | 195 |
| | hex, `Dataflow` | `<16,11>` | 40 151 | 39 060 | 0 | 33 | 194 |
| | hex, exact | `<20,12>` | 38 152 | 47 338 | 130 | 14 | 195 |
| | square 3x3 | `<16,11>` | 43 589 | 40 291 | 0 | 17 | 207 |
| `<10,4>` / `<9,3>` | hex, default | `<19,13>` | 54 354 | 53 049 | 0 | 19 | 195 |
| | hex, `Dataflow` | `<19,13>` | 55 230 | 52 156 | 0 | 51 | 194 |
| | hex, exact | `<26,14>` | 46 417 | 74 660 | 272 | 19 | 195 |
| | square 3x3 | `<19,13>` | 66 600 | 56 085 | 0 | 24 | 207 |
| `<16,6>` / `<16,6>` | hex, default | `<28,18>` | 38 584 | 126 550 | 755 | 28 | 196 |
| | hex, `Dataflow` | `<28,18>` | 39 193 | 123 690 | 755 | 78 | 194 |
| | hex, exact | `<39,19>` | 116 642 | 238 235 | 925 | 28 | 199 |
| | square 3x3 | `<28,18>` | 46 107 | 144 452 | 971 | 36 | 207 |

Against the square layer the hex layer has the cost its 7 taps promise: **755 DSPs against 971 (0.78 =
7/9)** with the wide types, 11 to 18 % fewer LUTs, 1 to 12 % fewer flip-flops and 18 to 22 % fewer BRAMs,
and a latency of 195 cycles (14 x 13 pixel iterations: the 12x12 image plus the rows and columns that flush
the pipeline) against 207. The `Dataflow` kernel reaches the same latency
as the default one on this layer: it was designed for larger ones. Its extra BRAM (the stream between its two
processes) was measured before that stream became a shift register, which removes it.

With narrow types the exact accumulator mostly moves work from LUTs to DSPs and flip-flops; with wide
types it triples the LUTs. The latency and the clock are about the same. These are synthesis estimates,
not results after place and route, for dense weights: pruned weights (a weight at 0 bit is a
multiplication that is not built) should lower the difference, which was not measured. It is therefore
off by default and meant for checking that the firmware does what the trained model does; the
`AccumPrecision` of a single layer is available when only some layers need it.

## What hls4ml 1.4 adds

The hexagonal layers give the same Verilog with hls4ml 1.3.1 and 1.4.0: the version changes what can be built around
them, not their cost. With 1.4:

- [Weights that change while the circuit runs](#weights-that-change-while-the-circuit-runs).
- **Branches with different input quantizers**, in `io_stream` too: see the
  [quantization guide](quantization.md#export-to-hls4ml-the-types-derived-by-hls4ml).
- **Recurrent layers after a hexagonal one**: `LSTM` and `SimpleRNN`, in addition to `GRU`. With 1.3.1 the `LSTM` did not
  compile, and the `SimpleRNN` was left out of the firmware without a message. Do not name the layer `recurrent`: the
  C++ would not compile.
- **`Conv2DTranspose`** after a hexagonal layer, and **`Strategy="Fused"`** for the `Dense` layers at the end.
- **`backend="VitisUnified"`**, for a whole board (ZCU102, KV260, Alveo): see
  [other backends](#other-backends-and-split-models).
- **Place and route from Python**: `hls_model.build(synth=True, pnr=True)` runs Vivado to the end, and the report has the
  final figures under `VivadoImplReport`. Two convolutions, a pooling and a `Dense` on a 10x8 grid took 21 320 LUT with
  0.30 ns to spare at 5 ns (`xc7a200tfbg676-3`), where Vitis HLS had estimated 33 619 LUT.

In `io_stream`, `config["Flows"] = ["vitis:fifo_depth_optimization"]` sizes the FIFOs between the layers from a
co-simulation, with 1.3 as well (it needs `input_data_tb` and Vitis HLS during the conversion). On that same network it
brought them from 80 places to 2 after the first convolution, and the estimated memories from 41 to 17 BRAM_18K. The RTL
gave the same values.

`tests/test_hls4ml_1_4_csim.py` compares these layers with Keras.

## Other backends and split models

The layers also export with `backend="VivadoAccelerator"`, and with `backend="VitisUnified"` of hls4ml 1.4, which replaces
it for the ZCU102, the KV260 and the Alveo boards. Both were checked in C simulation only, not on a board. hls4ml 1.4 warns
that `Vivado` and `VivadoAccelerator` will be removed: start new designs with `Vitis` or `VitisUnified`.

A Vitis model can be split with hls4ml's `MultiModelGraph.from_model_graph(hls_model, [names])`, at a hex layer too
(`conv1_linebuffer`...). To stitch the parts in Vivado and simulate the result, four things of hls4ml 1.3.0 get in
the way; the first three happen with `Conv2D` as well:

- **`FileNotFoundError: hls4ml logo not found`** when hls4ml comes from pip: `build(stitch_design=True)` looks for an
  image that the package does not contain. Skip that step, which only decorates the Vivado blocks:

  ```python
  from hls4ml.model.graph import MultiModelGraph

  parts = MultiModelGraph.from_model_graph(hls_model, ["conv2_linebuffer"])
  parts._replace_logos = lambda: None
  parts.build(csim=False, export=True, stitch_design=True)
  ```

- **Outputs that are all zero** in `predict(x, sim="rtl")`: the Verilog test bench is wrong when the input type is not
  as wide as its port. 24 bits gave zeros, 32 bits work.
- **No result** from `predict(x, sim="rtl")` in `io_parallel` (`KeyError: 'BehavSimResults'`).
- **`No matching input ap_vld port`** while stitching in `io_parallel`: a layer leaves some of its inputs unused, as a
  hex pooling with a stride does. Split elsewhere.

In `io_stream`, three parts stitched this way gave the values of Keras in RTL simulation.

## Checking the RTL

A C simulation can be right and the RTL wrong. Run the co-simulation of hls4ml (`build(cosim=True, validation=True)`)
on a design before relying on it, with several different events, and give **both** `input_data_tb` and
`output_data_tb` to `convert_from_keras_model`: with the inputs alone, hls4ml's test bench simulates zeros.
`tests/smoke_cosim_dataflow.py` does it on a small network (needs Vitis HLS), for the kernels of both `io_type`s, and
with `--continual` for a network that keeps frames from one event to the next.
