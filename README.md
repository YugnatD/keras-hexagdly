# keras-hexagdly

Hexagonal convolution and pooling layers for [Keras 3](https://keras.io) (TensorFlow, JAX or PyTorch), with
quantization-aware training and an FPGA export.

This is a port of [HexagDLy](https://github.com/ai4iacts/hexagdly), written for PyTorch by Tim Lukas Holch and
Constantin Steppa (ai4iacts). It reproduces HexagDLy's hexagonal addressing scheme and sub-kernel decomposition
exactly (cross-checked against the upstream package in
[hexagdly-oracle](https://github.com/YugnatD/hexagdly-oracle)), in a channels-last (`NHWC` / `NDHWC`) layout.

What it adds to HexagDLy:

- **[Weight sharing](#weight-sharing-share_neighbors)** (`share_neighbors`): cells of a kernel share their weights,
  in three symmetric patterns.
- **[Quantization-aware training](#quantization-aware-training)** with HGQ2: `QConv2d` and friends.
- **[FPGA export](#fpga-export)** through hls4ml, 2D and 3D.
- **`AvgPool2d`**, over the same window as `MaxPool2d`.
- **`depth_padding="same"`** on `Conv3d`: the depth (time) axis keeps its length.
- **[Continual mode](#reading-a-stream-frame-by-frame)** (`to_continual`): a 3D model trained on clips reads a stream
  frame by frame, without computing the older frames again, in Keras and on the FPGA.
- **[Weights that change while the circuit runs](https://github.com/YugnatD/keras-hexagdly/blob/main/guides/hls4ml.md#weights-that-change-while-the-circuit-runs)**
  (`loadable_weights`): several sets of weights in one FPGA design, or new ones loaded into it.
- **[Kernel sizes as square widths](#kernel-size-in-rings-or-in-pixels)** (`kernel_size_unit="pixels"`), and a true 1x1.
- **Keras arguments**: the layers take the keyword arguments of `Conv2D`, `MaxPool2D` and `AveragePooling2D`.

## Installation

```
pip install keras-hexagdly          # the layers
pip install keras-hexagdly[qat]     # + quantization-aware training (HGQ2, Python >= 3.10)
pip install keras-hexagdly[hls]     # + FPGA export (hls4ml 1.3 or 1.4, Python >= 3.10)
```

Install the Keras backend of your choice yourself (`tensorflow`, `jax` or `torch`). With JAX 0.12, add `scipy`: Keras
needs it and JAX no longer installs it.

## Usage

```python
import keras
import keras_hexagdly as hgly

inputs = keras.Input((21, 21, 1))  # channels last: (H, W, C)
x = hgly.Conv2d(filters=32, kernel_size=1, activation="relu")(inputs)
x = hgly.MaxPool2d(pool_size=1, strides=2)(x)
outputs = keras.layers.Dense(2)(keras.layers.Flatten()(x))
model = keras.Model(inputs, outputs)
```

The data must already be on the square-tensor layout of HexagDLy (zig-zag columns): the
[addressing scheme notebook](https://github.com/YugnatD/keras-hexagdly/blob/main/notebooks/keras_hexagdly_addressing_scheme.ipynb) shows how to get there from raw
detector coordinates.

| | 2D | 3D (depth or time, then the hexagon) |
|---|---|---|
| convolution | `Conv2d` | `Conv3d` |
| with your own fixed kernels | `Conv2d_CustomKernel` | `Conv3d_CustomKernel` |
| pooling | `MaxPool2d`, `AvgPool2d` | `MaxPool3d` |

The arguments follow Keras, so one model can switch between a hexagonal and a square grid:

```python
if hexagonal:
    conv_cls, pool_cls = hgly.Conv2d, hgly.MaxPool2d
else:
    conv_cls, pool_cls = keras.layers.Conv2D, keras.layers.MaxPool2D
```

Differences to know about:

- `kernel_size` counts rings by default: `1` is the 7-cell hexagon ([below](#kernel-size-in-rings-or-in-pixels)).
- `padding` only accepts `"same"`: the hex grid is always padded, and the output size depends only on the stride.
- For `Conv2d`, pass anything after `strides` by keyword: its fourth positional argument is `use_bias`.
- `MaxPool2d` pads the border with zeros, like HexagDLy, where `keras.layers.MaxPool2D` ignores the cells outside the
  grid. A window that overlaps the border never returns less than 0. Nothing changes after a ReLU.
- The PyTorch-style names (`in_channels`, `out_channels`, `stride`, `bias`) were removed in 0.4.0 and raise an error.

### Weight sharing: `share_neighbors`

On `Conv2d` and `Conv3d`. Cells of the kernel that share a weight reduce the number of parameters and impose a
symmetry on the learned kernel. For `kernel_size=2` (19 cells):

| `share_neighbors="ring"` | `share_neighbors="diag"` | `share_neighbors="sym"` |
|:---:|:---:|:---:|
| ![ring](https://raw.githubusercontent.com/YugnatD/keras-hexagdly/main/figures/share_ring_k2.png) | ![diag](https://raw.githubusercontent.com/YugnatD/keras-hexagdly/main/figures/share_diag_k2.png) | ![sym](https://raw.githubusercontent.com/YugnatD/keras-hexagdly/main/figures/share_sym_k2.png) |
| **3 weights**: cells at the same distance from the center share one (concentric rings). | **10 weights**: opposite (antipodal) cells share one. | **10 weights**: adjacent pairs, 60 degrees apart, share one. |

```python
hgly.Conv2d(filters=3, kernel_size=2, share_neighbors="ring")
```

| | no sharing | `"ring"` | `"diag"` | `"sym"` |
|---|---|---|---|---|
| `kernel_size=1` (7 cells) | 7 | 2 | 4 | 4 |
| `kernel_size=2` (19 cells) | 19 | 3 | 10 | 10 |

`"ring"` gives exact 6-fold rotational symmetry and works at any kernel size. `"diag"` and `"sym"` are defined up to
`kernel_size=2`, as in [pytorch-hexagdly](https://github.com/YugnatD/pytorch-hexagdly). `True` is an alias of `"ring"`.

### Kernel size, in rings or in pixels

With the default `kernel_size_unit="rings"`, `kernel_size=1` is a cell and its six neighbours, `2` the 19-cell
hexagon, and `0` a plain 1x1. `kernel_size_unit="pixels"` reads the number as the width of a square kernel instead
(radius = `kernel_size // 2`), so the same architecture has a comparable receptive field on both grids, as in
[indexedconv](https://github.com/IndexedConv/IndexedConv)'s `MaskedConv2d`:

```python
hgly.Conv2d(filters=32, kernel_size=3, kernel_size_unit="pixels")  # the 7-cell hexagon
hgly.Conv2d(filters=32, kernel_size=1, kernel_size_unit="pixels")  # a plain 1x1, no neighbours
```

A hexagonal window only exists for odd widths: an even one is rounded **up** (`2` gives the window of `3`) with a
`UserWarning`. The pooling layers take the same argument, for `pool_size`. In 3D only the hexagonal element of the
`(depth, hex)` size follows the unit.

### 3D convolution over depth or time

```python
hgly.Conv3d(filters=8, kernel_size=(3, 1), depth_padding="same")  # output depth == input depth
```

The default, `"valid"`, is the behaviour of HexagDLy: the output is shorter by `depth - 1`.

### Reading a stream frame by frame

A model trained on clips of 5 frames computes everything again when the clip moves on by one frame. `to_continual`
makes a model with the same weights that is given the new frame only, and keeps from the older ones what it still needs:

```python
clip_model = keras.Sequential([keras.Input((5, 24, 24, 1)), hgly.Conv3d(4, (5, 1), share_neighbors="ring")])
stream_model = hgly.to_continual(clip_model)
y = stream_model.predict(frames[:, None])  # frames: (T, 24, 24, 1); y[t] is for the clip that ends with frame t
```

**The batch axis is time**: the batches are consecutive packets of one stream, and a call goes on where the one before
stopped. `reset_history(stream_model)` starts another stream; the first `stream_model.warmup_packets` outputs of a
stream depend on frames from before its start, and are to be ignored. Train the clip model, not this one.

### Weights from PyTorch

Weights trained with [pytorch-hexagdly](https://github.com/YugnatD/pytorch-hexagdly) can be loaded with
[`keras_hexagdly.torch_interop`](https://github.com/YugnatD/keras-hexagdly/blob/main/src/keras_hexagdly/torch_interop.py), without installing torch if the state
dict is saved as `.npz`. See the [example notebook](https://github.com/YugnatD/keras-hexagdly/blob/main/notebooks/pytorch_to_keras_example.ipynb).

## Quantization-aware training

Each layer has a quantized version (`QConv2d`, `QConv3d`, `QMaxPool2d`, `QMaxPool3d`, `QAvgPool2d`, and the custom
kernel ones) that takes [HGQ2](https://github.com/calad0i/HGQ2) quantizers, and trains with the rounding it will have
in fixed point. The bit widths can be learned, or the weights kept to powers of two (`kq_conf=hgly.PowerOfTwo()`), which
need no multiplier in an FPGA.

```python
from hgq.quantizer import QuantizerConfig
from hgq.regularizers import MonoL1

# start at 8 bits per weight; the L1 term pushes the bit widths down
weights = QuantizerConfig("kbi", "weight", k0=1, b0=8, i0=2, br=MonoL1(1e-5))

inputs = keras.Input((24, 24, 8))
x = hgly.QConv2d(16, kernel_size=1, kq_conf=weights, enable_ebops=False, name="hex0")(inputs)
model = keras.Model(inputs, keras.layers.Dense(1)(keras.layers.Flatten()(x)))
# ... compile and fit as usual, then:
frozen, types = hgly.freeze(model)  # plain layers with the quantized values, and their ap_fixed types
```

The [quantization guide](https://github.com/YugnatD/keras-hexagdly/blob/main/guides/quantization.md) covers the quantizers, the cost of a model in EBOPs, and the export
to hls4ml, where the C simulation equals the Keras model bit for bit.

## FPGA export

```python
import hls4ml
from keras_hexagdly.hls4ml_ext import check_hls_config, hex_reuse_config, patch_model_for_hls
from keras_hexagdly.hls4ml_handler import register_hex_gather_layers

register_hex_gather_layers("Vitis")
hls_ready = patch_model_for_hls(model)

config = hls4ml.utils.config_from_keras_model(hls_ready, granularity="name", backend="Vitis")
hex_reuse_config(config, hls_ready)  # a ReuseFactor for each hex layer
check_hls_config(config, hls_ready, io_type="io_stream")  # warns about settings that synthesise badly

hls_model = hls4ml.converters.convert_from_keras_model(
    hls_ready, hls_config=config, io_type="io_stream", backend="Vitis", output_dir="prj"
)
hls_model.compile()
```

| | `io_stream` | `io_parallel` |
|---|---|---|
| `Conv2d`, `MaxPool2d` | **supported** | supported, small grids |
| `Conv3d`, `MaxPool3d` | **supported (experimental)** | experimental, small grids |
| a model that reads a stream (`to_continual`) | not supported | experimental, small grids, up to a frame per cycle |
| `AvgPool2d` | not supported | not supported |

`io_stream` keeps only a few rows of the image in memory and is the one to use; `io_parallel` is for small grids. The
[hls4ml guide](https://github.com/YugnatD/keras-hexagdly/blob/main/guides/hls4ml.md) covers the settings (reuse factor, latency, widths), measured resources, the 3D
layers, split models, and the faults of hls4ml to know about.

## Notebooks

| notebook | |
|---|---|
| [2d_example](https://github.com/YugnatD/keras-hexagdly/blob/main/notebooks/keras_hexagdly_2d_example.ipynb) | first steps: convolution, pooling, `share_neighbors`, `depth_padding` |
| [addressing_scheme](https://github.com/YugnatD/keras-hexagdly/blob/main/notebooks/keras_hexagdly_addressing_scheme.ipynb) | from hexagonal detector coordinates to the tensor layout of the layers |
| [custom_kernels_example](https://github.com/YugnatD/keras-hexagdly/blob/main/notebooks/keras_hexagdly_custom_kernels_example.ipynb) | a Gaussian smoothing kernel with `Conv2d_CustomKernel` |
| [cnn_example](https://github.com/YugnatD/keras-hexagdly/blob/main/notebooks/keras_hexagdly_cnn_example.ipynb) | a small CNN that classifies toy hexagonal shapes |
| [hex_vs_square](https://github.com/YugnatD/keras-hexagdly/blob/main/notebooks/keras_hexagdly_hex_vs_square.ipynb) | hexagonal against square kernels: parameters, time, accuracy |
| [qat_hgq2_to_hls4ml](https://github.com/YugnatD/keras-hexagdly/blob/main/notebooks/keras_hexagdly_qat_hgq2_to_hls4ml.ipynb) | quantization-aware training, `freeze`, hls4ml, and the resources against a uniform precision |
| [hls4ml_export](https://github.com/YugnatD/keras-hexagdly/blob/main/notebooks/keras_hexagdly_hls4ml_export.ipynb) | a trained CNN to an hls4ml project, synthesis and RTL co-simulation |
| [cta_lst_hexconv_gamma_vs_noise](https://github.com/YugnatD/keras-hexagdly/blob/main/notebooks/cta_lst_hexconv_gamma_vs_noise.ipynb) | a 3D CNN on LST camera images: gamma-ray showers against noise (needs `ctapipe`) |
| [pytorch_to_keras_example](https://github.com/YugnatD/keras-hexagdly/blob/main/notebooks/pytorch_to_keras_example.ipynb) | train in PyTorch, reload here, compare the outputs (in French) |

The first five are ported from [HexagDLy's](https://github.com/ai4iacts/hexagdly/tree/master/notebooks).

## Performance

For one layer on an RTX 3090 Ti, against PyTorch HexagDLy: compiled, as `model.fit` and `model.predict` do, JAX is 1.1
to 3.1 times faster and TensorFlow about as fast (0.6 to 1.1 times). The torch backend is 1.0 to 1.5 times faster on
large inputs and 1.5 to 2.7 times slower on small ones. Layers called eagerly in JAX or TensorFlow are 4 to 30 times
slower: compile them.

On the torch backend, leave `jit_compile=True` off: it made a small CNN slower on the one GPU where it was tried, with
square convolutions as well. Tables and method: [benchmarks/](https://github.com/YugnatD/keras-hexagdly/tree/main/benchmarks).

## Development

```
git clone https://github.com/YugnatD/keras-hexagdly
git clone https://github.com/YugnatD/hexagdly-oracle
cd keras-hexagdly
pip install -e .[dev,qat,hls] hexagdly torch
KERAS_BACKEND=torch pytest tests/
PYTHONPATH=../hexagdly-oracle/src pytest ../hexagdly-oracle/tests/
```

`tests/` holds what is local to this package. [hexagdly-oracle](https://github.com/YugnatD/hexagdly-oracle), shared with
[pytorch-hexagdly](https://github.com/YugnatD/pytorch-hexagdly), holds the hand-verified outputs, the comparison with
upstream and most of the export tests. The [CI](https://github.com/YugnatD/keras-hexagdly/blob/main/.github/workflows/test.yml) runs both on the three
backends and three Python versions.

On a GPU with the torch backend, convolutions run in TF32 (about 1e-3 relative precision) unless
`torch.backends.cudnn.allow_tf32 = False`, which is enough to fail the equality tests. The library never changes that
setting.

## License and citation

MIT, see [LICENSE](https://github.com/YugnatD/keras-hexagdly/blob/main/LICENSE). This is a derivative work of HexagDLy (Copyright (c) 2018 ai4iacts): see
[NOTICE.md](https://github.com/YugnatD/keras-hexagdly/blob/main/NOTICE.md) for the attribution and how to cite it. Changes are listed in the
[changelog](https://github.com/YugnatD/keras-hexagdly/blob/main/CHANGELOG.md).
