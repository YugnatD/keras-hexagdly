"""The io_parallel kernels of the hex layers: C simulation against Keras, and what hls4ml generates.

C simulation does not validate a kernel by itself (a `rewind` in the convolution passed every test
here and gave a wrong RTL): after a change in the kernels, run
``python tests/smoke_cosim_dataflow.py OUT_DIR --parallel 2 --reuse 4,8`` and ``--reuse 1,1``.
The 3D layers are in test_hex_3d_csim.py.
"""

import shutil

import numpy as np
import pytest

hls4ml = pytest.importorskip("hls4ml")
keras = pytest.importorskip("keras")

import keras_hexagdly as hgly  # noqa: E402
from keras_hexagdly.hls4ml_ext import check_hls_config, patch_model_for_hls  # noqa: E402
from keras_hexagdly.hls4ml_handler import register_hex_gather_layers  # noqa: E402

needs_gxx = pytest.mark.skipif(shutil.which("g++") is None, reason="C simulation needs g++")


def on_a_grid(model, seed=0):
    """Weights that are multiples of 1/64: exact in the types used here."""
    rng = np.random.default_rng(seed)
    for weight in model.weights:
        weight.assign(np.round(rng.uniform(-1, 1, weight.shape) * 64) / 64)
    return model


def convert(tmp_path, model, reuse=1, pixels=1, strategy="Latency"):
    register_hex_gather_layers("Vitis")
    patched = patch_model_for_hls(model)
    config = hls4ml.utils.config_from_keras_model(
        patched, granularity="name", backend="Vitis", default_precision="ap_fixed<40,16>"
    )
    config["Model"].update(Strategy=strategy, ReuseFactor=reuse)
    for layer in patched.layers:
        config["LayerName"].setdefault(layer.name, {}).update(
            Strategy=strategy, ReuseFactor=reuse, ParallelizationFactor=pixels
        )
    return hls4ml.converters.convert_from_keras_model(
        patched,
        hls_config=config,
        io_type="io_parallel",
        backend="Vitis",
        output_dir=str(tmp_path / "prj"),
        part="xc7vx485tffg1927-2",
        clock_period=5,
        project_name="m",
    )


@needs_gxx
@pytest.mark.parametrize(
    "kernel_size, strides, share, strategy, reuse, pixels",
    [
        (1, 1, False, "Latency", 1, 1),
        (2, 1, "ring", "Resource", 1, 4),
        (1, 2, False, "Latency", 5, 1),  # 5 does not divide the 14 inputs of the products
        (1, 1, "sym", "Latency", 3, 6),
        (2, 3, False, "Resource", 4, 1),
        (1, 1, False, "Latency", 2, 42),  # every pixel at once: the `pipeline` style of hls4ml
    ],
)
def test_convolution_and_pooling_equal_keras(
    tmp_path, kernel_size, strides, share, strategy, reuse, pixels
):
    inputs = keras.Input((6, 7, 2))
    x = hgly.Conv2d(3, kernel_size, strides=strides, share_neighbors=share, name="conv")(inputs)
    model = on_a_grid(keras.Model(inputs, hgly.MaxPool2d(1, 1, name="pool")(x)))
    rng = np.random.default_rng(1)
    data = (np.round(rng.uniform(-1, 1, (4, 6, 7, 2)) * 64) / 64).astype("float32")
    hls_model = convert(tmp_path, model, reuse, pixels, strategy)
    hls_model.compile()
    expected = model.predict(data, verbose=0)
    np.testing.assert_allclose(hls_model.predict(data).reshape(expected.shape), expected, atol=1e-5)


def _generated(tmp_path, reuse, pixels):
    inputs = keras.Input((8, 8, 2))
    model = keras.Model(inputs, hgly.Conv2d(4, 1, name="conv")(inputs))
    convert(tmp_path, model, reuse, pixels).write()
    firmware = tmp_path / "prj" / "firmware"
    return (firmware / "m.cpp").read_text(), (firmware / "parameters.h").read_text()


@pytest.mark.parametrize("reuse, pixels, folded", [(1, 1, "false"), (7, 8, "true")])
def test_a_model_of_hex_layers_computes_its_pixels_one_group_at_a_time(
    tmp_path, reuse, pixels, folded
):
    """hls4ml only looked at its own convolutions to choose the style: a model with hex layers
    alone was pipelined as a whole, with every product in parallel (2875 DSP instead of 52)."""
    top, parameters = _generated(tmp_path, reuse, pixels)
    assert "#pragma HLS DATAFLOW" in top and "#pragma HLS PIPELINE" not in top
    assert f"n_pixels     = {pixels};" in parameters
    assert f"n_partitions = {64 // pixels};" in parameters
    assert f"folded       = {folded};" in parameters


def test_every_pixel_at_once_keeps_the_pipeline_style(tmp_path):
    top, parameters = _generated(tmp_path, 1, 64)
    assert "#pragma HLS PIPELINE" in top
    assert "n_partitions = 1;" in parameters


def test_check_hls_config_warns_about_grids_too_large_for_io_parallel():
    def patched(size):
        inputs = keras.Input((size, size, 4), name="x")
        return patch_model_for_hls(keras.Model(inputs, hgly.Conv2d(8, 1, name="conv")(inputs)))

    config = {"Model": {"Strategy": "Latency", "ReuseFactor": 1}}
    assert check_hls_config(config, patched(8), io_type="io_parallel") == []
    with pytest.warns(UserWarning, match="io_stream"):
        (issue,) = check_hls_config(config, patched(40), io_type="io_parallel")
    assert "conv_linebuffer 12800" in issue
    with pytest.raises(ValueError, match="io_type"):
        check_hls_config(config, patched(8), io_type="parallel")
