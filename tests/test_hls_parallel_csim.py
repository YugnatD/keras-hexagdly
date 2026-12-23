"""The io_parallel kernels of the hex layers: C simulation against Keras, and what hls4ml generates.

C simulation does not validate a kernel by itself (a `rewind` in the convolution passed every test
here and gave a wrong RTL): after a change in the kernels, run
``python tests/smoke_cosim_dataflow.py OUT_DIR --parallel 2 --reuse 4,8`` and ``--reuse 1,1``.
The 3D layers are in test_hex_3d_csim.py.
"""

import shutil
import subprocess

import numpy as np
import pytest

hls4ml = pytest.importorskip("hls4ml")
keras = pytest.importorskip("keras")

import keras_hexagdly as hgly  # noqa: E402
from keras_hexagdly.hls4ml_ext import check_hls_config, patch_model_for_hls  # noqa: E402
from keras_hexagdly.hls4ml_handler import (  # noqa: E402
    _shifting_window,
    register_hex_gather_layers,
)
from keras_hexagdly.indexed import build_neighbor_table  # noqa: E402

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


@pytest.mark.parametrize("frames", [1, 3])
@pytest.mark.parametrize("size", [1, 2, 3])
@pytest.mark.parametrize("rows, cols", [(6, 7), (8, 8), (5, 4), (4, 1)])
def test_the_shifting_window_reads_the_neighbor_table(rows, cols, size, frames):
    """What hex_lb_gather does, on the pixel numbers: load the window, shift it by n_pixels at each
    partition with n_pixels new pixels at its end, read each tap at one of two positions."""
    layer = hgly.Conv2d(1, size)
    layer.build((None, rows, cols, 1))
    frame, _, _ = build_neighbor_table(layer, rows, cols)
    n_in = rows * cols
    table = np.concatenate([np.where(frame < 0, -1, frame + f * n_in) for f in range(frames)])
    for pixels in (d for d in range(1, len(table) + 1) if len(table) % d == 0):
        first, length, positions, select = _shifting_window(table, pixels)
        assert length <= 2 * size * cols + 2 * size + 1 + pixels
        window = first + np.arange(length)
        for partition, expected in enumerate(table.reshape(-1, pixels * table.shape[1])):
            if partition:
                window = np.concatenate((window[pixels:], window[-pixels:] + pixels))
            both = window[positions]
            got = np.select([select[partition] == 1, select[partition] == 2], both.T, -1)
            np.testing.assert_array_equal(got, expected)


def test_the_window_is_for_stride_1_only(tmp_path):
    """With a larger stride the taps do not move by a constant step: one multiplexer per tap, over
    fewer partitions."""
    for strides, expected in ((1, True), (2, False)):
        inputs = keras.Input((8, 8, 2))
        x = hgly.Conv2d(4, 1, strides=strides, name="conv")(inputs)
        convert(tmp_path / str(strides), keras.Model(inputs, x)).write()
        parameters = (tmp_path / str(strides) / "prj" / "firmware" / "parameters.h").read_text()
        assert ("shift_window  = true;" in parameters) is expected


@needs_gxx
@pytest.mark.parametrize("strides, reuse, pixels", [(2, 1, 1), (2, 3, 2), (1, 1, 4)])
def test_the_kernel_reads_inside_its_tables(tmp_path, strides, reuse, pixels):
    """The strided kernel read one row past its table in the iterations that only flush the
    pipeline: the value was not used, but the address does not exist."""
    inputs = keras.Input((6, 7, 2))
    model = keras.Model(inputs, hgly.Conv2d(3, 1, strides=strides, name="conv")(inputs))
    convert(tmp_path, on_a_grid(model), reuse, pixels).write()
    built = subprocess.run(
        ["g++", "-std=c++0x", "-w", "-fsanitize=address,bounds", "-fno-sanitize-recover=all",
         '-DWEIGHTS_DIR="firmware/weights"', "-I.", "-Ifirmware/ap_types", "firmware/m.cpp",
         "m_test.cpp", "-o", "bench"],
        cwd=tmp_path / "prj", capture_output=True, text=True,
    )  # fmt: skip
    if built.returncode and "sanitize" in built.stderr + built.stdout:
        pytest.skip("g++ has no address sanitizer here")
    assert built.returncode == 0, built.stderr[-2000:]
    run = subprocess.run(["./bench"], cwd=tmp_path / "prj", capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]


def blocks(project, config):
    """What hex_lb_blocks says of a layer: whether its pixels go by blocks, and how many in each."""
    source = project / "blocks.cpp"
    source.write_text(
        '#include <iostream>\n#include "firmware/defines.h"\n#include "firmware/parameters.h"\n'
        f"int main() {{ typedef nnet::hex_lb_blocks<{config}> b; "
        "const unsigned size = b::size; std::cout << b::value << ' ' << size; }"
    )
    subprocess.run(
        ["g++", "-std=c++11", f"-I{project}/firmware/ap_types", str(source), "-o", f"{source}.out"],
        check=True,
        cwd=project,
    )
    done = subprocess.run([f"{source}.out"], check=True, capture_output=True, text=True)
    return tuple(int(x) for x in done.stdout.split())


@needs_gxx
@pytest.mark.parametrize("share, filters, size", [(False, 4, 14), ("ring", 24, 7)])
def test_a_large_frame_at_once_goes_by_blocks_of_pixels(tmp_path, share, filters, size):
    inputs = keras.Input((6, 7, 4))
    layer = hgly.Conv2d(filters, 1, share_neighbors=share, name="conv")
    model = on_a_grid(keras.Model(inputs, layer(inputs)))
    hls_model = convert(tmp_path, model, pixels=42)
    hls_model.write()
    assert blocks(tmp_path / "prj", "config2") == (1, size)
    hls_model.compile()
    x = np.random.default_rng(0).integers(-64, 64, (5, 6, 7, 4)).astype("float32") / 32
    expected = model.predict(x, verbose=0)
    np.testing.assert_allclose(hls_model.predict(x).reshape(expected.shape), expected, atol=1e-5)


def test_the_parallelization_factor_of_the_model_section_is_read(tmp_path):
    """A ``LayerName`` entry without the key hid the one of ``Model``: one pixel at a time."""
    register_hex_gather_layers("Vitis")
    inputs = keras.Input((6, 7, 2))
    patched = patch_model_for_hls(keras.Model(inputs, hgly.Conv2d(3, 1, name="conv")(inputs)))
    config = hls4ml.utils.config_from_keras_model(patched, granularity="name", backend="Vitis")
    config["Model"]["ParallelizationFactor"] = 7
    hls_model = hls4ml.converters.convert_from_keras_model(
        patched, hls_config=config, io_type="io_parallel", backend="Vitis",
        output_dir=str(tmp_path / "prj"),
    )  # fmt: skip
    hls_model.write()
    parameters = (tmp_path / "prj" / "firmware" / "parameters.h").read_text()
    assert "n_partitions = 6;" in parameters and "n_pixels     = 7;" in parameters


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
