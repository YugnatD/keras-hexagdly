"""The hex layers with the other ways of hls4ml to build a project: the backends for whole boards,
and a model split into sub-graphs (MultiModelGraph). C simulation against Keras."""

import shutil

import numpy as np
import pytest

hls4ml = pytest.importorskip("hls4ml")
keras = pytest.importorskip("keras")
from hls4ml.model.graph import MultiModelGraph  # noqa: E402

import keras_hexagdly as hgly  # noqa: E402
from keras_hexagdly.hls4ml_ext import patch_model_for_hls  # noqa: E402
from keras_hexagdly.hls4ml_handler import register_hex_gather_layers  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="C simulation needs g++")


def network(volumetric=False):
    if volumetric:
        inputs = keras.Input((4, 6, 5, 2))
        x = hgly.Conv3d(3, (2, 1), name="first")(inputs)
        x = hgly.MaxPool3d((2, 1), (1, 1), name="pool")(x)
        x = hgly.Conv3d(2, (2, 1), name="second")(x)
    else:
        inputs = keras.Input((6, 7, 2))
        x = hgly.Conv2d(3, 1, activation="relu", name="first")(inputs)
        x = hgly.MaxPool2d(1, 2, name="pool")(x)
        x = hgly.Conv2d(2, 1, share_neighbors="ring", name="second")(x)
    model = keras.Model(inputs, keras.layers.Dense(3)(keras.layers.Flatten()(x)))
    rng = np.random.default_rng(0)
    for weight in model.weights:  # multiples of 1/64: exact in the types below
        weight.assign(np.round(rng.uniform(-1, 1, weight.shape) * 64) / 64)
    data = (np.round(rng.uniform(-1, 1, (4, *inputs.shape[1:])) * 64) / 64).astype("float32")
    return patch_model_for_hls(model), data, model.predict(data, verbose=0)


def convert(tmp_path, patched, backend, io_type="io_stream", **kwargs):
    config = hls4ml.utils.config_from_keras_model(
        patched, granularity="name", backend=backend, default_precision="ap_fixed<40,16>"
    )
    return hls4ml.converters.convert_from_keras_model(
        patched,
        hls_config=config,
        io_type=io_type,
        backend=backend,
        output_dir=str(tmp_path / "prj"),
        **kwargs,
    )


@pytest.mark.parametrize("backend", ["VivadoAccelerator", "VitisUnified"])
def test_a_backend_for_a_whole_board_equals_keras(tmp_path, backend):
    if backend.lower() not in hls4ml.backends.get_available_backends():
        pytest.skip(f"{backend} is not in this hls4ml")
    register_hex_gather_layers("Vitis")  # any of the names covers them all
    patched, data, expected = network()
    hls_model = convert(tmp_path, patched, backend, board="zcu102")
    hls_model.compile()
    np.testing.assert_allclose(hls_model.predict(data), expected, atol=2e-3)


@pytest.mark.parametrize(
    "volumetric, io_type, split",
    [
        (False, "io_stream", ("pool",)),
        (False, "io_stream", ("pool", "second")),
        (False, "io_parallel", ("second",)),
        (True, "io_stream", ("pool", "second")),
    ],
)
def test_a_model_split_before_hex_layers_equals_keras(tmp_path, volumetric, io_type, split):
    """The call of the first layer of a sub-graph kept the name of its former input."""
    register_hex_gather_layers("Vitis")
    patched, data, expected = network(volumetric)
    whole = convert(tmp_path, patched, "Vitis", io_type)
    names = [layer.name for layer in whole.get_layers()]
    starts = [next(name for name in names if name.startswith(prefix)) for prefix in split]
    stitched = MultiModelGraph.from_model_graph(whole, starts)
    assert len(stitched.graphs) == len(split) + 1
    stitched.compile()
    np.testing.assert_allclose(stitched.predict(data), expected, atol=1e-4)
