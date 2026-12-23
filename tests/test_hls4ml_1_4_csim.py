"""What hls4ml 1.4 brings behind the hexagonal layers: C simulation against Keras."""

import shutil

import numpy as np
import pytest

hls4ml = pytest.importorskip("hls4ml")
keras = pytest.importorskip("keras")

import keras_hexagdly as hgly  # noqa: E402
from keras_hexagdly.hls4ml_ext import patch_model_for_hls  # noqa: E402
from keras_hexagdly.hls4ml_handler import register_hex_gather_layers  # noqa: E402

pytestmark = [
    pytest.mark.skipif(hls4ml.__version__.startswith("1.3."), reason="needs hls4ml 1.4"),
    pytest.mark.skipif(shutil.which("g++") is None, reason="C simulation needs g++"),
]
T, H, W = 4, 6, 5
RECURRENT = {"gru": "GRU", "lstm": "LSTM", "simple_rnn": "SimpleRNN"}


def network(case):
    if case in RECURRENT:  # a hexagonal layer on every frame, then a recurrent layer over time
        inputs = keras.Input((T, H, W, 1))
        x = hgly.Conv3d(2, (1, 1), name="hex", activation="relu")(inputs)
        x = keras.layers.Reshape((T, H * W * 2), name="frames")(x)
        # not a layer named "recurrent": hls4ml's own recurrent_weight_t would hide its type
        x = getattr(keras.layers, RECURRENT[case])(6, name="memory")(x)
        return keras.Model(inputs, keras.layers.Dense(2, name="out")(x))
    inputs = keras.Input((H, W, 1))
    x = hgly.Conv2d(2, 1, name="hex", activation="relu")(inputs)
    if case == "transpose":
        x = keras.layers.Conv2DTranspose(1, 2, strides=2, name="up")(x)
    else:
        x = keras.layers.Flatten(name="flat")(x)
        x = keras.layers.Dense(16, activation="relu", name="dense")(x)
        x = keras.layers.Dense(4, name="out")(x)
    return keras.Model(inputs, x)


@pytest.mark.parametrize(
    "case, io_type, tolerance",
    [
        ("gru", "io_parallel", 2e-3),  # the tables of tanh and of the sigmoid
        ("gru", "io_stream", 2e-3),
        ("lstm", "io_parallel", 2e-3),
        ("simple_rnn", "io_parallel", 2e-3),
        ("fused", "io_parallel", 1e-4),
        ("transpose", "io_parallel", 1e-4),
        ("transpose", "io_stream", 1e-4),
    ],
)
def test_a_layer_of_hls4ml_1_4_after_a_hexagonal_one(tmp_path, case, io_type, tolerance):
    model = network(case)
    rng = np.random.default_rng(0)
    for weight in model.trainable_weights:
        weight.assign(rng.uniform(-0.5, 0.5, weight.shape))
    patched = patch_model_for_hls(model)
    register_hex_gather_layers("Vitis")
    config = hls4ml.utils.config_from_keras_model(
        patched, granularity="name", backend="Vitis", default_precision="ap_fixed<32,12>"
    )
    config["Model"].update(Strategy="Latency", ReuseFactor=1)
    if case == "fused":
        for name in ("dense", "out"):
            config["LayerName"][name].update(Strategy="Fused", ReuseFactor=4)
    for name, entry in config["LayerName"].items():
        if "memory" in name:
            entry.update(TableSize=8192, table_t="ap_fixed<24,4>")
    converted = hls4ml.converters.convert_from_keras_model(
        patched,
        hls_config=config,
        io_type=io_type,
        backend="Vitis",
        output_dir=str(tmp_path / "prj"),
    )
    converted.compile()
    x = rng.uniform(-1, 1, (50, *model.input_shape[1:])).astype("float32")
    expected = model.predict(x, verbose=0)
    np.testing.assert_allclose(
        converted.predict(x).reshape(expected.shape), expected, atol=tolerance
    )
    assert np.abs(expected).max() > 100 * tolerance
