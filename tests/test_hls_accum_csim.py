"""C simulation of an exported hex convolution: its accumulator must not lose or wrap anything.

Each case compiles a one-layer hls4ml project (about a minute), so they are kept to the three ways
the accumulator used to be wrong: activations larger than the weight type implies, an input finer
than the weights, and a bias wider than the sum of the products.
"""

import re
import shutil

import numpy as np
import pytest

hls4ml = pytest.importorskip("hls4ml")
keras = pytest.importorskip("keras")

import keras_hexagdly as hgly  # noqa: E402
from keras_hexagdly.hls4ml_ext import patch_model_for_hls  # noqa: E402
from keras_hexagdly.hls4ml_handler import register_hex_gather_layers  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="C simulation needs g++")

CENTRE_SHAPE, RING_SHAPE = (3, 1, 1, 2), (2, 2, 1, 2)


def simulate(tmp_path, weights, bias, x, *, input_p, weight_p, bias_p):
    """(hls4ml C simulation, Keras) outputs of a 4x4-grid hex convolution, and its accumulator."""
    register_hex_gather_layers("Vitis")
    grid = keras.Input((4, 4, 1), name="x")
    conv = hgly.Conv2d(2, kernel_size=1, use_bias=True, share_neighbors=False, name="c")
    model = keras.Model(grid, conv(grid))
    conv.set_weights([*weights, bias])
    patched = patch_model_for_hls(model)
    config = hls4ml.utils.config_from_keras_model(
        patched, granularity="name", backend="Vitis", default_precision="ap_fixed<24,12>"
    )
    config["Model"].update(Strategy="Latency", ReuseFactor=1)
    config["LayerName"]["x"] = {"Precision": {"result": input_p}}
    config["LayerName"]["c_linebuffer"] = {
        "Precision": {"result": "ap_fixed<24,12>", "mac_weights": weight_p, "mac_bias": bias_p}
    }
    hls_model = hls4ml.converters.convert_from_keras_model(
        patched,
        hls_config=config,
        io_type="io_stream",
        backend="Vitis",
        output_dir=str(tmp_path / "prj"),
        part="xc7vx485tffg1927-2",
        clock_period=5,
        project_name="m",
    )
    hls_model.compile()
    reference = model.predict(x, verbose=0)
    parameters = (tmp_path / "prj" / "firmware" / "parameters.h").read_text()
    accum = re.findall(r"typedef (ap_u?fixed<\d+, *\d+>) accum_t", parameters)[0]
    return hls_model.predict(np.ascontiguousarray(x)).reshape(reference.shape), reference, accum


def multiples_of(rng, step, shape):
    return (rng.integers(-8, 9, shape) * step).astype("float32")


def test_large_activations_do_not_wrap(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 500, (20, 4, 4, 1)).astype("float32") / 10  # up to 50
    weights = [multiples_of(rng, 0.25, CENTRE_SHAPE), multiples_of(rng, 0.25, RING_SHAPE)]
    out, ref, accum = simulate(
        tmp_path,
        weights,
        np.zeros(2, "float32"),
        x,
        input_p="ap_fixed<18,7>",
        weight_p="ap_fixed<16,3>",
        bias_p="ap_fixed<20,8>",
    )
    assert np.abs(out - ref).max() < 0.05 * np.abs(ref).max(), accum


def test_input_finer_than_the_weights_is_not_truncated(tmp_path):
    rng = np.random.default_rng(1)
    x = (rng.integers(0, 2**11, (20, 4, 4, 1)) / 2**11).astype("float32")  # 11 fractional bits
    weights = [multiples_of(rng, 1 / 8, CENTRE_SHAPE), multiples_of(rng, 1 / 8, RING_SHAPE)]
    out, ref, accum = simulate(
        tmp_path,
        weights,
        np.zeros(2, "float32"),
        x,
        input_p="ap_fixed<18,2>",
        weight_p="ap_fixed<8,3>",
        bias_p="ap_fixed<16,4>",
    )
    assert np.abs(out - ref).max() < 0.01, accum


def test_bias_wider_than_the_products_does_not_wrap(tmp_path):
    rng = np.random.default_rng(2)
    x = rng.integers(0, 2, (20, 4, 4, 1)).astype("float32")
    weights = [np.full(shape, 0.25, "float32") for shape in (CENTRE_SHAPE, RING_SHAPE)]
    out, ref, accum = simulate(
        tmp_path,
        weights,
        np.array([1000.0, -1000.0], "float32"),
        x,
        input_p="ap_fixed<4,2>",
        weight_p="ap_fixed<16,3>",
        bias_p="ap_fixed<24,12>",
    )
    assert np.abs(out - ref).max() < 0.1, accum


def test_a_bias_added_to_products_that_fill_the_accumulator_does_not_wrap(tmp_path):
    """The accumulator had no bit for the carry of the bias: 109.8 + 100 wrapped around at 128."""
    x = np.full((2, 4, 4, 1), 7.96875, "float32")
    out, ref, accum = simulate(
        tmp_path,
        [np.full(shape, 1.96875, "float32") for shape in (CENTRE_SHAPE, RING_SHAPE)],
        np.full(2, 100.0, "float32"),
        x,
        input_p="ap_ufixed<8,3>",
        weight_p="ap_ufixed<7,1>",
        bias_p="ap_ufixed<12,7>",
    )
    assert ref.max() > 200
    np.testing.assert_allclose(out, ref, atol=0.3, err_msg=accum)


def exported(tmp_path, activation, configure, name="prj"):
    """A hex convolution exported with every type left to ``auto`` but what ``configure`` sets."""
    register_hex_gather_layers("Vitis")
    grid = keras.Input((6, 6, 2), name="x")
    model = keras.Model(grid, hgly.Conv2d(3, 1, activation=activation, name="c")(grid))
    rng = np.random.default_rng(0)
    for variable in model.trainable_variables:
        variable.assign(rng.integers(0, 8, variable.shape) / 8)
    patched = patch_model_for_hls(model)
    config = hls4ml.utils.config_from_keras_model(patched, granularity="name", backend="Vitis")
    configure(config)
    hls_model = hls4ml.converters.convert_from_keras_model(
        patched, hls_config=config, io_type="io_stream", backend="Vitis",
        output_dir=str(tmp_path / name),
    )  # fmt: skip
    return model, hls_model


def result_types(hls_model):
    """{layer name: (width, integer bits)} of the results."""
    types = {
        layer.name: layer.get_output_variable().type.precision for layer in hls_model.get_layers()
    }
    return {name: (precision.width, precision.integer) for name, precision in types.items()}


def accum_typedef(hls_model, tmp_path, name="prj"):
    hls_model.write()
    parameters = (tmp_path / name / "firmware" / "parameters.h").read_text()
    return re.findall(r"typedef (ap_[^;]*) accum_t;", parameters)[0]


@pytest.mark.parametrize("activation", [None, "relu"])
def test_a_result_left_to_auto_does_not_wrap(tmp_path, activation):
    """The result was the model default, fixed<16,6>: every sum above 32 wrapped, silently."""
    model, hls_model = exported(tmp_path, activation, lambda config: None)
    hls_model.compile()
    x = (np.random.default_rng(1).integers(0, 64, (20, 6, 6, 2)) / 8).astype("float32")
    reference = np.asarray(model.predict(x, verbose=0))
    assert reference.max() > 32
    out = hls_model.predict(np.ascontiguousarray(x)).reshape(reference.shape)
    np.testing.assert_array_equal(out, reference)  # weights and inputs are multiples of 1/8


def test_the_inferred_result_type_is_the_accumulator_type(tmp_path):
    _, hls_model = exported(tmp_path, "relu", lambda config: None)
    types = result_types(hls_model)
    # fixed<16,6> weights and input, 14 products: 6 + 6 + 4 integer bits, 10 fractional bits
    assert types["c_linebuffer"] == types["c_activation"] == (26, 16)
    assert accum_typedef(hls_model, tmp_path).replace(" ", "") == "ap_fixed<26,16>"


def test_a_result_type_that_was_set_is_kept(tmp_path):
    def configure(config):
        config["LayerName"]["c_linebuffer"]["Precision"]["result"] = "ap_fixed<20,9>"
        config["LayerName"]["c_activation"]["Precision"]["result"] = "ap_ufixed<12,8>"

    types = result_types(exported(tmp_path, "relu", configure)[1])
    assert types["c_linebuffer"] == (20, 9) and types["c_activation"] == (12, 8)


def test_an_activation_that_bounds_its_output_keeps_the_default(tmp_path):
    types = result_types(exported(tmp_path, "tanh", lambda config: None)[1])
    assert types["c_linebuffer"] == (26, 16) and types["c_activation"] == (16, 6)


def test_the_maximum_precision_of_the_model_caps_the_result(tmp_path):
    def configure(config):
        config["Model"]["Precision"] = {"default": "fixed<16,6>", "maximum": "fixed<20,10>"}

    assert result_types(exported(tmp_path, None, configure)[1])["c_linebuffer"] == (20, 10)


@pytest.mark.parametrize(
    "value, typedef",
    [
        ("ap_fixed<48,24>", "ap_fixed<48,24>"),
        ("fixed<40,20,RND,SAT>", "ap_fixed<40,20,AP_RND,AP_SAT,0>"),
    ],
)
def test_the_accum_key_of_precision_is_read(tmp_path, value, typedef):
    """hls4ml's own key was ignored without a word: only AccumPrecision was read."""

    def configure(config):
        config["LayerName"]["c_linebuffer"]["Precision"]["accum"] = value

    _, hls_model = exported(tmp_path, None, configure)
    assert accum_typedef(hls_model, tmp_path) == typedef


def test_accum_precision_wins_over_the_accum_key(tmp_path):
    def configure(config):
        config["LayerName"]["c_linebuffer"]["Precision"]["accum"] = "ap_fixed<48,24>"
        config["LayerName"]["c_linebuffer"]["AccumPrecision"] = "ap_fixed<30,18>"

    _, hls_model = exported(tmp_path, None, configure)
    assert accum_typedef(hls_model, tmp_path) == "ap_fixed<30,18>"


def test_accum_precision_takes_the_spelling_of_hls4ml(tmp_path):
    """``fixed<60,36>``, what hls4ml writes everywhere, reached the C++ code as it was."""

    def configure(config):
        config["LayerName"]["c_linebuffer"]["AccumPrecision"] = "fixed<60,36>"

    _, hls_model = exported(tmp_path, None, configure)
    assert accum_typedef(hls_model, tmp_path).startswith("ap_fixed<60,36")
