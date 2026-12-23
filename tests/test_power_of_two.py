"""``PowerOfTwo``: weights trained to be 0 or a power of two, which cost no multiplier."""

import warnings

import keras
import numpy as np
import pytest

import keras_hexagdly as hgly

pytest.importorskip("hgq")
from hgq.quantizer import Quantizer, QuantizerConfig  # noqa: E402

np_ = keras.ops.convert_to_numpy
H, W = 7, 6
RNG = np.random.default_rng(0)
FRAMES = RNG.integers(0, 16, (64, 5, H, W, 1)).astype("float32") * (
    RNG.random((64, 5, H, W, 1)) < 0.3
)


def powers(largest, smallest):
    positive = 2.0 ** np.arange(smallest, largest + 1)
    return np.concatenate([-positive[::-1], [0.0], positive])


def four_bits():
    return QuantizerConfig(
        "kif",
        "datalane",
        k0=0,
        i0=4,
        f0=0,
        overflow_mode="SAT",
        homogeneous_axis=(0, 1, 2, 3, 4),
        trainable=False,
    )


def trigger(filters=2, conf=None, share="ring", **kwargs):
    kwargs.setdefault("iq_conf", four_bits())
    kwargs.setdefault("use_bias", False)
    x = keras.Input((5, H, W, 1))
    conf = hgly.PowerOfTwo(-1, -7) if conf is None else conf
    layer = hgly.QConv3d(filters, (5, 1), share_neighbors=share, kq_conf=conf, name="t", **kwargs)
    return keras.Model(x, layer(x)), layer


@pytest.mark.parametrize("largest, smallest", [(0, -7), (-1, -7), (3, 1), (-2, -2), (0, -20)])
def test_a_weight_becomes_the_nearest_value_of_the_list(largest, smallest):
    allowed = powers(largest, smallest)
    top = allowed[-1]
    values = np.concatenate([RNG.uniform(-2 * top, 2 * top, 4000), allowed, 10 * allowed, [-0.0]])
    values = np.concatenate([values, 2.0 ** RNG.uniform(smallest - 3, largest + 2, 4000)])
    values = values.astype("float32")
    quantizer = Quantizer(hgly.PowerOfTwo(largest, smallest))
    quantizer.build(values.shape)
    got = np_(quantizer(values))
    distance = np.abs(np.float64(values)[:, None] - allowed)
    assert np.isin(got, allowed).all()  # exactly: no rounding error left
    np.testing.assert_array_equal(np.abs(np.float64(values) - got), distance.min(axis=1))
    np.testing.assert_array_equal(np_(quantizer(allowed.astype("float32"))), allowed)


def test_the_default_goes_from_one_down_to_a_128th():
    assert hgly.PowerOfTwo().get_config() == {"largest": 0, "smallest": -7}


def test_training_keeps_the_weights_on_the_list_and_learns():
    keras.utils.set_random_seed(0)
    teacher, wanted = trigger(1, QuantizerConfig("kif", "weight", k0=1, i0=0, f0=7))
    weights = np.reshape([0.5, -0.125, -0.5, 0.25, 0.0, 0.5, -0.25, 0.125, 0.5, 0], (5, 2, 1, 1))
    wanted.ring_weights.assign(weights.astype("float32"))
    target = np_(teacher(FRAMES))
    model, layer = trigger(1, enable_ebops=False)
    before = np_(layer.ring_weights).copy()
    model.compile(keras.optimizers.Adam(0.02), "mse")
    losses = model.fit(FRAMES, target, epochs=30, batch_size=16, verbose=0).history["loss"]
    assert losses[-1] < losses[0] / 3
    assert (np_(layer.ring_weights) != before).all()  # the gradient goes through the rounding
    assert np.isin(layer.quantized_weights()[0], powers(-1, -7)).all()
    assert not np.isin(np_(layer.ring_weights), powers(-1, -7)).all()  # the float weights stay


@pytest.mark.parametrize("share", [False, "ring"])
def test_the_weights_of_a_float_layer_can_be_copied_first(share):
    """The recipe of the guide."""
    x = keras.Input((5, H, W, 1))
    plain = hgly.Conv3d(2, (5, 1), share_neighbors=share)
    keras.Model(x, plain(x))
    _, layer = trigger(2, share=share, use_bias=True)
    for source, target in zip(plain.weights, layer.weights):
        target.assign(source)
    pairs = [(plain.bias_tensor, layer.bias_tensor)]
    if share:
        pairs.append((plain.ring_weights, layer.ring_weights))
    else:
        pairs += list(zip(plain._base_kernels, layer._base_kernels))
    for source, target in pairs:
        np.testing.assert_array_equal(np_(target), np_(source))


@pytest.mark.parametrize("extension", ["keras", "h5"])
def test_save_load_and_clone_keep_the_quantizer(tmp_path, extension):
    model, _ = trigger(use_bias=True, bq_conf=hgly.PowerOfTwo(2, -3))
    path = str(tmp_path / f"m.{extension}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Keras calls .h5 legacy
        model.save(path)
    loaded = keras.models.load_model(path)
    layer = loaded.get_layer("t")
    assert isinstance(layer.kq_conf, hgly.PowerOfTwo)
    assert layer.kq_conf.get_config() == {"largest": -1, "smallest": -7}
    assert layer.bq_conf.get_config() == {"largest": 2, "smallest": -3}
    expected = np_(model(FRAMES))
    np.testing.assert_array_equal(np_(loaded(FRAMES)), expected)
    clone = keras.models.clone_model(model)
    clone.set_weights(model.get_weights())
    np.testing.assert_array_equal(np_(clone(FRAMES)), expected)


@pytest.mark.parametrize("share", [False, "ring", "diag"])
def test_freeze_gives_plain_layers_with_these_weights(share):
    model, layer = trigger(share=share)
    frozen, types = hgly.freeze(model)
    np.testing.assert_array_equal(np_(frozen(FRAMES)), np_(model(FRAMES)))
    plain = frozen.get_layer("t")
    assert type(plain) is hgly.Conv3d
    for value in plain.get_weights():
        assert np.isin(value, powers(-1, -7)).all()
    if share == "ring":
        layer.ring_weights.assign(np.resize([0.5, 2**-7], layer.ring_weights.shape))
        assert layer.weight_type() == "ap_fixed<8,1>"


def ebops_of(layer, model):
    model(FRAMES[:1], training=True)
    return float(np_(layer.ebops))


@pytest.mark.parametrize("share", [False, "ring"])
def test_a_weight_counts_for_one_bit_and_a_zero_for_none(share):
    def count(conf, value):
        model, layer = trigger(1, conf, share)
        for variable in layer.trainable_weights:
            variable.assign(np.full(variable.shape, value, "float32"))
        return ebops_of(layer, model)

    one_bit = QuantizerConfig("kbi", "weight", k0=1, b0=1, i0=0, trainable=False)
    assert count(None, 0.25) == count(None, 2.0**-7) == count(one_bit, 0.5) > 0
    assert count(None, 2.0**-9) == 0  # rounded to 0: nothing to build


def test_the_ebops_follow_the_weights_that_are_left():
    model, layer = trigger(1, use_bias=True, bq_conf=hgly.PowerOfTwo())
    weights = np.zeros(layer.ring_weights.shape, "float32")
    layer.bias_tensor.assign([0.0])
    counts = []
    for depth in range(5):
        weights[depth, 0] = 0.5  # one more centre weight, on an input of 4 bits (5 with its sign)
        layer.ring_weights.assign(weights)
        counts.append(ebops_of(layer, model))
    steps = np.diff([0.0] + counts)
    np.testing.assert_allclose(steps, steps[0])
    assert steps[0] == float(np_(layer._iq.bits_((1, 5, H, W, 1))).max()) * H * W
    layer.bias_tensor.assign([1.0])
    assert ebops_of(layer, model) == counts[-1] + H * W


def test_beta_goes_to_the_loss_and_the_model_still_trains():
    model, layer = trigger(beta0=1e-3)
    model.compile("adam", "mse")
    target = np.zeros(model.compute_output_shape((64, 5, H, W, 1)), "float32")
    loss = model.fit(FRAMES, target, epochs=1, batch_size=64, verbose=0).history["loss"][0]
    assert loss >= 1e-3 * float(np_(layer.ebops)) > 0
    assert np.isfinite(layer.get_weights()[0]).all()


@pytest.mark.skipif(keras.backend.backend() == "tensorflow", reason="HGQ2 needs float32 there")
def test_half_precision_gives_the_same_weights():
    _, layer = trigger(dtype="mixed_float16")
    _, reference = trigger()
    weights = RNG.uniform(-0.7, 0.7, layer.ring_weights.shape).astype("float16")
    for each in (layer, reference):
        each.ring_weights.assign(weights.astype("float32"))
    np.testing.assert_array_equal(layer.quantized_weights()[0], reference.quantized_weights()[0])


@pytest.mark.parametrize("name", ["iq_conf", "oq_conf"])
def test_it_is_refused_on_the_values_of_a_layer(name):
    with pytest.raises(ValueError, match="PowerOfTwo is for weights"):
        hgly.QConv2d(2, 1, enable_ebops=False, **{name: hgly.PowerOfTwo()})


def test_wrong_exponents_are_refused():
    with pytest.raises(ValueError, match="exponent of a power of two"):
        hgly.PowerOfTwo(largest=0.5)
    with pytest.raises(ValueError, match="must not be above largest"):
        hgly.PowerOfTwo(largest=-3, smallest=-1)
