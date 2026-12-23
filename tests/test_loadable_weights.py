"""Weights that are ports of the circuit (``loadable_weights``): C simulation against Keras, types
that hold any weights of the declared range, and the values for the banks of hls4ml 1.4."""

import shutil

import numpy as np
import pytest

hls4ml = pytest.importorskip("hls4ml")
keras = pytest.importorskip("keras")
pytest.importorskip("hgq")
from hgq.quantizer import QuantizerConfig  # noqa: E402

import keras_hexagdly as hgly  # noqa: E402
from keras_hexagdly import hls4ml_handler  # noqa: E402
from keras_hexagdly.hls4ml_ext import loadable_weights, patch_model_for_hls  # noqa: E402

HLS4ML_1_3 = hls4ml.__version__.startswith("1.3.")
needs_1_4 = pytest.mark.skipif(HLS4ML_1_3, reason="needs hls4ml 1.4")
needs_gpp = pytest.mark.skipif(shutil.which("g++") is None, reason="C simulation needs g++")
POWERS = hgly.PowerOfTwo(largest=-1, smallest=-7)
H, W = 6, 5


def fixed(place, k, i, f):
    return QuantizerConfig(
        "kif", place, k0=k, i0=i, f0=f, trainable=False, overflow_mode="SAT", round_mode="TRN",
        homogeneous_axis=None, heterogeneous_axis=(),
    )  # fmt: skip


def draw(shape, powers, seed):
    rng = np.random.default_rng(seed)
    if seed is None:  # the largest sums
        return np.full(shape, 0.5 if powers else -1.0)
    if powers:
        values = rng.choice([-1, 1], shape) * 2.0 ** -rng.integers(1, 8, shape)
        return values * (rng.random(shape) > 0.2)
    return rng.integers(-16, 16, shape) / 16


def network(kind, powers, signed, seed, share="ring"):
    """A convolution on 4-bit inputs: a plain 2D one with a bias, or a continual 3D one."""
    kernel = POWERS if powers else fixed("weight", 1, 0, 4)
    settings = dict(share_neighbors=share, name="hex", kq_conf=kernel)
    settings["iq_conf"] = fixed("datalane", signed, 4, 0)
    if kind == "2d":
        inputs = keras.Input((H, W, 2))
        layer = hgly.QConv2d(3, 1, bq_conf=fixed("weight", 1, 2, 2), **settings)
    else:
        inputs = keras.Input((3, H, W, 2))
        layer = hgly.QConv3d(3, (3, 1), use_bias=False, **settings)
    model = keras.Model(inputs, layer(inputs))
    if share:
        layer.ring_weights.assign(draw(layer.ring_weights.shape, powers, seed))
    else:
        for kernel in layer.trainable_weights:
            if "bias" not in kernel.name:
                kernel.assign(draw(kernel.shape, powers, seed))
    if kind == "2d":
        layer.bias_tensor.assign([1.25, -3.0, 0.5])
    frozen, _ = hgly.freeze(model)
    return frozen if kind == "2d" else hgly.to_continual(frozen)


def convert(tmp_path, model, values, io_type="io_parallel", reuse=1, layers="hex", **kwargs):
    hls4ml_handler.register_hex_gather_layers("Vitis")
    patched = patch_model_for_hls(model)
    config = hls4ml.utils.config_from_keras_model(patched, granularity="name", backend="Vitis")
    config["Model"].update(Strategy="Latency", ReuseFactor=reuse)
    for entry in config["LayerName"].values():
        entry.update(Strategy="Latency", ReuseFactor=reuse, ParallelizationFactor=H * W)
    loadable_weights(config, patched, layers, values, **kwargs)
    return hls4ml.converters.convert_from_keras_model(
        patched, hls_config=config, io_type=io_type, backend="Vitis",
        output_dir=str(tmp_path / "prj"), part="xc7vx485tffg1927-2", clock_period=4,
    )  # fmt: skip


@needs_1_4
@needs_gpp
@pytest.mark.parametrize("signed", [0, 1])
@pytest.mark.parametrize("powers", [True, False])
@pytest.mark.parametrize("share", ["ring", False])
@pytest.mark.parametrize("kind", ["2d", "continual"])
def test_the_simulation_equals_keras(tmp_path, kind, share, powers, signed):
    """For ordinary weights, and for those that give the largest sums."""
    values = POWERS if powers else "fixed<5,1>"
    channels = (H, W, 2) if kind == "2d" else (1, H, W, 2)
    x = np.random.default_rng(3).integers(-16 if signed else 0, 16, (40, *channels))
    x[20:30], x[30:] = 15, -16 if signed else 0
    types = set()
    for seed in (0, None):
        model = network(kind, powers, signed, seed, share)
        expected = model.predict(x.astype("float32"), batch_size=40, verbose=0)
        hls_model = convert(tmp_path / str(seed), model, values)
        hls_model.compile()
        simulated = hls_model.predict(x.astype("float32")).reshape(expected.shape)
        assert np.abs(expected).max() > 0
        np.testing.assert_array_equal(simulated, expected)
        node = hls_model.graph["hex_linebuffer"]
        types.add(
            (
                str(node.get_weights("mac_weights").type.precision),
                str(node.attributes["accum_t"].precision),
                str(node.get_output_variable().type.precision),
            )
        )
    assert len(types) == 1  # those of the declared range, whatever the weights are


@needs_1_4
def test_the_banks_hold_the_weights_of_other_models(tmp_path):
    from hls4ml.contrib.parameter_banks.pack import pack_banks

    kwargs = dict(values="fixed<5,1>", bias="fixed<6,3>")
    first, second = (
        convert(tmp_path / str(seed), network("2d", False, 0, seed), **kwargs) for seed in (0, 1)
    )
    first.write()
    node = first.graph["hex_linebuffer"]
    names = {role: node.get_weights(role).name for role in ("mac_weights", "mac_bias")}
    banks = pack_banks(first, [first, second])
    assert set(banks) == set(names.values())
    for bank, model in enumerate((first, second)):
        for role, width, step in (("mac_weights", 5, 1 / 16), ("mac_bias", 6, 1 / 8)):
            values = np.ravel(model.graph["hex_linebuffer"].get_weights(role).data)
            codes = (np.round(values / step).astype(int) % 2**width).tolist()
            assert banks[names[role]].per_bank[bank] == codes
    top = (tmp_path / "0/prj/firmware/myproject.cpp").read_text()
    assert top.count("INTERFACE bram port=") == 2


@needs_1_4
def test_what_the_kernels_cannot_do_is_refused(tmp_path):
    model = network("2d", True, 0, 0)
    with pytest.raises(NotImplementedError, match="io_type='io_parallel'"):
        convert(tmp_path, model, POWERS, io_type="io_stream")
    with pytest.raises(NotImplementedError, match="ReuseFactor=1"):
        convert(tmp_path, model, POWERS, reuse=2)
    with pytest.raises(ValueError, match="mac_weights has values that its declared type cannot"):
        convert(tmp_path, model, "fixed<5,1>")  # 1/128 needs 7 fractional bits
    with pytest.raises(ValueError, match="mac_weights has values that its declared type cannot"):
        convert(tmp_path, network("2d", False, 0, 0), POWERS)  # 3/16 is not a power of two


@pytest.mark.skipif(not HLS4ML_1_3, reason="hls4ml 1.4 has them")
def test_hls4ml_1_3_is_refused(tmp_path):
    with pytest.raises(NotImplementedError, match=r"need hls4ml 1\.4 \(found 1\.3"):
        convert(tmp_path, network("2d", True, 0, 0), POWERS)


def test_the_arguments_are_checked():
    patched = patch_model_for_hls(network("2d", True, 0, 0))
    with pytest.raises(ValueError, match="is not a hexagonal convolution of this model"):
        loadable_weights({}, patched, "hexx", POWERS)
    with pytest.raises(ValueError, match="or a fixed-point type"):
        loadable_weights({}, patched, "hex", "float")
    config = loadable_weights({}, patched, ["hex"], hgly.PowerOfTwo(largest=1, smallest=-2))
    declared = config["LayerName"]["hex_linebuffer"]["LoadableWeights"]["mac_weights"]
    assert declared == {"precision": "fixed<5,3>", "power_of_two": [1, -2]}
