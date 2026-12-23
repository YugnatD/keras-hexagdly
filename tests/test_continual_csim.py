"""The exported continual models (io_parallel): the generated C++ keeps the stream as Keras does.

The events given to the C simulation are the packets of one stream, one call of the firmware each,
and its state stays between two calls of ``predict``. C simulation says nothing about the schedule
of a state: after a change in the kernels, run
``python tests/smoke_cosim_dataflow.py OUT_DIR --continual``.
"""

import shutil

import numpy as np
import pytest

hls4ml = pytest.importorskip("hls4ml")
keras = pytest.importorskip("keras")

import keras_hexagdly as hgly  # noqa: E402
from keras_hexagdly.hls4ml_ext import (  # noqa: E402
    apply_quantized_types,
    check_hls_config,
    patch_model_for_hls,
)
from keras_hexagdly.hls4ml_handler import register_hex_gather_layers  # noqa: E402

pytestmark = pytest.mark.skipif(
    keras.backend.backend() == "jax", reason="the hls4ml export targets tensorflow / torch"
)
register_hex_gather_layers("Vitis")
needs_gxx = pytest.mark.skipif(shutil.which("g++") is None, reason="C simulation needs g++")

H, W = 6, 5


def on_a_grid(model, seed=0):
    """Weights that are multiples of 1/8: exact in the types used here."""
    rng = np.random.default_rng(seed)
    for weight in model.weights:
        weight.assign(np.round(rng.uniform(-1, 1, weight.shape) * 8) / 8)
    return model


def configure(patched, reuse=1, pixels=10**6, default="ap_fixed<40,20>"):
    config = hls4ml.utils.config_from_keras_model(
        patched, granularity="name", backend="Vitis", default_precision=default
    )
    config["Model"].update(Strategy="Latency", ReuseFactor=reuse)
    for layer in patched.layers:
        config["LayerName"].setdefault(layer.name, {}).update(
            Strategy="Latency", ReuseFactor=reuse, ParallelizationFactor=pixels
        )
    return config


def convert(tmp_path, patched, config, io_type="io_parallel"):
    return hls4ml.converters.convert_from_keras_model(
        patched,
        hls_config=config,
        io_type=io_type,
        backend="Vitis",
        output_dir=str(tmp_path / "prj"),
        part="xc7vx485tffg1927-2",
        clock_period=4,
        project_name="m",
    )


def equals_keras(hls_model, continual, frames, packets=24, scale=8):
    channels = continual.input_shape[-1]
    rng = np.random.default_rng(1)
    stream = rng.integers(-8, 8, (packets, frames, H, W, channels)).astype("float32") / scale
    hls_model.compile()
    hgly.reset_history(continual)
    expected = continual.predict(stream, verbose=0)
    half = packets // 2
    parts = [hls_model.predict(np.ascontiguousarray(x)) for x in (stream[:half], stream[half:])]
    np.testing.assert_array_equal(np.concatenate(parts).reshape(expected.shape), expected)
    assert np.ptp(expected, axis=0).max() > 0


def shared(x):
    return hgly.Conv3d(3, (3, 1), share_neighbors="ring")(x)


def shared_strided(x):
    return hgly.Conv3d(2, (3, 2), strides=(2, 2), share_neighbors="sym", activation="relu")(x)


def ring_strided(x):
    return hgly.Conv3d(2, (3, 2), strides=(2, 2), share_neighbors="ring")(x)


def not_shared(x):
    return hgly.Conv3d(2, (4, 1))(x)


def pooling(x):
    return hgly.MaxPool3d((3, 1), strides=(1, 2))(x)


def network(x):
    x = hgly.Conv3d(3, (3, 1), activation="relu", share_neighbors="ring")(x)
    x = hgly.MaxPool3d((2, 1), strides=(1, 2))(x)
    x = hgly.Conv3d(2, (2, 1))(x)
    return keras.layers.Dense(2)(keras.layers.Flatten()(x))


@needs_gxx
@pytest.mark.parametrize(
    "build, clip, frames, reuse, pixels",
    [
        (shared, 3, 1, 1, 10**6),
        (shared, 5, 2, 1, 6),
        (shared, 3, 1, 4, 5),  # folded products, a few pixels at a time
        (shared_strided, 5, 2, 1, 10**6),
        (not_shared, 4, 1, 1, 10**6),
        (not_shared, 4, 3, 2, 10),
        (pooling, 4, 1, 1, 10**6),
        (network, 7, 1, 1, 10**6),
        (network, 7, 3, 1, 10**6),
    ],
)
def test_the_c_simulation_equals_keras_on_a_stream(tmp_path, build, clip, frames, reuse, pixels):
    x = keras.Input((clip, H, W, 2))
    continual = hgly.to_continual(on_a_grid(keras.Model(x, build(x))), frames)
    patched = patch_model_for_hls(continual)
    hls_model = convert(tmp_path, patched, configure(patched, reuse, pixels))
    equals_keras(hls_model, continual, frames)


@needs_gxx
@pytest.mark.parametrize(
    "build, clip, frames, pixels, fused",
    [
        (shared, 3, 1, 10**6, True),
        (shared, 6, 3, 10**6, True),  # three output frames per packet
        (ring_strided, 5, 2, 10**6, True),
        (ring_strided, 7, 4, 10**6, True),  # two of them, two input frames apart
        (not_shared, 5, 2, 10**6, True),
        (not_shared, 4, 1, 10, False),  # not a packet per cycle: the depth stage stays apart
    ],
)
def test_the_frames_of_a_pixel_are_one_word_when_a_packet_takes_one_cycle(
    tmp_path, build, clip, frames, pixels, fused
):
    x = keras.Input((clip, H, W, 2))
    continual = hgly.to_continual(on_a_grid(keras.Model(x, build(x))), frames)
    patched = patch_model_for_hls(continual)
    hls_model = convert(tmp_path, patched, configure(patched, 1, pixels, "ap_fixed<20,10>"))
    kinds = [layer.class_name for layer in hls_model.get_layers()]
    assert ("HHexDepthStack" not in kinds) == fused
    top = (tmp_path / "prj" / "firmware" / "m.cpp").read_text
    equals_keras(hls_model, continual, frames)
    assert ("nnet::hex_conv_history<" in top()) == fused


@needs_gxx
@pytest.mark.parametrize("share, filters", [("ring", 8), (False, 2)])
def test_a_larger_trigger_goes_by_blocks_of_pixels(tmp_path, share, filters):
    x = keras.Input((5, H, W, 2))
    y = hgly.Conv3d(filters, (5, 1), share_neighbors=share, name="conv")(x)
    continual = hgly.to_continual(on_a_grid(keras.Model(x, y)))
    patched = patch_model_for_hls(continual)
    hls_model = convert(tmp_path, patched, configure(patched, default="ap_fixed<20,10>"))
    [layer] = [x for x in hls_model.get_layers() if x.name == "conv_linebuffer"]
    a = layer.attributes
    operations = a["n_chan"] * (a["k"] + a["num_weight_rows"] * filters)
    assert a["n_history"] == 4 and H * W * operations > 4096  # hex_lb_blocks
    equals_keras(hls_model, continual, 1)


def test_a_pixel_too_wide_for_an_integer_of_hls_keeps_its_depth_stage(tmp_path):
    x = keras.Input((5, H, W, 8))
    model = keras.Model(x, hgly.Conv3d(1, (5, 1))(x))
    patched = patch_model_for_hls(hgly.to_continual(model))
    kinds = {}
    for bits in (25, 26):  # 5 frames of 8 channels: 1000 and 1040 bits, for 1024 at most
        config = configure(patched, default=f"ap_fixed<{bits},10>")
        hls_model = convert(tmp_path / str(bits), patched, config)
        kinds[bits] = [layer.class_name for layer in hls_model.get_layers()]
    assert "HHexDepthStack" not in kinds[25] and "HHexDepthStack" in kinds[26]


def names(model):
    return [layer.name for layer in model.layers if not isinstance(layer, keras.layers.InputLayer)]


def test_shared_weights_keep_the_ring_sums():
    x = keras.Input((5, H, W, 2))
    y = hgly.Conv3d(3, (5, 1), share_neighbors="ring", name="conv")(x)
    patched = patch_model_for_hls(hgly.to_continual(keras.Model(x, y)))
    assert names(patched) == ["conv_ringsum", "conv_depth", "conv_linebuffer"]
    depth = patched.get_layer("conv_depth")
    assert tuple(depth.frames.shape) == (4, H, W, 4)  # (centre, sum of the neighbors) x 2 channels
    assert patched.get_layer("conv_linebuffer").K == 1  # no neighbor is read again
    y = hgly.Conv3d(3, (5, 1), name="conv")(x)
    patched = patch_model_for_hls(hgly.to_continual(keras.Model(x, y)))
    assert names(patched) == ["conv_depth", "conv_linebuffer"]
    # a clip model is exported as before
    y = hgly.Conv3d(3, (5, 1), share_neighbors="ring", name="conv")(x)
    assert names(patch_model_for_hls(keras.Model(x, y))) == ["conv_depth", "conv_linebuffer"]


@pytest.mark.parametrize("strategy", ["linebuffer", "folded"])
def test_the_exported_model_has_its_own_stream(strategy):
    x = keras.Input((4, H, W, 1))
    y = hgly.Conv3d(2, (3, 1), share_neighbors="ring")(x)
    y = hgly.Conv3d(1, (2, 1))(y)
    continual = hgly.to_continual(on_a_grid(keras.Model(x, y)))
    patched = patch_model_for_hls(continual, strategy=strategy)
    stream = np.random.default_rng(0).integers(0, 9, (10, 1, H, W, 1)).astype("float32")
    first = continual.predict(stream, verbose=0)
    np.testing.assert_allclose(patched.predict(stream, verbose=0), first, atol=1e-4)
    hgly.reset_history(continual)
    patched.predict(stream, verbose=0)  # must not move the stream of the other model on
    np.testing.assert_allclose(continual.predict(stream, verbose=0), first, atol=1e-6)


def quantized_tdscan(filters=1, kq_conf=None):
    config = pytest.importorskip("hgq.config")

    def fixed(k, i, f, place, axes):
        return config.QuantizerConfig(
            "kif", place, k0=k, i0=i, f0=f, homogeneous_axis=axes, trainable=False
        )

    x = keras.Input((5, H, W, 1))
    layer = hgly.QConv3d(
        filters,
        (5, 1),
        share_neighbors="ring",
        use_bias=False,
        iq_conf=fixed(0, 4, 0, "datalane", (0, 1, 2, 3, 4)),
        kq_conf=kq_conf or fixed(1, 0, 7, "weight", (0, 1, 2, 3)),
        name="tdscan",
    )
    model = keras.Model(x, layer(x))
    centre, neighbors = [0.5, -0.5, -0.5, 0.5, 0.5], [-(2**-7), -(2**-5), -(2**-3), 2**-4, 2**-2]
    weights = np.stack([centre, neighbors], axis=1).reshape(5, 2, 1, 1)
    layer.ring_weights.assign(np.repeat(weights, filters, axis=-1).astype("float32"))
    return model


@needs_gxx
def test_a_quantized_trigger_is_exact_and_gets_the_narrowest_types(tmp_path):
    frozen, _ = hgly.freeze(quantized_tdscan())
    continual = hgly.to_continual(frozen)
    patched = patch_model_for_hls(continual)
    config = hls4ml.utils.config_from_keras_model(patched, granularity="name", backend="Vitis")
    config["Model"].update(Strategy="Latency", ReuseFactor=1, ParallelizationFactor=H * W)
    hls_model = convert(tmp_path, patched, config)
    types = {l.name: str(l.get_output_variable().type.precision) for l in hls_model.get_layers()}
    assert types["tdscan_ringsum"].startswith("ufixed<7,7")  # 6 neighbors of 4 bits: at most 90
    assert types["tdscan_linebuffer"].startswith("fixed<14,7")  # -29.8 to 50.6 by steps of 1/128
    hls_model.compile()
    stream = np.random.default_rng(0).integers(0, 16, (40, 1, H, W, 1)).astype("float32")
    expected = continual.predict(stream, verbose=0)
    np.testing.assert_array_equal(hls_model.predict(stream).reshape(expected.shape), expected)


@needs_gxx
def test_power_of_two_weights_are_exact_in_a_continual_trigger(tmp_path):
    pytest.importorskip("hgq")
    model = quantized_tdscan(3, hgly.PowerOfTwo(largest=-1, smallest=-7))
    layer = model.get_layer("tdscan")
    weights = np.random.default_rng(1).uniform(-0.7, 0.7, layer.ring_weights.shape)
    layer.ring_weights.assign(weights.astype("float32"))  # not powers of two: the layer rounds them
    continual = hgly.to_continual(hgly.freeze(model)[0])
    patched = patch_model_for_hls(continual)
    config = hls4ml.utils.config_from_keras_model(patched, granularity="name", backend="Vitis")
    config["Model"].update(Strategy="Latency", ReuseFactor=1, ParallelizationFactor=H * W)
    hls_model = convert(tmp_path, patched, config)
    hls_model.compile()
    clip = np.random.default_rng(0).integers(0, 16, (24, 1, H, W, 1)).astype("float32")
    simulated = hls_model.predict(clip).reshape(24, H, W, 3)
    # the trained model, on each window of 5 frames of the stream
    windows = np.stack([clip[i : i + 5, 0] for i in range(20)])
    expected = keras.ops.convert_to_numpy(model(windows))[:, 0]
    np.testing.assert_array_equal(simulated[4:], expected)


@needs_gxx
def test_the_types_of_freeze_can_be_applied_to_a_continual_model(tmp_path):
    frozen, types = hgly.freeze(quantized_tdscan(2), activation_quantizers="types")
    continual = hgly.to_continual(frozen)
    patched = patch_model_for_hls(continual)
    config = configure(patched, default="ap_fixed<16,6>")
    apply_quantized_types(config, patched, types)
    hls_model = convert(tmp_path, patched, config)
    precision = {l.name: l.get_output_variable().type.precision for l in hls_model.get_layers()}
    assert (precision["tdscan_ringsum"].width, precision["tdscan_ringsum"].integer) == (7, 7)
    hls_model.compile()
    stream = np.random.default_rng(0).integers(0, 16, (20, 1, H, W, 1)).astype("float32")
    expected = continual.predict(stream, verbose=0)
    np.testing.assert_array_equal(hls_model.predict(stream).reshape(expected.shape), expected)


def test_io_stream_is_refused(tmp_path):
    x = keras.Input((3, H, W, 1))
    patched = patch_model_for_hls(hgly.to_continual(keras.Model(x, not_shared_short(x))))
    config = configure(patched)
    with pytest.warns(UserWarning, match="io_parallel"):
        check_hls_config(config, patched, io_type="io_stream")
    with pytest.raises(NotImplementedError, match="io_parallel"):
        convert(tmp_path, patched, config, io_type="io_stream")


def not_shared_short(x):
    return hgly.Conv3d(1, (3, 1), name="conv")(x)


def test_without_quantizers_the_ring_sums_get_no_more_bits_than_they_need(tmp_path):
    clip = keras.Sequential(
        [keras.Input((3, H, W, 1)), hgly.Conv3d(2, (3, 1), share_neighbors="ring", name="c")]
    )
    patched = patch_model_for_hls(hgly.to_continual(clip))
    config = configure(patched, default="ap_fixed<16,6>")
    hls_model = convert(tmp_path, patched, config)
    types = {x.name: x.get_output_variable().type.precision for x in hls_model.get_layers()}
    # 6 integer bits, 3 for the sum of 7 values and 1 for the weights 0 and 1, instead of 6
    assert (types["c_ringsum"].width, types["c_ringsum"].integer) == (20, 10)
    [message] = [m for m in check_hls_config(config, patched, "io_parallel") if "auto" in m]
    for name in ("c_ringsum", "c_linebuffer"):  # the check announces the types of the export
        assert f"{name} {types[name].width} bits" in message


def test_the_check_does_not_send_a_large_continual_model_to_io_stream():
    clip = keras.Sequential([keras.Input((5, 24, 24, 1)), hgly.Conv3d(1, (5, 1))])
    patched = patch_model_for_hls(hgly.to_continual(clip))
    assert not [
        m for m in check_hls_config(configure(patched), patched, "io_parallel") if "io_stream" in m
    ]


def test_the_check_says_how_often_a_packet_is_taken(recwarn):
    x = keras.Input((3, H, W, 1))
    patched = patch_model_for_hls(hgly.to_continual(keras.Model(x, not_shared_short(x))))
    config = configure(patched)
    assert not [m for m in check_hls_config(config, patched, "io_parallel") if "packet" in m]
    config["LayerName"]["conv_linebuffer"]["ParallelizationFactor"] = 1
    [message] = [m for m in check_hls_config(config, patched, "io_parallel") if "packet" in m]
    assert "every 30 cycles" in message and "conv_linebuffer: 30" in message
