"""Continual mode: on a stream, ``to_continual(model)`` gives what ``model`` gives on clips."""

import warnings

import numpy as np
import pytest

keras = pytest.importorskip("keras")

import keras_hexagdly as hgly  # noqa: E402
from keras_hexagdly.continual import FrameHistory  # noqa: E402

H, W = 6, 7


def video(frames, channels, seed=0):
    values = np.random.default_rng(seed).standard_normal((frames, H, W, channels))
    return values.astype("float32")


def run(model, stream, frames=1, batch_size=7):
    """The outputs of a continual model, one per packet."""
    packets = stream.reshape(-1, frames, *stream.shape[1:])
    return model.predict(packets, batch_size=batch_size, verbose=0)


def equals_the_clips(model, frames=1, packets=20, atol=1e-5):
    """Each output after the warm-up is the one of ``model`` on the clip that ends there."""
    clip, channels = model.input_shape[1], model.input_shape[-1]
    stream = video(packets * frames, channels)
    continual = hgly.to_continual(model, frames)
    outputs = run(continual, stream, frames)
    assert len(outputs) == packets
    ends = [(p, (p + 1) * frames) for p in range(continual.warmup_packets, packets)]
    ends = [(p, end) for p, end in ends if end >= clip]
    assert len(ends) >= 5
    expected = model.predict(np.stack([stream[e - clip : e] for _, e in ends]), verbose=0)
    got = outputs[[p for p, _ in ends]]
    if got.ndim == 5:  # a packet gives the last frames of the clip's output
        expected = expected[:, -got.shape[1] :]
    np.testing.assert_allclose(got, expected, atol=atol, rtol=1e-5)
    return continual


def two_convolutions(x):
    x = hgly.Conv3d(3, (3, 1), activation="relu", share_neighbors="ring")(x)
    return hgly.Conv3d(2, (2, 2))(x)


def a_whole_network(x):
    x = hgly.Conv3d(3, (3, 1), strides=(2, 2))(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.ReLU()(x)
    x = hgly.MaxPool3d((2, 1), strides=(1, 1))(x)
    x = keras.layers.Flatten()(x)
    return keras.layers.Dense(2)(x)


def two_branches(x):
    x = hgly.Conv3d(3, (2, 1))(x)
    a = hgly.Conv3d(2, (3, 1))(x)
    b = hgly.Conv3d(2, (3, 2))(x)
    x = keras.layers.Concatenate()([keras.layers.Add()([a, b]), a])
    return keras.layers.Dense(1)(keras.layers.GlobalAveragePooling3D()(x))


def a_stride_above_the_kernel(x):
    return hgly.Conv3d(2, (1, 1), strides=(3, 1))(x)


def a_layer_called_twice(x):
    layer = hgly.Conv3d(1, (2, 1))
    return layer(layer(x))


def a_custom_kernel(x):
    kernels = [np.ones((1, 1, 2, 3, 1), "float32"), np.full((1, 1, 2, 2, 2), 0.5, "float32")]
    return hgly.Conv3d_CustomKernel(kernels)(x)


@pytest.mark.parametrize(
    "build, clip, channels, frames, warmup",
    [
        (two_convolutions, 6, 2, 1, 3),
        (two_convolutions, 6, 2, 2, 2),
        (two_convolutions, 6, 2, 3, 1),
        (a_whole_network, 9, 2, 2, 4),
        (a_whole_network, 9, 2, 4, 2),
        (two_branches, 7, 2, 1, 6),
        (a_stride_above_the_kernel, 6, 2, 3, 0),
        (a_layer_called_twice, 5, 1, 1, 2),
        (a_custom_kernel, 4, 1, 1, 1),
    ],
)
def test_the_stream_gives_what_the_clips_give(build, clip, channels, frames, warmup):
    x = keras.Input((clip, H, W, channels))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="to_continual")
        continual = equals_the_clips(keras.Model(x, build(x)), frames)
    assert continual.warmup_packets == warmup


def test_only_the_frames_that_are_needed_are_kept():
    x = keras.Input((9, H, W, 2))
    continual = hgly.to_continual(keras.Model(x, a_whole_network(x)), 2)
    kept = {type(l).__name__: [] for l in continual.layers}
    for layer in continual.layers:
        if isinstance(layer, FrameHistory):
            kept["FrameHistory"].append((layer.history, tuple(layer.frames.shape)))
    # kernel 3 in stride 2, a pooling of 2, then the 3 frames of the clip that Flatten reads
    assert kept["FrameHistory"] == [(1, (1, 6, 7, 2)), (1, (1, 3, 4, 3)), (2, (2, 3, 4, 3))]


@pytest.mark.parametrize(
    "build, reason",
    [
        (lambda x: hgly.Conv3d(2, (3, 1), depth_padding="same")(x), "depth_padding='same'"),
        (lambda x: keras.layers.PReLU()(x), "depend on the number of frames"),
        (lambda x: keras.layers.Permute((2, 3, 1, 4))(x), "not known to work frame by frame"),
        (lambda x: keras.layers.LayerNormalization(axis=[1, 4])(x), "not known"),
    ],
)
def test_a_layer_without_a_continual_form_reads_the_whole_clip(build, reason):
    x = keras.Input((5, H, W, 2))
    y = build(hgly.Conv3d(2, (2, 1))(x))
    model = keras.Model(x, keras.layers.Dense(2)(keras.layers.Flatten()(y)))
    with pytest.warns(UserWarning, match=reason):
        equals_the_clips(model)


def test_a_quantizer_with_a_width_per_frame_reads_the_whole_clip():
    config = pytest.importorskip("hgq.config")
    quantizer = pytest.importorskip("hgq.quantizer").Quantizer(
        config.QuantizerConfig("kif", "datalane", k0=1, i0=2, f0=4, homogeneous_axis=(0, 2, 3, 4))
    )
    x = keras.Input((5, H, W, 1))
    model = keras.Model(x, keras.layers.Flatten()(hgly.Conv3d(1, (2, 1))(quantizer(x))))
    for weight in quantizer.quantizer.weights:
        if tuple(weight.shape) == (1, 5, 1, 1, 1) and "f" in weight.name:
            weight.assign(np.array([0, 1, 2, 3, 4], "float32").reshape(1, 5, 1, 1, 1))
    with pytest.warns(UserWarning, match="depend on the number of frames"):
        equals_the_clips(model)


def test_frames_turned_into_vectors():
    x = keras.Input((5, H, W, 1))
    y = keras.layers.TimeDistributed(keras.layers.Flatten())(hgly.Conv3d(2, (2, 1))(x))
    y = keras.layers.LayerNormalization()(keras.layers.Dense(3)(y))
    model = keras.Model(x, keras.layers.GlobalAveragePooling1D()(y))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="to_continual")
        equals_the_clips(model)


def small_model(clip=4, name="clip"):
    x = keras.Input((clip, H, W, 1))
    return keras.Model(x, hgly.Conv3d(2, (3, 1))(x), name=name)


def test_the_batch_size_does_not_matter_and_the_stream_goes_on():
    continual, stream = hgly.to_continual(small_model()), video(24, 1)
    whole = run(continual, stream, batch_size=24)
    hgly.reset_history(continual)
    np.testing.assert_allclose(run(continual, stream, batch_size=5), whole, atol=1e-6)
    hgly.reset_history(continual)
    parts = [run(continual, stream[:9], batch_size=4), run(continual, stream[9:], batch_size=4)]
    np.testing.assert_allclose(np.concatenate(parts), whole, atol=1e-6)
    # without a reset, the first frames of a stream see the end of the one before
    assert not np.allclose(run(continual, stream)[:2], whole[:2], atol=1e-3)


def test_the_two_models_do_not_share_anything():
    model = small_model()
    continual, stream = hgly.to_continual(model), video(12, 1)
    before = run(continual, stream)
    for weight in model.weights:
        weight.assign(np.zeros(weight.shape, "float32"))
    hgly.reset_history(continual)
    np.testing.assert_array_equal(run(continual, stream), before)


def test_a_loaded_model_starts_a_new_stream(tmp_path):
    continual, stream = hgly.to_continual(small_model()), video(12, 1)
    first = run(continual, stream)
    continual.save(tmp_path / "m.keras")
    loaded = keras.saving.load_model(tmp_path / "m.keras")
    np.testing.assert_allclose(run(loaded, stream), first, atol=1e-6)


def test_it_cannot_be_trained():
    continual, stream = hgly.to_continual(small_model()), video(8, 1)
    continual.compile("sgd", "mse")
    with pytest.raises(ValueError, match="cannot be trained"):
        continual.fit(stream[:, None], np.zeros((8, 1, H, W, 2), "float32"), verbose=0)


def test_what_cannot_be_converted_is_explained():
    x = keras.Input((6, H, W, 1))
    strided = keras.Model(x, hgly.Conv3d(1, (3, 1), strides=(2, 1))(x))
    with pytest.raises(ValueError, match="multiple of the product of the depth strides"):
        hgly.to_continual(strided, 3)
    a, b = (hgly.Conv3d(1, (size, 1), strides=(2, 1))(x) for size in (3, 4))
    with pytest.raises(ValueError, match="do not end on the same frame"):
        hgly.to_continual(keras.Model(x, keras.layers.Add()([a, b])), 2)
    with pytest.raises(ValueError, match="fewer than the 8"):
        flat = keras.layers.Flatten()(hgly.Conv3d(1, (3, 1))(x))
        hgly.to_continual(keras.Model(x, flat), 8)
    with pytest.raises(ValueError, match="already a continual model"):
        hgly.to_continual(hgly.to_continual(small_model()))
    image = keras.Input((H, W, 1))
    with pytest.raises(ValueError, match="no time axis"):
        hgly.to_continual(keras.Model(image, hgly.Conv2d(1, 1)(image)))
    with pytest.raises(ValueError, match="positive integer"):
        hgly.to_continual(small_model(), 0)
    with pytest.raises(TypeError, match="Keras model"):
        hgly.to_continual("model")


# ---- the TDSCAN trigger: one Conv3d of 5 frames with two weights per frame ----

# (centre, neighbors), oldest frame first
TDSCAN = [(2**-1, -(2**-7)), (-(2**-1), -(2**-5)), (-(2**-1), -(2**-3)), (0.5, 2**-4), (0.5, 0.25)]


def tdscan_by_hand(frames):
    """The trigger written out pixel by pixel, on the last 5 of ``frames`` (T, H, W)."""
    padded = np.pad(frames[-5:], ((0, 0), (1, 1), (1, 1)))
    out = np.zeros((H, W))
    for row in range(H):
        for col in range(W):
            r, c, low = row + 1, col + 1, col % 2  # the odd columns are half a cell lower
            around = [(r - 1, c), (r + 1, c)]
            around += [(r - 1 + low + i, c + side) for side in (-1, 1) for i in (0, 1)]
            for t, (centre, neighbors) in enumerate(TDSCAN):
                out[row, col] += centre * padded[t, r, c]
                out[row, col] += neighbors * sum(padded[t, i, j] for i, j in around)
    return out


def test_the_tdscan_on_a_stream():
    x = keras.Input((5, H, W, 1))
    layer = hgly.Conv3d(1, (5, 1), share_neighbors="ring", use_bias=False)
    model = keras.Model(x, layer(x))
    layer.set_weights([np.array(TDSCAN, "float32").reshape(5, 2, 1, 1)])
    stream = np.random.default_rng(0).integers(0, 16, (12, H, W, 1)).astype("float32")
    outputs = run(hgly.to_continual(model), stream)[:, 0, :, :, 0]
    for t in range(4, 12):
        np.testing.assert_array_equal(outputs[t], tdscan_by_hand(stream[: t + 1, :, :, 0]))


def test_a_quantized_model_is_frozen_first():
    config = pytest.importorskip("hgq.config")
    fixed = dict(k0=1, i0=1, f0=3, homogeneous_axis=(0, 1, 2, 3, 4), trainable=False)
    x = keras.Input((5, H, W, 1))
    y = hgly.QConv3d(2, (3, 1), iq_conf=config.QuantizerConfig("kif", "datalane", **fixed))(x)
    y = hgly.QConv3d(2, (2, 1), iq_conf=config.QuantizerConfig("kif", "datalane", **fixed))(y)
    model = keras.Model(x, y)
    with pytest.raises(ValueError, match="freeze"):
        hgly.to_continual(model)
    frozen, _ = hgly.freeze(model)
    continual = equals_the_clips(frozen)
    # the history is behind the input quantizer: it holds values of the input type
    for layer in continual.layers:
        if isinstance(layer, FrameHistory):
            frames = keras.ops.convert_to_numpy(layer.frames) * 8
            assert np.abs(frames).max() > 0
            np.testing.assert_array_equal(frames, np.round(frames))
