"""The hex convolutions of the torch backend, done as two dense ones, equal the decomposition."""

import copy
import pickle

import keras
import numpy as np
import pytest

import keras_hexagdly as hgly

if keras.backend.backend() != "torch":
    pytest.skip("the dense convolution is the torch backend's", allow_module_level=True)

import torch  # noqa: E402

from keras_hexagdly import _torch_conv  # noqa: E402

GRIDS = [(9, 10), (8, 9), (7, 1), (3, 2), (5, 3), (12, 7)]


def reference(layer, x):
    """The operations of HexBase on the kernels of the layer (no activation)."""
    if hasattr(layer, "_materialize_kernels"):
        layer._materialize_kernels()
    if layer.hexbase_stride == 1:
        return layer.operation_with_single_hexbase_stride(x)
    return layer.operation_with_arbitrary_stride(x)


def random_input(shape, dtype=torch.float64):
    device = keras.ops.zeros(1).device
    generator = torch.Generator().manual_seed(0)
    return torch.randn(shape, dtype=dtype, generator=generator).to(device)


def gradients(layer, output):
    weights = [w.value for w in layer.trainable_variables]
    factors = random_input(output.shape, output.dtype)
    return torch.autograd.grad((output * factors).sum(), weights)


def assert_same(layer, x):
    assert layer.hexbase_size > 0 or layer.hexbase_stride > 1  # else the reference is what runs
    y, expected = layer(x), reference(layer, x)
    assert y.shape == expected.shape == layer.compute_output_shape(x.shape)
    assert y.dtype == expected.dtype
    # float64: the order of the sums is the only difference, a wrong cell would be of order one
    torch.testing.assert_close(y, expected, rtol=0, atol=1e-11)
    if layer.trainable_variables:
        for grad, expected_grad in zip(gradients(layer, y), gradients(layer, expected)):
            torch.testing.assert_close(grad, expected_grad, rtol=0, atol=1e-10)


@pytest.mark.parametrize("share", [False, "ring", "sym"])
@pytest.mark.parametrize("stride", [1, 2, 3, 4])
@pytest.mark.parametrize("size", [0, 1, 2, 3, 4])
def test_conv2d_equals_the_decomposition(size, stride, share):
    if (size, stride) == (0, 1) or (share == "sym" and size not in (1, 2)):
        pytest.skip("not a case of the dense convolution")
    for rows, cols in GRIDS:
        if stride > 1 and rows <= stride // 2:
            continue
        layer = hgly.Conv2d(3, size, strides=stride, share_neighbors=share, dtype="float64")
        assert_same(layer, random_input((2, rows, cols, 2)))


@pytest.mark.parametrize("share", [False, "ring"])
@pytest.mark.parametrize("depth_padding", ["valid", "same"])
@pytest.mark.parametrize("strides", [1, (2, 1), (1, 2), (2, 3)])
@pytest.mark.parametrize("size", [1, 2])
def test_conv3d_equals_the_decomposition(size, strides, depth_padding, share):
    for rows, cols in GRIDS[:4]:
        layer = hgly.Conv3d(
            3, (3, size), strides=strides, depth_padding=depth_padding, share_neighbors=share,
            use_bias=False, dtype="float64",
        )  # fmt: skip
        layer.build((None, 5, rows, cols, 2))
        x = random_input((2, 5, rows, cols, 2))
        if depth_padding == "valid":
            assert_same(layer, x)
        else:  # the reference operations come after the padding of the depth axis
            y = layer(x)
            expected = reference(layer, torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 0, 1, 1)))
            torch.testing.assert_close(y, expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("depth", [None, 2])
def test_custom_kernels_equal_the_decomposition(stride, depth):
    rng = np.random.default_rng(0)
    size, between = 2, () if depth is None else (depth,)
    kernels = [
        rng.normal(size=(3, 2, *between, 2 * size + 1 - i, 1 if i == 0 else 2))
        for i in range(size + 1)
    ]
    cls = hgly.Conv2d_CustomKernel if depth is None else hgly.Conv3d_CustomKernel
    layer = cls(kernels, strides=stride, bias=np.arange(3.0), trainable=True, dtype="float64")
    shape = (2, 9, 10, 2) if depth is None else (2, 4, 9, 10, 2)
    assert_same(layer, random_input(shape))


def test_the_dense_convolution_is_what_runs(monkeypatch):
    layer = hgly.Conv2d(2, 1)
    x = random_input((1, 5, 5, 1), torch.float32)
    layer(x)
    calls = []
    original = _torch_conv.dense_hex_conv
    monkeypatch.setattr(
        _torch_conv, "dense_hex_conv", lambda *args: calls.append(1) or original(*args)
    )
    layer(x)
    assert calls
    # a layer whose convolutions are replaced goes through the decomposition, which calls them
    calls.clear()
    layer.process = lambda *args, **kwargs: hgly.layers._ConvProcess(2)(*args, **kwargs)
    layer(x)
    assert not calls


def test_the_first_call_may_be_symbolic_or_under_inference_mode():
    """The cell numbers are kept from one call to the next: they must be usable by all of them."""
    x = random_input((2, 6, 7, 2), torch.float32)
    for first in ("symbolic", "inference"):
        _torch_conv._INDEX_CACHE.clear()
        layer = hgly.Conv2d(3, 1)
        if first == "symbolic":
            keras.Model(inp := keras.Input((6, 7, 2)), layer(inp))
        else:
            layer.build(x.shape)  # weights created in inference mode could not train
            with torch.inference_mode():
                layer(x)
        layer(x).square().sum().backward()
        assert all(w.value.grad is not None for w in layer.trainable_variables)
        assert all(index.device.type != "meta" for index in _torch_conv._INDEX_CACHE.values())


def test_mixed_precision_copy_and_pickle():
    x = random_input((2, 6, 7, 2), torch.float32)
    layer = hgly.Conv2d(3, 1, dtype="mixed_bfloat16")
    y = layer(x)
    assert y.dtype == torch.bfloat16
    y.float().sum().backward()
    assert torch.equal(copy.deepcopy(layer)(x), y)
    plain = hgly.Conv2d(3, 2, strides=2)
    plain(x)
    assert torch.equal(pickle.loads(pickle.dumps(plain))(x), plain(x))


def test_a_model_trains_and_predicts():
    inp = keras.Input((8, 9, 2))
    h = hgly.Conv2d(4, 1, activation="relu")(inp)
    h = hgly.Conv2d(4, 2, strides=2, share_neighbors="ring", activation="relu")(h)
    model = keras.Model(inp, keras.layers.Dense(1)(keras.layers.Flatten()(h)))
    model.compile(keras.optimizers.Adam(0.01), "mse")
    x = np.random.default_rng(0).normal(size=(64, 8, 9, 2)).astype("float32")
    y = x[:, 3:5, 4:6].sum(axis=(1, 2, 3), keepdims=False)[:, None]
    losses = model.fit(x, y, epochs=15, batch_size=16, verbose=0).history["loss"]
    assert losses[-1] < 0.5 * losses[0]
    np.testing.assert_allclose(
        model.predict(x, verbose=0), keras.ops.convert_to_numpy(model(x)), atol=1e-4
    )
