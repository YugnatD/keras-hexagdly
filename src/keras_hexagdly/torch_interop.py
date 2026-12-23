"""Load PyTorch hexagonal-conv weights into the Keras layers.

Works with BOTH PyTorch implementations, which name their parameters
identically for the unshared case (`kernel0`, `kernel1`, ..., `bias_tensor`):

  * upstream `hexagdly` -- unshared only, it has no weight-sharing concept;
  * `pytorch-hexagdly` (this project's fork) -- same names unshared, plus
    `shared_weights` when share_neighbors is "ring"/"diag"/"sym".

**This module does not import torch.** It takes an already-loaded mapping of
name -> array-like and duck-types the values, so it works equally on a live
`net.state_dict()` and on arrays restored from an `.npz`:

    # once, on the training machine (torch available)
    sd = torch.load("model.pth", map_location="cpu")["model_state_dict"]
    np.savez("model.npz", **{k: v.numpy() for k, v in sd.items()})

    # afterwards, anywhere (keras + numpy only)
    load_torch_state_dict(keras_model, dict(np.load("model.npz")), mapping={...})

What this module contributes is the LAYOUT knowledge -- PyTorch keeps
channels first, Keras channels last -- which is otherwise re-derived by hand in
every export script. What it deliberately does not do is guess which PyTorch
parameter belongs to which Keras layer: the two graphs are built independently,
so the caller states the correspondence. An implicit by-order pairing would fail
silently on any mismatch, and a silently mis-transposed model still runs and
still produces plausible numbers.

For that same reason `verify_against` exists and the docstrings point at it:
transposition errors are invisible without a numerical check.
"""

import warnings

import numpy as np

__all__ = [
    "to_numpy",
    "load_hex_conv2d_weights",
    "load_torch_state_dict",
    "verify_against",
]


def _key(prefix, name):
    """Join a parameter prefix and a name, tolerating an empty prefix.

    `prefix=""` is the legitimate case of a bare layer whose parameters sit at
    the state dict's root ("kernel0" rather than "block.0.kernel0").
    """
    return f"{prefix}.{name}" if prefix else name


def to_numpy(value):
    """array-like -> numpy, accepting torch tensors without importing torch."""
    if hasattr(value, "detach"):  # torch.Tensor, duck-typed
        value = value.detach().cpu()
    return np.asarray(value)


def load_hex_conv2d_weights(layer, state_dict, prefix):
    """Copy a pytorch-hexagdly Conv2d's weights into a keras-hexagdly Conv2d.

    `prefix` is the PyTorch parameter prefix, e.g. "spatial.0" for parameters
    named "spatial.0.kernel0", "spatial.0.kernel1", ...

    Layout: PyTorch stores each sub-kernel as (out, in, kh, kw), Keras as
    (kh, kw, in, out) -- a (2, 3, 1, 0) transpose.

    Weight sharing is supported for all of pytorch-hexagdly's modes
    ("ring"/"diag"/"sym"). Upstream `hexagdly` never takes this branch -- it has
    no sharing -- so an unshared checkpoint from either implementation loads the
    same way. In the shared case: PyTorch keeps `shared_weights` as
    (out, in, num_shared) and Keras keeps `ring_weights` as
    (num_shared, in, out) -- a (2, 1, 0) transpose. That correspondence is the
    one hexagdly-oracle's test_cross_framework.py exercises numerically against
    the PyTorch implementation, mode by mode.
    """
    if getattr(layer, "share_neighbors", False):
        key = _key(prefix, "shared_weights")
        if key not in state_dict:
            raise KeyError(
                f"{layer.name}: share_neighbors={layer.share_neighbors!r} expects "
                f"{key} in the state dict. Is the PyTorch layer sharing weights too?"
            )
        w = to_numpy(state_dict[key])  # (out, in, num_shared)
        got = np.transpose(w, (2, 1, 0)).shape  # (num_shared, in, out)
        expected = tuple(layer.ring_weights.shape)
        if got != expected:
            raise ValueError(
                f"{layer.name}: PyTorch shared_weights {w.shape} transposes to {got}, "
                f"but the Keras layer expects {expected}. The sharing modes most "
                "likely differ -- check share_neighbors on both sides."
            )
        layer.ring_weights.assign(np.transpose(w, (2, 1, 0)))
        _load_hex_bias(layer, state_dict, prefix)
        return

    n_sub = layer.hexbase_size + 1
    missing = [
        _key(prefix, f"kernel{i}")
        for i in range(n_sub)
        if _key(prefix, f"kernel{i}") not in state_dict
    ]
    if missing:
        raise KeyError(
            f"{layer.name}: missing {missing} in the state dict. Available keys "
            f"(the first 12): {sorted(state_dict)[:12]}"
        )

    for i in range(n_sub):
        w = to_numpy(state_dict[_key(prefix, f"kernel{i}")])  # (out, in, kh, kw)
        expected = tuple(layer._base_kernels[i].shape)
        got = np.transpose(w, (2, 3, 1, 0)).shape  # (kh, kw, in, out)
        if got != expected:
            raise ValueError(
                f"{layer.name}.kernel{i}: PyTorch weight {w.shape} transposes to "
                f"{got}, but the Keras layer expects {expected}. The two models "
                "are not the same architecture."
            )
        layer._base_kernels[i].assign(np.transpose(w, (2, 3, 1, 0)))

    _load_hex_bias(layer, state_dict, prefix)


def _load_hex_bias(layer, state_dict, prefix):
    bias_key = _key(prefix, "bias_tensor")
    if getattr(layer, "use_bias", False):
        if bias_key not in state_dict:
            raise KeyError(f"{layer.name}: expects a bias but {bias_key} is absent")
        layer.bias_tensor.assign(to_numpy(state_dict[bias_key]))
    elif bias_key in state_dict:
        raise ValueError(
            f"{layer.name}: built with use_bias=False but the state dict carries "
            f"{bias_key}; the weights would be silently dropped"
        )


_MODEL_INPUT = object()  # _feature_order: the walk reached an input of the (nested) model


def _flatten_permutation(shape):
    """Index in PyTorch's ``(C, *spatial)`` flattening of each Keras ``(*spatial, C)`` feature."""
    torch_index = np.arange(int(np.prod(shape))).reshape((shape[-1],) + tuple(shape[:-1]))
    return np.moveaxis(torch_index, 0, -1).reshape(-1)


# What leaves each value of a (*spatial, C) tensor where it is, and what only moves the values
_ELEMENTWISE = (
    "Activation", "ReLU", "LeakyReLU", "PReLU", "ELU", "Softmax", "Identity", "Dropout",
    "SpatialDropout1D", "SpatialDropout2D", "SpatialDropout3D", "GaussianDropout", "GaussianNoise",
    "AlphaDropout", "BatchNormalization", "LayerNormalization", "GroupNormalization", "Rescaling",
)  # fmt: skip
_MOVING = ("Permute", "Transpose", "Moveaxis", "Swapaxes", "Reshape")


def _flat_index(tensor, name):
    """Where PyTorch, when it flattens the same tensor, puts each value of ``tensor``.

    An array of the shape of ``tensor`` without the batch axis, for a tensor about to be flattened.

    A (*spatial, C) tensor is (C, *spatial) in PyTorch, unless it comes from a ``Dense``: a PyTorch
    ``Linear`` keeps its features on the last axis too. What moves the values between there and the
    ``Flatten`` is followed: ``Permute((3, 1, 2))`` gives PyTorch's own order. The PyTorch model is
    taken to have no such permutation itself.
    """
    import warnings

    import keras

    shape = tuple(int(d) for d in tensor.shape[1:])
    as_they_are = np.arange(int(np.prod(shape))).reshape(shape)
    channels_last = _flatten_permutation(shape).reshape(shape)
    try:
        producer, node_index, _ = tensor._keras_history
        sources = list(producer._inbound_nodes[node_index].input_tensors)
    except (AttributeError, IndexError, ValueError, TypeError):
        return channels_last
    if len(sources) != 1 or None in tuple(sources[0].shape[1:]):
        return channels_last
    kind, source = type(producer).__name__, sources[0]
    if isinstance(producer, keras.layers.Dense):
        return as_they_are
    if isinstance(producer, keras.Model) and len(producer.outputs) == 1:  # what it ends with
        return _flat_index(producer.outputs[0], name)
    if kind in _ELEMENTWISE:
        return _flat_index(source, name)
    if kind not in _MOVING:
        # made here: a convolution, a pooling... which Keras can also run on (C, *spatial) tensors
        channels_first = getattr(producer, "data_format", None) == "channels_first"
        return as_they_are if channels_first else channels_last
    if len(source.shape) == 2:  # a vector, reshaped
        order = _feature_order(source, name)
        vector = as_they_are.reshape(-1)
        return (vector if order is None or order is _MODEL_INPUT else order).reshape(shape)
    index = keras.ops.convert_to_tensor(_flat_index(source, name)[None], dtype="int32")
    index = np.array(keras.ops.convert_to_numpy(producer.call(index)))[0]
    if kind != "Reshape" and not np.array_equal(index, as_they_are):
        warnings.warn(
            f"{name}: it reads a tensor flattened after {kind} {producer.name!r}, which does not "
            "put it in PyTorch's (C, H, W) order; its weights are loaded as if the PyTorch model "
            "had no such permutation. Check with verify_against.",
            stacklevel=6,
        )
    return index


def _feature_order(tensor, name):
    """Where each feature of the rank-2 `tensor` sits in the PyTorch model's vector.

    Returns a permutation (Keras column -> PyTorch column), None when the features are in the
    same order on both sides (they never were a tensor with a channel axis: a global pooling,
    another Dense...), or ``_MODEL_INPUT`` when the walk ends on an input of the model.

    Walks back through the layers that keep the features where they are (Dropout, Activation,
    BatchNormalization, a Flatten or Reshape of what is already a vector, a nested model), to a
    Flatten -- or a Reshape to a vector -- of a tensor with a channel axis and at least one other
    axis, whose own order is in ``_flat_index``. A Concatenate of vectors is followed branch by
    branch. A layer of another kind that turns such a tensor into a vector gets a warning, since its
    feature order is unknown.
    """
    import warnings

    import keras

    for _ in range(1000):
        try:
            producer, node_index, _ = tensor._keras_history
            sources = list(producer._inbound_nodes[node_index].input_tensors)
        except (AttributeError, IndexError, ValueError, TypeError):
            return None
        if isinstance(producer, keras.layers.InputLayer) or not sources:
            return _MODEL_INPUT
        if isinstance(producer, keras.Model):  # a nested model: through it, then on from its input
            if len(producer.outputs) != 1 or len(sources) != 1:
                return None
            inner = _feature_order(producer.outputs[0], name)
            if inner is not _MODEL_INPUT:
                return inner
            tensor = sources[0]
            continue
        out_rank = len(tensor.shape)
        if len(sources) > 1:
            if out_rank != 2 or any(len(t.shape) != 2 for t in sources):
                return None
            orders = [_feature_order(t, name) for t in sources]
            widths = [t.shape[-1] for t in sources]
            plain = [None if o is _MODEL_INPUT else o for o in orders]
            if all(o is None for o in plain):
                return None
            if isinstance(producer, keras.layers.Concatenate) and None not in widths:
                parts, offset = [], 0
                for order, width in zip(plain, widths):
                    parts.append(offset + (np.arange(width) if order is None else order))
                    offset += width
                return np.concatenate(parts)
            first = plain[0]
            if all(o is not None and np.array_equal(o, first) for o in plain):
                return first  # an element-wise merge of vectors in the same order
            warnings.warn(
                f"{name}: its input goes through {type(producer).__name__} {producer.name!r}, "
                "which merges flattened tensors in a way this loader does not follow; its weights "
                "are loaded in the order of PyTorch. Check with verify_against.",
                stacklevel=5,
            )
            return None
        source = sources[0]
        shape = tuple(source.shape)
        if isinstance(producer, (keras.layers.Flatten, keras.layers.Reshape)):
            if out_rank != 2:
                return None
            if len(shape) == 2:  # a vector already: nothing moves
                tensor = source
                continue
            if len(shape) < 3 or any(d is None for d in shape[1:]):
                return None
            index = _flat_index(source, name)
            if getattr(producer, "data_format", None) == "channels_first":
                index = np.moveaxis(index, 0, -1)  # what this Flatten does first
            return index.reshape(-1)
        if len(shape) != 2:
            if out_rank == 2 and "Global" not in type(producer).__name__:
                warnings.warn(
                    f"{name}: its input comes from {type(producer).__name__} "
                    f"{producer.name!r}, which turns a {shape} tensor into a vector in an order "
                    "this loader does not know; its weights are loaded in the order of PyTorch. "
                    "Check with verify_against.",
                    stacklevel=5,
                )
            return None
        if isinstance(producer, keras.layers.Dense) or tuple(tensor.shape) != shape:
            return None  # the features are made here
        tensor = source  # a layer that keeps the features where they are
    return None


def _dense_feature_order(layer):
    """The permutation `_feature_order` finds for the input of `layer`, or None.

    `layer` is a Dense, or a BatchNormalization of vectors."""
    try:
        tensor = layer.input
    except Exception:  # not in a functional graph (a subclassed model), or several inputs
        # Nothing tells what feeds this layer. After a Flatten of a tensor with channels its
        # weights need the reordering below, and they used to be loaded without it and without a
        # word: say so.
        warnings.warn(
            f"{layer.name}: this {type(layer).__name__} is not part of a functional graph, so the "
            "loader cannot tell whether it reads a flattened (H, W, C) tensor. The order of its "
            "input features is taken as the same on both sides; if it does read one, the model is "
            "wrong (PyTorch flattens (C, H, W)). Build the model with the functional API or "
            "keras.Sequential, or pass flatten_order='channels_last' if the PyTorch model "
            "flattens channels-last. Check with verify_against.",
            stacklevel=4,
        )
        return None
    if len(tensor.shape) != 2:
        return None
    order = _feature_order(tensor, layer.name)
    return None if order is _MODEL_INPUT else order


def _refuse_dropped_bias(layer, state_dict, prefix):
    """As the hex layers do: a bias in the state dict and none in the layer is an error."""
    bias_key = _key(prefix, "bias")
    if bias_key in state_dict and state_dict[bias_key] is not None:
        raise ValueError(
            f"{layer.name}: built with use_bias=False but the state dict carries {bias_key}; "
            "the bias would be silently dropped"
        )


def _load_dense(layer, state_dict, prefix, flatten_order="channels_first"):
    """PyTorch Linear (out, in) -> Keras Dense (in, out).

    After a Flatten of a tensor with a channel axis the input features are not in the same order
    on the two sides: PyTorch flattens (C, *spatial), Keras (*spatial, C). The columns of the
    weight are then permuted accordingly -- a plain transpose loaded without an error and gave a
    wrong model (only `verify_against` would tell). That also holds when the flattened features
    are concatenated with others, flattened again or go through a nested model on the way to
    the Dense. ``flatten_order="channels_last"`` skips it, for a PyTorch model that permutes to
    channels-last itself before flattening.
    """
    w = to_numpy(state_dict[_key(prefix, "weight")])
    order = _dense_feature_order(layer) if flatten_order == "channels_first" else None
    if order is not None:
        if w.shape[1] != order.size:
            raise ValueError(
                f"{layer.name}: {prefix}.weight has {w.shape[1]} input features but the "
                f"flattened tensor it reads has {order.size}."
            )
        w = w[:, order]
    w = w.T
    weights = [w]
    if layer.use_bias:
        weights.append(to_numpy(state_dict[_key(prefix, "bias")]))
    else:
        _refuse_dropped_bias(layer, state_dict, prefix)
    layer.set_weights(weights)


def _load_conv2d(layer, state_dict, prefix):
    """PyTorch Conv2d (out, in, kh, kw) -> Keras Conv2D (kh, kw, in, out)."""
    raw = to_numpy(state_dict[_key(prefix, "weight")])
    if raw.ndim != 4:
        raise ValueError(
            f"{layer.name}: expected a 4-D PyTorch Conv2d weight (out, in, kh, kw) "
            f"but {prefix}.weight has shape {raw.shape}. A Conv3d reformulated as "
            "Conv2D is a model-specific rewrite -- set that layer's weights yourself."
        )
    w = np.transpose(raw, (2, 3, 1, 0))
    weights = [w]
    if layer.use_bias:
        weights.append(to_numpy(state_dict[_key(prefix, "bias")]))
    else:
        _refuse_dropped_bias(layer, state_dict, prefix)
    layer.set_weights(weights)


def _load_batch_norm(layer, state_dict, prefix, flatten_order="channels_first"):
    """PyTorch BatchNorm1d/2d/3d -> Keras BatchNormalization over its last axis.

    weight -> gamma, bias -> beta, running_mean -> moving_mean, running_var -> moving_variance: all
    vectors, one value per channel. On a flattened tensor the channels are the features, which are
    reordered as in `_load_dense`.
    """
    rank = layer.input_spec.ndim  # set by build
    if layer.axis not in (-1, rank - 1):
        raise ValueError(
            f"{layer.name}: normalizes axis {layer.axis} of its input, and the channels of a "
            "PyTorch BatchNorm are the last axis on the Keras side: build it with axis=-1."
        )
    values = {}
    for name, attribute, used in (
        ("weight", "gamma", layer.scale),
        ("bias", "beta", layer.center),
        ("running_mean", "moving_mean", True),
        ("running_var", "moving_variance", True),
    ):
        key = _key(prefix, name)
        present = key in state_dict and state_dict[key] is not None
        if used and not present:
            raise KeyError(
                f"{layer.name}: expects {key}, absent from the state dict. The PyTorch layer has "
                "no weight and bias with affine=False (Keras: scale=False, center=False), and no "
                "running statistics with track_running_stats=False, which Keras cannot reproduce."
            )
        if present and not used:
            flag = "scale" if attribute == "gamma" else "center"
            raise ValueError(
                f"{layer.name}: built with {flag}=False but the state dict carries {key}; it "
                "would be silently dropped"
            )
        if used:
            values[attribute] = to_numpy(state_dict[key])

    variables = {attribute: getattr(layer, attribute) for attribute in values}
    for attribute, value in values.items():
        if value.shape != tuple(variables[attribute].shape):
            raise ValueError(
                f"{layer.name}: {attribute} has shape {tuple(variables[attribute].shape)} but the "
                f"PyTorch layer has {value.shape} values. The two models are not the same "
                "architecture."
            )
    if rank == 2 and flatten_order == "channels_first":
        order = _dense_feature_order(layer)
        if order is not None:
            values = {attribute: value[order] for attribute, value in values.items()}
    if abs(float(layer.epsilon) - 1e-5) > 1e-9:
        warnings.warn(
            f"{layer.name}: epsilon is {layer.epsilon:g}. A state dict does not hold the eps of "
            "the PyTorch layer, whose default is 1e-05 (Keras: 0.001): build the Keras layer with "
            "the same value, or the outputs differ where the variance is small.",
            stacklevel=3,
        )
    for attribute, value in values.items():
        variables[attribute].assign(value)


def _loader_for(layer):
    """The function (layer, state_dict, prefix, flatten_order) that loads `layer`, or None."""
    import keras

    import keras_hexagdly as hgly

    if isinstance(layer, hgly.Conv2d):
        return lambda l, state, prefix, order: load_hex_conv2d_weights(l, state, prefix)
    if isinstance(layer, keras.layers.Dense):
        return _load_dense
    if isinstance(layer, keras.layers.BatchNormalization):
        return _load_batch_norm
    if isinstance(layer, keras.layers.Conv2D):
        return lambda l, state, prefix, order: _load_conv2d(l, state, prefix)
    return None


def load_torch_state_dict(model, state_dict, mapping, flatten_order="channels_first", ignore=()):
    """Copy PyTorch weights into `model`, layer by layer.

    Args:
        model:      a built keras.Model.
        state_dict: mapping of parameter name -> array-like (torch tensors or
                    numpy arrays; nothing torch-specific is imported).
        mapping:    {keras layer name: pytorch parameter prefix}. Explicit on
                    purpose -- see the module docstring.

        flatten_order: how the PyTorch model ordered the features it flattened
                    into a Linear. "channels_first" (default): it flattened its
                    (N, C, ...) tensor as it was, so the weight of a Dense that
                    reads a Flatten (also through Dropout, an activation, a nested
                    model, a second Flatten, a Concatenate with other vectors...,
                    or a Reshape to a vector) is reordered to Keras' (..., C) order.
                    "channels_last": it permuted to (N, ..., C) itself before
                    flattening; the weight is only transposed.
        ignore:     names of the Keras layers this call leaves alone, for the types it
                    does not handle: load their weights yourself, before or after.

    Handles keras_hexagdly.Conv2d, keras.layers.Conv2D, keras.layers.Dense and
    keras.layers.BatchNormalization (whose epsilon must be the eps of the PyTorch
    layer: a state dict does not hold it). Any other layer with weights must be in
    `ignore`, or it raises rather than being skipped, so a layer that silently
    keeps its random initialisation is impossible. This is checked first: a
    model refused for it is left unchanged.

    Always follow this with `verify_against` -- a transposed weight loads
    without complaint and only shows up as degraded accuracy.
    """
    if flatten_order not in ("channels_first", "channels_last"):
        raise ValueError("flatten_order must be 'channels_first' or 'channels_last'.")
    if isinstance(ignore, str):
        ignore = (ignore,)
    for name in ignore:
        model.get_layer(name)  # raises if absent: a misspelled name would hide nothing
        if name in mapping:
            raise ValueError(f"{name!r} is both in `mapping` and in `ignore`.")

    loaders = {}
    for keras_name in mapping:
        layer = model.get_layer(keras_name)  # raises if absent
        loaders[keras_name] = _loader_for(layer)
        if loaders[keras_name] is None:
            raise NotImplementedError(
                f"{keras_name}: no loader for {type(layer).__name__}. Set its weights directly, "
                "take it out of `mapping` and name it in `ignore`."
            )
    unmapped = [
        l.name for l in model.layers if l.weights and l.name not in mapping and l.name not in ignore
    ]
    if unmapped:
        raise ValueError(
            f"these layers carry weights but are not in `mapping`, so they would "
            f"keep their random initialisation: {unmapped}. Name in `ignore` those whose "
            "weights you set yourself."
        )

    for keras_name, prefix in mapping.items():
        loaders[keras_name](model.get_layer(keras_name), state_dict, prefix, flatten_order)
    return model


def verify_against(keras_model, torch_model, x_nchw, atol=1e-4):
    """Assert the two models agree on `x_nchw` (PyTorch's channels-first layout).

    Not optional in practice: a wrong transpose produces a model that runs and
    returns plausible numbers. `torch_model` is called as-is, so this is the one
    place torch enters -- through the caller's object, never through an import.

    The outputs must have the same shape, axes of length one aside (a PyTorch model
    that squeezes its last axis agrees with a Keras `Dense(1)`), and be finite: a NaN
    is a disagreement, in one model or in both.
    """
    to_last = lambda a: (0,) + tuple(range(2, a.ndim)) + (1,)  # noqa: E731

    if getattr(torch_model, "training", False):
        warnings.warn(
            "verify_against: the PyTorch model is in training mode; with dropout or batch "
            "normalisation it will not match the Keras model in inference. Call "
            "torch_model.eval() first.",
            stacklevel=2,
        )

    y_torch = to_numpy(torch_model(_as_tensor_like(x_nchw, torch_model)))
    y_keras = np.asarray(keras_model.predict(np.transpose(x_nchw, to_last(x_nchw)), verbose=0))

    # The OUTPUT needs converting too, not just the input: torch returns
    # (N, C, ...) and Keras (N, ..., C). Flattening both and subtracting -- as an
    # earlier revision did -- compares different memory layouts and reports a
    # large error on a perfectly good model. Outputs of rank <= 2 (after a
    # Flatten or Dense) have no channel axis to move.
    if y_torch.ndim > 2:
        y_torch = np.transpose(y_torch, to_last(y_torch))

    def shape(y):  # the batch axis, then the others without those of length one
        return y.shape[:1] + tuple(size for size in y.shape[1:] if size != 1)

    if shape(y_torch) != shape(y_keras):
        raise AssertionError(
            f"PyTorch and Keras outputs have different shapes: {y_torch.shape} (channels last) "
            f"and {y_keras.shape}."
        )
    for name, y in (("PyTorch", y_torch), ("Keras", y_keras)):
        if not np.all(np.isfinite(y)):
            raise AssertionError(
                f"The {name} model returns {int(np.sum(~np.isfinite(y)))} NaN or infinite "
                f"value(s) out of {y.size}: the two models cannot be compared on this input."
            )
    err = float(np.max(np.abs(y_torch.reshape(-1) - y_keras.reshape(-1))))
    if err > atol:
        raise AssertionError(
            f"PyTorch and Keras disagree by {err:.3e} (> {atol:.0e}). The most "
            "likely cause is a weight left in PyTorch's layout."
        )
    return err


def _as_tensor_like(x, torch_model):
    """Turn `x` into a tensor of the model's own kind, without importing torch.

    Borrows it from the model's first parameter via `new_tensor`, which carries
    the right dtype and device. Inspecting the model's module name instead does
    not work -- a layer defined in `pytorch_hexagdly` reports that module, not
    `torch`, so the conversion was silently skipped and the raw ndarray reached
    the forward pass.
    """
    try:
        param = next(torch_model.parameters())
    except (AttributeError, StopIteration):
        return x  # not a torch module; let the caller's object cope
    return param.new_tensor(np.asarray(x))
