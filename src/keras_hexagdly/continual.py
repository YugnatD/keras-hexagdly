"""Continual mode: a 3D model that reads its stream packet by packet instead of clip by clip.

A model of ``Conv3d`` layers trained on clips of D frames computes everything again when the clip
moves on by one frame, although all but one of its frames are the same. ``to_continual`` turns it
into a model that is given the new frames only, one or a few at a time, and remembers the older ones
it still needs (the idea of "Continual 3D Convolutional Neural Networks", arXiv 2106.00050):

    clip_model = keras.Model(...)                  # input (D, H, W, C), trained as usual
    stream_model = to_continual(clip_model)        # input (1, H, W, C), same weights
    y = stream_model.predict(frames[:, None])      # frames: (T, H, W, C), one output per frame

``y[t]`` is what ``clip_model`` gives for the clip that ends with frame ``t``.

**The batch axis is time.** The elements of a batch are consecutive packets of ONE stream, and a
batch goes on where the one before stopped, so the ``batch_size`` of ``predict`` changes nothing to
the result. It is also what the firmware does: each call of an hls4ml model is the next packet.
``reset_history`` starts a new stream. The model is for inference: train the clip model.

What is remembered is the *input* of each layer that looks along the time axis, in a
``FrameHistory`` placed in front of it. Stored after the input quantizer of the layer, it costs
the registers of the quantized frames and nothing else.
"""

import math
import warnings

import keras

from .layers import (
    Conv3d,
    Conv3d_CustomKernel,
    MaxPool3d,
    _copy_layer,
    _require_static_spatial,
)


class _HoldsFrames:
    """The last ``history`` frames of a stream, kept from one call to the next.

    Goes before ``keras.layers.Layer`` in the bases of the layers that have a history. The frames
    are a non-trainable variable, zero at the start, which is not saved with the model: a model that
    is loaded, or whose weights are, starts a new stream."""

    history = 0

    def _build_history(self, input_shape):
        if None in tuple(input_shape)[1:]:
            raise ValueError(
                f"{self.name}: every axis but the batch must have a fixed size, got "
                f"input_shape={tuple(input_shape)}."
            )
        if self.history:
            self.frames = self.add_weight(
                name="frames",
                shape=(self.history, *input_shape[2:]),
                dtype=self.compute_dtype,
                initializer="zeros",
                trainable=False,
            )

    def _with_history(self, x):
        """``(B, N, ...)`` -> ``(B, history + N, ...)``: each packet of N frames behind the
        ``history`` frames that come before it in the stream."""
        if not self.history:
            return x
        packet, length = x.shape[1], self.history + x.shape[1]
        stream = keras.ops.concatenate(
            [
                keras.ops.cast(self.frames, x.dtype),
                keras.ops.reshape(x, (-1, *x.shape[2:])),
            ],
            axis=0,
        )
        first = keras.ops.arange(keras.ops.shape(x)[0], dtype="int32") * packet
        index = first[:, None] + keras.ops.arange(length, dtype="int32")[None]
        self.frames.assign(stream[-self.history :])
        return keras.ops.reshape(keras.ops.take(stream, index, axis=0), (-1, length, *x.shape[2:]))

    def reset_state(self):
        """Forget the frames: the next call starts a new stream."""
        if self.history and self.built:
            # not zeros_like, which JAX 0.12 refuses on a Keras variable
            self.frames.assign(keras.ops.zeros(self.frames.shape, self.frames.dtype))

    def save_own_variables(self, store):
        pass

    def load_own_variables(self, store):
        self.reset_state()


@keras.saving.register_keras_serializable(package="hexagdly_tf")
class FrameHistory(_HoldsFrames, keras.layers.Layer):
    """Puts the last ``history`` frames of the stream in front of each packet.

    Input:  (B, N, H, W, C), B consecutive packets of N frames of one stream
    Output: (B, history + N, H, W, C), oldest frame first (the axes after N may be any others)

    ``to_continual`` places one in front of every layer that looks along the time axis. The frames
    from before the start of the stream are zeros.
    """

    def __init__(self, history, **kwargs):
        super().__init__(**kwargs)
        self.history = int(history)
        if self.history < 1:
            raise ValueError(f"history must be at least 1 frame, got {history!r}.")

    def build(self, input_shape):
        self._build_history(input_shape)
        super().build(input_shape)

    def call(self, x, training=None):
        if training:
            raise ValueError(
                f"{self.name}: a continual model cannot be trained, since the elements of its "
                "batches are consecutive packets of one stream. Train the clip model it was made "
                "from and call to_continual again."
            )
        return self._with_history(x)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.history + input_shape[1], *input_shape[2:])

    def get_config(self):
        config = super().get_config()
        config["history"] = self.history
        return config


def reset_history(model):
    """Start a new stream: every frame that ``model`` remembers goes back to zero."""
    for layer in model._flatten_layers():
        if isinstance(layer, _HoldsFrames):
            layer.reset_state()


class _Frames:
    """What a tensor of the continual model is, compared with the one of the clip model.

    n:      frames of the tensor per packet; None once the whole clip is there (after a Flatten)
    clip:   frames of the same tensor in the clip model
    step:   input frames between two frames of the tensor
    before: input frames from the start of the last frame's receptive field to the end of the packet
    """

    def __init__(self, n, clip, step, before):
        self.n, self.clip, self.step, self.before = n, clip, step, before

    def key(self):
        return (self.n, self.clip, self.step, self.before)

    def after(self, depth_size, depth_stride):
        """The output of a layer with this kernel and stride along the time axis."""
        # a stride above the kernel size skips the last frames of each packet
        skipped = max(0, depth_stride - depth_size)
        return _Frames(
            self.n // depth_stride,
            (self.clip - depth_size) // depth_stride + 1,
            self.step * depth_stride,
            self.before + (depth_size - 1 + skipped) * self.step,
        )

    def whole(self):
        """The tensor with all the frames of the clip."""
        return _Frames(None, self.clip, self.step, self.before + (self.clip - 1) * self.step)

    def needed(self):
        """Input frames that the output of a packet depends on, counted from its last one."""
        return self.before + ((self.n or 1) - 1) * self.step


_ELEMENTWISE_LAYERS = (
    keras.layers.ReLU,
    keras.layers.LeakyReLU,
    keras.layers.ELU,
    keras.layers.PReLU,
    keras.layers.Dropout,
    keras.layers.SpatialDropout3D,
    keras.layers.GaussianNoise,
    keras.layers.GaussianDropout,
    keras.layers.Rescaling,
    keras.layers.Identity,
    keras.layers.TimeDistributed,
    keras.layers.Add,
    keras.layers.Subtract,
    keras.layers.Multiply,
    keras.layers.Average,
    keras.layers.Maximum,
    keras.layers.Minimum,
    keras.layers.Dense,
)
_ELEMENTWISE_OPS = ("Cast", "Add", "Subtract", "Multiply", "Maximum", "Minimum", "Relu")
# they are given the whole clip because it is what they are for: nothing to warn about
_ON_THE_CLIP = (
    keras.layers.Flatten,
    keras.layers.Reshape,
    keras.layers.GlobalAveragePooling3D,
    keras.layers.GlobalMaxPooling3D,
    keras.layers.GlobalAveragePooling1D,
    keras.layers.GlobalMaxPooling1D,
)


def _is_frame_by_frame(operation, tensors):
    """Whether ``operation`` gives each frame its own output, the same on any number of frames."""
    rank = len(tensors[0].shape)  # (B, N, ...): the axes above 1 are those of a frame
    if any(len(t.shape) != rank for t in tensors):
        return False
    if not isinstance(operation, keras.layers.Layer):
        return type(operation).__name__ in _ELEMENTWISE_OPS
    if isinstance(operation, keras.layers.Activation):
        module = getattr(operation.activation, "__module__", None) or ""
        return module.split(".")[0] == "keras"  # not a function of the user, which may do anything
    if isinstance(operation, keras.layers.BatchNormalization):
        return operation.axis % rank == rank - 1
    if isinstance(operation, keras.layers.LayerNormalization):
        axes = operation.axis if isinstance(operation.axis, (list, tuple)) else [operation.axis]
        return all(axis % rank > 1 for axis in axes)
    if isinstance(operation, keras.layers.Concatenate):
        return operation.axis % rank > 1
    if type(operation).__module__.startswith("hgq") and type(operation).__name__ == "Quantizer":
        return True  # one with a width per frame is caught by the shape of its variables
    return isinstance(operation, _ELEMENTWISE_LAYERS)


class _ContinualGraph:
    """Rebuilds the graph of a clip model for packets of a few frames, see ``to_continual``."""

    def __init__(self):
        self.known = {}  # id of a new tensor -> (its _Frames or None, the tensor, kept alive)
        self.copies = {}  # id of an original layer -> its copy, shared by all its calls
        self.names = {}  # name of a layer -> number of histories it has

    def set(self, tensors, frames):
        for tensor in keras.tree.flatten(tensors):
            self.known[id(tensor)] = (frames, tensor)

    def frames(self, tensor):
        return self.known[id(tensor)][0]

    def call(self, operation):
        return lambda *args, **kwargs: self._apply(operation, args, kwargs)

    def _apply(self, operation, args, kwargs):
        tensors = [t for t in keras.tree.flatten((args, kwargs)) if id(t) in self.known]
        timed = [t for t in tensors if self.frames(t) is not None and self.frames(t).n is not None]
        if not timed:
            return self._done(operation, self._run(operation, args, kwargs), tensors)

        if isinstance(operation, (Conv3d, Conv3d_CustomKernel, MaxPool3d)):
            size, stride = operation.depth_size, operation.depth_stride
            if getattr(operation, "depth_padding", "valid") == "valid" or size == 1:
                return self._along_time(operation, args, kwargs, timed[0], size, stride)
            reason = "of its depth_padding='same': build it with 'valid' to avoid that"
        elif len(timed) == len(tensors) and _is_frame_by_frame(operation, tensors):
            outputs = self._run(operation, args, kwargs, required=False)
            if outputs is not None:
                return self._done(operation, outputs, tensors)
            reason = "its variables depend on the number of frames"
        else:
            reason = "it is not known to work frame by frame"

        # Always right, whatever the layer does: give it all the frames of the clip.
        if not isinstance(operation, _ON_THE_CLIP):
            warnings.warn(
                f"to_continual: {operation.name!r} ({type(operation).__name__}) and what follows "
                f"it are computed on the whole clip for every packet, because {reason}. The "
                "result is right, but nothing is saved from there on.",
                stacklevel=2,
            )
        whole = {id(t): self._whole(operation, t) for t in timed}
        args, kwargs = keras.tree.map_structure(lambda t: whole.get(id(t), t), (args, kwargs))
        tensors = [whole.get(id(t), t) for t in tensors]
        return self._done(operation, self._run(operation, args, kwargs), tensors)

    def _run(self, operation, args, kwargs, required=True):
        """The outputs of the copy of ``operation``, which gets the values of its variables. None
        when they do not have the same shapes on these inputs, unless it is ``required``."""
        if not isinstance(operation, keras.layers.Layer):
            return operation(*args, **kwargs)
        copy = self.copies.get(id(operation))
        if copy is not None:
            return copy(*args, **kwargs)
        copy = _copy_layer(operation, built=False)
        outputs = copy(*args, **kwargs)
        if [tuple(w.shape) for w in copy.weights] != [tuple(w.shape) for w in operation.weights]:
            if required:
                raise ValueError(
                    f"to_continual cannot copy {operation.name!r} ({type(operation).__name__}): "
                    "the variables of the copy do not have the shapes of the original."
                )
            return None
        if copy is not operation:
            copy.set_weights(operation.get_weights())
        self.copies[id(operation)] = copy
        return outputs

    def _done(self, operation, outputs, tensors):
        """Records what the outputs of a layer that does not look along the time axis are."""
        inputs = [self.frames(t) for t in tensors if self.frames(t) is not None]
        for other in inputs[1:]:
            if other.n is None and inputs[0].n is None:
                aligned = other.before == inputs[0].before
            else:
                aligned = other.key() == inputs[0].key()
            if not aligned:
                raise ValueError(
                    f"to_continual: the branches that meet in {operation.name!r} do not end on "
                    "the same frame of the stream, because of their depth strides. Give them "
                    "kernels and strides that leave no frame of the clip unused."
                )
        self.set(outputs, inputs[0] if inputs else None)
        return outputs

    def _history(self, operation, tensor, history):
        if not history:
            return tensor
        count = self.names[operation.name] = self.names.get(operation.name, 0) + 1
        suffix = "" if count == 1 else f"_{count}"
        return FrameHistory(history, name=f"{operation.name}_history{suffix}")(tensor)

    def _along_time(self, operation, args, kwargs, tensor, size, stride):
        frames = self.frames(tensor)
        if frames.n % stride:
            raise ValueError(
                f"to_continual: {operation.name!r} has a depth stride of {stride} and gets "
                f"{frames.n} frame(s) per packet. The number of frames per packet must be a "
                "multiple of the product of the depth strides."
            )
        longer = self._history(operation, tensor, max(0, size - stride))
        args, kwargs = keras.tree.map_structure(
            lambda t: longer if t is tensor else t, (args, kwargs)
        )
        outputs = self._run(operation, args, kwargs)
        self.set(outputs, frames.after(size, stride))
        return outputs

    def _whole(self, operation, tensor):
        frames = self.frames(tensor)
        if frames.n > frames.clip:
            raise ValueError(
                f"to_continual: {operation.name!r} reads the {frames.clip} frames of the clip at "
                f"once, fewer than the {frames.n} it gets per packet. Use fewer frames per packet."
            )
        whole = self._history(operation, tensor, frames.clip - frames.n)
        self.set(whole, frames.whole())
        return whole


def to_continual(model, frames=1):
    """The model that computes on a stream, packet by packet, what ``model`` computes on clips.

    Args:
        model: a built Functional or Sequential model with ``(D, H, W, C)`` inputs, for example one
            with ``Conv3d`` layers. A quantized model goes through ``freeze`` first. It is not
            modified, and the new model has its own copy of the weights.
        frames: the frames per packet, a multiple of the product of the depth strides. One packet
            gives one output (or ``frames`` / product of the depth strides, when the model has no
            layer that gathers the time axis).

    Returns:
        A ``keras.Model`` with ``(frames, H, W, C)`` inputs. Its batches are consecutive packets of
        one stream (see the module). It goes through ``patch_model_for_hls`` like any other, for
        ``io_parallel``.

    The output for a packet is the one of ``model`` for the clip that ends with it. A clip whose
    last frames are unused, because of a depth stride that does not divide, has them unused here as
    well: the output then corresponds to the clip whose last *used* frame ends the packet.

    The first ``warmup_packets`` outputs of a stream (an attribute of the returned model) depend on
    frames from before its start, which count as zeros in every layer: ignore them.

    Every layer that looks along the time axis gets a ``FrameHistory`` of ``depth_size -
    depth_stride`` frames, and the first layer that needs the whole clip (``Flatten``, a global
    pooling) one that completes it. The layers that work frame by frame are left as they are.
    ``depth_padding="same"`` has no continual form: the ends of a clip are inside the stream. Such a
    layer is given the whole clip for every packet, with a warning, and so is any layer that is not
    known here.
    """
    if not isinstance(model, keras.Model):
        raise TypeError(f"to_continual expects a Keras model, got {type(model).__name__}.")
    if getattr(model, "inputs", None) is None:
        raise ValueError(
            f"to_continual needs a built Functional or Sequential model ({model.name!r} has no "
            "inputs yet: give it an Input or call it once)."
        )
    if isinstance(frames, bool) or int(frames) != frames or frames < 1:
        raise ValueError(f"frames must be a positive integer, got {frames!r}.")
    frames = int(frames)
    unfrozen = [
        layer.name
        for layer in model._flatten_layers(include_self=False)
        if getattr(layer, "_hexagdly_qat", False)
    ]
    if unfrozen:
        raise ValueError(
            f"to_continual: the quantized layers {unfrozen} are not frozen. Call "
            "keras_hexagdly.freeze(model) first and convert the model it returns: its input "
            "quantizers are then layers, and the quantized frames are what is remembered."
        )
    if any(isinstance(layer, _HoldsFrames) for layer in model._flatten_layers()):
        raise ValueError(f"to_continual: {model.name!r} is already a continual model.")
    if isinstance(model, keras.Sequential):
        model = keras.Model(model.inputs, model.outputs, name=model.name)

    graph, inputs = _ContinualGraph(), []
    for tensor in model.inputs:
        shape = tuple(tensor.shape)
        timed = len(shape) == 5
        if timed:
            _require_static_spatial(shape, 3)
            shape = (shape[0], frames, *shape[2:])
        new = keras.Input(
            batch_shape=shape, dtype=tensor.dtype, name=tensor._keras_history.operation.name
        )
        graph.set(new, _Frames(frames, int(tensor.shape[1]), 1, 1) if timed else None)
        inputs.append(new)
    if not any(len(t.shape) == 5 for t in model.inputs):
        raise ValueError(
            f"to_continual: {model.name!r} has no (D, H, W, C) input, hence no time axis."
        )
    outputs = model._run_through_graph(inputs, graph.call)
    structure = keras.tree.pack_sequence_as(model.input, inputs)
    continual = keras.Model(structure, outputs, name=model.name + "_continual")
    needed = [graph.frames(t).needed() for t in continual.outputs if graph.frames(t) is not None]
    continual.warmup_packets = math.ceil(max(needed, default=1) / frames) - 1
    return continual
