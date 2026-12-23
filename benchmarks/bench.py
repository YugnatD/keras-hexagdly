"""Forward-pass speed benchmark: keras_hexagdly (on each Keras 3 backend) vs
the upstream PyTorch hexagdly package.

Run once per backend (KERAS_BACKEND is read at import time, so each backend
needs its own process), then aggregate with summarize.py:

    KERAS_BACKEND=tensorflow python benchmarks/bench.py tensorflow
    KERAS_BACKEND=torch       python benchmarks/bench.py torch
    KERAS_BACKEND=torch       python benchmarks/bench.py torch_cpu   # force CPU
    KERAS_BACKEND=jax         python benchmarks/bench.py jax
                              python benchmarks/bench.py pytorch      # CPU oracle
                              python benchmarks/bench.py pytorch_gpu  # GPU oracle
    python benchmarks/summarize.py
"""

import json
import sys
import time

import numpy as np

CASES = [
    # name,            H,   W,  Cin, Cout, kernel_size, stride
    ("small_k1_s1", 20, 20, 4, 8, 1, 1),
    ("small_k2_s1", 20, 20, 4, 8, 2, 1),
    ("small_k3_s1", 20, 20, 4, 8, 3, 1),
    ("medium_k2_s1", 64, 64, 8, 16, 2, 1),
    ("medium_k2_s2", 64, 64, 8, 16, 2, 2),
    ("large_k2_s1", 128, 128, 16, 32, 2, 1),
    ("large_k3_s1", 128, 128, 16, 32, 3, 1),
    ("many_channels", 64, 64, 64, 64, 2, 1),
]

BATCH = 8
N_WARMUP = 5
N_REPS = 30


def _timed(call, x, wait):
    """Median time in ms of one ``call(x)``, its result included.

    On a GPU a call returns before its result exists, on every backend. ``wait(y)`` blocks until
    ``y`` is computed; it follows each call, warm-up included, so that a call never pays for the
    previous one.
    """
    for _ in range(N_WARMUP):
        wait(call(x))
    times = []
    for _ in range(N_REPS):
        t0 = time.perf_counter()
        wait(call(x))
        times.append(time.perf_counter() - t0)
    return float(np.median(times)) * 1000


def _wait_function(backend):
    """What blocks until a tensor of this backend is computed."""
    if backend == "jax":
        import jax

        return jax.block_until_ready
    if backend == "torch":
        import torch

        return lambda y: torch.cuda.synchronize() if y.is_cuda else None
    if backend == "tensorflow":
        import tensorflow as tf

        # On a CPU eager TensorFlow is synchronous, and sync_devices does nothing.
        return lambda y: tf.test.experimental.sync_devices()
    raise ValueError(f"no way to wait for a result of the {backend!r} backend")


def bench_keras_hexagdly(compiled=False, device=None):
    import contextlib

    import keras

    import keras_hexagdly as hgly

    backend = keras.backend.backend()
    wait = _wait_function(backend)
    if backend == "torch":
        import torch

        no_grad = torch.no_grad()  # as for the upstream layer: inference only
    else:
        no_grad = contextlib.nullcontext()
    results = []
    with no_grad, keras.device(device) if device else contextlib.nullcontext():
        for name, h, w, cin, cout, k, s in CASES:
            layer = hgly.Conv2d(cout, kernel_size=k, strides=s, use_bias=True)
            x = keras.ops.convert_to_tensor(np.random.randn(BATCH, h, w, cin).astype(np.float32))
            layer(x)  # builds the weights, outside any compilation

            call = layer
            if compiled:
                if backend == "tensorflow":
                    import tensorflow as tf

                    # XLA, as model.fit and model.predict do by default for this layer
                    call = tf.function(layer, jit_compile=True)
                elif backend == "jax":
                    import jax

                    call = jax.jit(layer)
                elif backend == "torch":
                    call = torch.compile(layer)
            results.append((name, _timed(call, x, wait)))
    return results


def bench_pytorch(device="cpu"):
    import hexagdly
    import torch

    wait = _wait_function("torch")
    results = []
    with torch.no_grad():
        for name, h, w, cin, cout, k, s in CASES:
            layer = hexagdly.Conv2d(cin, cout, kernel_size=k, stride=s, bias=True).to(device)
            x = torch.from_numpy(np.random.randn(BATCH, cin, h, w).astype(np.float32)).to(device)
            results.append((name, _timed(layer, x, wait)))
    return results


if __name__ == "__main__":
    which = sys.argv[1]
    compiled = "--compiled" in sys.argv
    if which == "pytorch":
        results = bench_pytorch(device="cpu")
    elif which == "pytorch_gpu":
        results = bench_pytorch(device="cuda")
    elif which == "torch_cpu":
        results = bench_keras_hexagdly(compiled=compiled, device="cpu")
    else:
        results = bench_keras_hexagdly(compiled=compiled)
    if compiled:
        which += "_compiled"

    out = {"backend": which, "results": results}
    path = f"benchmarks/results_{which}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")
    for name, ms in results:
        print(f"  {name:>16s}: {ms:7.3f} ms")
