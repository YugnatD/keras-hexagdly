# Speed benchmarks: keras_hexagdly vs. upstream PyTorch HexagDLy

`bench.py` times a `Conv2d` forward pass across 8 shape/kernel/stride
configurations, batch size 8, on CPU and (where available) GPU. Run once per
backend (`KERAS_BACKEND` is read at import time):

```
python benchmarks/bench.py pytorch                       # upstream HexagDLy, CPU
python benchmarks/bench.py pytorch_gpu                   # upstream HexagDLy, GPU (cuda)
KERAS_BACKEND=tensorflow python benchmarks/bench.py tensorflow
KERAS_BACKEND=tensorflow python benchmarks/bench.py tensorflow --compiled   # tf.function, XLA
KERAS_BACKEND=jax         python benchmarks/bench.py jax
KERAS_BACKEND=jax         python benchmarks/bench.py jax --compiled        # jax.jit
KERAS_BACKEND=torch       python benchmarks/bench.py torch                 # GPU if available
KERAS_BACKEND=torch       python benchmarks/bench.py torch --compiled      # torch.compile
KERAS_BACKEND=torch       python benchmarks/bench.py torch_cpu             # force CPU
python benchmarks/summarize.py
```

## Results (i7-13700KF · RTX 3090 Ti · CUDA 12 · torch 2.3.1 · jax 0.6.2 · tensorflow 2.21 · keras 3.12.1)

Time of one call in ms, until its result is computed (`cuda.synchronize()`, `block_until_ready()`,
`sync_devices()` after every call): the median of 30 calls, and the lower of two runs of the script.
`upstream` is HexagDLy. `jit` and `XLA` are the `--compiled` runs, which is how `model.fit` and
`model.predict` run a layer on these two backends; the other columns are eager calls.

On the GPU:

| case | upstream | keras/torch | keras/jax | keras/jax, jit | keras/tf | keras/tf, XLA |
|---|---|---|---|---|---|---|
| small k1 s1   | 0.099 | 0.270 | 1.639 | **0.032** | 2.460 | 0.166 |
| small k2 s1   | 0.126 | 0.298 | 2.488 | **0.049** | 3.259 | 0.172 |
| small k3 s1   | 0.172 | 0.319 | 3.155 | **0.078** | 4.994 | 0.185 |
| medium k2 s1  | 0.141 | 0.302 | 2.221 | **0.110** | 3.202 | 0.207 |
| medium k2 s2  | 0.203 | 0.312 | 3.608 | **0.093** | 5.034 | 0.187 |
| large k2 s1   | 0.599 | 0.544 | 2.359 | **0.503** | 3.314 | 0.551 |
| large k3 s1   | 0.928 | **0.637** | 3.373 | 0.844 | 4.742 | 0.898 |
| many channels | 0.563 | 0.541 | 2.594 | **0.449** | 3.211 | 0.553 |

On the CPU (the smallest cases vary by up to a factor of 2 between runs):

| case | upstream | keras/torch | keras/jax | keras/jax, jit | keras/tf | keras/tf, XLA |
|---|---|---|---|---|---|---|
| small k1 s1   | 0.216 | 0.580 | 1.011 | **0.098** | 2.640 | 0.245 |
| small k2 s1   | 0.515 | 0.617 | 1.312 | **0.228** | 3.546 | 0.381 |
| small k3 s1   | 0.740 | 0.662 | 1.975 | **0.326** | 5.645 | 0.388 |
| medium k2 s1  | 1.692 | **1.025** | 3.738 | 2.042 | 3.695 | 2.322 |
| medium k2 s2  | 1.198 | 0.767 | 2.496 | **0.245** | 5.770 | 0.568 |
| large k2 s1   | 20.375 | **5.605** | 28.759 | 11.785 | 17.887 | 12.050 |
| large k3 s1   | 24.365 | **10.175** | 38.095 | 19.144 | 27.715 | 18.427 |
| many channels | 9.619 | **8.716** | 25.908 | 11.036 | 15.257 | 10.978 |

Up to 0.7.2 the script did not wait for the results of JAX and TensorFlow, and measured the time to
*launch* the computation. It made little difference to the eager GPU figures published here, since
launching the many small operations of the layer is most of their time. It made compiled JAX look far
faster than it is: "3-16x faster than upstream" on a CPU, which is 0.8 to 5x here.

## Takeaways

- **Compiled JAX is the fastest in most cases**: 1.1 to 3.1 times faster than upstream on the GPU, 0.8 to
  4.9 times on the CPU. TensorFlow with XLA is between 0.6 and 1.1 times the speed of upstream on the GPU,
  0.7 to 2.1 times on the CPU.

- **Eager JAX and TensorFlow are slow**: 4 to 30 times slower than upstream on the GPU. HexagDLy's
  sub-kernel decomposition takes many small operations, each launched on its own. Compile
  (`jax.jit`, `tf.function(jit_compile=True)`), or use `fit` / `predict`, which do.

- **The torch backend is always eager, so it does not use that decomposition**: it computes two dense
  convolutions instead (`_torch_conv.py`). On the GPU it is as fast as upstream or faster on the large
  cases (1.0 to 1.5 times) and 1.5 to 2.7 times slower on the small and medium ones, where a call is
  mostly launch time (0.3 ms). On the CPU it is 1.1 to 3.6 times faster, except on the two smallest cases.

- **`torch.compile` brings nothing here.** It runs with torch 2.14 and 2.15, but fails
  with the torch 2.3.1 of the tables, on the convolutions of Keras too. Where it was timed
  (`fit` and `predict` with `jit_compile=True`, torch 2.12, RTX 500 Ada) it was slower than
  eager, for hexagonal and square convolutions alike.
