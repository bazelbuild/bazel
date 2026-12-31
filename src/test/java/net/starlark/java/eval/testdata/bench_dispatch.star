"""Benchmarks argument binding and method calls, with a loop control.

Run with

    bazel run //src/test/java/net/starlark/java/eval:Benchmarks -- --filter bench_dispatch
"""

def _benchmark(work, result_after):
    def bench(b):
        n = b.n

        # Warm up the JVM with the same inputs as the timed call.
        expected = work(n)
        if n and expected != result_after(n):
            fail("after %d iterations, got %s, want %s" % (n, expected, result_after(n)))
        b.restart()
        if work(n) != expected:
            fail("result changed after warmup")

    return bench

def _pick(_x, y = 7, _z = 11):
    return y

def _positional(n):
    value = None
    for i in range(n):
        value = _pick(i)
    return value

def _keyword(n):
    value = None
    for i in range(n):
        value = _pick(_z = 12, _x = i, y = i)
    return value

def _nested(n):
    value = None
    for i in range(n):
        value = _pick(_pick(i), _pick(i, y = _pick(i)))
    return value

_PATH = "bazel-out/k8-fastbuild/bin/library.py"

def _methods(n):
    path = _PATH
    d = {path: 17}
    value = None
    for _ in range(n):
        if path.startswith("bazel-out/") and path.endswith(".py"):
            value = d.get(path) + len(path)
    return value

def _loop_control(n):
    x, y = 1, 2
    for _ in range(n):
        tmp = x
        x = y
        y = tmp
    return x

bench_positional = _benchmark(_positional, lambda n: 7)
bench_keyword = _benchmark(_keyword, lambda n: n - 1)
bench_nested = _benchmark(_nested, lambda n: 7)
bench_methods = _benchmark(_methods, lambda n: 17 + len(_PATH))
bench_loop_control = _benchmark(_loop_control, lambda n: 2 if n % 2 else 1)
