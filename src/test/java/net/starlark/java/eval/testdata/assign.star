# tests of assignment

# computation in a[...]=x expression.
a = [0, 1, 2, 3, 4, 5]
a[[i for i in range(6) if i == 2][0]] = "z"
assert_eq(a, [0, 1, "z", 3, 4, 5])

# Sequence assignment evaluates the right-hand side first, then assigns to the targets from left to
# right, evaluating the operands of each target just before assigning to it.
log = []

def f(x):
    log.append(x)
    return x

d = {}
d[f("a")], [d[f("b")], d[f("c")]] = f(1), (f(2), f(3))
assert_eq(log, [1, 2, 3, "a", "b", "c"])
assert_eq(d, {"a": 1, "b": 2, "c": 3})
