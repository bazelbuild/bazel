# tests of assignment

# computation in a[...]=x expression.
a = [0, 1, 2, 3, 4, 5]
a[[i for i in range(6) if i == 2][0]] = "z"
assert_eq(a, [0, 1, "z", 3, 4, 5])

# Sequence assignment reads all elements of the right-hand side before assigning to any target, so
# targets that mutate the right-hand side don't affect the assigned values.
def test_unpack_list_grown_by_target():
    l = [1, 2]
    d = {}
    d[l.append(3)], y = l
    assert_eq(d, {None: 1})
    assert_eq(y, 2)
    assert_eq(l, [1, 2, 3])

test_unpack_list_grown_by_target()

def test_unpack_list_shrunk_by_target():
    l = [1, 2]
    d = {}
    d[l.pop()], y = l
    assert_eq(d, {2: 1})
    assert_eq(y, 2)
    assert_eq(l, [1])

test_unpack_list_shrunk_by_target()

def test_unpack_list_assigned_by_target():
    l = [1, 2, 3]
    x, l[2], y = l
    assert_eq(x, 1)
    assert_eq(l, [1, 2, 2])
    assert_eq(y, 3)

test_unpack_list_assigned_by_target()

def test_unpack_list_swapped_by_targets():
    l = [1, 2]
    l[1], l[0] = l
    assert_eq(l, [2, 1])

test_unpack_list_swapped_by_targets()

def test_unpack_dict_grown_by_target():
    d = {1: 2, 3: 4}
    d[5], y = d
    assert_eq(d, {1: 2, 3: 4, 5: 1})
    assert_eq(y, 3)

test_unpack_dict_grown_by_target()

def test_unpack_dict_shrunk_by_target():
    d = {1: 2, 3: 4}
    e = {}
    e[d.pop(3)], y = d
    assert_eq(e, {4: 1})
    assert_eq(y, 3)
    assert_eq(d, {1: 2})

test_unpack_dict_shrunk_by_target()

def test_unpack_set_grown_by_target():
    s = set([1, 2])
    d = {}
    d[s.add(3)], y = s
    assert_eq(d, {None: 1})
    assert_eq(y, 2)
    assert_eq(s, set([1, 2, 3]))

test_unpack_set_grown_by_target()

def test_unpack_in_for_loop_shrunk_by_target():
    l = [[1, 2]]
    d = {}
    for d[l[0].pop()], y in l:
        pass
    assert_eq(d, {2: 1})
    assert_eq(y, 2)
    assert_eq(l, [[1]])

test_unpack_in_for_loop_shrunk_by_target()

def test_unpack_in_comprehension_shrunk_by_target():
    l = [1, 2]
    d = {}
    ys = [y for d[l.pop()], y in [l]]
    assert_eq(d, {2: 1})
    assert_eq(ys, [2])
    assert_eq(l, [1])

test_unpack_in_comprehension_shrunk_by_target()
