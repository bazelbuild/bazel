# tests of assignment

# computation in a[...]=x expression.
a = [0, 1, 2, 3, 4, 5]
a[[i for i in range(6) if i == 2][0]] = "z"
assert_eq(a, [0, 1, "z", 3, 4, 5])

# Sequence assignment reads all elements of the right-hand side before assigning to any target, so
# targets that mutate the right-hand side don't affect the assigned values.
def unpack_list_grown_by_target():
    l = [1, 2]
    d = {}
    d[l.append(3)], y = l
    return d, y, l

assert_eq(unpack_list_grown_by_target(), ({None: 1}, 2, [1, 2, 3]))

def unpack_list_shrunk_by_target():
    l = [1, 2]
    d = {}
    d[l.pop()], y = l
    return d, y, l

assert_eq(unpack_list_shrunk_by_target(), ({2: 1}, 2, [1]))

def unpack_list_assigned_by_target():
    l = [1, 2, 3]
    x, l[2], y = l
    return x, l, y

assert_eq(unpack_list_assigned_by_target(), (1, [1, 2, 2], 3))

def unpack_list_swapped_by_targets():
    l = [1, 2]
    l[1], l[0] = l
    return l

assert_eq(unpack_list_swapped_by_targets(), [2, 1])

def unpack_dict_grown_by_target():
    d = {1: 2, 3: 4}
    d[5], y = d
    return d, y

assert_eq(unpack_dict_grown_by_target(), ({1: 2, 3: 4, 5: 1}, 3))

def unpack_dict_shrunk_by_target():
    d = {1: 2, 3: 4}
    e = {}
    e[d.pop(3)], y = d
    return e, y, d

assert_eq(unpack_dict_shrunk_by_target(), ({4: 1}, 3, {1: 2}))

def unpack_set_grown_by_target():
    s = set([1, 2])
    d = {}
    d[s.add(3)], y = s
    return d, y, s

assert_eq(unpack_set_grown_by_target(), ({None: 1}, 2, set([1, 2, 3])))

def unpack_in_for_loop_shrunk_by_target():
    l = [[1, 2]]
    d = {}
    for d[l[0].pop()], y in l:
        pass
    return d, y, l

assert_eq(unpack_in_for_loop_shrunk_by_target(), ({2: 1}, 2, [[1]]))

def unpack_in_comprehension_shrunk_by_target():
    l = [1, 2]
    d = {}
    ys = [y for d[l.pop()], y in [l]]
    return d, ys, l

assert_eq(unpack_in_comprehension_shrunk_by_target(), ({2: 1}, [2], [1]))
