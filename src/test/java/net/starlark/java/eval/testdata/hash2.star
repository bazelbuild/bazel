# hash2

# Values computed independently with Python's hashlib:
#   int.from_bytes(sha256(b"bazel_hash2".ljust(64, b"\0") + data).digest()[:8], "big") >> 1
# where data is each string's length in UTF-8 bytes in decimal, a colon and its UTF-8 bytes.
assert_eq(hash2(""), 7926466905320344236)
assert_eq(hash2("starlark"), 878696867753037492)
assert_eq(hash2("Hello, world!"), 2056378646540822550)
assert_eq(hash2("x" * 100), 5864150934852309227)
assert_eq(hash2("a", "bc"), 5414086503789576162)
assert_eq(hash2("ab", "c"), 8150963196776411163)

# Non-ASCII strings hash as their UTF-8 bytes, however the interpreter stores strings.
assert_eq(hash2("é€😀"), 8931148035370622)

# All of these would hash the same if hash2 joined its arguments, and some if it skipped empty ones.
values = [
    ("abc",),
    ("abc", ""),
    ("", "abc"),
    ("ab", "c"),
    ("a", "bc"),
    ("a", "", "bc"),
    ("a", "b", "c"),
]
assert_eq(len({hash2(*v): None for v in values}), len(values))
assert_eq(len({hash2(*([""] * k)): None for k in range(1, 5)}), 4)

---
hash2() ### missing 1 required positional argument: value
---
hash2(1) ### parameter 'value' got value of type 'int', want 'string'
---
hash2("a", None) ### argument 2 got value of type 'NoneType', want 'string'
