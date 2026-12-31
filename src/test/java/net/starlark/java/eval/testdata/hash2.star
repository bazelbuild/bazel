# hash2

# Values computed independently with Python's hashlib:
#   int.from_bytes(sha256(b"bazel_hash2".ljust(64, b"\0") + data).digest()[:16], "big")
# where data is each string's length in UTF-8 bytes in decimal, a colon and its UTF-8 bytes.
assert_eq(hash2(""), 292435012822345899225641918795365899722)
assert_eq(hash2("starlark"), 32418192475620979946626604789901934455)
assert_eq(hash2("Hello, world!"), 75866981222759574245745243156628733724)
assert_eq(hash2("x" * 100), 216348983009650324285667237935789213632)
assert_eq(hash2("a", "bc"), 199744536256662459876680186718282495902)
assert_eq(hash2("ab", "c"), 300717464090319848904394223370458624590)

# The top 40 bits, as suggested in the documentation.
assert_eq("%x" % (hash2("Hello, world!") >> 88), "391372f7bd")

# Non-ASCII strings hash as their UTF-8 bytes, however the interpreter stores strings.
assert_eq(hash2("é€😀"), 329501204185791479277899299354877831)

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
