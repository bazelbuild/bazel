load("@rules_java//java:defs.bzl", "java_library", "java_test")

package(
    default_applicable_licenses = ["//:license"],
)

filegroup(
    name = "srcs",
    testonly = 0,
    srcs = glob(["**"]) + [
        "//src/test/java/com/google/devtools/build/lib/skyframe/serialization/analysis:srcs",
        "//src/test/java/com/google/devtools/build/lib/skyframe/serialization/autocodec:srcs",
        "//src/test/java/com/google/devtools/build/lib/skyframe/serialization/strings:srcs",
        "//src/test/java/com/google/devtools/build/lib/skyframe/serialization/testutils:srcs",
    ],
    visibility = [
        "//src/test/java/com/google/devtools/build/lib:__pkg__",
        "//src/test/java/com/google/devtools/build/lib/skyframe:__pkg__",
    ],
)

java_test(
    name = "WireTypeTest",
    size = "small",
    srcs = ["WireTypeTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:wire_type",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "PackageLookupValueCodecTest",
    size = "small",
    srcs = ["PackageLookupValueCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/packages",
        "//src/main/java/com/google/devtools/build/lib/skyframe:package_lookup_value",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/com/google/devtools/build/lib/vfs",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "MutableListCodecTest",
    size = "small",
    srcs = ["MutableListCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/net/starlark/java/eval",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "SingletonCodecTest",
    size = "small",
    srcs = ["SingletonCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "TupleCodecTest",
    size = "small",
    srcs = ["TupleCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/net/starlark/java/eval",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "TransitiveTraversalValueCodecTest",
    size = "small",
    srcs = ["TransitiveTraversalValueCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/analysis:transitive_info_provider",
        "//src/main/java/com/google/devtools/build/lib/packages",
        "//src/main/java/com/google/devtools/build/lib/packages:provider",
        "//src/main/java/com/google/devtools/build/lib/skyframe:transitive_traversal_value",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/mockito",
    ],
)

java_test(
    name = "MemoizerTest",
    size = "small",
    srcs = ["MemoizerTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils:round-tripping",
        "//src/main/java/com/google/devtools/build/lib/util:hash_codes",
        "//third_party/java/error_prone:annotations",
        "//third_party/java/guava:collect",
        "//third_party/java/jsr305_annotations",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "RecursivePkgKeyCodecTest",
    size = "small",
    srcs = ["RecursivePkgKeyCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/cmdline",
        "//src/main/java/com/google/devtools/build/lib/skyframe:recursive_pkg_key",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "RootedPathCodecTest",
    size = "small",
    srcs = ["RootedPathCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/com/google/devtools/build/lib/vfs",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "IgnoredSubdirectoriesValueCodecTest",
    size = "small",
    srcs = ["IgnoredSubdirectoriesValueCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe:ignored_subdirectories_value",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/com/google/devtools/build/lib/vfs:pathfragment",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "LongCodecTest",
    size = "small",
    srcs = ["LongCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "StarlarkInfoCodecTest",
    size = "small",
    srcs = ["StarlarkInfoCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/cmdline",
        "//src/main/java/com/google/devtools/build/lib/packages:provider",
        "//src/main/java/com/google/devtools/build/lib/skyframe:bzl_load_value",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/skyframe",
        "//src/main/java/net/starlark/java/eval",
        "//src/test/java/com/google/devtools/build/lib/analysis/util",
        "//src/test/java/com/google/devtools/build/lib/skyframe/util:SkyframeExecutorTestUtils",
        "//third_party/java/guava:collect",
        "//third_party/java/guava:concurrent",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "StatementCodecTest",
    size = "small",
    srcs = ["StatementCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/net/starlark/java/syntax",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "ByteArrayCodecTest",
    size = "small",
    srcs = ["ByteArrayCodecTest.java"],
    javacopts = [
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "IntegerCodecTest",
    size = "small",
    srcs = ["IntegerCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "NullableListCodecTest",
    size = "small",
    srcs = ["NullableListCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "BooleanCodecTest",
    size = "small",
    srcs = ["BooleanCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "ExpressionCodecTest",
    size = "small",
    srcs = ["ExpressionCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/net/starlark/java/syntax",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "FileSymlinkExceptionCodecTest",
    size = "small",
    srcs = ["FileSymlinkExceptionCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/io:file_symlink_cycle_exception",
        "//src/main/java/com/google/devtools/build/lib/io:file_symlink_exception",
        "//src/main/java/com/google/devtools/build/lib/io:file_symlink_infinite_expansion_exception",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/com/google/devtools/build/lib/vfs",
        "//src/main/java/com/google/devtools/build/lib/vfs:pathfragment",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "NoSuchTargetExceptionCodecTest",
    size = "small",
    srcs = ["NoSuchTargetExceptionCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/cmdline",
        "//src/main/java/com/google/devtools/build/lib/packages",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/junit",
        "//third_party/java/mockito",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "DirectoryListingValueCodecTest",
    size = "small",
    srcs = ["DirectoryListingValueCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe:directory_listing_state_value",
        "//src/main/java/com/google/devtools/build/lib/skyframe:directory_listing_value",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/com/google/devtools/build/lib/vfs",
        "//src/main/java/com/google/devtools/build/lib/vfs:pathfragment",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "DirectoryListingStateValueCodecTest",
    size = "small",
    srcs = ["DirectoryListingStateValueCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe:directory_listing_state_value",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/com/google/devtools/build/lib/vfs",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "DictCodecTest",
    size = "small",
    srcs = ["DictCodecTest.java"],
    runtime_deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:starlark_collection_codecs",
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/net/starlark/java/eval",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/testparameterinjector",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "StarlarkSetCodecTest",
    size = "small",
    srcs = ["StarlarkSetCodecTest.java"],
    runtime_deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:starlark_collection_codecs",
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/net/starlark/java/eval",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/testparameterinjector",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "ModuleCodecTest",
    size = "small",
    srcs = ["ModuleCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/cmdline",
        "//src/main/java/com/google/devtools/build/lib/packages",
        "//src/main/java/com/google/devtools/build/lib/skyframe:bzl_load_value",
        "//src/main/java/com/google/devtools/build/lib/skyframe:skyframe_core",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:builtin_manager_codec",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:module_codec",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils:round-tripping",
        "//src/main/java/com/google/devtools/build/skyframe:skyframe-objects",
        "//src/main/java/net/starlark/java/eval",
        "//src/main/java/net/starlark/java/syntax",
        "//src/test/java/com/google/devtools/build/lib/analysis/util",
        "//third_party/java/guava:collect",
        "//third_party/java/jsr305_annotations",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "NoSuchPackageExceptionCodecTest",
    size = "small",
    srcs = ["NoSuchPackageExceptionCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/cmdline",
        "//src/main/java/com/google/devtools/build/lib/packages",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/com/google/devtools/build/lib/vfs:pathfragment",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "BzlLoadValueCodecTest",
    size = "small",
    srcs = ["BzlLoadValueCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/cmdline",
        "//src/main/java/com/google/devtools/build/lib/collect/nestedset",
        "//src/main/java/com/google/devtools/build/lib/packages:bzl_visibility",
        "//src/main/java/com/google/devtools/build/lib/skyframe:bzl_load_value",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils:round-tripping",
        "//src/main/java/net/starlark/java/eval",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "ProviderCodecTest",
    size = "small",
    srcs = ["ProviderCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/packages:provider",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "ProfileCollectorTest",
    size = "small",
    srcs = ["ProfileCollectorTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:write_statuses",
        "//third_party/java/error_prone:annotations",
        "//third_party/java/guava:collect",
        "//third_party/java/guava:concurrent",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/truth",
        "//third_party/pprof:profile_java_proto",
    ],
)

java_test(
    name = "ProfileRecorderTest",
    size = "small",
    srcs = ["ProfileRecorderTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:write_statuses",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/truth",
        "//third_party/pprof:profile_java_proto",
    ],
)

java_test(
    name = "StarlarkListCodecTest",
    size = "small",
    srcs = ["StarlarkListCodecTest.java"],
    runtime_deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:starlark_collection_codecs",
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/net/starlark/java/eval",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "CodecScannerTest",
    size = "small",
    srcs = ["CodecScannerTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/vfs:pathfragment",
        "//third_party/java/bytebuddy",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "FieldAccessUtilsTest",
    size = "small",
    srcs = ["FieldAccessUtilsTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_library(
    name = "serialization-subjects",
    srcs = [
        "ArrayTypesSubject.java",
        "NestedArrayTypesSubject.java",
        "PrimitiveTypesSubject.java",
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/autocodec",
    ],
)

java_library(
    name = "serialization-tests",
    testonly = 1,
    srcs = glob(
        ["*.java"],
        exclude = [
            "ArrayTypesSubject.java",
            "AspectCodecsTest.java",
            "ChunkedValueSerializationTest.java",
            "CodecScannerTest.java",
            "FieldAccessUtilsTest.java",
            "NestedArrayTypesSubject.java",
            "PackageLookupValueCodecTest.java",
            "PrimitiveTypesSubject.java",
            "MutableListCodecTest.java",
            "SingletonCodecTest.java",
            "StarlarkListCodecTest.java",
            "StarlarkProviderIdentifierCodecTest.java",
            "StarlarkSetCodecTest.java",
            "StarlarkValueCodecTest.java",
            "TupleCodecTest.java",
            "TransitiveTraversalValueCodecTest.java",
            "MemoizerTest.java",
            "FileSymlinkExceptionCodecTest.java",
            "FrontierNodeVersionTest.java",
            "DirectoryListingValueCodecTest.java",
            "NoSuchTargetExceptionCodecTest.java",
            "NoSuchPackageExceptionCodecTest.java",
            "ModuleCodecTest.java",
            "DictCodecTest.java",
            "DirectoryListingStateValueCodecTest.java",
            "ProfileCollectorTest.java",
            "RecursivePkgKeyCodecTest.java",
            "RootedPathCodecTest.java",
            "IgnoredSubdirectoriesValueCodecTest.java",
            "LongCodecTest.java",
            "StarlarkInfoCodecTest.java",
            "StatementCodecTest.java",
            "ByteArrayCodecTest.java",
            "IntegerCodecTest.java",
            "NullableListCodecTest.java",
            "BooleanCodecTest.java",
            "ExpressionCodecTest.java",
            "BzlLoadValueCodecTest.java",
            "ProviderCodecTest.java",
        ],
    ),
    runtime_deps = [
        "//src/main/java/com/google/devtools/build/lib/collect:iterable_codecs",
    ],
    deps = [
        ":serialization-subjects",
        "//src/main/java/com/google/devtools/build/lib/analysis:analysis_core",
        "//src/main/java/com/google/devtools/build/lib/analysis/config:build_options",
        "//src/main/java/com/google/devtools/build/lib/analysis/config:common_options",
        "//src/main/java/com/google/devtools/build/lib/analysis/config:core_options",
        "//src/main/java/com/google/devtools/build/lib/cmdline",
        "//src/main/java/com/google/devtools/build/lib/concurrent/safeexecutor:safe_executor",
        "//src/main/java/com/google/devtools/build/lib/events",
        "//src/main/java/com/google/devtools/build/lib/skyframe:precomputed_value",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:depend_on_future_shim",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:error_message_helper",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:fingerprint_value_store",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:frontier_node_version",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:key_bytes_provider",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:serialization_registry_setup_helpers",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:skyvalue_retriever",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:visible-for-serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:wire_type",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:write_status",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:write_statuses",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/analysis:client_id",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/analysis:lookup_result",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/analysis:remote_analysis_cache_client",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/analysis:skycache_channel_state_advisor",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/analysis/proto:analysis_cache_service_miss_reason_java_proto",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/autocodec",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/autocodec:serialization-constant",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils:dumper",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils:fake_directories",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils:fake_invalidation_data_helper",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils:round-tripping",
        "//src/main/java/com/google/devtools/build/lib/vfs",
        "//src/main/java/com/google/devtools/build/lib/vfs:pathfragment",
        "//src/main/java/com/google/devtools/build/skyframe",
        "//src/main/java/com/google/devtools/build/skyframe:skyframe-objects",
        "//src/main/protobuf:build_java_proto",
        "//src/test/java/com/google/devtools/build/lib/testutil:TestUtils",
        "//third_party/java/auto:auto_value",
        "//third_party/java/error_prone:annotations",
        "//third_party/java/guava:base",
        "//third_party/java/guava:collect",
        "//third_party/java/guava:concurrent",
        "//third_party/java/guava:hash",
        "//third_party/java/guava:io",
        "//third_party/java/guava:testing",
        "//third_party/java/jsr305_annotations",
        "//third_party/java/junit",
        "//third_party/java/mockito",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/testparameterinjector",
        "//third_party/java/truth",
        "//third_party/pprof:profile_java_proto",
    ],
)

java_test(
    name = "FrontierNodeVersionTest",
    size = "small",
    srcs = ["FrontierNodeVersionTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/analysis:blaze_version_info",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:frontier_node_version",
        "//src/main/java/com/google/devtools/build/skyframe:skyframe-objects",
        "//third_party/java/guava:collect",
        "//third_party/java/guava:hash",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "AspectCodecsTest",
    size = "small",
    srcs = ["AspectCodecsTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/cmdline",
        "//src/main/java/com/google/devtools/build/lib/packages",
        "//src/main/java/com/google/devtools/build/lib/skyframe:bzl_load_value",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "ChunkedValueSerializationTest",
    size = "small",
    srcs = ["ChunkedValueSerializationTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization:write_status",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/truth",
        "//third_party/java/zstd_jni",
    ],
)

java_test(
    name = "StarlarkProviderIdentifierCodecTest",
    size = "small",
    srcs = ["StarlarkProviderIdentifierCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/cmdline",
        "//src/main/java/com/google/devtools/build/lib/packages:provider",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/net/starlark/java/eval",
        "//src/main/java/net/starlark/java/syntax",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "StarlarkValueCodecTest",
    size = "small",
    srcs = ["StarlarkValueCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils:round-tripping",
        "//src/main/java/net/starlark/java/eval",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "SerializationTests",
    test_class = "com.google.devtools.build.lib.AllTests",
    runtime_deps = [
        ":serialization-tests",
        "//src/test/java/com/google/devtools/build/lib:AllTests",
    ],
)
