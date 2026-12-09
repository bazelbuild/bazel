load("@rules_java//java:defs.bzl", "java_library", "java_test")

package(
    default_applicable_licenses = ["//:license"],
    default_testonly = 1,
    default_visibility = ["//src/test/java/com/google/devtools/build/lib:test_lib"],
)

filegroup(
    name = "srcs",
    testonly = 0,
    srcs = glob(["**"]),
    visibility = ["//src/test/java/com/google/devtools/build/lib:__pkg__"],
)

ABSTRACT_TEST_SRCS = [
    "AbstractBuildEventRecorder.java",
    "AbstractBuildEventServiceTransportTest.java",
]

java_library(
    name = "AbstractBuildEventServiceTransportTest",
    srcs = ABSTRACT_TEST_SRCS,
    visibility = [
        "//src/test/java/com/google/devtools/build/lib:__subpackages__",
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/buildeventservice:build_event_service_options",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice:build_event_service_transport",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice/client:build_event_service_client",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice/client:build_event_service_proto_util",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice/client:command_context",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice/client:lifecycle_event",
        "//src/main/java/com/google/devtools/build/lib/buildeventstream",
        "//src/main/java/com/google/devtools/build/lib/buildeventstream/proto:build_event_stream_java_proto",
        "//src/main/java/com/google/devtools/build/lib/buildtool:build_request",
        "//src/main/java/com/google/devtools/build/lib/buildtool/buildevent",
        "//src/main/java/com/google/devtools/build/lib/clock",
        "//src/main/java/com/google/devtools/build/lib/unsafe:string",
        "//src/main/java/com/google/devtools/build/lib/util:abrupt_exit_exception",
        "//src/main/java/com/google/devtools/build/lib/util:detailed_exit_code",
        "//src/main/java/com/google/devtools/build/lib/util:exit_code",
        "//src/main/java/com/google/devtools/build/lib/util:pair",
        "//src/main/java/com/google/devtools/build/lib/vfs",
        "//src/main/java/com/google/devtools/build/lib/vfs/inmemoryfs",
        "//src/main/java/com/google/devtools/common/options",
        "//src/main/protobuf:failure_details_java_proto",
        "//src/test/java/com/google/devtools/build/lib/testutil",
        "//third_party/google/devtools/build/v1:build_events_java_proto",
        "//third_party/google/devtools/build/v1:publish_build_event_java_proto",
        "//third_party/google/protobuf:any_java_proto",
        "//third_party/java/flogger",
        "//third_party/java/grpc:core",
        "//third_party/java/guava:collect",
        "//third_party/java/guava:concurrent",
        "//third_party/java/guava:hash",
        "//third_party/java/jsr305_annotations",
        "//third_party/java/junit",
        "//third_party/java/mockito",
        "//third_party/java/netty4:common",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "BuildEventTransportTest",
    srcs = [
        "BuildEventServiceGrpcClientTest.java",
        "BuildEventServiceProtoUtilTest.java",
    ],
    test_class = "com.google.devtools.build.lib.AllTests",
    runtime_deps = ["//src/test/java/com/google/devtools/build/lib:AllTests"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/buildeventservice/client:build_event_service_grpc_client",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice/client:build_event_service_proto_util",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice/client:command_context",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice/client:lifecycle_event",
        "//src/main/java/com/google/devtools/build/lib/buildeventstream/proto:build_event_stream_java_proto",
        "//src/test/java/com/google/devtools/build/lib/testutil",
        "//third_party/google/devtools/build/v1:build_events_java_proto",
        "//third_party/google/devtools/build/v1:build_status_java_proto",
        "//third_party/google/devtools/build/v1:publish_build_event_java_proto",
        "//third_party/google/devtools/build/v1:publish_build_event_proto_grpc",
        "//third_party/google/protobuf:any_java_proto",
        "//third_party/google/protobuf:timestamp_java_proto",
        "//third_party/java/grpc:core",
        "//third_party/java/grpc:inprocess",
        "//third_party/java/grpc:stub",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_library(
    name = "BuildEventServiceTransportGrpcTestLib",
    srcs = ["BuildEventServiceTransportGrpcTest.java"],
    visibility = [
    ],
    runtime_deps = ["//third_party/java/grpc:netty"],
    deps = [
        ":AbstractBuildEventServiceTransportTest",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice/client:build_event_service_client",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice/client:build_event_service_grpc_client",
        "//src/main/java/com/google/devtools/build/lib/util:pair",
        "//src/main/java/com/google/devtools/build/lib/vfs",
        "//src/test/java/com/google/devtools/build/lib/remote/util:free_port_finder",
        "//third_party/google/devtools/build/v1:publish_build_event_java_proto",
        "//third_party/google/devtools/build/v1:publish_build_event_proto_grpc",
        "//third_party/google/protobuf:empty_java_proto",
        "//third_party/java/grpc:core",
        "//third_party/java/grpc:stub",
        "//third_party/java/guava:base",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "BuildEventServiceTransportGrpcTest",
    test_class = "com.google.devtools.build.lib.buildeventservice.BuildEventServiceTransportGrpcTest",
    runtime_deps = [
        ":BuildEventServiceTransportGrpcTestLib",
    ],
)

java_test(
    name = "BazelBuildEventServiceModuleTest",
    srcs = ["BazelBuildEventServiceModuleTest.java"],
    shard_count = 10,
    tags = [
        "no_windows",
    ],
    deps = [
        ":build_event_service_test_utils",
        "//src/main/java/com/google/devtools/build/lib/actions",
        "//src/main/java/com/google/devtools/build/lib/actions:action_lookup_data",
        "//src/main/java/com/google/devtools/build/lib/authandtls",
        "//src/main/java/com/google/devtools/build/lib/authandtls/credentialhelper:credential_module",
        "//src/main/java/com/google/devtools/build/lib/bugreport",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice:bazel_build_event_service_module",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice:build_event_service_module",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice:build_event_service_options",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice:build_event_service_transport",
        "//src/main/java/com/google/devtools/build/lib/buildeventservice:prev_invocation_bes_upload_report_failed_event",
        "//src/main/java/com/google/devtools/build/lib/buildeventstream",
        "//src/main/java/com/google/devtools/build/lib/buildeventstream:build_event_service_upload_complete_event",
        "//src/main/java/com/google/devtools/build/lib/buildeventstream/proto:build_event_stream_java_proto",
        "//src/main/java/com/google/devtools/build/lib/buildeventstream/transports",
        "//src/main/java/com/google/devtools/build/lib/exec:spawn_exec_exception",
        "//src/main/java/com/google/devtools/build/lib/network:connectivity_status",
        "//src/main/java/com/google/devtools/build/lib/network:noop_connectivity",
        "//src/main/java/com/google/devtools/build/lib/packages/metrics",
        "//src/main/java/com/google/devtools/build/lib/remote/util:tracing_metadata_utils",
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
        "//src/main/java/com/google/devtools/build/lib/runtime:no_spawn_cache_module",
        "//src/main/java/com/google/devtools/build/lib/util:abrupt_exit_exception",
        "//src/main/java/com/google/devtools/build/lib/util:exit_code",
        "//src/main/java/com/google/devtools/common/options:options_internal",
        "//src/main/protobuf:command_line_java_proto",
        "//src/main/protobuf:failure_details_java_proto",
        "//src/test/java/com/google/devtools/build/lib/analysis/util",
        "//src/test/java/com/google/devtools/build/lib/buildtool/util",
        "//src/test/java/com/google/devtools/build/lib/testutil:TestConstants",
        "//src/test/java/com/google/devtools/build/lib/testutil:controllable_action_strategy_module",
        "//src/test/java/com/google/devtools/build/lib/testutil:spawn_controller",
        "//src/test/java/com/google/devtools/build/skyframe:testutil",
        "//third_party/java/grpc:core",
        "//third_party/java/grpc:inprocess",
        "//third_party/java/grpc:util",
        "//third_party/java/guava:collect",
        "//third_party/java/guava:concurrent",
        "//third_party/java/guava:eventbus",
        "//third_party/java/jsr305_annotations",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/testparameterinjector",
        "//third_party/java/truth",
        "//third_party/java/truth/extensions:proto",
    ],
)

java_library(
    name = "build_event_service_test_utils",
    srcs = [
        "DelayingPublishBuildEventService.java",
    ],
    visibility = [
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/remote/util:tracing_metadata_utils",
        "//third_party/google/devtools/build/v1:build_events_java_proto",
        "//third_party/google/devtools/build/v1:publish_build_event_java_proto",
        "//third_party/google/devtools/build/v1:publish_build_event_proto_grpc",
        "//third_party/google/protobuf:empty_java_proto",
        "//third_party/java/grpc:core",
        "//third_party/java/grpc:stub",
        "//third_party/java/guava:base",
        "//third_party/java/guava:collect",
        "//third_party/java/guava:concurrent",
        "//third_party/java/jsr305_annotations",
        "//third_party/java/truth",
        "@remoteapis//:build_bazel_remote_execution_v2_remote_execution_java_proto",
    ],
)
