load("@rules_java//java:defs.bzl", "java_test")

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

java_test(
    name = "SleepPreventionModuleTest",
    timeout = "short",
    srcs = ["SleepPreventionModuleTest.java"],
    # Avoid JDK 24+ restricted-method warnings (JEP 454 / JEP 472) for
    # java.lang.foreign downcalls in SleepPreventionModule.
    jvm_flags = ["--enable-native-access=ALL-UNNAMED"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/platform:sleep_prevention_module",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "PlatformTelemetryNonDarwinTest",
    timeout = "short",
    srcs = ["PlatformTelemetryNonDarwinTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/platform:system_cpu_speed_module",
        "//src/main/java/com/google/devtools/build/lib/platform:system_disk_space_module",
        "//src/main/java/com/google/devtools/build/lib/platform:system_load_advisory_module",
        "//src/main/java/com/google/devtools/build/lib/platform:system_memory_pressure_monitor",
        "//src/main/java/com/google/devtools/build/lib/platform:system_suspension_module",
        "//src/main/java/com/google/devtools/build/lib/platform:system_thermal_module",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "SystemSuspensionEventTest",
    timeout = "short",
    srcs = ["SystemSuspensionEventTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/platform:system_suspension_module",
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//src/test/java/com/google/devtools/build/lib/buildtool/util",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "SystemMemoryPressureEventTest",
    timeout = "short",
    srcs = ["SystemMemoryPressureEventTest.java"],
    data = select({
        "//src/conditions:darwin": [
            "//src/test/java/com/google/devtools/build/lib/platform/darwin:notifier",
        ],
        "//conditions:default": [
        ],
    }),
    deps = [
        "//src/main/java/com/google/devtools/build/lib/platform:system_memory_pressure_module",
        "//src/main/java/com/google/devtools/build/lib/platform:system_memory_pressure_monitor",
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//src/test/java/com/google/devtools/build/lib/buildtool/util",
        "//third_party/java/junit",
        "//third_party/java/truth",
        "@rules_java//java/runfiles",
    ],
)

java_test(
    name = "SystemThermalEventTest",
    timeout = "short",
    srcs = ["SystemThermalEventTest.java"],
    data = select({
        "//src/conditions:darwin": [
            "//src/test/java/com/google/devtools/build/lib/platform/darwin:notifier",
        ],
        "//conditions:default": [
        ],
    }),
    deps = [
        "//src/main/java/com/google/devtools/build/lib/platform:system_thermal_module",
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//src/test/java/com/google/devtools/build/lib/buildtool/util",
        "//third_party/java/junit",
        "//third_party/java/truth",
        "@rules_java//java/runfiles",
    ],
)

java_test(
    name = "SystemDiskSpaceEventTest",
    timeout = "short",
    srcs = ["SystemDiskSpaceEventTest.java"],
    data = select({
        "//src/conditions:darwin": [
            "//src/test/java/com/google/devtools/build/lib/platform/darwin:notifier",
        ],
        "//conditions:default": [
        ],
    }),
    deps = [
        "//src/main/java/com/google/devtools/build/lib/platform:system_disk_space_module",
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//src/test/java/com/google/devtools/build/lib/buildtool/util",
        "//third_party/java/junit",
        "//third_party/java/truth",
        "@rules_java//java/runfiles",
    ],
)

java_test(
    name = "SystemCPUSpeedEventTest",
    timeout = "short",
    srcs = ["SystemCPUSpeedEventTest.java"],
    data = select({
        "//src/conditions:darwin": [
            "//src/test/java/com/google/devtools/build/lib/platform/darwin:notifier",
        ],
        "//conditions:default": [
        ],
    }),
    deps = [
        "//src/main/java/com/google/devtools/build/lib/platform:system_cpu_speed_module",
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//src/test/java/com/google/devtools/build/lib/buildtool/util",
        "//third_party/java/junit",
        "//third_party/java/truth",
        "@rules_java//java/runfiles",
    ],
)

java_test(
    name = "SystemModulesTest",
    timeout = "short",
    srcs = ["SystemModulesTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/platform:system_cpu_speed_module",
        "//src/main/java/com/google/devtools/build/lib/platform:system_disk_space_module",
        "//src/main/java/com/google/devtools/build/lib/platform:system_load_advisory_module",
        "//src/main/java/com/google/devtools/build/lib/platform:system_memory_pressure_module",
        "//src/main/java/com/google/devtools/build/lib/platform:system_memory_pressure_monitor",
        "//src/main/java/com/google/devtools/build/lib/platform:system_suspension_module",
        "//src/main/java/com/google/devtools/build/lib/platform:system_thermal_module",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)
