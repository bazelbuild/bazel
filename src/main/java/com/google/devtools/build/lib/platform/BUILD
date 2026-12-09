load("@rules_java//java:defs.bzl", "java_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//src/main/java/com/google/devtools/build/lib:build_lib"],
)

filegroup(
    name = "srcs",
    srcs = glob(["**"]),
    visibility = ["//src/main/java/com/google/devtools/build/lib:__pkg__"],
)

java_library(
    name = "sleep_prevention_module",
    srcs = ["SleepPreventionModule.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
        "//src/main/java/com/google/devtools/build/lib/skymetal:skymetal_bridge",
        "//third_party/java/error_prone:annotations",
    ],
)

java_library(
    name = "system_suspension_module",
    srcs = [
        "SystemSuspensionEvent.java",
        "SystemSuspensionModule.java",
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/analysis:blaze_directories",
        "//src/main/java/com/google/devtools/build/lib/events",
        "//src/main/java/com/google/devtools/build/lib/jni",
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//third_party/java/flogger",
        "//third_party/java/jsr305_annotations",
    ],
)

java_library(
    name = "system_thermal_module",
    srcs = [
        "SystemThermalEvent.java",
        "SystemThermalModule.java",
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/analysis:blaze_directories",
        "//src/main/java/com/google/devtools/build/lib/events",
        "//src/main/java/com/google/devtools/build/lib/jni",
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//third_party/java/flogger",
        "//third_party/java/jsr305_annotations",
    ],
)

java_library(
    name = "system_disk_space_module",
    srcs = [
        "SystemDiskSpaceEvent.java",
        "SystemDiskSpaceModule.java",
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/analysis:blaze_directories",
        "//src/main/java/com/google/devtools/build/lib/events",
        "//src/main/java/com/google/devtools/build/lib/jni",
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//third_party/java/flogger",
        "//third_party/java/jsr305_annotations",
    ],
)

java_library(
    name = "system_load_advisory_module",
    srcs = [
        "SystemLoadAdvisoryEvent.java",
        "SystemLoadAdvisoryModule.java",
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/analysis:blaze_directories",
        "//src/main/java/com/google/devtools/build/lib/events",
        "//src/main/java/com/google/devtools/build/lib/jni",
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//third_party/java/flogger",
        "//third_party/java/jsr305_annotations",
    ],
)

java_library(
    name = "system_memory_pressure_module",
    srcs = [
        "SystemMemoryPressureModule.java",
    ],
    deps = [
        ":system_memory_pressure_monitor",
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
    ],
)

java_library(
    name = "system_memory_pressure_monitor",
    srcs = [
        "SystemMemoryPressureEvent.java",
        "SystemMemoryPressureMonitor.java",
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/events",
        "//src/main/java/com/google/devtools/build/lib/jni",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//third_party/java/flogger",
        "//third_party/java/jsr305_annotations",
    ],
)

java_library(
    name = "system_memory_usage",
    srcs = ["SystemMemoryUsage.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/jni",
        "//src/main/java/com/google/devtools/build/lib/util:os",
    ],
)

java_library(
    name = "system_cpu_speed_module",
    srcs = [
        "SystemCPUSpeedEvent.java",
        "SystemCPUSpeedModule.java",
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/analysis:blaze_directories",
        "//src/main/java/com/google/devtools/build/lib/events",
        "//src/main/java/com/google/devtools/build/lib/jni",
        "//src/main/java/com/google/devtools/build/lib/runtime:blaze_command_cluster",
        "//src/main/java/com/google/devtools/build/lib/util:os",
        "//third_party/java/flogger",
        "//third_party/java/guava:base",
        "//third_party/java/jsr305_annotations",
    ],
)
