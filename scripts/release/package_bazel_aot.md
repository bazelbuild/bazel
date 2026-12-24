# Packaging Bazel with JVM AOT caches on Linux x86-64

To package a separate executable for fresh Linux x86-64 servers, build Bazel
with its embedded JDK and run the release helper:

```sh
bazel build -c opt //src:bazel
scripts/release/package_bazel_aot.sh bazel-bin/src/bazel ./bazel-aot
```

Run the helper on Linux x86-64 with Bash, GNU coreutils and Info-ZIP. It trains
the embedded JVM by analyzing a synthetic Starlark target with 1,000
dependencies, bundles the caches for 8- and 16-byte object alignment, and checks
that both load after a fresh extraction. The launcher uses a bundled cache
when the JVM configuration matches. Pass `--host_jvm_args=-XX:AOTMode=off`
to disable it.

Training records the server JAR path and execution profiles. Use the same
absolute output path for repeat runs. The profiles can still vary, so separate
runs need not produce identical executables even with identical inputs. The
helper leaves `//src:bazel` unchanged and publishes nothing. When distributing
the trained executable, use the same output file to assemble installers and
packages, run release tests, and generate checksums and signatures.
