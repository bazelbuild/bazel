// Copyright 2026 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.worker;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.WorkerProtocol.ClonePrivateFallbackReason;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import com.google.protobuf.ByteString;
import java.io.File;
import java.io.IOException;
import java.util.Set;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Fail-closed checks that do not require macOS process creation or host output publication. */
@RunWith(JUnit4.class)
public final class DarwinCloneSingleplexWorkerTest {
  private static final Set<String> INPUTS = Set.of("src/input.js", "bazel-out/manifest.json");
  private static final SandboxOutputs OUTPUTS =
      SandboxOutputs.create(
          ImmutableMap.of(PathFragment.create("bazel-out/result.js"),
              PathFragment.create("bazel-out/result.js")), ImmutableMap.of());

  @Test
  public void nativeFallbackRequiresExactTypedEmptyReply() {
    for (ClonePrivateFallbackReason reason :
        ImmutableList.of(
            ClonePrivateFallbackReason.UNSUPPORTED_CONFIG,
            ClonePrivateFallbackReason.OUTPUT_TOO_LARGE)) {
      WorkResponse valid =
          WorkResponse.newBuilder()
              .setRequestId(7)
              .setExitCode(125)
              .setClonePrivateFallbackReason(reason)
              .build();
      assertThat(DarwinCloneSingleplexWorker.validFallbackResponse(7, valid)).isTrue();
      assertThat(DarwinCloneSingleplexWorker.validFallbackResponse(8, valid)).isFalse();
      assertThat(
              DarwinCloneSingleplexWorker.validFallbackResponse(
                  7, valid.toBuilder().setInlineOutput(ByteString.EMPTY).build()))
          .isFalse();
      assertThat(
              DarwinCloneSingleplexWorker.validFallbackResponse(
                  7, valid.toBuilder().setOutput("diagnostic").build()))
          .isFalse();
      assertThat(
              DarwinCloneSingleplexWorker.validFallbackResponse(
                  7, valid.toBuilder().setExitCode(0).build()))
          .isFalse();
    }
    assertThat(
            DarwinCloneSingleplexWorker.validFallbackResponse(
                7,
                WorkResponse.newBuilder()
                    .setRequestId(7)
                    .setExitCode(125)
                    .setClonePrivateFallbackReasonValue(99)
                    .build()))
        .isFalse();
  }

  @Test
  public void nativeStartupRequiresExactPrivateExecutableAndFlags() {
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("bin/swcx-worker", "--clone-private-inline", "--persistent_worker")))
        .isTrue();
    for (String binary : ImmutableList.of("swc-darwin-arm64", "swc-darwin-x64")) {
      assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
          ImmutableList.of("bin/" + binary, "--clone-private-inline", "--persistent_worker")))
          .isTrue();
    }
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("bin/swcx-worker", "--persistent_worker", "--clone-private-inline")))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("bin/swcx-worker", "--clone-private-inline", "--persistent_worker",
            "--imports"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("/bin/swcx-worker", "--clone-private-inline", "--persistent_worker")))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("../bin/swcx-worker", "--clone-private-inline", "--persistent_worker")))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("bin/node", "--clone-private-inline", "--persistent_worker")))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("bin/swc-linux-x64-gnu", "--clone-private-inline", "--persistent_worker")))
        .isFalse();
  }

  @Test
  public void nativeRequestRequiresCompileMappedSourceAndExactDeclaredOutput() {
    Set<String> fixtureInputs = Set.of(".swcrc", "sources/entry_000.ts");
    SandboxOutputs fixtureOutputs =
        SandboxOutputs.create(
            ImmutableMap.of(
                PathFragment.create("native_worker_private_probe/sources/entry_000.js"),
                PathFragment.create("native_worker_private_probe/sources/entry_000.js")),
            ImmutableMap.of());
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(
        ImmutableList.of("compile", "--config-file=.swcrc", "--source-maps=false",
            "--out-file=native_worker_private_probe/sources/entry_000.js",
            "sources/entry_000.ts"), fixtureInputs, fixtureOutputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(
        ImmutableList.of("compile", "--config-file=bazel-out/manifest.json",
            "--source-maps=false", "--out-file=bazel-out/result.js", "src/input.js"),
        INPUTS, OUTPUTS)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(
        ImmutableList.of("compile", "src/input.js", "--config-file=bazel-out/manifest.json",
            "--source-maps=false", "--out-file=bazel-out/result.js"),
        INPUTS, OUTPUTS)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(
        ImmutableList.of("compile", "compile", "--out-file=bazel-out/result.js"),
        Set.of("compile"), OUTPUTS)).isFalse();
    for (ImmutableList<String> args : ImmutableList.of(
        ImmutableList.of("src/input.js", "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "--source-maps=false",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "--config-file=bazel-out/manifest.json",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "compile", "src/input.js", "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/unknown.js", "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "--out-file=bazel-out/other.js"),
        ImmutableList.of("compile", "src/input.js", "--out-file=bazel-out/result.js",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "src/input.js",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "--config-file=missing.json",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "--source-maps=true",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "--unknown=foo",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "@bazel-out/manifest.json", "src/input.js",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "/tmp/host", "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "../src/input.js", "--out-file=bazel-out/result.js"))) {
      assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(args, INPUTS, OUTPUTS))
          .isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument("compile", INPUTS, OUTPUTS))
        .isFalse();
  }

  @Test
  public void acceptsOnlyDeclaredPrivatePathsAndInlineOutputAsRequestValues() {
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--input=src/input.js", INPUTS, OUTPUTS)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--output=bazel-out/result.js", INPUTS, OUTPUTS)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--imports", INPUTS, OUTPUTS)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--manifest=bazel-out/other.json", INPUTS, OUTPUTS)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--input=/private/tmp/host", INPUTS, OUTPUTS)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--input=../src/input.js", INPUTS, OUTPUTS)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "@bazel-out/manifest.json", INPUTS, OUTPUTS)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--output=bazel-out/unlisted.js", INPUTS, OUTPUTS)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--input=src/input.js;touch /tmp/host", INPUTS, OUTPUTS)).isFalse();
  }

  @Test
  public void nativeRequestAcceptsDeclaredFilenamesWithLiteralDotsAndAtSigns() {
    String source = "src/entry..draft@team.ts";
    String config = "configs/team@v1..draft.swcrc";
    String output = "bazel-out/entry..draft@team.js";
    SandboxOutputs outputs = SandboxOutputs.create(
        ImmutableMap.of(PathFragment.create(output), PathFragment.create(output)), ImmutableMap.of());
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(
        ImmutableList.of("compile", "--config-file=" + config, "--source-maps=false",
            "--out-file=" + output, source), Set.of(source, config), outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--input=src/part\\name..draft.ts", Set.of("src/part\\name..draft.ts"), outputs))
        .isEqualTo(File.separatorChar != '\\');
  }

  @Test
  public void mappedRequestPathsRejectTraversalAliasesAndResponseFiles() {
    for (String path : ImmutableList.of(
        "src/../input.js", "src/./input.js", "src//input.js", "../input.js",
        "/tmp/host", "@flags", "src/line\ninput.js", "src/line\rinput.js")) {
      assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(path, Set.of(path), OUTPUTS))
          .isFalse();
      assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
          "--input=" + path, Set.of(path), OUTPUTS)).isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--mode=..", INPUTS, OUTPUTS)).isFalse();
  }

  @Test
  public void genericPreparationNeverStagesInputs() throws IOException {
    InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var root = fs.getPath("/private-worker");
    var worker =
        new DarwinCloneSingleplexWorker(
            WorkerTestUtils.createWorkerKey(fs, false, true, false), 1,
            root, root.getChild("worker"), root.getRelative("worker/logs/stderr"),
            WorkerOptions.DEFAULTS, null, null, null);

    assertThrows(
        IOException.class,
        () -> worker.prepareExecution(null, OUTPUTS, Set.of(), ImmutableMap.of()));
    assertThat(root.exists()).isFalse();
  }

  @Test
  public void destroyingUnstartedWorkerDoesNotDeletePreexistingTree() throws IOException {
    InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var root = fs.getPath("/clone-private-1");
    root.createDirectory();
    root.getChild("stale").createDirectory();
    var worker =
        new DarwinCloneSingleplexWorker(
            WorkerTestUtils.createWorkerKey(fs, false, true, false), 1,
            root, root.getChild("worker"), root.getRelative("worker/logs/stderr"),
            WorkerOptions.DEFAULTS, null, null, null);

    worker.destroy();

    assertThat(root.getChild("stale").isDirectory()).isTrue();
  }
}
