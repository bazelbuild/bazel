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
import static com.google.common.truth.Truth.assertWithMessage;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.hash.HashCode;
import com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat;
import com.google.devtools.build.lib.actions.ActionExecutionMetadata;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.WorkerProtocol.ClonePrivateFallbackReason;
import com.google.devtools.build.lib.worker.WorkerProtocol.ClonePrivateInputStatus;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Tool;
import com.google.devtools.build.lib.worker.WorkerProcessStatus.Status;
import com.google.protobuf.ByteString;
import com.google.protobuf.UnknownFieldSet;
import java.io.File;
import java.io.IOException;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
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
  private static final String SASS_PREFIX = "bazel-out/darwin_arm64-fastbuild/bin/";
  private static final String SASS_EXEC_PREFIX = "bazel-out/darwin_arm64-opt-exec/bin/";
  private static final String ADDON_TOOL_ROOT = SASS_EXEC_PREFIX + "pkg/addon_worker_tools";
  private static final String SWC_JS = "dist/conversion/convert.js";
  private static final String SWC_SOURCE = "src/conversion/convert.ts";
  private static final String SWC_CONFIG = "bazel-out/arm64/bin/time-utils/generated.swcrc";
  private static final Set<String> SWC_INPUTS = Set.of(SWC_SOURCE, SWC_CONFIG);
  private static final List<String> SWC_PAIR_ARGS = List.of(
      "compile", "--config-file=" + SWC_CONFIG, "--source-maps=true",
      "--source-file-name=../../" + SWC_SOURCE, "--out-file=" + SWC_JS, SWC_SOURCE);

  private static DarwinCloneSingleplexWorker workerWithOldInputDisposal(
      CompletableFuture<Void> disposal) throws Exception {
    InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var root = fs.getPath("/clone-private-pending-disposal");
    root.createDirectory();
    root.getChild("stale").createDirectory();
    var worker = new DarwinCloneSingleplexWorker(
        WorkerTestUtils.createWorkerKey(fs, false, true, false), 1,
        root, root.getChild("worker"), root.getRelative("worker/logs/stderr"),
        WorkerOptions.DEFAULTS, null, null, null);
    Field pending = DarwinCloneSingleplexWorker.class.getDeclaredField("oldInputDisposal");
    pending.setAccessible(true);
    pending.set(worker, disposal);
    return worker;
  }

  private static boolean isQuarantined(DarwinCloneSingleplexWorker worker) throws Exception {
    Field quarantine = DarwinCloneSingleplexWorker.class.getDeclaredField("quarantine");
    quarantine.setAccessible(true);
    return quarantine.getBoolean(worker);
  }

  @Test
  public void nextPreparationWaitsForOldInputDisposal() throws Exception {
    CompletableFuture<Void> disposal = new CompletableFuture<>();
    var worker = workerWithOldInputDisposal(disposal);
    var started = new CountDownLatch(1);
    var executor = Executors.newSingleThreadExecutor();
    try {
      Future<?> preparation = executor.submit(() -> {
        started.countDown();
        assertThrows(IOException.class,
            () -> worker.prepareClonePrivateExecution(null, OUTPUTS, ImmutableMap.of()));
      });
      assertThat(started.await(2, TimeUnit.SECONDS)).isTrue();
      assertThrows(TimeoutException.class, () -> preparation.get(100, TimeUnit.MILLISECONDS));
      disposal.complete(null);
      preparation.get(2, TimeUnit.SECONDS);
    } finally {
      disposal.complete(null);
      executor.shutdownNow();
    }
  }

  @Test
  public void failedOldInputDisposalRejectsSparseRetry() throws Exception {
    CompletableFuture<Void> disposal = new CompletableFuture<>();
    var worker = workerWithOldInputDisposal(disposal);
    disposal.completeExceptionally(new IOException("failed deletion"));

    IOException failure = assertThrows(IOException.class,
        () -> worker.retryFullStageAfterSparseMiss(1, null, OUTPUTS));

    assertThat(failure).hasMessageThat().contains("could not be disposed");
    assertThat(isQuarantined(worker)).isTrue();
  }

  @Test
  public void destroyingWorkerDoesNotWaitForUnfinishedOldInputDisposal() throws Exception {
    CompletableFuture<Void> disposal = new CompletableFuture<>();
    var worker = workerWithOldInputDisposal(disposal);
    var executor = Executors.newSingleThreadExecutor();
    try {
      Future<?> destruction = executor.submit(worker::destroy);
      destruction.get(2, TimeUnit.SECONDS);
      assertThat(disposal.isDone()).isFalse();
      assertThat(isQuarantined(worker)).isTrue();
    } finally {
      disposal.complete(null);
      executor.shutdownNow();
    }
  }

  @Test
  public void completedDeferredDisposalRemovesBaseAfterWorkerDestruction() throws Exception {
    CompletableFuture<Void> disposal = new CompletableFuture<>();
    var worker = workerWithOldInputDisposal(disposal);
    Field owned = DarwinCloneSingleplexWorker.class.getDeclaredField("ownsPrivateTree");
    owned.setAccessible(true);
    owned.setBoolean(worker, true);
    Field base = DarwinCloneSingleplexWorker.class.getDeclaredField("workerBase");
    base.setAccessible(true);
    var privateTree = (Path) base.get(worker);

    worker.destroy();
    assertThat(privateTree.exists()).isTrue();

    Method finished = DarwinCloneSingleplexWorker.class.getDeclaredMethod("finishOldInputDisposal");
    finished.setAccessible(true);
    finished.invoke(worker);
    disposal.complete(null);

    assertThat(privateTree.exists()).isFalse();
  }

  @Test
  public void disposalFailureIsMarkedKilledOnEitherSideOfTeardown() throws Exception {
    Method failed = DarwinCloneSingleplexWorker.class.getDeclaredMethod(
        "recordOldInputDisposalFailure", Throwable.class);
    failed.setAccessible(true);
    for (boolean destroyFirst : List.of(false, true)) {
      var worker = workerWithOldInputDisposal(new CompletableFuture<>());
      worker.getStatus().maybeUpdateStatus(Status.ALIVE);
      if (destroyFirst) {
        worker.destroy();
      }
      failed.invoke(worker, new IOException("old input disposal failed"));
      if (!destroyFirst) {
        worker.destroy();
      }
      assertThat(worker.getStatus().get()).isEqualTo(Status.KILLED_DUE_TO_IO_EXCEPTION);
      assertThat(isQuarantined(worker)).isTrue();
    }
  }

  private static SandboxOutputs inlineOutputs(String... names) {
    ImmutableMap.Builder<PathFragment, PathFragment> files = ImmutableMap.builder();
    for (String name : names) {
      PathFragment path = PathFragment.create(name);
      files.put(path, path);
    }
    return SandboxOutputs.create(files.buildOrThrow(), ImmutableMap.of());
  }

  @Test
  public void nativeEsbuildOutputTextAcceptsOnlyBoundedWarnings() {
    WorkResponse warning = WorkResponse.newBuilder()
        .setClonePrivateDirectFileOutputs(true)
        .setOutput("\u25b2 [WARNING] This import is unused\n")
        .build();
    assertThat(DarwinCloneSingleplexWorker.validNativeEsbuildOutputText(warning, true)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.validNativeEsbuildOutputText(warning, false)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validNativeEsbuildOutputText(
        warning.toBuilder().setOutput("w".repeat(64 * 1024)).build(), true)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.validNativeEsbuildOutputText(
        warning.toBuilder().setOutput("w".repeat(64 * 1024 + 1)).build(), true)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validNativeEsbuildOutputText(
        warning.toBuilder().setOutput("\u00e9".repeat(32 * 1024 + 1)).build(), true)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validNativeEsbuildOutputText(
        warning.toBuilder().clearOutput().build(), false)).isTrue();
  }

  @Test
  public void sparseMissRequiresOptInStagedSubsetAndEmptyResponse() {
    WorkResponse valid = WorkResponse.newBuilder().setRequestId(7)
        .setClonePrivateInputStatus(ClonePrivateInputStatus.NEED_FULL_STAGE).build();
    assertThat(DarwinCloneSingleplexWorker.validSparseMiss(true, true, 7, valid)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.validSparseMiss(false, true, 7, valid)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSparseMiss(true, false, 7, valid)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSparseMiss(true, true, 8, valid)).isFalse();
    for (WorkResponse bad : List.of(
        valid.toBuilder().setExitCode(1).build(),
        valid.toBuilder().setOutput("diagnostic").build(),
        valid.toBuilder().setWasCancelled(true).build(),
        valid.toBuilder().setInlineOutput(ByteString.EMPTY).build(),
        valid.toBuilder().setInlineSourceMap(ByteString.EMPTY).build(),
        valid.toBuilder().addObservedPrivateReads("src/file.ts").build(),
        valid.toBuilder().setClonePrivateFallbackReason(
            ClonePrivateFallbackReason.OUTPUT_TOO_LARGE).build(),
        valid.toBuilder().setUnknownFields(UnknownFieldSet.newBuilder()
            .addField(101, UnknownFieldSet.Field.newBuilder().addVarint(1).build()).build())
            .build())) {
      assertThat(DarwinCloneSingleplexWorker.validSparseMiss(true, true, 7, bad)).isFalse();
    }
  }

  @Test
  public void sparseHintsRequireUniqueCanonicalCurrentRegularFilesAndInlineSuccess()
      throws Exception {
    WorkResponse valid = WorkResponse.newBuilder().setRequestId(7)
        .setInlineOutput(ByteString.copyFromUtf8("ok"))
        .addObservedPrivateReads("src/current.ts").build();
    assertThat(DarwinCloneSingleplexWorker.validatedSparseReadHints(
        valid, Set.of("src/current.ts"))).containsExactly(PathFragment.create("src/current.ts"));
    assertThrows(IOException.class, () -> DarwinCloneSingleplexWorker.validatedSparseReadHints(
        valid, Set.of("src/old.ts")));
    for (String invalid : List.of("src/../current.ts", "src/./current.ts", "src//current.ts",
        "../current.ts", "/tmp/host.ts", "@flags", "src/current.ts\n")) {
      WorkResponse bad = valid.toBuilder().clearObservedPrivateReads()
          .addObservedPrivateReads(invalid).build();
      assertThrows(IOException.class, () -> DarwinCloneSingleplexWorker.validatedSparseReadHints(
          bad, Set.of(invalid)));
    }
    assertThrows(IOException.class, () -> DarwinCloneSingleplexWorker.validatedSparseReadHints(
        valid.toBuilder().addObservedPrivateReads("src/current.ts").build(),
        Set.of("src/current.ts")));
    for (WorkResponse bad : List.of(
        valid.toBuilder().clearInlineOutput().build(),
        valid.toBuilder().setExitCode(1).build(),
        valid.toBuilder().setOutput("diagnostic").build(),
        valid.toBuilder().setClonePrivateInputStatus(ClonePrivateInputStatus.NEED_FULL_STAGE)
            .build(),
        valid.toBuilder().setClonePrivateFallbackReason(
            ClonePrivateFallbackReason.OUTPUT_TOO_LARGE).build())) {
      assertThrows(IOException.class, () -> DarwinCloneSingleplexWorker.validatedSparseReadHints(
          bad, Set.of("src/current.ts")));
    }
    String longName = "src/" + "x".repeat(1050);
    WorkResponse.Builder oversized = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY);
    for (int i = 0; i < 1000; i++) {
      oversized.addObservedPrivateReads(longName + i);
    }
    Set<String> declared = new java.util.HashSet<>(oversized.getObservedPrivateReadsList());
    assertThrows(IOException.class, () -> DarwinCloneSingleplexWorker.validatedSparseReadHints(
        oversized.build(), declared));
    WorkResponse.Builder tooMany = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY);
    for (int i = 0; i <= 32768; i++) {
      tooMany.addObservedPrivateReads("src/f" + i);
    }
    assertThrows(IOException.class, () -> DarwinCloneSingleplexWorker.validatedSparseReadHints(
        tooMany.build(), Set.copyOf(tooMany.getObservedPrivateReadsList())));
  }

  @Test
  public void sparseHintsUseUnicodeOnWireAndInternalNamesForSelection() throws Exception {
    String unicode = "src/caf\u00e9.ts";
    PathFragment internal = PathFragment.create(StringEncoding.unicodeToInternal(unicode));
    assertThat(DarwinCloneSingleplexWorker.wirePaths(Set.of(internal)))
        .containsExactly(unicode);
    WorkResponse response = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY)
        .addObservedPrivateReads(unicode).build();
    assertThat(DarwinCloneSingleplexWorker.validatedSparseReadHints(
        response, Set.of(internal.getPathString()))).containsExactly(internal);
    assertThrows(IOException.class, () -> DarwinCloneSingleplexWorker.validatedSparseReadHints(
        response, Set.of("src/unrelated.ts")));
  }

  @Test
  public void sparseSelectionDropsStaleAndUnselectedPathsAndRetainsProjectAndManifest() {
    PathFragment manifest = PathFragment.create("bazel-out/manifest.json");
    PathFragment project = PathFragment.create("tsconfig.json");
    PathFragment current = PathFragment.create("src/current.ts");
    PathFragment stale = PathFragment.create("src/old.ts");
    PathFragment unselected = PathFragment.create("src/unselected.ts");
    Set<PathFragment> selected = DarwinCloneSingleplexWorker.selectSparseInputs(
        Set.of(manifest, project, current, unselected), List.of("--project=tsconfig.json"),
        "--manifest=bazel-out/manifest.json", Set.of(current, stale));
    assertThat(selected).containsExactly(manifest, project, current);
    assertThat(selected).doesNotContain(unselected);
    assertThat(DarwinCloneSingleplexWorker.selectSparseInputs(
        Set.of(manifest, project), List.of("--project", "tsconfig.json"),
        "--manifest=bazel-out/manifest.json", Set.of(stale)))
        .containsExactly(manifest, project);
    assertThat(DarwinCloneSingleplexWorker.selectSparseInputs(
        Set.of(manifest, project), List.of("--project=tsconfig.json"),
        "--manifest=bazel-out/manifest.json", Set.of())).isNull();
  }

  @Test
  public void initialSparseSelectionRetainsTypeScriptSourcesJsonProjectAndManifest() {
    PathFragment manifest = PathFragment.create("bazel-out/manifest.json");
    PathFragment project = PathFragment.create("config/project.cfg");
    PathFragment source = PathFragment.create("src/source.tsx");
    PathFragment declaration = PathFragment.create("node_modules/pkg/index.d.mts");
    PathFragment settings = PathFragment.create("node_modules/pkg/package.json");
    PathFragment javascript = PathFragment.create("node_modules/pkg/index.js");
    Set<PathFragment> files = Set.of(manifest, project, source, declaration, settings, javascript);
    assertThat(DarwinCloneSingleplexWorker.selectInitialSparseInputs(
        files, List.of("--project", "config/project.cfg"),
        "--manifest=bazel-out/manifest.json"))
        .containsExactly(manifest, project, source, declaration, settings);
    assertThat(DarwinCloneSingleplexWorker.selectInitialSparseInputs(
        files, List.of("--project", "config/project.cfg"),
        "--manifest=bazel-out/missing.json")).isNull();
    assertThat(DarwinCloneSingleplexWorker.selectInitialSparseInputs(
        Set.of(manifest, source, settings), List.of(),
        "--manifest=bazel-out/manifest.json"))
        .containsExactly(manifest, source, settings);
  }

  @Test
  public void sparseReuseShrinksLargeStagedSetToValidatedReads() throws Exception {
    PathFragment manifest = PathFragment.create("bazel-out/manifest.json");
    PathFragment project = PathFragment.create("tsconfig.json");
    PathFragment read = PathFragment.create("src/read.ts");
    Set<PathFragment> staged = new HashSet<>(Set.of(manifest, project, read));
    for (int i = 0; i < 2048; i++) {
      staged.add(PathFragment.create("src/unused" + i + ".ts"));
    }
    WorkResponse response = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY)
        .addObservedPrivateReads("src/read.ts").build();
    Set<PathFragment> retained = DarwinCloneSingleplexWorker.retainSuccessfulSparseReads(
        staged, DarwinCloneSingleplexWorker.validatedSparseReadHints(
            response, Set.of("src/read.ts")));
    assertThat(retained).containsExactly(read);
    assertThat(DarwinCloneSingleplexWorker.selectSparseInputs(
        staged, List.of("--project=tsconfig.json"),
        "--manifest=bazel-out/manifest.json", retained))
        .containsExactly(manifest, project, read);
  }

  @Test
  public void sparseStageReplacementOnlyForLargeShrinks() {
    assertThat(DarwinCloneSingleplexWorker.shouldReplaceSparseStage(12_016, 446)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.shouldReplaceSparseStage(446, 445)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.shouldReplaceSparseStage(5_000, 1_000)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.shouldReplaceSparseStage(6_000, 1_000)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.shouldReplaceSparseStage(12_016, 0)).isFalse();
  }

  @Test
  public void sparseReuseWithEmptyOrAbsentHintsPreservesStageOrFallsBackToFull()
      throws Exception {
    PathFragment manifest = PathFragment.create("bazel-out/manifest.json");
    PathFragment source = PathFragment.create("src/source.ts");
    Set<PathFragment> staged = Set.of(manifest, source);
    // An overflowed read trace is reported as an empty hint list, not a partial list.
    Set<PathFragment> empty = DarwinCloneSingleplexWorker.validatedSparseReadHints(
        WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY).build(),
        Set.of("src/source.ts"));
    assertThat(empty).isEmpty();
    assertThat(DarwinCloneSingleplexWorker.retainSuccessfulSparseReads(staged, empty))
        .containsExactly(manifest, source);
    assertThat(DarwinCloneSingleplexWorker.retainSuccessfulSparseReads(staged, null))
        .containsExactly(manifest, source);
    assertThat(DarwinCloneSingleplexWorker.selectSparseInputs(
        staged, List.of(), "--manifest=bazel-out/manifest.json",
        DarwinCloneSingleplexWorker.retainSuccessfulSparseReads(staged, empty)))
        .containsExactly(manifest, source);
    assertThat(DarwinCloneSingleplexWorker.selectSparseInputs(
        staged, List.of(), "--manifest=bazel-out/manifest.json",
        DarwinCloneSingleplexWorker.retainSuccessfulSparseReads(null, empty))).isNull();
  }

  @Test
  public void sparseReuseReconcilesAddedAndRemovedFilesAgainstCurrentMapping() {
    PathFragment manifest = PathFragment.create("bazel-out/manifest.json");
    PathFragment source = PathFragment.create("src/source.ts");
    PathFragment removed = PathFragment.create("src/removed.ts");
    PathFragment added = PathFragment.create("src/added.ts");
    PathFragment unselected = PathFragment.create("src/unselected.ts");
    Set<PathFragment> hints = DarwinCloneSingleplexWorker.retainSuccessfulSparseReads(
        Set.of(manifest, source, removed), Set.of(source, added));
    assertThat(hints).containsExactly(source, added);
    assertThat(DarwinCloneSingleplexWorker.selectSparseInputs(
        Set.of(manifest, source, added, unselected), List.of(),
        "--manifest=bazel-out/manifest.json", hints))
        .containsExactly(manifest, source, added);
    assertThat(DarwinCloneSingleplexWorker.selectSparseInputs(
        Set.of(manifest, added, unselected), List.of(),
        "--manifest=bazel-out/manifest.json", hints))
        .containsExactly(manifest, added);
  }

  private static WorkerKey sparseCacheKey(String target, byte toolByte) {
    return sparseCacheKey(new InMemoryFileSystem(DigestHashFunction.SHA256), target, toolByte);
  }

  private static WorkerKey sparseCacheKey(
      InMemoryFileSystem fs, String target, byte toolByte) {
    ImmutableList<String> args = ImmutableList.of(
        "bin/node", "--preserve-symlinks-main", "tool_clone_worker.js", "--imports",
        "--cohort=" + target, "--manifest=bazel-out/manifest.json", "--inline-output",
        "--private-input-root=../../inputs", "--persistent_worker");
    Map<String, Tool> tools = new HashMap<>();
    for (String name : List.of("bin/node", "tool_clone_worker.js")) {
      PathFragment path = PathFragment.create(name);
      tools.put(name, new Tool(Kind.FILE, path, null,
          ByteString.copyFrom(new byte[] {toolByte, 0, 0, 0, 0, 0, 0, 0,
              0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})));
    }
    Map<PathFragment, Tool> snapshot = new HashMap<>();
    tools.forEach((name, tool) -> snapshot.put(PathFragment.create(name), tool));
    return new WorkerKey(
        args, ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"),
        fs.getPath("/execroot"), "TsProjectCheck", HashCode.fromInt(1),
        ImmutableSortedMap.of(), true, false, false, false, WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked(target), "cfg",
            new ToolBootstrapSnapshot(snapshot));
  }

  private static DarwinCloneSingleplexWorker sparseCacheWorker(WorkerKey key, int id)
      throws IOException {
    var root = key.getExecRoot().getFileSystem().getPath("/private-" + id);
    var worker = new DarwinCloneSingleplexWorker(
        key, id, root, root.getChild("worker"), root.getRelative("worker/logs/stderr"),
        WorkerOptions.DEFAULTS, null, null, null);
    worker.enableSparseTypecheckForAction();
    return worker;
  }

  private static WorkerKey sparseCacheKeyWithTypescriptLibs(InMemoryFileSystem fs) {
    String target = "//:sparse_cache_typescript_libs";
    WorkerKey base = sparseCacheKey(fs, target, (byte) 1);
    Map<PathFragment, Tool> tools = new HashMap<>(base.getClonePrivateTools().tools());
    ImmutableSortedMap.Builder<PathFragment, byte[]> workerFiles =
        ImmutableSortedMap.naturalOrder();
    for (int i = 0; i < 109; i++) {
      PathFragment name = PathFragment.create(
          "bazel-out/darwin_arm64-fastbuild/bin/pkgs/ecs-entities/"
              + "ecs-entities_typescript/lib/lib." + "a".repeat(20) + i + ".d.ts");
      byte[] digest = new byte[32];
      tools.put(name, new Tool(Kind.FILE, name, null, ByteString.copyFrom(digest)));
      workerFiles.put(name, digest);
    }
    var files = workerFiles.buildOrThrow();
    return new WorkerKey(
        base.getArgs(), base.getEnv(), base.getExecRoot(), base.getMnemonic(),
        HashCode.fromInt(1), files, true, false, false, false,
        WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked(target), "cfg",
            new ToolBootstrapSnapshot(tools));
  }

  @Test
  public void typescriptToolInventoryStillAllowsSparseWorkerRecreation() throws Exception {
    var fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var first = sparseCacheWorker(sparseCacheKeyWithTypescriptLibs(fs), 21);
    List<String> args = List.of("--project=tsconfig.json", "--out=check.typecheck.ok");
    PathFragment manifest = PathFragment.create("bazel-out/manifest.json");
    PathFragment project = PathFragment.create("tsconfig.json");
    PathFragment read = PathFragment.create("src/read.ts");
    PathFragment unused = PathFragment.create("src/unused.ts");
    first.rememberValidatedSparseReads(args,
        WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY)
            .addObservedPrivateReads(read.getPathString()).build(), Set.of(read.getPathString()));
    var recreated = sparseCacheWorker(sparseCacheKeyWithTypescriptLibs(fs), 22);
    assertThat(recreated.selectSparseSubsetForAction(Set.of(manifest, project, read, unused), args))
        .containsExactly(manifest, project, read);
  }

  @Test
  public void successfulSparseReadsSurviveWorkerRecreationAndIntersectNewMapping()
      throws Exception {
    var fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    WorkerKey key = sparseCacheKey(fs, "//:sparse_cache_recreation", (byte) 1);
    var first = sparseCacheWorker(key, 1);
    List<String> args = List.of("--project=tsconfig.json", "--out=bazel-out/check.typecheck.ok");
    PathFragment manifest = PathFragment.create("bazel-out/manifest.json");
    PathFragment project = PathFragment.create("tsconfig.json");
    PathFragment read = PathFragment.create("src/read.ts");
    PathFragment unused = PathFragment.create("src/unused.ts");
    Set<PathFragment> declared = Set.of(manifest, project, read, unused);
    assertThat(first.selectSparseSubsetForAction(declared, args)).containsExactlyElementsIn(declared);
    WorkResponse response = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY)
        .addObservedPrivateReads("src/read.ts").build();
    first.rememberValidatedSparseReads(args, response, Set.of("src/read.ts"));
    WorkerKey recreatedKey = sparseCacheKey(fs, "//:sparse_cache_recreation", (byte) 1);
    assertThat(recreatedKey).isNotSameInstanceAs(key);
    var recreated = sparseCacheWorker(recreatedKey, 2);
    assertThat(recreated.selectSparseSubsetForAction(declared, args))
        .containsExactly(manifest, project, read);
    assertThat(recreated.selectSparseSubsetForAction(Set.of(manifest, project, unused), args))
        .containsExactly(manifest, project);
    assertThat(recreated.selectSparseSubsetForAction(Set.of(project, read, unused), args)).isNull();
  }

  @Test
  public void largeValidatedReadSetStagesSparselyOnRecreationAndDropsStalePaths()
      throws Exception {
    WorkerKey key = sparseCacheKey("//:sparse_cache_large_reads", (byte) 1);
    var first = sparseCacheWorker(key, 14);
    List<String> args = List.of("--project=tsconfig.json", "--out=large.typecheck.ok");
    PathFragment manifest = PathFragment.create("bazel-out/manifest.json");
    PathFragment project = PathFragment.create("tsconfig.json");
    PathFragment unobserved = PathFragment.create("src/unobserved.ts");
    Set<PathFragment> files = new HashSet<>(Set.of(manifest, project, unobserved));
    Set<String> declared = new HashSet<>();
    WorkResponse.Builder response = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY);
    for (int i = 0; i < 5600; i++) {
      String name = "src/read" + i + ".ts";
      files.add(PathFragment.create(name));
      declared.add(name);
      response.addObservedPrivateReads(name);
    }
    first.rememberValidatedSparseReads(args, response.build(), declared);
    var recreated = sparseCacheWorker(key, 15);
    Set<PathFragment> selected = recreated.selectSparseSubsetForAction(files, args);
    assertThat(selected).hasSize(5602);
    assertThat(selected).containsAtLeast(manifest, project, PathFragment.create("src/read0.ts"));
    assertThat(selected).doesNotContain(unobserved);

    PathFragment stale = PathFragment.create("src/read0.ts");
    files.remove(stale);
    files.add(PathFragment.create("src/new-unobserved.ts"));
    Set<PathFragment> changed = recreated.selectSparseSubsetForAction(files, args);
    assertThat(changed).hasSize(5601);
    assertThat(changed).containsAtLeast(manifest, project, PathFragment.create("src/read1.ts"));
    assertThat(changed).containsNoneOf(stale, unobserved, PathFragment.create("src/new-unobserved.ts"));
    files.remove(manifest);
    assertThat(recreated.selectSparseSubsetForAction(files, args)).isNull();
  }

  @Test
  public void sparseCacheSeparatesActionTargetAndToolBytes() throws Exception {
    var fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    WorkerKey key = sparseCacheKey(fs, "//:sparse_cache_identity", (byte) 1);
    var worker = sparseCacheWorker(key, 3);
    List<String> args = List.of("--project=tsconfig.json", "--out=first.typecheck.ok");
    Set<PathFragment> files = Set.of(PathFragment.create("bazel-out/manifest.json"),
        PathFragment.create("src/read.ts"), PathFragment.create("src/unused.ts"));
    worker.rememberValidatedSparseReads(args,
        WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY)
            .addObservedPrivateReads("src/read.ts").build(), Set.of("src/read.ts"));
    assertThat(sparseCacheWorker(key, 4).selectSparseSubsetForAction(files, args))
        .doesNotContain(PathFragment.create("src/unused.ts"));
    assertThat(sparseCacheWorker(key, 5).selectSparseSubsetForAction(
        files, List.of("--project=tsconfig.json", "--out=second.typecheck.ok")))
        .contains(PathFragment.create("src/unused.ts"));
    assertThat(sparseCacheWorker(sparseCacheKey(fs, "//:other_sparse_cache_identity", (byte) 1), 6)
        .selectSparseSubsetForAction(files, args)).contains(PathFragment.create("src/unused.ts"));
    assertThat(sparseCacheWorker(sparseCacheKey(fs, "//:sparse_cache_identity", (byte) 2), 7)
        .selectSparseSubsetForAction(files, args)).contains(PathFragment.create("src/unused.ts"));
  }

  @Test
  public void liveSparseHintsAreOnlyUsedForMatchingExpandedArguments() throws Exception {
    WorkerKey key = sparseCacheKey("//:sparse_cache_live_action", (byte) 1);
    var live = sparseCacheWorker(key, 23);
    List<String> firstArgs = List.of("--out=first.typecheck.ok");
    List<String> secondArgs = List.of("--out=second.typecheck.ok");
    PathFragment manifest = PathFragment.create("bazel-out/manifest.json");
    PathFragment firstRead = PathFragment.create("src/first.ts");
    PathFragment secondRead = PathFragment.create("src/second.ts");
    Set<PathFragment> files = Set.of(manifest, firstRead, secondRead);
    live.rememberValidatedSparseReads(firstArgs, WorkResponse.newBuilder()
        .setInlineOutput(ByteString.EMPTY).addObservedPrivateReads("src/first.ts").build(),
        Set.of("src/first.ts"));
    var launched = DarwinCloneSingleplexWorker.class.getDeclaredField("launched");
    launched.setAccessible(true);
    launched.setBoolean(live, true);
    assertThat(live.selectSparseSubsetForAction(files, secondArgs))
        .containsExactlyElementsIn(files);

    var other = sparseCacheWorker(key, 24);
    other.rememberValidatedSparseReads(secondArgs, WorkResponse.newBuilder()
        .setInlineOutput(ByteString.EMPTY).addObservedPrivateReads("src/second.ts").build(),
        Set.of("src/second.ts"));
    assertThat(live.selectSparseSubsetForAction(files, secondArgs))
        .containsExactly(manifest, secondRead);
    assertThat(live.selectSparseSubsetForAction(files, firstArgs))
        .containsExactly(manifest, firstRead);
  }

  @Test
  public void uncacheableSparseReadsKeepPreviousValidatedEntry() throws Exception {
    WorkerKey key = sparseCacheKey("//:sparse_cache_keep_valid", (byte) 1);
    var worker = sparseCacheWorker(key, 25);
    List<String> args = List.of("--out=keep.typecheck.ok");
    PathFragment manifest = PathFragment.create("bazel-out/manifest.json");
    PathFragment read = PathFragment.create("src/read.ts");
    PathFragment unused = PathFragment.create("src/unused.ts");
    Set<PathFragment> files = Set.of(manifest, read, unused);
    worker.rememberValidatedSparseReads(args, WorkResponse.newBuilder()
        .setInlineOutput(ByteString.EMPTY).addObservedPrivateReads("src/read.ts").build(),
        Set.of("src/read.ts"));

    Set<PathFragment> tooMany = new HashSet<>();
    for (int i = 0; i <= 32768; i++) {
      tooMany.add(PathFragment.create("src/file" + i + ".ts"));
    }
    Set<PathFragment> tooLarge = new HashSet<>();
    for (int i = 0; i < 514; i++) {
      tooLarge.add(PathFragment.create("src/" + "x".repeat(2040) + i));
    }
    var remember = DarwinCloneSingleplexWorker.class.getDeclaredMethod(
        "rememberSparseReads", List.class, Set.class);
    remember.setAccessible(true);
    for (Object invalid : new Object[] {null, Set.of(), tooMany, tooLarge}) {
      remember.invoke(worker, args, invalid);
      assertThat(sparseCacheWorker(key, 26).selectSparseSubsetForAction(files, args))
          .containsExactly(manifest, read);
    }
  }

  @Test
  public void failedOrOversizedSparseHintsDoNotSeedRecreatedWorker() throws Exception {
    WorkerKey key = sparseCacheKey("//:sparse_cache_failed", (byte) 1);
    var worker = sparseCacheWorker(key, 8);
    List<String> args = List.of("--out=failed.typecheck.ok");
    Set<PathFragment> files = Set.of(PathFragment.create("bazel-out/manifest.json"),
        PathFragment.create("src/read.ts"), PathFragment.create("src/unused.ts"));
    WorkResponse failed = WorkResponse.newBuilder().setExitCode(1)
        .addObservedPrivateReads("src/read.ts").build();
    assertThrows(IOException.class, () -> worker.rememberValidatedSparseReads(
        args, failed, Set.of("src/read.ts")));
    assertThat(sparseCacheWorker(key, 9).selectSparseSubsetForAction(files, args))
        .containsExactlyElementsIn(files);
    Set<PathFragment> tooMany = new HashSet<>();
    for (int i = 0; i <= 32768; i++) {
      tooMany.add(PathFragment.create("src/file" + i + ".ts"));
    }
    WorkResponse.Builder manyResponse = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY);
    tooMany.forEach(path -> manyResponse.addObservedPrivateReads(path.getPathString()));
    assertThrows(IOException.class, () -> worker.rememberValidatedSparseReads(
        args, manyResponse.build(), DarwinCloneSingleplexWorker.wirePaths(tooMany)));
    assertThat(sparseCacheWorker(key, 10).selectSparseSubsetForAction(files, args))
        .containsExactlyElementsIn(files);
    Set<PathFragment> tooLarge = new HashSet<>();
    for (int i = 0; i < 514; i++) {
      tooLarge.add(PathFragment.create("src/" + "x".repeat(2040) + i));
    }
    WorkResponse.Builder largeResponse = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY);
    tooLarge.forEach(path -> largeResponse.addObservedPrivateReads(path.getPathString()));
    assertThrows(IOException.class, () -> worker.rememberValidatedSparseReads(
        args, largeResponse.build(), DarwinCloneSingleplexWorker.wirePaths(tooLarge)));
    assertThat(sparseCacheWorker(key, 11).selectSparseSubsetForAction(files, args))
        .containsExactlyElementsIn(files);
  }

  @Test
  public void sparseCacheEvictsOldestAction() throws Exception {
    WorkerKey key = sparseCacheKey("//:sparse_cache_eviction", (byte) 1);
    var worker = sparseCacheWorker(key, 12);
    Set<PathFragment> files = Set.of(PathFragment.create("bazel-out/manifest.json"),
        PathFragment.create("src/read.ts"), PathFragment.create("src/unused.ts"));
    WorkResponse response = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY)
        .addObservedPrivateReads("src/read.ts").build();
    for (int i = 0; i < 5; i++) {
      worker.rememberValidatedSparseReads(
          List.of("--out=check" + i + ".typecheck.ok"), response, Set.of("src/read.ts"));
    }
    var recreated = sparseCacheWorker(key, 13);
    assertThat(recreated.selectSparseSubsetForAction(
        files, List.of("--out=check0.typecheck.ok"))).containsExactlyElementsIn(files);
    assertThat(recreated.selectSparseSubsetForAction(
        files, List.of("--out=check4.typecheck.ok")))
        .containsExactly(PathFragment.create("bazel-out/manifest.json"),
            PathFragment.create("src/read.ts"));
  }

  @Test
  public void sparseCacheEvictsByTotalReadBytesBeforeEntryLimit() throws Exception {
    WorkerKey key = sparseCacheKey("//:sparse_cache_byte_budget", (byte) 1);
    var worker = sparseCacheWorker(key, 19);
    WorkResponse.Builder response = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY);
    Set<String> declared = new HashSet<>();
    for (int i = 0; i < 5600; i++) {
      String name = "src/" + "x".repeat(145) + i + ".ts";
      response.addObservedPrivateReads(name);
      declared.add(name);
    }
    WorkResponse valid = response.build();
    for (int i = 0; i < 4; i++) {
      worker.rememberValidatedSparseReads(
          List.of("--out=byte" + i + ".typecheck.ok"), valid, declared);
    }
    PathFragment manifest = PathFragment.create("bazel-out/manifest.json");
    PathFragment read = PathFragment.create("src/" + "x".repeat(145) + "0.ts");
    PathFragment unused = PathFragment.create("src/unused.ts");
    Set<PathFragment> files = Set.of(manifest, read, unused);
    var recreated = sparseCacheWorker(key, 20);
    assertThat(recreated.selectSparseSubsetForAction(
        files, List.of("--out=byte0.typecheck.ok"))).containsExactlyElementsIn(files);
    assertThat(recreated.selectSparseSubsetForAction(
        files, List.of("--out=byte3.typecheck.ok"))).containsExactly(manifest, read);
  }

  @Test
  public void launchedWorkerKeepsOwnHintsAfterGlobalEntryIsOverwrittenAndEvicted()
      throws Exception {
    WorkerKey key = sparseCacheKey("//:sparse_cache_live_worker", (byte) 1);
    var live = sparseCacheWorker(key, 16);
    List<String> args = List.of("--out=live.typecheck.ok");
    PathFragment manifest = PathFragment.create("bazel-out/manifest.json");
    PathFragment local = PathFragment.create("src/local.ts");
    PathFragment global = PathFragment.create("src/global.ts");
    PathFragment unused = PathFragment.create("src/unused.ts");
    Set<PathFragment> files = Set.of(manifest, local, global, unused);
    live.rememberValidatedSparseReads(args, WorkResponse.newBuilder()
        .setInlineOutput(ByteString.EMPTY).addObservedPrivateReads("src/local.ts").build(),
        Set.of("src/local.ts"));
    var launched = DarwinCloneSingleplexWorker.class.getDeclaredField("launched");
    launched.setAccessible(true);
    launched.setBoolean(live, true);
    var other = sparseCacheWorker(key, 17);
    other.rememberValidatedSparseReads(args, WorkResponse.newBuilder()
        .setInlineOutput(ByteString.EMPTY).addObservedPrivateReads("src/global.ts").build(),
        Set.of("src/global.ts"));
    assertThat(live.selectSparseSubsetForAction(files, args)).containsExactly(manifest, local);
    WorkResponse response = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY)
        .addObservedPrivateReads("src/global.ts").build();
    for (int i = 0; i < 4; i++) {
      other.rememberValidatedSparseReads(
          List.of("--out=evict" + i + ".typecheck.ok"), response, Set.of("src/global.ts"));
    }
    assertThat(sparseCacheWorker(key, 18).selectSparseSubsetForAction(files, args))
        .contains(unused);
    assertThat(live.selectSparseSubsetForAction(files, args)).containsExactly(manifest, local);
  }

  @Test
  public void semanticCacheIsOnlyEnabledForMarkedSparseWorker() {
    var fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var root = fs.getPath("/private-worker");
    var standard = DarwinCloneSingleplexWorker.privateProcessEnv(root, false);
    assertThat(standard).doesNotContainKey("CLONE_PRIVATE_TYPECHECK_SEMANTIC_CACHE");
    assertThat(DarwinCloneSingleplexWorker.privateProcessEnv(root, true))
        .containsEntry("CLONE_PRIVATE_TYPECHECK_SEMANTIC_CACHE", "1");
  }

  @Test
  public void sparseOptInRejectsNativeAndPairModesInEitherOrder() throws Exception {
    WorkerKey nativeKey = swcPairKey("swcx-worker");
    var nativeRoot = nativeKey.getExecRoot().getFileSystem().getPath("/native-private");
    var nativeWorker = new DarwinCloneSingleplexWorker(
        nativeKey, 1, nativeRoot, nativeRoot.getChild("worker"),
        nativeRoot.getRelative("worker/logs/stderr"), WorkerOptions.DEFAULTS, null, null, null);
    assertThrows(IOException.class, nativeWorker::enableSparseTypecheckForAction);

    ImmutableList<String> args = ImmutableList.of(
        "bin/node", "--preserve-symlinks-main", "tool_clone_worker.js", "--imports",
        "--cohort=//:worker", "--manifest=bazel-out/manifest.json", "--inline-output",
        "--private-input-root=../../inputs", "--persistent_worker");
    Map<String, Tool> tools = new HashMap<>();
    for (String name : List.of("bin/node", "tool_clone_worker.js", "worker.js")) {
      PathFragment path = PathFragment.create(name);
      tools.put(name, new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
    }
    WorkerKey key = sassKey(args, tools);
    var root = key.getExecRoot().getFileSystem().getPath("/node-private");
    var worker = new DarwinCloneSingleplexWorker(
        key, 1, root, root.getChild("worker"), root.getRelative("worker/logs/stderr"),
        WorkerOptions.DEFAULTS, null, null, null);
    assertThrows(IOException.class, worker::forceFullStageForNextSparseTypecheckRequest);
    worker.enableSparseTypecheckForAction();
    worker.forceFullStageForNextSparseTypecheckRequest();
    assertThrows(IOException.class, worker::enableSassPairForAction);
    assertThrows(IOException.class, worker::enableSparseTypecheckForAction);
    var other = new DarwinCloneSingleplexWorker(
        key, 2, root, root.getChild("worker"), root.getRelative("worker/logs/stderr"),
        WorkerOptions.DEFAULTS, null, null, null);
    other.enableSassPairForAction();
    assertThrows(IOException.class, other::enableSparseTypecheckForAction);

    WorkerKey wrongScript = sassKey(ImmutableList.<String>builder().addAll(args.subList(0, 2))
        .add("worker.js").addAll(args.subList(3, args.size())).build(), tools);
    var wrongRoot = wrongScript.getExecRoot().getFileSystem().getPath("/wrong-private");
    var wrongWorker = new DarwinCloneSingleplexWorker(
        wrongScript, 3, wrongRoot, wrongRoot.getChild("worker"),
        wrongRoot.getRelative("worker/logs/stderr"), WorkerOptions.DEFAULTS, null, null, null);
    assertThrows(IOException.class, wrongWorker::enableSparseTypecheckForAction);
  }

  private static SandboxOutputs swcOutputs(String jsName, String mapName) {
    PathFragment js = PathFragment.create(jsName);
    PathFragment map = PathFragment.create(mapName);
    return SandboxOutputs.create(ImmutableMap.of(js, js, map, map), ImmutableMap.of());
  }

  private static WorkerKey swcPairKey(String executable) {
    PathFragment path = PathFragment.create(executable);
    InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    return new WorkerKey(
        ImmutableList.of(executable, "--clone-private-inline", "--persistent_worker"),
        ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"),
        fs.getPath("/execroot"), "SWCCompile", HashCode.fromInt(1),
        ImmutableSortedMap.of(), true, false, false, false, WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//:worker"), "cfg",
            new ToolBootstrapSnapshot(
                Map.of(path, new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32]))),
                Map.of(path, 0100755)));
  }
  private static final ImmutableMap<String, String> FIXTURE_DIGESTS =
      ImmutableMap.<String, String>builder()
          .put("node", "35d4bc736bbe4161f0c074aa140ddb74586e46969bc2ad63d32c838bec4463ff")
          .put("worker_tool.js", "772f79747119b4be96e3d52ff0cd897204db27332388e1b9f5d3d23caf721443")
          .put("sass_tool/sass.node.js", "eb7a01ba57a04a0a421bdef0bf2f43558af4790b540a45501ec83900b07b0625")
          .put("sass_tool/sass.dart.js", "f558f0ddc8031343d8351e61ca0b364fb6143679b17b85cbd9be04b5ed74965f")
          .put("sass_tool/node_modules/immutable/package.json", "662ad133db0b86e4a4f780f01dcd04d850e6ca54780f96b37b518316fc682abf")
          .put("sass_tool/node_modules/immutable/dist/immutable.js", "357518ba2cab55c9990e60550dadddb8c39108bfe44ace61809af254a34d5d54")
          .buildOrThrow();

  private static SandboxOutputs sassOutputs(String kind) {
    PathFragment css = PathFragment.create(SASS_PREFIX + "worker/" + kind + ".css");
    PathFragment map = PathFragment.create(css.getPathString() + ".map");
    return SandboxOutputs.create(ImmutableMap.of(css, css, map, map), ImmutableMap.of());
  }

  private static WorkerKey sassKey(ImmutableList<String> args, Map<String, Tool> suppliedTools) {
    return sassKey(args, suppliedTools, "/tmp");
  }

  private static WorkerKey sassKey(
      ImmutableList<String> args, Map<String, Tool> suppliedTools, String tmpdir) {
    return sassKey(args, suppliedTools, tmpdir, "//:worker");
  }

  private static WorkerKey sassKey(
      ImmutableList<String> args, Map<String, Tool> suppliedTools, String tmpdir, String target) {
    InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Map<PathFragment, Tool> tools = new HashMap<>();
    Map<PathFragment, Integer> modes = new HashMap<>();
    suppliedTools.forEach((name, tool) -> {
      PathFragment path = PathFragment.create(name);
      tools.put(path, tool);
      if (tool.kind() == Kind.FILE) {
        modes.put(path,
            name.endsWith("/node") || name.endsWith("/esbuild_worker_bin") ? 0100755 : 0100644);
      }
    });
    return new WorkerKey(
        args, ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", tmpdir),
        fs.getPath("/execroot"), "SassMapPrivateWorker", HashCode.fromInt(1),
        ImmutableSortedMap.of(), true, false, false, false, WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked(target), "cfg",
            new ToolBootstrapSnapshot(tools, modes));
  }

  private static ImmutableList<String> sass119Args() {
    return ImmutableList.of(
        SASS_EXEC_PREFIX + "node", "--preserve-symlinks-main",
        SASS_PREFIX + "private_worker_adapter.js", "--imports",
        "--cohort=@@//:sass_project_owner", "--manifest=manifest_unregistered.json",
        "--inline-output", "--private-input-root=../../inputs", "--persistent_worker");
  }

  private static final String PROJECT_TOOL_ROOT =
      SASS_EXEC_PREFIX + "pkgs/theme/owner_sass_worker_tools";
  private static final String PROJECT_CSS = SASS_PREFIX + "pkgs/theme/theme.css";

  private static ImmutableList<String> sassProjectArgs() {
    return ImmutableList.of(
        PROJECT_TOOL_ROOT + "/bin/node", "--preserve-symlinks-main",
        PROJECT_TOOL_ROOT + "/worker.js", "--imports", "--cohort=//pkgs/theme:owner",
        "--manifest=" + SASS_PREFIX + "pkgs/theme/owner.manifest", "--inline-output",
        "--private-input-root=../../inputs", "--persistent_worker");
  }

  private static Map<String, Tool> sassProjectTools() {
    Map<String, Tool> result = new HashMap<>();
    for (String name : List.of("bin/node", "worker.js", "sass/sass.dart.js")) {
      PathFragment path = PathFragment.create(PROJECT_TOOL_ROOT + "/" + name);
      result.put(path.getPathString(),
          new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
    }
    return result;
  }

  private static ImmutableList<String> directOutputsArgs() {
    ImmutableList<String> args = sassProjectArgs();
    return ImmutableList.<String>builder().addAll(args.subList(0, 6))
        .add("--direct-outputs").addAll(args.subList(7, args.size())).build();
  }

  private static Map<String, Tool> directOutputsTools() {
    Map<String, Tool> tools = new HashMap<>();
    for (String name : List.of("bin/node", "worker.js")) {
      PathFragment path = PathFragment.create(PROJECT_TOOL_ROOT + "/" + name);
      tools.put(path.getPathString(),
          new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
    }
    return tools;
  }

  @Test
  public void directOutputsStartupAcceptsPhysicalNodeAndScriptWithOneOrTwoFiles() {
    WorkerKey key = sassKey(directOutputsArgs(), directOutputsTools(), "/tmp",
        "//pkgs/theme:owner");

    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        key, inlineOutputs("dist/app.js"))).isTrue();
    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        key, inlineOutputs("dist/app.js", "dist/app.css"))).isTrue();
    PathFragment tree = PathFragment.create("dist/bundle");
    SandboxOutputs treeOutput =
        SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of(tree, tree));
    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(key, treeOutput)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArguments(
        List.of("--output=dist/bundle/assets/app.js", "--map=dist/bundle/assets/app.js.map"),
        Set.of("src/entry.ts"), treeOutput)).isTrue();
    for (String invalid : List.of("--output=dist/bundle/../../host.js",
        "--output=dist/other.js", "--output=dist/bundle/../other.js")) {
      assertThat(DarwinCloneSingleplexWorker.safeRequestArguments(
          List.of(invalid), Set.of("src/entry.ts"), treeOutput)).isFalse();
    }
  }

  @Test
  public void directOutputsStartupAcceptsOnlyPhysicalNativeEsbuildWorkerForTree() {
    PathFragment executable = PathFragment.create(
        SASS_EXEC_PREFIX + "tools/esbuild_worker_bin");
    ImmutableList<String> args = ImmutableList.of(
        executable.getPathString(), "--persistent_worker");
    Tool binary = new Tool(Kind.FILE, executable, null, ByteString.copyFrom(new byte[32]));
    PathFragment tree = PathFragment.create("dist/bundle");
    SandboxOutputs output = SandboxOutputs.create(
        ImmutableMap.of(), ImmutableMap.of(tree, tree));

    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        sassKey(args, Map.of(executable.getPathString(), binary)), output)).isTrue();
    PathFragment other = PathFragment.create(SASS_EXEC_PREFIX + "tools/other");
    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        sassKey(args, Map.of(other.getPathString(),
            new Tool(Kind.FILE, other, null, ByteString.copyFrom(new byte[32])))), output))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        sassKey(args, Map.of(
            executable.getPathString(),
            new Tool(Kind.LINK, executable, PathFragment.create("other"), null),
            other.getPathString(),
            new Tool(Kind.FILE, other, null, ByteString.copyFrom(new byte[32])))), output))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        sassKey(ImmutableList.of(SASS_EXEC_PREFIX + "tools/transpiler_bin", "--persistent_worker"),
            Map.of(executable.getPathString(), binary)), output)).isFalse();
  }

  @Test
  public void directOutputsStartupRejectsMissingOrAliasedToolsAndWrongMode() {
    ImmutableList<String> args = directOutputsArgs();
    Map<String, Tool> declared = directOutputsTools();
    SandboxOutputs outputs = inlineOutputs("dist/app.js");
    String nodeName = PROJECT_TOOL_ROOT + "/bin/node";
    String scriptName = PROJECT_TOOL_ROOT + "/worker.js";
    PathFragment node = PathFragment.create(nodeName);
    PathFragment script = PathFragment.create(scriptName);

    Map<String, Tool> missingNode = new HashMap<>(declared);
    missingNode.remove(nodeName);
    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        sassKey(args, missingNode, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    Map<String, Tool> missingScript = new HashMap<>(declared);
    missingScript.remove(scriptName);
    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        sassKey(args, missingScript, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();

    Map<String, Tool> linkedNode = new HashMap<>(declared);
    linkedNode.put(nodeName,
        new Tool(Kind.LINK, node, PathFragment.create("../worker.js"), null));
    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        sassKey(args, linkedNode, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    Map<String, Tool> linkedScript = new HashMap<>(declared);
    linkedScript.put(scriptName,
        new Tool(Kind.LINK, script, PathFragment.create("bin/node"), null));
    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        sassKey(args, linkedScript, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();

    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        sassKey(sassProjectArgs(), declared, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        swcPairKey("swcx-worker"), outputs)).isFalse();
  }

  @Test
  public void directOutputsStartupRejectsUnsafeOrUnboundedOutputDeclarations() {
    WorkerKey key = sassKey(directOutputsArgs(), directOutputsTools(), "/tmp",
        "//pkgs/theme:owner");
    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        key, SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of()))).isFalse();
    for (String bad : List.of("../host.js", "/tmp/host.js", "dist/../../host.js")) {
      assertWithMessage("output path %s", bad).that(DarwinCloneSingleplexWorker.directOutputsStartup(
          key, inlineOutputs(bad))).isFalse();
    }
    for (SandboxOutputs bad : List.of(
        inlineOutputs("dist/app.js", "DIST/APP.js"),
        inlineOutputs("dist/app.js", "dist/app.js/generated.js"),
        SandboxOutputs.create(ImmutableMap.of(PathFragment.create("dist/app.js"),
                PathFragment.create("dist/other.js")), ImmutableMap.of()),
        SandboxOutputs.create(ImmutableMap.of(PathFragment.create("dist/app.js"),
                PathFragment.create("dist/app.js")),
            ImmutableMap.of(PathFragment.create("dist/tree"), PathFragment.create("dist/tree"))))) {
      assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(key, bad)).isFalse();
    }
    ImmutableMap.Builder<PathFragment, PathFragment> tooMany = ImmutableMap.builder();
    for (int i = 0; i < 257; i++) {
      PathFragment file = PathFragment.create("dist/file" + i + ".js");
      tooMany.put(file, file);
    }
    assertThat(DarwinCloneSingleplexWorker.directOutputsStartup(
        key, SandboxOutputs.create(tooMany.buildOrThrow(), ImmutableMap.of()))).isFalse();
  }

  private static SandboxOutputs sassProjectOutputs() {
    PathFragment css = PathFragment.create(PROJECT_CSS);
    PathFragment map = PathFragment.create(PROJECT_CSS + ".map");
    return SandboxOutputs.create(ImmutableMap.of(css, css, map, map), ImmutableMap.of());
  }

  private static SandboxOutputs sassManyOutputs() {
    PathFragment first = PathFragment.create(SASS_PREFIX + "pkgs/theme/owner/first.css");
    PathFragment second = PathFragment.create(SASS_PREFIX + "pkgs/theme/owner/second.css");
    return SandboxOutputs.create(ImmutableMap.of(first, first, second, second), ImmutableMap.of());
  }

  @Test
  public void sassManyGrantRequiresBothMarkersAndRejectsConflictingModes() throws Exception {
    Spawn spawn = mock(Spawn.class);
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    WorkerKey key = sassKey(sassProjectArgs(), sassProjectTools(), "/tmp", "//pkgs/theme:owner");
    SandboxOutputs outputs = sassManyOutputs();
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-sass-multi", "1");
    when(owner.getExecutionInfo()).thenReturn(markers);
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThat(WorkerSpawnRunner.checkedSassManyAction(spawn, key, outputs, true)).isFalse();
    when(spawn.getExecutionInfo()).thenReturn(markers);
    assertThat(WorkerSpawnRunner.checkedSassManyAction(spawn, key, outputs, true)).isTrue();
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassManyAction(spawn, key, outputs, false));
    for (ImmutableMap<String, String> declaration : List.of(
        ImmutableMap.<String, String>of(),
        ImmutableMap.of("supports-darwin-clone-private-worker-bootstrap", "1"),
        ImmutableMap.of("supports-darwin-clone-private-worker-bootstrap", "1",
            "supports-darwin-clone-private-sass-multi", "0"))) {
      when(owner.getExecutionInfo()).thenReturn(declaration);
      assertThrows(IOException.class,
          () -> WorkerSpawnRunner.checkedSassManyAction(spawn, key, outputs, true));
    }
    when(owner.getExecutionInfo()).thenReturn(markers);
    for (String conflict : List.of(
        "supports-darwin-clone-private-input-namespace",
        "supports-darwin-clone-private-sparse-typecheck",
        "supports-darwin-clone-private-inline-multi",
        "supports-darwin-clone-private-sass-pair",
        "supports-darwin-clone-private-sass-project-pair",
        "supports-darwin-clone-private-swc-pair",
        "supports-darwin-clone-private-swc-addon-pair")) {
      when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.<String, String>builder()
          .putAll(markers).put(conflict, "1").buildOrThrow());
      assertWithMessage("conflicting action marker %s", conflict)
          .that(assertThrows(IOException.class,
              () -> WorkerSpawnRunner.checkedSassManyAction(spawn, key, outputs, true)))
          .hasMessageThat().contains("no verified grant");
    }
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-sass-multi", "0"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassManyAction(spawn, key, outputs, true));
  }

  @Test
  public void sassManyStartupRejectsUnsafeToolsAndOutputDeclarations() {
    WorkerKey key = sassKey(sassProjectArgs(), sassProjectTools(), "/tmp", "//pkgs/theme:owner");
    SandboxOutputs outputs = sassManyOutputs();
    assertThat(DarwinCloneSingleplexWorker.sassManyStartup(key, outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.sassManyStartup(
        sassKey(sassProjectArgs(), sassProjectTools(), "/tmp", "//other:owner"), outputs))
        .isFalse();
    Map<String, Tool> extra = new HashMap<>(sassProjectTools());
    PathFragment extraPath = PathFragment.create(PROJECT_TOOL_ROOT + "/extra.js");
    extra.put(extraPath.getPathString(),
        new Tool(Kind.FILE, extraPath, null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.sassManyStartup(
        sassKey(sassProjectArgs(), extra, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    PathFragment first = PathFragment.create(SASS_PREFIX + "pkgs/theme/owner/first.css");
    for (String bad : List.of(
        SASS_PREFIX + "pkgs/theme/owner/second.css.map",
        SASS_PREFIX + "pkgs/theme/other/second.css",
        SASS_EXEC_PREFIX + "pkgs/theme/owner/second.css",
        SASS_PREFIX + "pkgs/theme/owner/nested/second.css")) {
      PathFragment path = PathFragment.create(bad);
      assertWithMessage("output %s", bad).that(DarwinCloneSingleplexWorker.sassManyStartup(
          key, SandboxOutputs.create(ImmutableMap.of(first, first, path, path), ImmutableMap.of())))
          .isFalse();
    }
    PathFragment second = PathFragment.create(SASS_PREFIX + "pkgs/theme/owner/second.css");
    PathFragment otherConfig = PathFragment.create(
        "bazel-out/darwin_arm64-opt/bin/pkgs/theme/owner/second.css");
    assertThat(DarwinCloneSingleplexWorker.sassManyStartup(key,
        SandboxOutputs.create(ImmutableMap.of(first, first, otherConfig, otherConfig),
            ImmutableMap.of()))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.sassManyStartup(key,
        SandboxOutputs.create(ImmutableMap.of(first, second), ImmutableMap.of()))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.sassManyStartup(key,
        SandboxOutputs.create(outputs.files(), ImmutableMap.of(
            PathFragment.create("some/tree"), PathFragment.create("some/tree"))))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.sassManyStartup(
        key, SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of()))).isFalse();
    ImmutableMap.Builder<PathFragment, PathFragment> tooMany = ImmutableMap.builder();
    for (int i = 0; i < 257; i++) {
      PathFragment path = PathFragment.create(SASS_PREFIX + "pkgs/theme/owner/file" + i + ".css");
      tooMany.put(path, path);
    }
    assertThat(DarwinCloneSingleplexWorker.sassManyStartup(
        key, SandboxOutputs.create(tooMany.buildOrThrow(), ImmutableMap.of()))).isFalse();
  }

  @Test
  public void sassManyRequestRequiresDistinctMappedSourcesAndExactCssDestinations() {
    String first = SASS_PREFIX + "pkgs/theme/owner/first.css";
    String second = SASS_PREFIX + "pkgs/theme/owner/second.css";
    SandboxOutputs outputs = sassManyOutputs();
    Set<String> inputs = Set.of("pkgs/theme/first.scss", "pkgs/theme/second.sass");
    List<String> request = List.of("--input=pkgs/theme/first.scss", "--output=" + first,
        "--input=pkgs/theme/second.sass", "--output=" + second);
    assertThat(DarwinCloneSingleplexWorker.safeSassManyRequest(request, inputs, outputs)).isTrue();
    for (List<String> unsafe : List.of(
        request.subList(0, 2),
        List.of("--input=pkgs/theme/first.scss", "--output=" + first,
            "--input=pkgs/theme/first.scss", "--output=" + second),
        List.of("--input=pkgs/theme/first.scss", "--output=" + first,
            "--input=pkgs/theme/unmapped.sass", "--output=" + second),
        List.of("--input=../first.scss", "--output=" + first,
            "--input=pkgs/theme/second.sass", "--output=" + second),
        List.of("--input=pkgs/theme/first.css", "--output=" + first,
            "--input=pkgs/theme/second.sass", "--output=" + second),
        List.of("--input=pkgs/theme/first.scss", "--output=" + second,
            "--input=pkgs/theme/second.sass", "--output=" + first),
        List.of("--input=pkgs/theme/first.scss", "--output=../first.css",
            "--input=pkgs/theme/second.sass", "--output=" + second),
        List.of("--input=pkgs/theme/first.scss", "--output=" + first,
            "--input=pkgs/theme/second.sass", "--output=" + second, "--style=compressed"))) {
      assertWithMessage("request %s", unsafe)
          .that(DarwinCloneSingleplexWorker.safeSassManyRequest(unsafe, inputs, outputs))
          .isFalse();
    }
  }

  @Test
  public void sassProjectPairRequiresDeclaredSeparateMarker() throws Exception {
    Spawn spawn = mock(Spawn.class);
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    WorkerKey key = sassKey(sassProjectArgs(), sassProjectTools(), "/tmp", "//pkgs/theme:owner");
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-sass-project-pair", "1");
    when(spawn.getExecutionInfo()).thenReturn(markers);
    when(owner.getExecutionInfo()).thenReturn(markers);
    assertThat(WorkerSpawnRunner.checkedSassProjectPairAction(
        spawn, key, sassProjectOutputs(), true)).isTrue();
    assertThat(WorkerSpawnRunner.checkedSassPairAction(
        spawn, key, sassProjectOutputs(), true)).isFalse();
    assertThrows(IOException.class, () -> WorkerSpawnRunner.checkedSassProjectPairAction(
        spawn, key, sassProjectOutputs(), false));
    when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class, () -> WorkerSpawnRunner.checkedSassProjectPairAction(
        spawn, key, sassProjectOutputs(), true));
    when(owner.getExecutionInfo()).thenReturn(markers);
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-sass-project-pair", "1",
        "supports-darwin-clone-private-sass-pair", "1"));
    assertThrows(IOException.class, () -> WorkerSpawnRunner.checkedSassProjectPairAction(
        spawn, key, sassProjectOutputs(), true));
  }

  @Test
  public void sassProjectPairStartupChecksOwnerToolTreeAndAdjacentOutputs() {
    Map<String, Tool> tools = sassProjectTools();
    ImmutableList<String> args = sassProjectArgs();
    SandboxOutputs outputs = sassProjectOutputs();
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, tools, "/tmp", "//pkgs/theme:owner"), outputs)).isTrue();
    Map<String, Tool> modernTools = new HashMap<>(tools);
    for (String name : List.of("sass/sass.node.js", "node_modules/immutable/package.json",
        "node_modules/immutable/dist/immutable.js")) {
      PathFragment path = PathFragment.create(PROJECT_TOOL_ROOT + "/" + name);
      modernTools.put(path.getPathString(),
          new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
    }
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, modernTools, "/tmp", "//pkgs/theme:owner"), outputs)).isTrue();
    modernTools.remove(PROJECT_TOOL_ROOT + "/node_modules/immutable/package.json");
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, modernTools, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    Map<String, Tool> changedCompiler = new HashMap<>(tools);
    PathFragment compiler = PathFragment.create(PROJECT_TOOL_ROOT + "/sass/sass.dart.js");
    byte[] changedDigest = new byte[32];
    changedDigest[0] = 1;
    changedCompiler.put(compiler.getPathString(), new Tool(Kind.FILE, compiler, null,
        ByteString.copyFrom(changedDigest)));
    WorkerKey first = sassKey(args, tools, "/tmp", "//pkgs/theme:owner");
    WorkerKey changed = sassKey(args, changedCompiler, "/tmp", "//pkgs/theme:owner");
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        changed, outputs)).isTrue();
    assertThat(first.getClonePrivateTools().sameManifest(changed.getClonePrivateTools()))
        .isFalse();
    Map<String, Tool> aliasedAdapter = new HashMap<>(tools);
    PathFragment script = PathFragment.create(PROJECT_TOOL_ROOT + "/worker.js");
    aliasedAdapter.put(script.getPathString(),
        new Tool(Kind.LINK, script, PathFragment.create("sass/sass.dart.js"), null));
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, aliasedAdapter, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, tools, "/tmp", "//other:owner"), outputs)).isFalse();
    String foreignRoot = SASS_EXEC_PREFIX + "other/evil_sass_worker_tools";
    ImmutableList<String> foreignArgs = args.stream()
        .map(arg -> arg.replace(PROJECT_TOOL_ROOT, foreignRoot))
        .collect(ImmutableList.toImmutableList());
    Map<String, Tool> foreignTools = new HashMap<>();
    tools.keySet().forEach(name -> {
      PathFragment path = PathFragment.create(name.replace(PROJECT_TOOL_ROOT, foreignRoot));
      foreignTools.put(path.getPathString(),
          new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
    });
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(foreignArgs, foreignTools, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    Map<String, Tool> externalTool = new HashMap<>(tools);
    PathFragment outside = PathFragment.create(SASS_EXEC_PREFIX + "other/extra.js");
    externalTool.put(outside.getPathString(),
        new Tool(Kind.FILE, outside, null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, externalTool, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    Map<String, Tool> unexpectedTool = new HashMap<>(tools);
    PathFragment extra = PathFragment.create(PROJECT_TOOL_ROOT + "/other.js");
    unexpectedTool.put(extra.getPathString(),
        new Tool(Kind.FILE, extra, null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, unexpectedTool, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    PathFragment foreignMap = PathFragment.create(SASS_PREFIX + "other/theme.css.map");
    PathFragment css = PathFragment.create(PROJECT_CSS);
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, tools, "/tmp", "//pkgs/theme:owner"),
        SandboxOutputs.create(ImmutableMap.of(css, css, foreignMap, foreignMap),
            ImmutableMap.of()))).isFalse();
  }

  @Test
  public void sassProjectPairRequestRequiresDeclaredSourceImportsAndExactOutput() {
    List<String> args = List.of("--input=pkgs/theme/theme.scss", "--output=" + PROJECT_CSS,
        "--style=compressed", "--source-map=true", "--embed-sources=false",
        "--import=pkgs/theme/includes/_palette.scss");
    Set<String> inputs = Set.of("pkgs/theme/theme.scss", "pkgs/theme/includes/_palette.scss");
    SandboxOutputs outputs = sassProjectOutputs();
    assertThat(DarwinCloneSingleplexWorker.safeSassProjectPairRequest(args, inputs, outputs))
        .isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeSassProjectPairRequest(
        args, Set.of("pkgs/theme/theme.scss"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassProjectPairRequest(
        ImmutableList.<String>builder().addAll(args).add(args.get(5)).build(), inputs, outputs))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassProjectPairRequest(
        List.of("--input=../outside.scss", "--output=" + PROJECT_CSS,
            "--style=compressed", "--source-map=true", "--embed-sources=false"),
        Set.of("../outside.scss"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassProjectPairRequest(
        List.of(args.get(0), "--output=" + SASS_PREFIX + "other/theme.css",
            args.get(2), args.get(3), args.get(4)), inputs, outputs)).isFalse();
  }

  private static Map<String, Tool> sass119Tools() {
    Map<String, Tool> result = new HashMap<>();
    Map<String, String> digests = Map.of(
        SASS_EXEC_PREFIX + "node", FIXTURE_DIGESTS.get("node"),
        SASS_PREFIX + "private_worker_adapter.js",
            "8c47c4ce698f847576cdee5ec92afa4b63f7ccdfb5e4d873823b56c28a8722fb",
        SASS_PREFIX + "sass_tool/sass.dart.js",
            "43723c8e15d2f7b0fa3df4b83cf08a7ae4aa3107d5e8b1062909ff1d6508bda5");
    digests.forEach((name, digest) -> {
      PathFragment path = PathFragment.create(name);
      result.put(name, new Tool(
          Kind.FILE, path, null, ByteString.copyFrom(HashCode.fromString(digest).asBytes())));
    });
    return result;
  }

  private static Map<String, Tool> sassTools() {
    Map<String, Tool> tools = new HashMap<>();
    for (String name : FIXTURE_DIGESTS.keySet()) {
      PathFragment path = PathFragment.create(
          (name.equals("node") ? SASS_EXEC_PREFIX : SASS_PREFIX) + name);
      tools.put(path.getPathString(), new Tool(
          Kind.FILE, path, null,
          ByteString.copyFrom(HashCode.fromString(FIXTURE_DIGESTS.get(name)).asBytes())));
    }
    return tools;
  }

  private static ImmutableList<String> sassArgs() {
    return ImmutableList.of(
        SASS_EXEC_PREFIX + "node", "--preserve-symlinks-main", SASS_PREFIX + "worker_tool.js",
        "--imports", "--cohort=//:worker", "--manifest=fixture.json", "--inline-output",
        "--private-input-root=../../inputs", "--persistent_worker");
  }

  @Test
  public void sassPairRequiresBothActionAndDeclaredMarkersWithVerifiedStartup() throws Exception {
    Spawn spawn = mock(Spawn.class);
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    WorkerKey key = sassKey(sassArgs(), sassTools());
    SandboxOutputs pair = sassOutputs("selector");
    ImmutableMap<String, String> both = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-sass-pair", "1");
    when(spawn.getExecutionInfo()).thenReturn(both);
    when(owner.getExecutionInfo()).thenReturn(both);
    assertThat(WorkerSpawnRunner.checkedSassPairAction(spawn, key, pair, true)).isTrue();
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassPairAction(spawn, key, pair, false));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassPairAction(spawn, key, OUTPUTS, true));
    when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassPairAction(spawn, key, pair, true));
    when(owner.getExecutionInfo()).thenReturn(both);
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassPairAction(spawn, key, pair, true));
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-sass-pair", "0"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassPairAction(spawn, key, pair, true));
    when(spawn.getExecutionInfo()).thenReturn(both);
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassPairAction(spawn,
            WorkerTestUtils.createWorkerKey(new InMemoryFileSystem(DigestHashFunction.SHA256),
                false, true, false), pair, true));
  }

  @Test
  public void sassPairStartupRequiresExactGeneratedToolClosureAndKeyArguments() {
    Map<String, Tool> tools = sassTools();
    SandboxOutputs outputs = sassOutputs("selector");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(sassKey(sassArgs(), tools), outputs))
        .isTrue();
    for (String name : tools.keySet()) {
      Map<String, Tool> changedBytes = new HashMap<>(tools);
      PathFragment path = PathFragment.create(name);
      changedBytes.put(name, new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
      assertWithMessage("substituted fixture tool %s", name)
          .that(DarwinCloneSingleplexWorker.sassPairStartup(
              sassKey(sassArgs(), changedBytes), outputs))
          .isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(sassArgs(), tools, "/var/folders/user/T/"), outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(sassArgs(), tools), sassOutputs("import"))).isTrue();
    ImmutableList<String> targetConfiguredNode = ImmutableList.<String>builder()
        .add(SASS_PREFIX + "node").addAll(sassArgs().subList(1, sassArgs().size())).build();
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(targetConfiguredNode, tools), outputs)).isFalse();
    ImmutableList<String> execConfiguredAdapter = ImmutableList.of(
        SASS_EXEC_PREFIX + "node", "--preserve-symlinks-main",
        SASS_EXEC_PREFIX + "worker_tool.js", "--imports", "--cohort=//:worker",
        "--manifest=fixture.json", "--inline-output", "--private-input-root=../../inputs",
        "--persistent_worker");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(execConfiguredAdapter, tools), outputs)).isFalse();
    for (int index : List.of(0, 1, 2, 3, 4, 5, 6, 7, 8)) {
      ImmutableList.Builder<String> changed = ImmutableList.builder();
      for (int i = 0; i < sassArgs().size(); i++) {
        changed.add(i == index ? "--untrusted" : sassArgs().get(i));
      }
      assertThat(DarwinCloneSingleplexWorker.sassPairStartup(sassKey(changed.build(), tools), outputs))
          .isFalse();
    }
    for (String name : tools.keySet()) {
      Map<String, Tool> incomplete = new HashMap<>(tools);
      incomplete.remove(name);
      assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
          sassKey(sassArgs(), incomplete), outputs)).isFalse();
    }
    Map<String, Tool> extra = new HashMap<>(tools);
    PathFragment other = PathFragment.create(SASS_PREFIX + "sass_tool/extra.js");
    extra.put(other.getPathString(), new Tool(Kind.FILE, other, null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(sassKey(sassArgs(), extra), outputs))
        .isFalse();
    Map<String, Tool> wrongCompilerConfiguration = new HashMap<>(tools);
    PathFragment compiler = PathFragment.create(SASS_PREFIX + "sass_tool/sass.node.js");
    wrongCompilerConfiguration.remove(compiler.getPathString());
    PathFragment execCompiler = PathFragment.create(SASS_EXEC_PREFIX + "sass_tool/sass.node.js");
    wrongCompilerConfiguration.put(execCompiler.getPathString(),
        new Tool(Kind.FILE, execCompiler, null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(sassArgs(), wrongCompilerConfiguration), outputs)).isFalse();
    Map<String, Tool> aliasedNode = new HashMap<>(tools);
    aliasedNode.put(SASS_EXEC_PREFIX + "node",
        new Tool(Kind.FILE, PathFragment.create(SASS_PREFIX + "node"), null,
            ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(sassArgs(), aliasedNode), outputs)).isFalse();
    PathFragment wrongConfigCss = PathFragment.create(SASS_EXEC_PREFIX + "worker/selector.css");
    PathFragment wrongConfigMap = PathFragment.create(wrongConfigCss.getPathString() + ".map");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(sassKey(sassArgs(), tools),
        SandboxOutputs.create(
            ImmutableMap.of(wrongConfigCss, wrongConfigCss, wrongConfigMap, wrongConfigMap),
            ImmutableMap.of()))).isFalse();
    PathFragment css = PathFragment.create(SASS_PREFIX + "worker/selector.css");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(sassKey(sassArgs(), tools),
        SandboxOutputs.create(ImmutableMap.of(css, css), ImmutableMap.of()))).isFalse();
    PathFragment wrong = PathFragment.create(SASS_PREFIX + "worker/selector.css.other.map");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(sassKey(sassArgs(), tools),
        SandboxOutputs.create(ImmutableMap.of(css, css, wrong, wrong), ImmutableMap.of()))).isFalse();
  }

  @Test
  public void sass119PairPinsReviewedToolBytesAndOriginalOutputs() {
    Map<String, Tool> tools = sass119Tools();
    PathFragment css = PathFragment.create(SASS_PREFIX + "input19.css");
    PathFragment map = PathFragment.create(css.getPathString() + ".map");
    SandboxOutputs outputs = SandboxOutputs.create(
        ImmutableMap.of(css, css, map, map), ImmutableMap.of());
    WorkerKey key = sassKey(sass119Args(), tools, "/tmp", "//:sass_project_owner");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(key, outputs)).isTrue();
    ImmutableList<String> canonicalArgs = ImmutableList.<String>builder()
        .addAll(sass119Args().subList(0, 4))
        .add("--cohort=//:sass_project_owner")
        .addAll(sass119Args().subList(5, sass119Args().size()))
        .build();
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(canonicalArgs, tools, "/tmp", "//:sass_project_owner"), outputs)).isTrue();
    for (String name : tools.keySet()) {
      Map<String, Tool> replaced = new HashMap<>(tools);
      PathFragment path = PathFragment.create(name);
      replaced.put(name, new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
      assertWithMessage("substituted Sass 1.19 tool %s", name)
          .that(DarwinCloneSingleplexWorker.sassPairStartup(
              sassKey(sass119Args(), replaced, "/tmp", "//:sass_project_owner"), outputs))
          .isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(sass119Args(), tools), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(key,
        sassOutputs("entry_019"))).isFalse();
    for (int number = 1; number <= 40; number++) {
      PathFragment output = PathFragment.create(SASS_PREFIX + "input" + number + ".css");
      PathFragment sourceMap = PathFragment.create(output.getPathString() + ".map");
      assertWithMessage("original entry %s", number)
          .that(DarwinCloneSingleplexWorker.sassPairStartup(key,
              SandboxOutputs.create(ImmutableMap.of(output, output, sourceMap, sourceMap),
                  ImmutableMap.of())))
          .isTrue();
    }
  }

  @Test
  public void sass119PairRequestRequiresExactFlagsAndInputs() {
    PathFragment css = PathFragment.create(SASS_PREFIX + "input19.css");
    PathFragment map = PathFragment.create(css.getPathString() + ".map");
    SandboxOutputs outputs = SandboxOutputs.create(
        ImmutableMap.of(css, css, map, map), ImmutableMap.of());
    List<String> args = List.of("--input=input19.scss", "--output=" + css.getPathString(),
        "--style=compressed", "--source-map=true", "--embed-sources=false",
        "--load-path=./", "--load-path=./includes",
        "--load-path=" + SASS_PREFIX.substring(0, SASS_PREFIX.length() - 1) + "/",
        "--load-path=" + SASS_PREFIX + "includes",
        "--load-path=" + SASS_PREFIX.substring(0, SASS_PREFIX.length() - 1) + "/",
        "--load-path=" + SASS_PREFIX + "includes");
    Set<String> inputs = Set.of("input19.scss", "includes/_palette.scss",
        "manifest_unregistered.json", SASS_PREFIX + "sass_project_owner.requests/bin19.flags");
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(args, inputs, outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(args,
        Set.of("input19.scss", "manifest_unregistered.json",
            SASS_PREFIX + "sass_project_owner.requests/bin19.flags"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=input18.scss", "--output=" + css.getPathString()), inputs, outputs))
        .isFalse();
  }

  @Test
  public void sassPairRequestRequiresExactMappedSourceIncludeAndOutput() {
    SandboxOutputs selector = sassOutputs("selector");
    String css = SASS_PREFIX + "worker/selector.css";
    String flags = SASS_PREFIX + "worker/selector.flags";
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/selector.scss", "--output=" + css),
        Set.of("fixture.json", "inputs/selector.scss", flags), selector)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/selector.scss", "--output=" + css),
        Set.of("fixture.json", "inputs/selector.scss"), selector)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/selector.scss", "--output=" + css, "--style=compressed"),
        Set.of("fixture.json", "inputs/selector.scss", flags), selector)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/selector.scss", "--output=" + css),
        Set.of("fixture.json", "inputs/selector.scss", flags, "other.scss"), selector)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/entry.scss", "--include=inputs/includes/_palette.scss",
            "--output=" + SASS_PREFIX + "worker/import.css"),
        Set.of("fixture.json", "inputs/entry.scss", "inputs/includes/_palette.scss",
            SASS_PREFIX + "worker/import.flags"),
        sassOutputs("import"))).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/entry.scss", "--output=" + SASS_PREFIX + "worker/import.css"),
        Set.of("fixture.json", "inputs/entry.scss", "inputs/includes/_palette.scss",
            SASS_PREFIX + "worker/import.flags"),
        sassOutputs("import"))).isFalse();
  }

  @Test
  public void indexedSassPairAcceptsExactlyFortyFixtureActions() {
    WorkerKey key = sassKey(sassArgs(), sassTools());
    for (int i = 0; i < 40; i++) {
      String kind = String.format(java.util.Locale.ROOT, "entry_%03d", i);
      String css = SASS_PREFIX + "worker/" + kind + ".css";
      String source = "inputs/" + kind + ".scss";
      SandboxOutputs outputs = sassOutputs(kind);
      List<String> args = List.of("--input=" + source,
          "--include=inputs/includes/_palette.scss", "--output=" + css);
      Set<String> inputs = Set.of("fixture.json", source,
          "inputs/includes/_palette.scss", SASS_PREFIX + "worker/" + kind + ".flags");

      assertWithMessage("startup %s", kind)
          .that(DarwinCloneSingleplexWorker.sassPairStartup(key, outputs)).isTrue();
      assertWithMessage("request %s", kind)
          .that(DarwinCloneSingleplexWorker.safeSassPairRequest(args, inputs, outputs)).isTrue();
    }
  }

  @Test
  public void indexedSassPairRejectsOtherNamesAndMismatchedOutputs() {
    WorkerKey key = sassKey(sassArgs(), sassTools());
    for (String kind : List.of("entry_04", "entry_040", "entry_100", "entry_0000",
        "entry_00x", "entry_0_0", "entry_039_extra")) {
      SandboxOutputs outputs = sassOutputs(kind);
      assertWithMessage("startup %s", kind)
          .that(DarwinCloneSingleplexWorker.sassPairStartup(key, outputs)).isFalse();
      assertWithMessage("request %s", kind).that(
          DarwinCloneSingleplexWorker.safeSassPairRequest(
              List.of("--input=inputs/" + kind + ".scss",
                  "--include=inputs/includes/_palette.scss",
                  "--output=" + SASS_PREFIX + "worker/" + kind + ".css"),
              Set.of("fixture.json", "inputs/" + kind + ".scss",
                  "inputs/includes/_palette.scss", SASS_PREFIX + "worker/" + kind + ".flags"),
              outputs)).isFalse();
    }
    PathFragment css = PathFragment.create(SASS_PREFIX + "worker/entry_000.css");
    PathFragment wrongMap = PathFragment.create(SASS_PREFIX + "worker/entry_001.css.map");
    SandboxOutputs mismatched = SandboxOutputs.create(
        ImmutableMap.of(css, css, wrongMap, wrongMap), ImmutableMap.of());
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(key, mismatched)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/entry_000.scss", "--include=inputs/includes/_palette.scss",
            "--output=" + css.getPathString()),
        Set.of("fixture.json", "inputs/entry_000.scss", "inputs/includes/_palette.scss",
            SASS_PREFIX + "worker/entry_000.flags"), mismatched)).isFalse();
    PathFragment execCss = PathFragment.create(SASS_EXEC_PREFIX + "worker/entry_000.css");
    PathFragment execMap = PathFragment.create(execCss.getPathString() + ".map");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(key, SandboxOutputs.create(
        ImmutableMap.of(execCss, execCss, execMap, execMap), ImmutableMap.of()))).isFalse();
  }

  @Test
  public void indexedSassPairRequestRequiresSourceIncludeFlagsAndExactClosure() {
    SandboxOutputs outputs = sassOutputs("entry_019");
    String css = SASS_PREFIX + "worker/entry_019.css";
    String source = "inputs/entry_019.scss";
    String include = "--include=inputs/includes/_palette.scss";
    List<String> args = List.of("--input=" + source, include, "--output=" + css);
    Set<String> inputs = Set.of("fixture.json", source, "inputs/includes/_palette.scss",
        SASS_PREFIX + "worker/entry_019.flags");
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(args, inputs, outputs)).isTrue();
    for (List<String> invalid : List.of(
        List.of("--input=inputs/entry_018.scss", include, "--output=" + css),
        List.of("--input=" + source, "--output=" + css),
        List.of("--input=" + source, "--include=inputs/includes/other.scss",
            "--output=" + css),
        List.of(include, "--input=" + source, "--output=" + css),
        List.of("--input=" + source, include,
            "--output=" + SASS_PREFIX + "worker/entry_018.css"),
        List.of("--input=" + source, include, "--output=" + css, "--style=compressed"))) {
      assertWithMessage("args %s", invalid)
          .that(DarwinCloneSingleplexWorker.safeSassPairRequest(invalid, inputs, outputs))
          .isFalse();
    }
    for (String missing : inputs) {
      java.util.HashSet<String> incomplete = new java.util.HashSet<>(inputs);
      incomplete.remove(missing);
      assertWithMessage("missing %s", missing)
          .that(DarwinCloneSingleplexWorker.safeSassPairRequest(args, incomplete, outputs))
          .isFalse();
    }
    java.util.HashSet<String> extra = new java.util.HashSet<>(inputs);
    extra.add("inputs/undeclared.scss");
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(args, extra, outputs)).isFalse();
  }

  @Test
  public void sassPairResponseRequiresBothFieldsAndCombinedBoundWithoutFallback() {
    WorkResponse valid = WorkResponse.newBuilder().setRequestId(9)
        .setInlineOutput(ByteString.copyFromUtf8("css"))
        .setInlineSourceMap(ByteString.EMPTY).build();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(9, valid)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(8, valid)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().clearInlineSourceMap().build())).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().clearInlineOutput().build())).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().setClonePrivateFallbackReason(
            ClonePrivateFallbackReason.OUTPUT_TOO_LARGE).build())).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().setOutput("unexpected").build())).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().setUnknownFields(
            UnknownFieldSet.newBuilder().addField(8,
                UnknownFieldSet.Field.newBuilder().addVarint(1).build()).build()).build()))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().setInlineSourceMap(ByteString.copyFrom(new byte[1024 * 1024 - 2]))
            .build())).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, WorkResponse.newBuilder().setRequestId(9).setExitCode(1)
            .setOutput("compilation failed").build())).isTrue();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().setExitCode(1).build())).isFalse();
  }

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
  public void oxcFallbackRequiresExactStartupAndOnlyOutputTooLarge() {
    for (String name : List.of("transpiler_bin", "transpiler")) {
      assertThat(DarwinCloneSingleplexWorker.nativeOxcInlineManyStartup(
          ImmutableList.of("tools/" + name, "--persistent_worker"))).isTrue();
    }
    for (ImmutableList<String> startup : List.of(
        ImmutableList.of("tools/esbuild_worker_bin", "--persistent_worker"),
        ImmutableList.of("tools/transpiler_bin", "--persistent_worker", "--extra"),
        ImmutableList.of("/tools/transpiler", "--persistent_worker"),
        ImmutableList.of("tools/transpiler_bin", "--clone-private-inline", "--persistent_worker"))) {
      assertThat(DarwinCloneSingleplexWorker.nativeOxcInlineManyStartup(startup)).isFalse();
    }
    WorkResponse valid = WorkResponse.newBuilder().setRequestId(7).setExitCode(125)
        .setClonePrivateFallbackReason(ClonePrivateFallbackReason.OUTPUT_TOO_LARGE).build();
    assertThat(DarwinCloneSingleplexWorker.validOxcInlineManyFallbackResponse(7, valid)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.validOxcInlineManyFallbackResponse(7,
        valid.toBuilder().setClonePrivateFallbackReason(
            ClonePrivateFallbackReason.UNSUPPORTED_CONFIG).build())).isTrue();
    for (WorkResponse bad : List.of(
        valid.toBuilder().setRequestId(8).build(),
        valid.toBuilder().setExitCode(0).build(),
        valid.toBuilder().clearClonePrivateFallbackReason().build(),
        valid.toBuilder().setClonePrivateFallbackReasonValue(99).build(),
        valid.toBuilder().setWasCancelled(true).build(),
        valid.toBuilder().setInlineOutput(ByteString.EMPTY).build(),
        valid.toBuilder().setInlineSourceMap(ByteString.EMPTY).build(),
        valid.toBuilder().setClonePrivateDirectFileOutputs(true).build(),
        valid.toBuilder().setOutput("diagnostic").build(),
        valid.toBuilder().setClonePrivateInputStatus(ClonePrivateInputStatus.NEED_FULL_STAGE)
            .build(),
        valid.toBuilder().addObservedPrivateReads("src/file.ts").build(),
        valid.toBuilder().setUnknownFields(UnknownFieldSet.newBuilder().addField(101,
            UnknownFieldSet.Field.newBuilder().addVarint(1).build()).build()).build())) {
      assertWithMessage("bad OXC fallback: %s", bad)
          .that(DarwinCloneSingleplexWorker.validOxcInlineManyFallbackResponse(7, bad))
          .isFalse();
    }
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
  public void inlineManyStartupAndRequestRequireDeclaredDirectOutputs() {
    ImmutableList<String> startup =
        ImmutableList.of("bazel-out/darwin_arm64-opt-exec/bin/transpiler", "--persistent_worker");
    assertThat(DarwinCloneSingleplexWorker.nativeInlineManyStartup(startup)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.nativeInlineManyStartup(ImmutableList.of(
        "bazel-out/darwin_arm64-opt-exec/bin/external/aspect_rules_oxc+/oxc/private/transpiler_bin",
        "--persistent_worker"))).isTrue();
    assertThat(DarwinCloneSingleplexWorker.nativeInlineManyStartup(
        ImmutableList.of("/host/transpiler", "--persistent_worker"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.nativeInlineManyStartup(
        ImmutableList.of("bin/transpiler", "--unsafe", "--persistent_worker"))).isFalse();
    PathFragment declaration = PathFragment.create("dist/a.d.ts");
    PathFragment map = PathFragment.create("dist/a.d.ts.map");
    SandboxOutputs outputs = SandboxOutputs.create(
        ImmutableMap.of(declaration, declaration, map, map), ImmutableMap.of());
    List<String> request = List.of(
        "--emit-dts", "--declaration-maps", "--cpus", "4", "src/a.ts", "dist/a.d.ts");
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        request, Set.of("src/a.ts"), outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-dts", "--declaration-maps", "--", "--source.ts", "dist/a.d.ts"),
        Set.of("--source.ts"), outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-dts", "--", "--", "dist/a.d.ts"),
        Set.of("--source.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-dts", "--", "--source.ts", "../escape.d.ts"),
        Set.of("--source.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        request, Set.of("src/b.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-dts", "@../../secret", "src/a.ts", "dist/a.d.ts"),
        Set.of("src/a.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-dts", "src/a.ts", "../outside.d.ts"),
        Set.of("src/a.ts"), outputs)).isFalse();
  }

  @Test
  public void inlineManyRejectsCaseInsensitiveInputOutputAliases() {
    assertThat(DarwinCloneSingleplexWorker.safePrivateOutputPaths(
        Set.of("src/input.ts"), inlineOutputs("SRC/INPUT.ts"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safePrivateOutputPaths(
        Set.of("src/input.ts"), inlineOutputs("dist/first.js", "DIST/FIRST.js"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safePrivateOutputPaths(
        Set.of("src/input.ts"), inlineOutputs("dist/first.js", "DIST/FIRST.js/map"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "src/input.ts", "SRC/INPUT.ts"),
        Set.of("src/input.ts"), inlineOutputs("SRC/INPUT.ts"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "src/input.ts", "SRC/INPUT.ts/generated.js"),
        Set.of("src/input.ts"), inlineOutputs("SRC/INPUT.ts/generated.js"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "src/first.ts", "dist/first.js",
            "src/second.ts", "DIST/FIRST.js"),
        Set.of("src/first.ts", "src/second.ts"),
        inlineOutputs("dist/first.js", "DIST/FIRST.js"))).isFalse();
    String input = StringEncoding.unicodeToInternal("src/caf\u00e9.ts");
    String alias = StringEncoding.unicodeToInternal("SRC/CAFE\u0301.ts");
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", input, alias), Set.of(input), inlineOutputs(alias))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "src/input.ts", "SRC/compiled.js"),
        Set.of("src/input.ts"), inlineOutputs("SRC/compiled.js"))).isTrue();
  }

  @Test
  public void inlineManyBindsEachMapToEmittedOutputAndFlag() {
    List<String> jsRequest = List.of("--emit-js", "--source-maps", "src/a.ts", "dist/a.js");
    Set<String> inputs = Set.of("src/a.ts");
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        jsRequest, inputs, inlineOutputs("dist/a.js", "dist/a.js.map"))).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        jsRequest, inputs, inlineOutputs("dist/a.js", "dist/other.js.map"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        jsRequest, inputs, inlineOutputs("dist/a.js"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "src/a.ts", "dist/a.js"), inputs,
        inlineOutputs("dist/a.js", "dist/a.js.map"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "src/a.ts", "dist/a.js.map"), inputs,
        inlineOutputs("dist/a.js.map"))).isFalse();

    List<String> both = List.of("--emit-js", "--emit-dts", "--source-maps",
        "--declaration-maps", "src/a.ts", "dist/a.js", "dist/a.d.ts");
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        both, inputs, inlineOutputs("dist/a.js", "dist/a.js.map",
            "dist/a.d.ts", "dist/a.d.ts.map"))).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "--emit-dts", "--source-maps", "--declaration-maps",
            "src/a.ts", "dist/a.js", "dist/a.js"), inputs,
        inlineOutputs("dist/a.js", "dist/a.js.map"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "--emit-dts", "--source-maps",
            "src/a.ts", "dist/a.js", "dist/a.d.ts"), inputs,
        inlineOutputs("dist/a.js", "dist/a.js.map", "dist/a.d.ts",
            "dist/a.d.ts.map"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        both, inputs, inlineOutputs("dist/a.js", "dist/a.js.map",
            "dist/a.d.ts", "dist/other.d.ts.map"))).isFalse();
  }

  @Test
  public void nativeEsbuildRequestRequiresExactEntryAndDirectOutputSet() {
    ImmutableList<String> startup = ImmutableList.of(
        "bazel-out/darwin_arm64-opt-exec/bin/tools/esbuild_worker_bin", "--persistent_worker");
    assertThat(DarwinCloneSingleplexWorker.nativeEsbuildStartup(startup)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.nativeEsbuildStartup(
        ImmutableList.of("tools/transpiler_bin", "--persistent_worker"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.nativeEsbuildStartup(
        ImmutableList.of("../esbuild_worker_bin", "--persistent_worker"))).isFalse();

    PathFragment js = PathFragment.create("dist/index.js");
    PathFragment map = PathFragment.create("dist/index.js.map");
    PathFragment metrics = PathFragment.create("dist/metrics.json");
    SandboxOutputs outputs = SandboxOutputs.create(
        ImmutableMap.of(js, js, map, map, metrics, metrics), ImmutableMap.of());
    List<String> request = List.of("--entry=src/index.ts", "--js=dist/index.js",
        "--map=dist/index.js.map", "--metrics=dist/metrics.json");
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        request, Set.of("src/index.ts"), outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        request, Set.of("src/other.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        List.of("--entry=src/index.ts", "--js=dist/index.js", "--map=dist/index.js.map"),
        Set.of("src/index.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        List.of("--entry=../host/index.ts", "--js=dist/index.js",
            "--map=dist/index.js.map", "--metrics=dist/metrics.json"),
        Set.of("../host/index.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        List.of("--entry=src/index.ts", "--js=dist/index.js",
            "--map=dist/other.js.map", "--metrics=dist/metrics.json"),
        Set.of("src/index.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        List.of("--entry=src/index.ts", "--js=dist/index.js",
            "--map=dist/index.js.map", "--metrics=other/metrics.json"),
        Set.of("src/index.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        List.of("--entry=src/index.ts", "--js=dist/index.js",
            "--map=dist/index.js.map", "--metrics=dist/metrics.json", "--other=unsafe"),
        Set.of("src/index.ts"), outputs)).isFalse();
  }

  @Test
  public void nativeEsbuildTreeRequestRequiresOneDeclaredTreeAndInTreeOutputs() {
    PathFragment tree = PathFragment.create("dist/bundle");
    SandboxOutputs outputs = SandboxOutputs.create(
        ImmutableMap.of(), ImmutableMap.of(tree, tree));
    List<String> request = List.of("--tree=dist/bundle", "--entry=src/index.ts",
        "--js=dist/bundle/index.js", "--map=dist/bundle/index.js.map",
        "--metrics=dist/bundle/metrics.json");
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        request, Set.of("src/index.ts"), outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        request.subList(0, 4), Set.of("src/index.ts"), outputs)).isTrue();
    for (List<String> invalid : List.of(
        List.of("--tree=dist/other", "--entry=src/index.ts", "--js=dist/other/index.js",
            "--map=dist/other/index.js.map"),
        List.of("--tree=dist/bundle", "--entry=src/index.ts", "--js=dist/out/index.js",
            "--map=dist/out/index.js.map"),
        List.of("--tree=dist/bundle", "--entry=src/index.ts",
            "--js=dist/bundle/../index.js", "--map=dist/bundle/../index.js.map"),
        List.of("--tree=dist/bundle", "--entry=src/index.ts", "--js=dist/bundle/index.js",
            "--map=dist/bundle/other.js.map"))) {
      assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
          invalid, Set.of("src/index.ts"), outputs)).isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        request, Set.of("src/index.ts", "dist/bundle/source.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        request, Set.of("src/index.ts"), inlineOutputs("dist/bundle/index.js"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        List.of("--tree=dist/bundle", "--entry=src/index.ts", "--js=dist/bundle/index.js",
            "--map=dist/bundle/index.js.map", "--mode=stock"),
        Set.of("src/index.ts"), outputs)).isFalse();
  }

  @Test
  public void nativeEsbuildStockRequestRequiresExactFinalModeAndDirectPair() {
    SandboxOutputs outputs = inlineOutputs("dist/index.js", "dist/index.js.map");
    List<String> stock = List.of("--entry=src/index.ts", "--js=dist/index.js",
        "--map=dist/index.js.map", "--mode=stock");
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        stock, Set.of("src/index.ts"), outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        List.of("--entry=src/index.ts", "--js=dist/index.js", "--map=dist/index.js.map"),
        Set.of("src/index.ts"), outputs)).isTrue();
    for (List<String> invalid : List.of(
        List.of("--entry=src/index.ts", "--js=dist/index.js", "--map=dist/index.js.map",
            "--mode=other"),
        List.of("--entry=src/index.ts", "--mode=stock", "--js=dist/index.js",
            "--map=dist/index.js.map"),
        List.of("--entry=src/index.ts", "--js=dist/index.js", "--map=dist/index.js.map",
            "--mode=stock", "--mode=stock"),
        List.of("--entry=src/index.ts", "--js=dist/index.js", "--map=dist/index.js.map",
            "--mode=stock", "--metrics=dist/metrics.json"))) {
      assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
          invalid, Set.of("src/index.ts"), outputs)).isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        stock, Set.of("src/other.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        stock, Set.of("src/index.ts"), inlineOutputs("dist/index.js"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeEsbuildRequest(
        stock, Set.of("src/index.ts"), inlineOutputs("dist/index.js", "dist/other.js.map")))
        .isFalse();
  }

  @Test
  public void inlineManyRequestAcceptsMixedJsAndTsWithSourceRoot() {
    PathFragment js = PathFragment.create("dist/a.js");
    PathFragment plainJs = PathFragment.create("dist/b.js");
    PathFragment dts = PathFragment.create("dist/a.d.ts");
    PathFragment jsMap = PathFragment.create("dist/a.js.map");
    PathFragment plainJsMap = PathFragment.create("dist/b.js.map");
    PathFragment dtsMap = PathFragment.create("dist/a.d.ts.map");
    SandboxOutputs outputs = SandboxOutputs.create(
        ImmutableMap.<PathFragment, PathFragment>builder()
            .put(js, js).put(plainJs, plainJs).put(dts, dts)
            .put(jsMap, jsMap).put(plainJsMap, plainJsMap).put(dtsMap, dtsMap).buildOrThrow(),
        ImmutableMap.of());
    List<String> request = List.of("--emit-js", "--emit-dts", "--source-maps",
        "--declaration-maps",
        "--source-root", "/src", "--source-root-dir", ".",
        "--helpers-module", "@oxc-project/runtime", "src/a.ts", "dist/a.js", "dist/a.d.ts",
        "src/b.js", "dist/b.js", "");
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        request, Set.of("src/a.ts", "src/b.js"), outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        request, Set.of("src/a.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "--emit-dts", "src/a.ts", "", "dist/a.d.ts"),
        Set.of("src/a.ts"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "--emit-dts", "--source-root-dir", "../outside",
            "src/a.ts", "dist/a.js", "dist/a.d.ts", "src/b.js", "dist/b.js", ""),
        Set.of("src/a.ts", "src/b.js"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "--emit-dts", "src/a.ts", "dist/a.js", "dist/a.d.ts",
            "src/b.js", "dist/b.js", "", "../../host.ts", "dist/a.js", ""),
        Set.of("src/a.ts", "src/b.js"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "--manifest", "src/a.ts", "dist/a.js", "dist/a.d.ts"),
        Set.of("src/a.ts"), outputs)).isFalse();
    PathFragment onlyJs = PathFragment.create("dist/only.js");
    PathFragment onlyJsMap = PathFragment.create("dist/only.js.map");
    SandboxOutputs jsOutputs = SandboxOutputs.create(
        ImmutableMap.of(onlyJs, onlyJs, onlyJsMap, onlyJsMap), ImmutableMap.of());
    assertThat(DarwinCloneSingleplexWorker.safeInlineManyRequest(
        List.of("--emit-js", "--source-maps", "--source-root", "--emit-dts",
            "src/a.ts", "dist/only.js"),
        Set.of("src/a.ts"), jsOutputs)).isTrue();
  }

  @Test
  public void inlineManyGrantRequiresMatchingActionAndOwner() throws Exception {
    PathFragment tool = PathFragment.create("bazel-out/darwin_arm64-opt-exec/bin/transpiler");
    InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    WorkerKey key = new WorkerKey(
        ImmutableList.of(tool.getPathString(), "--persistent_worker"),
        ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"),
        fs.getPath("/execroot"), "OxcTranspile", HashCode.fromInt(1),
        ImmutableSortedMap.of(), true, false, false, false, WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//:transpile"), "cfg",
            new ToolBootstrapSnapshot(
                Map.of(tool, new Tool(Kind.FILE, tool, null, ByteString.copyFrom(new byte[32]))),
                Map.of(tool, 0100755)));
    PathFragment output = PathFragment.create("dist/a.d.ts");
    SandboxOutputs outputs = SandboxOutputs.create(ImmutableMap.of(output, output), ImmutableMap.of());
    Spawn spawn = mock(Spawn.class);
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-inline-multi", "1");
    when(spawn.getExecutionInfo()).thenReturn(markers);
    when(owner.getExecutionInfo()).thenReturn(markers);
    assertThat(WorkerSpawnRunner.checkedInlineManyAction(spawn, key, outputs, true)).isTrue();
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedInlineManyAction(spawn, key, outputs, false));
    when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedInlineManyAction(spawn, key, outputs, true));
    when(owner.getExecutionInfo()).thenReturn(markers);
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedInlineManyAction(spawn, key, outputs, true));
    when(spawn.getExecutionInfo()).thenReturn(markers);
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedInlineManyAction(spawn, key,
            SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of(output, output)), true));
  }

  @Test
  public void esbuildInlineGrantRequiresBoundedDirectOutputs() throws Exception {
    PathFragment tool = PathFragment.create("bazel-out/darwin_arm64-opt-exec/bin/esbuild_worker_bin");
    InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    WorkerKey key = new WorkerKey(
        ImmutableList.of(tool.getPathString(), "--persistent_worker"),
        ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"),
        fs.getPath("/execroot"), "EsbuildBundle", HashCode.fromInt(1),
        ImmutableSortedMap.of(), true, false, false, false, WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//:bundle"), "cfg",
            new ToolBootstrapSnapshot(
                Map.of(tool, new Tool(Kind.FILE, tool, null, ByteString.copyFrom(new byte[32]))),
                Map.of(tool, 0100755)));
    PathFragment js = PathFragment.create("dist/index.js");
    PathFragment map = PathFragment.create("dist/index.js.map");
    SandboxOutputs outputs = SandboxOutputs.create(ImmutableMap.of(js, js, map, map), ImmutableMap.of());
    Spawn spawn = mock(Spawn.class);
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-inline-multi", "1");
    when(spawn.getExecutionInfo()).thenReturn(markers);
    when(owner.getExecutionInfo()).thenReturn(markers);
    assertThat(WorkerSpawnRunner.checkedInlineManyAction(spawn, key, outputs, true)).isTrue();
    assertThrows(IOException.class, () -> WorkerSpawnRunner.checkedInlineManyAction(
        spawn, key, SandboxOutputs.create(ImmutableMap.of(js, js), ImmutableMap.of()), true));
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
  public void swcPairStartupRequiresNativeExecutableAndExactlyDeclaredSiblingOutputs() {
    WorkerKey key = swcPairKey("bin/swcx-worker");
    SandboxOutputs pair = swcOutputs(SWC_JS, SWC_JS + ".map");
    assertThat(DarwinCloneSingleplexWorker.swcPairStartup(key, pair)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.swcPairStartup(
        swcPairKey("bin/node"), pair)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.swcPairStartup(key, OUTPUTS)).isFalse();
    for (SandboxOutputs bad : List.of(
        swcOutputs(SWC_JS, "dist/conversion/other.js.map"),
        swcOutputs("dist/conversion/convert.css", "dist/conversion/convert.css.map"),
        swcOutputs("../dist/conversion/convert.js", "../dist/conversion/convert.js.map"))) {
      assertThat(DarwinCloneSingleplexWorker.swcPairStartup(key, bad)).isFalse();
    }
  }

  private static WorkerKey addonPairKey(ImmutableList<String> args, Map<String, Tool> tools) {
    return sassKey(args, tools);
  }

  private static ImmutableList<String> addonArgs() {
    return ImmutableList.of(ADDON_TOOL_ROOT + "/bin/node", "--preserve-symlinks-main",
        ADDON_TOOL_ROOT + "/worker.js", "--imports", "--cohort=//:worker",
        "--manifest=" + SASS_PREFIX + "manifest.json", "--inline-output",
        "--private-input-root=../../inputs", "--persistent_worker");
  }

  private static Map<String, Tool> addonTools() {
    Map<String, Tool> tools = new HashMap<>();
    for (String name : List.of(ADDON_TOOL_ROOT + "/bin/node", ADDON_TOOL_ROOT + "/worker.js")) {
      PathFragment path = PathFragment.create(name);
      tools.put(name, new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
    }
    return tools;
  }

  @Test
  public void addonPairStartupRequiresExactNodeAdapterAndDirectOutputs() {
    SandboxOutputs pair = swcOutputs(SWC_JS, SWC_JS + ".map");
    assertThat(DarwinCloneSingleplexWorker.swcAddonPairStartup(
        addonPairKey(addonArgs(), addonTools()), pair)).isTrue();
    for (int i = 0; i < addonArgs().size(); i++) {
      ImmutableList.Builder<String> changed = ImmutableList.builder();
      for (int j = 0; j < addonArgs().size(); j++) {
        changed.add(i == j ? "--untrusted" : addonArgs().get(j));
      }
      assertWithMessage("startup arg %s", i).that(DarwinCloneSingleplexWorker.swcAddonPairStartup(
          addonPairKey(changed.build(), addonTools()), pair)).isFalse();
    }
    for (SandboxOutputs bad : List.of(OUTPUTS,
        swcOutputs(SWC_JS, "dist/conversion/other.js.map"),
        swcOutputs("../dist/conversion/convert.js", "../dist/conversion/convert.js.map"))) {
      assertThat(DarwinCloneSingleplexWorker.swcAddonPairStartup(
          addonPairKey(addonArgs(), addonTools()), bad)).isFalse();
    }
    Map<String, Tool> symlink = addonTools();
    PathFragment script = PathFragment.create(ADDON_TOOL_ROOT + "/worker.js");
    symlink.put(script.getPathString(),
        new Tool(Kind.LINK, script, PathFragment.create("bin/node"), null));
    assertThat(DarwinCloneSingleplexWorker.swcAddonPairStartup(
        addonPairKey(addonArgs(), symlink), pair)).isFalse();
    Map<String, Tool> redirected = addonTools();
    redirected.put(script.getPathString(), new Tool(Kind.FILE,
        PathFragment.create("outside/worker.js"), null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.swcAddonPairStartup(
        addonPairKey(addonArgs(), redirected), pair)).isFalse();
    ImmutableList<String> arbitraryScript = ImmutableList.<String>builder()
        .addAll(addonArgs().subList(0, 2)).add(ADDON_TOOL_ROOT + "/arbitrary.js")
        .addAll(addonArgs().subList(3, addonArgs().size())).build();
    Map<String, Tool> arbitraryTools = addonTools();
    PathFragment arbitrary = PathFragment.create(ADDON_TOOL_ROOT + "/arbitrary.js");
    arbitraryTools.put(arbitrary.getPathString(),
        new Tool(Kind.FILE, arbitrary, null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.swcAddonPairStartup(
        addonPairKey(arbitraryScript, arbitraryTools), pair)).isFalse();
  }

  @Test
  public void addonPairRequestRequiresDeclaredSourceDirectOutputAndLogicalMapName() {
    String js = "bazel-out/darwin_arm64-fastbuild/bin/pkg/worker/foo.js";
    String src = "pkg/foo.ts";
    SandboxOutputs outputs = swcOutputs(js, js + ".map");
    Set<String> inputs = Set.of(src, "pkg/import.ts", "pkg/worker/manifest.json");
    List<String> args = List.of("--src=" + src, "--out-file=" + js,
        "--source-maps=true", "--source-file-name=../foo.ts", "--import=pkg/import.ts");
    assertThat(DarwinCloneSingleplexWorker.safeSwcAddonPairRequest(args, inputs, outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeSwcAddonPairRequest(
        args.subList(0, 4), inputs, outputs)).isTrue();
    for (List<String> bad : List.of(
        List.of("--src=pkg/missing.ts", args.get(1), args.get(2), args.get(3)),
        List.of("--src=../pkg/foo.ts", args.get(1), args.get(2), args.get(3)),
        List.of(args.get(0), "--out-file=pkg/other.js", args.get(2), args.get(3)),
        List.of(args.get(0), args.get(1), "--source-maps=false", args.get(3)),
        List.of(args.get(0), args.get(1), args.get(2), "--source-file-name=../../foo.ts"),
        List.of(args.get(0), args.get(1), args.get(2), "--import=pkg/import.ts"),
        List.of(args.get(0), args.get(1), args.get(2), args.get(3), "--import=../outside"),
        List.of(args.get(0), args.get(1), args.get(2), args.get(3), "@flags"),
        List.of(args.get(0), args.get(1), args.get(2), args.get(3),
            "--import=pkg/import.ts", "--import=pkg/import.ts"))) {
      assertWithMessage("request %s", bad)
          .that(DarwinCloneSingleplexWorker.safeSwcAddonPairRequest(bad, inputs, outputs))
          .isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.safeSwcAddonPairRequest(
        args, inputs, swcOutputs(js, "pkg/else.js.map"))).isFalse();
  }

  @Test
  public void swcPairRequestProvesGeneratedConfigAndOutputRelativeSourceFileName() {
    SandboxOutputs pair = swcOutputs(SWC_JS, SWC_JS + ".map");
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        SWC_PAIR_ARGS, SWC_INPUTS, pair)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(
        SWC_PAIR_ARGS, SWC_INPUTS, pair)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        SWC_PAIR_ARGS, Set.of(SWC_SOURCE), pair)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        SWC_PAIR_ARGS, Set.of(SWC_CONFIG), pair)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        SWC_PAIR_ARGS, SWC_INPUTS, swcOutputs(SWC_JS, "dist/other.js.map"))).isFalse();
    for (String replacement : List.of(
        "--source-file-name=" + SWC_SOURCE,
        "--source-file-name=../../../" + SWC_SOURCE,
        "--source-file-name=/tmp/host.ts",
        "--source-file-name=../../src/./conversion/convert.ts",
        "--source-maps=false", "--config-file=/tmp/host.swcrc",
        "--config-file=src/conversion/convert.ts", "--out-file=dist/other.js",
        "src/conversion/other.ts")) {
      List<String> changed = new java.util.ArrayList<>(SWC_PAIR_ARGS);
      int index = replacement.startsWith("--source-file-name=") ? 3
          : replacement.startsWith("--source-maps=") ? 2
          : replacement.startsWith("--config-file=") ? 1
          : replacement.startsWith("--out-file=") ? 4 : 5;
      changed.set(index, replacement);
      assertWithMessage("replacement %s", replacement)
          .that(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(changed, SWC_INPUTS, pair))
          .isFalse();
    }
    for (String duplicate : SWC_PAIR_ARGS.subList(1, SWC_PAIR_ARGS.size())) {
      List<String> changed = new java.util.ArrayList<>(SWC_PAIR_ARGS);
      changed.add(duplicate);
      assertWithMessage("duplicate %s", duplicate)
          .that(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(changed, SWC_INPUTS, pair))
          .isFalse();
    }
    List<String> reordered = new java.util.ArrayList<>(SWC_PAIR_ARGS);
    java.util.Collections.swap(reordered, 2, 3);
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        reordered, SWC_INPUTS, pair)).isFalse();
    List<String> sourceAsConfig = new java.util.ArrayList<>(SWC_PAIR_ARGS);
    sourceAsConfig.set(1, "--config-file=" + SWC_SOURCE);
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        sourceAsConfig, SWC_INPUTS, pair)).isFalse();
  }

  @Test
  public void swcPairRequestMatchesBazelOutputPathRelativeSourceName() {
    String source = "pkgs/time-utils/src/clock/clock.ts";
    String output = "bazel-out/darwin_arm64-fastbuild/bin/pkgs/time-utils/dist/clock/clock.js";
    String config = "bazel-out/darwin_arm64-fastbuild/bin/pkgs/time-utils/time-utils_swcrc.json";
    SandboxOutputs outputs = swcOutputs(output, output + ".map");
    List<String> arguments = List.of("compile", "--config-file=" + config,
        "--source-maps=true", "--source-file-name=../../src/clock/clock.ts",
        "--out-file=" + output, source);
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        arguments, Set.of(source, config), outputs)).isTrue();
    List<String> forged = new java.util.ArrayList<>(arguments);
    forged.set(3, "--source-file-name=../../../src/clock/clock.ts");
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        forged, Set.of(source, config), outputs)).isFalse();
  }

  @Test
  public void swcPairRequestMatchesGeneratedSourceRelativeToSameBazelOutputRoot() {
    String prefix = "bazel-out/darwin_arm64-fastbuild/bin/";
    String source = prefix + "pkg/src/file.ts";
    String output = prefix + "pkg/dist/file.js";
    String config = prefix + "pkg/generated.swcrc";
    SandboxOutputs outputs = swcOutputs(output, output + ".map");
    List<String> arguments = List.of("compile", "--config-file=" + config,
        "--source-maps=true", "--source-file-name=../src/file.ts",
        "--out-file=" + output, source);
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        arguments, Set.of(source, config), outputs)).isTrue();
    List<String> forged = new java.util.ArrayList<>(arguments);
    forged.set(3, "--source-file-name=../../bazel-out/darwin_arm64-fastbuild/bin/pkg/src/file.ts");
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        forged, Set.of(source, config), outputs)).isFalse();
  }

  @Test
  public void swcPairResponseRequiresBothFieldsCombinedLimitAndNoUnexpectedData() {
    WorkResponse valid = WorkResponse.newBuilder().setRequestId(9)
        .setInlineOutput(ByteString.copyFromUtf8("js"))
        .setInlineSourceMap(ByteString.copyFromUtf8("map")).build();
    assertThat(DarwinCloneSingleplexWorker.validSwcPairResponse(9, valid)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.validSwcPairResponse(8, valid)).isFalse();
    for (WorkResponse bad : List.of(
        valid.toBuilder().clearInlineSourceMap().build(),
        valid.toBuilder().clearInlineOutput().build(),
        valid.toBuilder().setInlineSourceMap(ByteString.copyFrom(new byte[1024 * 1024 - 1]))
            .build(),
        valid.toBuilder().setClonePrivateFallbackReason(
            ClonePrivateFallbackReason.OUTPUT_TOO_LARGE).build(),
        valid.toBuilder().setOutput("unexpected").build(),
        valid.toBuilder().setWasCancelled(true).build(),
        valid.toBuilder().setUnknownFields(UnknownFieldSet.newBuilder().addField(8,
            UnknownFieldSet.Field.newBuilder().addVarint(1).build()).build()).build(),
        valid.toBuilder().setExitCode(1).build())) {
      assertThat(DarwinCloneSingleplexWorker.validSwcPairResponse(9, bad)).isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.validSwcPairResponse(9,
        WorkResponse.newBuilder().setRequestId(9).setExitCode(1)
            .setOutput("compilation failed").build())).isTrue();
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
  public void scopedModuleValuesRequireTheirExactOptions() {
    assertThat(DarwinCloneSingleplexWorker.safeRequestArguments(
        List.of("--helpers-module", "@/runtime", "--jsx-import-source", "@scope/jsx",
            "--source-root", "@scope/assets"), INPUTS, OUTPUTS)).isTrue();
    for (List<String> args : List.of(
        List.of("@scope/jsx"), List.of("--input", "@scope/jsx"),
        List.of("--jsx-import-source", "@scope/../host"),
        List.of("--helpers-module", "@/../host"),
        List.of("--source-root", "@scope//host"))) {
      assertThat(DarwinCloneSingleplexWorker.safeRequestArguments(args, INPUTS, OUTPUTS))
          .isFalse();
    }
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
