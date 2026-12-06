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
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.hash.HashCode;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerTools;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerTools.WarmToolProof;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Tool;
import com.google.devtools.common.options.Options;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class ClonePrivateToolProofStoreTest {
  private static final PathFragment NAME = PathFragment.create("mapped/tool");
  private static final Label TARGET = Label.parseCanonicalUnchecked("//pkg:target");
  private static final boolean WINDOWS = java.io.File.separatorChar == '\\';

  private Path execRoot;
  private ClonePrivateToolProofStore store;
  private WarmToolProof proof;

  @Before
  public void setUp() throws Exception {
    FileSystem fs =
        WINDOWS
            ? new JavaIoFileSystem(DigestHashFunction.SHA256)
            : new UnixFileSystem(DigestHashFunction.SHA256, "");
    execRoot =
        fs.getPath(
                Files.createTempDirectory(
                        java.nio.file.Path.of(TestUtils.tmpDir()), "clone-proof-store-")
                    .toString())
            .resolveSymbolicLinks();
    store = new ClonePrivateToolProofStore(execRoot);
    proof = capture("original");
  }

  private WarmToolProof capture(String contents) throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/tool");
    Path source = execRoot.getRelative("bin/tool");
    source.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContent(source, contents.getBytes(UTF_8));
    if (WINDOWS) {
      // Cold capture requires Unix inode and mode attributes; exercise the store with a detached
      // manifest on Windows while keeping real cold capture on Unix.
      WarmToolProof stub = mock(WarmToolProof.class);
      when(stub.matchesExecRoot(execRoot)).thenReturn(true);
      when(stub.snapshot())
          .thenReturn(
              new ToolBootstrapSnapshot(
                  Map.of(
                      NAME,
                      new Tool(
                          Kind.FILE, tool.getExecPath(), null, ByteString.copyFrom(source.getDigest())))));
      when(stub.selectionKey()).thenReturn("tool-" + contents);
      return stub;
    }
    InputMetadataProvider metadata = mock(InputMetadataProvider.class);
    when(metadata.getInputMetadata(tool))
        .thenReturn(
            FileArtifactValue.createForNormalFile(source.getDigest(), null, source.getFileSize()));
    TreeMap<PathFragment, ActionInput> mapping = new TreeMap<>();
    mapping.put(NAME, tool);
    return DarwinCloneWorkerTools.captureColdVerified(
        new SpawnBuilder("tool").withTool(tool).build(),
        mapping,
        new SandboxInputs(ImmutableMap.of(NAME, source), ImmutableMap.of(), ImmutableMap.of()),
        metadata,
        execRoot);
  }

  private WorkerKey key(Label target, String cohort, ToolBootstrapSnapshot snapshot, Path root) {
    WorkerKey ordinary =
        new WorkerKey(
            ImmutableList.of("tool"),
            ImmutableMap.of(),
            root,
            "Tool",
            HashCode.fromInt(0),
            new TreeMap<>(),
            /* sandboxed= */ true,
            /* useInMemoryTracking= */ false,
            /* multiplex= */ false,
            /* cancellable= */ false,
            WorkerProtocolFormat.PROTO);
    return ordinary.forClonePrivateTarget(target, cohort, snapshot);
  }

  private WorkerKey key(Label target, String cohort) {
    return key(target, cohort, proof.snapshot(), execRoot);
  }

  @Test
  public void resolvesOnlyRegisteredTargetCohortAndExactSnapshot() {
    WorkerKey current = key(TARGET, "cfg");
    store.register(TARGET, "cfg", proof);

    ClonePrivateToolProofStore.Receipt receipt = store.resolve(current);
    assertThat(receipt.proof()).isSameInstanceAs(proof);
    assertThat(receipt.selectionKey()).isEqualTo(proof.selectionKey());
    assertThat(store.resolve(key(TARGET, "other"))).isNull();
    assertThat(store.resolve(key(Label.parseCanonicalUnchecked("//pkg:other"), "cfg")))
        .isNull();
    assertThat(store.resolve(key(TARGET, "cfg", null, execRoot))).isNull();
    assertThat(
            store.resolve(
                new WorkerKey(
                    ImmutableList.of("tool"),
                    ImmutableMap.of(),
                    execRoot,
                    "Tool",
                    HashCode.fromInt(0),
                    new TreeMap<>(),
                    true,
                    false,
                    false,
                    false,
                    WorkerProtocolFormat.PROTO)))
        .isNull();
    assertThat(store.resolve(null)).isNull();

    Tool original = proof.snapshot().tools().get(NAME);
    byte[] digest = original.digest().toByteArray();
    digest[0] ^= 1;
    ToolBootstrapSnapshot forged =
        new ToolBootstrapSnapshot(
            Map.of(
                NAME,
                new Tool(original.kind(), original.source(), null, ByteString.copyFrom(digest))),
            proof.snapshot().fileModes());
    assertThat(current).isEqualTo(key(TARGET, "cfg", forged, execRoot));
    assertThat(store.resolve(key(TARGET, "cfg", forged, execRoot))).isNull();
    assertThat(store.resolve(key(TARGET, "cfg", proof.snapshot(), execRoot.getChild("other"))))
        .isNull();
  }

  @Test
  public void replacementInvalidatesOldManifestAndClearRemovesProof() throws Exception {
    WorkerKey old = key(TARGET, "cfg");
    store.register(TARGET, "cfg", proof);
    WarmToolProof updated = capture("changed");
    WorkerKey current = key(TARGET, "cfg", updated.snapshot(), execRoot);
    store.register(TARGET, "cfg", updated);

    assertThat(store.resolve(old)).isNull();
    assertThat(store.resolve(current).proof()).isSameInstanceAs(updated);
    assertThat(store.resolve(current).selectionKey()).isEqualTo(updated.selectionKey());
    store.clear();
    assertThat(store.resolve(current)).isNull();
  }

  @Test
  public void rejectsInvalidRegistrations() {
    assertThrows(NullPointerException.class, () -> store.register(null, "cfg", proof));
    assertThrows(IllegalArgumentException.class, () -> store.register(TARGET, "", proof));
    assertThrows(IllegalArgumentException.class, () -> store.register(TARGET, null, proof));
    assertThrows(NullPointerException.class, () -> store.register(TARGET, "cfg", null));
    assertThrows(
        IllegalArgumentException.class,
        () -> new ClonePrivateToolProofStore(execRoot.getChild("other"))
            .register(TARGET, "cfg", proof));
  }

  @Test
  public void factoryRejectsWithoutReceiptOrProcessWrapper()
      throws IOException {
    Path base = execRoot.getChild("workers");
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    WorkerKey reserved = key(TARGET, "cfg");
    WorkerFactory unregistered = new WorkerFactory(base, options);
    assertThat(assertThrows(IOException.class, () -> unregistered.create(reserved)))
        .hasMessageThat()
        .contains("matching factory-owned tool receipt");

    store.register(TARGET, "cfg", proof);
    WorkerFactory registered = new WorkerFactory(base, options, null, null, null, store);
    assertThat(assertThrows(IOException.class, () -> registered.create(reserved)))
        .hasMessageThat()
        .contains("requires an installed process wrapper");
    assertThat(base.exists()).isFalse();
  }

  @Test
  public void factoryRefreshRejectsOldMarkedWorkersWithoutInvalidatingOrdinaryWorkers()
      throws Exception {
    Path base = execRoot.getChild("workers");
    Path wrapper = execRoot.getChild("process-wrapper");
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    WorkerFactory factory = new WorkerFactory(base, options, null, null, null, store, wrapper);
    WorkerKey marked = key(TARGET, "cfg");
    store.register(TARGET, "cfg", proof);
    Worker oldMarked = factory.create(marked);
    WorkerKey ordinary =
        new WorkerKey(
            ImmutableList.of("tool"), ImmutableMap.of(), execRoot, "Tool", HashCode.fromInt(0),
            new TreeMap<>(), true, false, false, false, WorkerProtocolFormat.PROTO);
    Worker unmarked = factory.create(ordinary);
    assertThat(factory.validateWorker(marked, oldMarked)).isTrue();
    assertThat(factory.validateWorker(ordinary, unmarked)).isTrue();

    factory.updatePrivateConfiguration(new WorkerFactory(base, options));
    assertThat(factory.validateWorker(marked, oldMarked)).isFalse();
    assertThat(factory.validateWorker(ordinary, unmarked)).isTrue();
    assertThat(assertThrows(IOException.class, () -> factory.create(marked)))
        .hasMessageThat().contains("matching factory-owned tool receipt");

    ClonePrivateToolProofStore nextStore = new ClonePrivateToolProofStore(execRoot);
    nextStore.register(TARGET, "cfg", proof);
    factory.updatePrivateConfiguration(
        new WorkerFactory(base, options, null, null, null, nextStore, wrapper));
    assertThat(factory.validateWorker(marked, oldMarked)).isFalse();
    assertThat(factory.validateWorker(ordinary, unmarked)).isTrue();
    Worker newMarked = factory.create(marked);
    assertThat(factory.validateWorker(marked, newMarked)).isTrue();
  }

  @Test
  public void evictsLeastRecentlyUsedAtSixteen() {
    for (int i = 0; i < 16; i++) {
      store.register(TARGET, "cfg-" + i, proof);
    }
    assertThat(store.resolve(key(TARGET, "cfg-0"))).isNotNull();
    store.register(TARGET, "cfg-16", proof);

    assertThat(store.resolve(key(TARGET, "cfg-1"))).isNull();
    assertThat(store.resolve(key(TARGET, "cfg-0"))).isNotNull();
    for (int i = 2; i <= 16; i++) {
      assertThat(store.resolve(key(TARGET, "cfg-" + i))).isNotNull();
    }
  }

  @Test
  public void evictionWhileWorkerCreationIsInFlightKeepsRegisteringThreadsReceipt()
      throws Exception {
    WorkerKey inFlight = key(TARGET, "cfg-0");
    store.register(TARGET, "cfg-0", proof);
    Tool original = proof.snapshot().tools().get(NAME);
    byte[] digest = original.digest().toByteArray();
    digest[0] ^= 1;
    ToolBootstrapSnapshot forged =
        new ToolBootstrapSnapshot(
            Map.of(
                NAME,
                new Tool(original.kind(), original.source(), null, ByteString.copyFrom(digest))),
            proof.snapshot().fileModes());
    Path base = execRoot.getChild("workers");
    WorkerFactory factory =
        new WorkerFactory(base, Options.getDefaults(WorkerOptions.class), null, null, null, store);
    ExecutorService otherThread = Executors.newSingleThreadExecutor();
    try {
      otherThread
          .submit(
              () -> {
                for (int i = 1; i <= 16; i++) {
                  store.register(TARGET, "cfg-" + i, proof);
                }
                assertThat(store.resolve(key(TARGET, "cfg-0", forged, execRoot))).isNull();
                assertThat(assertThrows(IOException.class, () -> factory.create(inFlight)))
                    .hasMessageThat()
                    .contains("requires an installed process wrapper");
              })
          .get();

      assertThat(store.resolve(inFlight)).isNull();
      assertThat(base.exists()).isFalse();
    } finally {
      otherThread.shutdownNow();
    }
  }

  @Test
  public void replacementWhileWorkerCreationIsInFlightKeepsOriginalProof() throws Exception {
    WorkerKey inFlight = key(TARGET, "cfg");
    store.register(TARGET, "cfg", proof);
    WarmToolProof updated = capture("updated");
    WorkerKey current = key(TARGET, "cfg", updated.snapshot(), execRoot);
    ExecutorService otherThread = Executors.newSingleThreadExecutor();
    try {
      ClonePrivateToolProofStore.Receipt receipt =
          otherThread
              .submit(
                  () -> {
                    store.register(TARGET, "cfg", updated);
                    return store.resolve(inFlight);
                  })
              .get();

      assertThat(receipt.proof()).isSameInstanceAs(proof);
      assertThat(receipt.selectionKey()).isEqualTo(proof.selectionKey());
      assertThat(store.resolve(inFlight)).isNull();
      assertThat(store.resolve(current).proof()).isSameInstanceAs(updated);
    } finally {
      otherThread.shutdownNow();
    }
  }

  @Test
  public void clearFromAnotherThreadInvalidatesPendingReceipt() throws Exception {
    WorkerKey inFlight = key(TARGET, "cfg");
    store.register(TARGET, "cfg", proof);
    ExecutorService otherThread = Executors.newSingleThreadExecutor();
    try {
      otherThread.submit(store::clear).get();
      assertThat(store.resolve(inFlight)).isNull();
    } finally {
      otherThread.shutdownNow();
    }
  }

  @Test
  public void closingRegistrationClearsPendingEvenWhenWorkerWasReused() {
    ClonePrivateToolProofStore.Registration first = store.register(TARGET, "cfg", proof);
    assertThat(store.pendingCountForTesting()).isEqualTo(1);
    first.close();
    assertThat(store.pendingCountForTesting()).isEqualTo(0);
    // The bounded cache remains available for a later worker creation.
    assertThat(store.resolve(key(TARGET, "cfg"))).isNotNull();
  }

  @Test
  public void oldRegistrationCannotClearNewOneOnSameThread() {
    ClonePrivateToolProofStore.Registration old = store.register(TARGET, "cfg", proof);
    ClonePrivateToolProofStore.Registration current = store.register(TARGET, "cfg", proof);
    old.close();
    assertThat(store.pendingCountForTesting()).isEqualTo(1);
    current.close();
    assertThat(store.pendingCountForTesting()).isEqualTo(0);
  }

  @Test
  public void pendingHandoffsAreBoundedAndOverflowFailsClosed() throws Exception {
    ExecutorService threads = Executors.newFixedThreadPool(17);
    CountDownLatch registered = new CountDownLatch(17);
    CountDownLatch release = new CountDownLatch(1);
    try {
      List<Future<?>> tasks = new ArrayList<>();
      for (int i = 0; i < 17; i++) {
        String cohort = "cfg-" + i;
        tasks.add(
            threads.submit(
                () -> {
                  try (ClonePrivateToolProofStore.Registration registration =
                      store.register(TARGET, cohort, proof)) {
                    registered.countDown();
                    release.await();
                  }
                  return null;
                }));
      }
      assertThat(registered.await(30, TimeUnit.SECONDS)).isTrue();
      assertThat(store.pendingCountForTesting()).isEqualTo(16);
      assertThat(store.resolve(key(TARGET, "cfg-0"))).isNull();
      release.countDown();
      for (Future<?> task : tasks) {
        task.get();
      }
      assertThat(store.pendingCountForTesting()).isEqualTo(0);
    } finally {
      release.countDown();
      threads.shutdownNow();
    }
  }

  @Test
  public void concurrentRegistrationResolutionAndClearStayBounded() throws Exception {
    ExecutorService threads = Executors.newFixedThreadPool(4);
    CountDownLatch start = new CountDownLatch(1);
    try {
      List<Future<?>> tasks = new ArrayList<>();
      for (int thread = 0; thread < 4; thread++) {
        int worker = thread;
        tasks.add(
            threads.submit(
                () -> {
                  start.await();
                  for (int i = 0; i < 32; i++) {
                    String cohort = "cfg-" + (worker * 32 + i);
                    store.register(TARGET, cohort, proof);
                    ClonePrivateToolProofStore.Receipt receipt = store.resolve(key(TARGET, cohort));
                    if (receipt != null) {
                      assertThat(receipt.proof()).isSameInstanceAs(proof);
                      assertThat(receipt.selectionKey()).isEqualTo(proof.selectionKey());
                    }
                    if (i % 13 == 0) {
                      store.clear();
                    }
                  }
                  return null;
                }));
      }
      start.countDown();
      for (Future<?> task : tasks) {
        task.get();
      }
      int retained = 0;
      for (int i = 0; i < 128; i++) {
        if (store.resolve(key(TARGET, "cfg-" + i)) != null) {
          retained++;
        }
      }
      assertThat(retained).isAtMost(16);
    } finally {
      threads.shutdownNow();
    }
  }
}
