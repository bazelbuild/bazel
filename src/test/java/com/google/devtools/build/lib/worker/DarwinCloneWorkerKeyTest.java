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

import com.google.common.hash.Hashing;
import com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Tool;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.util.Map;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Fail-closed reservation for a future clone-private singleplex worker. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerKeyTest {
  private final InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);

  @Test
  public void targetBoundKeyDoesNotAliasOtherTargetsOrOrdinaryWorkers() {
    WorkerKey ordinary = WorkerTestUtils.createWorkerKey(fs, false, true, false);
    Label target = Label.parseCanonicalUnchecked("//pkg:first");
    WorkerKey first = ordinary.forClonePrivateTarget(target, "cfg-a");
    WorkerKey same = ordinary.forClonePrivateTarget(target, "cfg-a");
    WorkerKey second =
        ordinary.forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:second"), "cfg-a");
    WorkerKey otherCohort = ordinary.forClonePrivateTarget(target, "cfg-b");

    assertThat(first).isEqualTo(same);
    assertThat(first.hashCode()).isEqualTo(same.hashCode());
    assertThat(first).isNotEqualTo(second);
    assertThat(first).isNotEqualTo(otherCohort);
    assertThat(first).isNotEqualTo(ordinary);
    assertThat(first.isClonePrivate()).isTrue();
    assertThat(ordinary.isClonePrivate()).isFalse();
  }

  @Test
  public void rejectsUnsandboxedMultiplexAndMissingTarget() {
    Label target = Label.parseCanonicalUnchecked("//pkg:first");
    assertThrows(
        IllegalArgumentException.class,
        () ->
            WorkerTestUtils.createWorkerKey(fs, false, false, false)
                .forClonePrivateTarget(target, "cfg-a"));
    WorkerKey multiplex = WorkerTestUtils.createWorkerKey(fs, true, false, false);
    assertThrows(
        IllegalArgumentException.class, () -> multiplex.forClonePrivateTarget(target, "cfg-a"));
    WorkerKey json =
        WorkerTestUtils.createWorkerKey(
            WorkerProtocolFormat.JSON, fs, "dummy", false, true, false);
    assertThrows(
        IllegalArgumentException.class, () -> json.forClonePrivateTarget(target, "cfg-a"));
    WorkerKey sandboxed = WorkerTestUtils.createWorkerKey(fs, false, true, false);
    assertThrows(
        NullPointerException.class, () -> sandboxed.forClonePrivateTarget(null, "cfg-a"));
    assertThrows(
        IllegalArgumentException.class, () -> sandboxed.forClonePrivateTarget(target, ""));
    assertThrows(
        IllegalArgumentException.class, () -> sandboxed.forClonePrivateTarget(target, null));
    assertThrows(
        IllegalStateException.class,
        () ->
            sandboxed
                .forClonePrivateTarget(target, "cfg-a")
                .forClonePrivateTarget(target, "cfg-a"));
  }

  @Test
  public void factoryRefusesToLaunchReservedKey() throws IOException {
    WorkerKey key =
        WorkerTestUtils.createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:first"), "cfg-a");
    WorkerFactory factory = new WorkerFactory(fs.getPath("/workers"), WorkerOptions.DEFAULTS);

    IOException failure = assertThrows(IOException.class, () -> factory.create(key));
    assertThat(failure).hasMessageThat().contains("matching factory-owned tool receipt");
    assertThat(fs.getPath("/workers").exists()).isFalse();
  }

  @Test
  public void detachedManifestPreservesCohortIdentityButRejectsStaleReuse() throws Exception {
    WorkerKey ordinary = WorkerTestUtils.createWorkerKey(fs, false, true, false);
    Label target = Label.parseCanonicalUnchecked("//pkg:first");
    byte[] digest = new byte[32];
    ToolBootstrapSnapshot original = snapshot("bin/node", digest);
    WorkerKey launched = ordinary.forClonePrivateTarget(target, "cfg-a", original);
    digest[0] = 1;
    ToolBootstrapSnapshot changed = snapshot("bin/node", digest);
    WorkerKey current = ordinary.forClonePrivateTarget(target, "cfg-a", changed);

    assertThat(launched).isEqualTo(current);
    assertThat(launched.hashCode()).isEqualTo(current.hashCode());
    assertThat(original.sameManifest(changed)).isFalse();
    assertThat(launched).isNotEqualTo(
        ordinary.forClonePrivateTarget(target, "cfg-a", snapshot("bin/other", digest)));
    Worker worker = mock(Worker.class);
    when(worker.getWorkerKey()).thenReturn(launched);
    WorkerFactory factory = new WorkerFactory(fs.getPath("/workers"), WorkerOptions.DEFAULTS);
    assertThat(factory.validateWorker(current, worker)).isFalse();
    assertThrows(IOException.class, () -> factory.create(current));
    assertThat(fs.getPath("/workers").exists()).isFalse();
  }

  @Test
  public void directoryAliasAcceptsRelativeLinkIntoNonemptyFileSubtree() {
    ToolBootstrapSnapshot snapshot =
        new ToolBootstrapSnapshot(
            Map.of(
                path("tools/alias"), dirLink("bin/alias", "real"),
                path("tools/alias-sibling/other"), fileTool("bin/alias-sibling/other"),
                path("tools/real/bin/node"), fileTool("bin/real/bin/node"),
                path("tools/real/data/config"), fileTool("bin/real/data/config")));

    assertThat(snapshot.tools().get(path("tools/alias")).kind()).isEqualTo(Kind.DIR_LINK);
    assertThat(snapshot.tools()).hasSize(4);
  }

  @Test
  public void directoryAliasRejectsMissingOrEmptyFileSubtree() {
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new ToolBootstrapSnapshot(
                Map.of(
                    path("tools/alias"), dirLink("bin/alias", "missing"),
                    path("tools/other"), fileTool("bin/other"))));
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new ToolBootstrapSnapshot(
                Map.of(
                    path("tools/alias"), dirLink("bin/alias", "empty"),
                    path("tools/empty/marker"),
                    new Tool(
                        Kind.EMPTY,
                        null,
                        null,
                        ByteString.copyFrom(Hashing.sha256().hashBytes(new byte[0]).asBytes())))));
  }

  @Test
  public void directoryAliasRejectsCycles() {
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new ToolBootstrapSnapshot(
                Map.of(
                    path("tools/alias"), dirLink("bin/alias", "alias"),
                    path("tools/other"), fileTool("bin/other"))));
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new ToolBootstrapSnapshot(
                Map.of(
                    path("tools/first"), dirLink("bin/first", "second"),
                    path("tools/second"), dirLink("bin/second", "first"),
                    path("tools/other"), fileTool("bin/other"))));
  }

  @Test
  public void directoryAliasRejectsFileUnderAliasDestination() {
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new ToolBootstrapSnapshot(
                Map.of(
                    path("tools/alias"), dirLink("bin/alias", "real"),
                    path("tools/alias/child"), fileTool("bin/alias/child"),
                    path("tools/real/child"), fileTool("bin/real/child"))));
  }

  @Test
  public void directoryAliasRejectsNonFileInTargetSubtree() {
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new ToolBootstrapSnapshot(
                Map.of(
                    path("tools/alias"), dirLink("bin/alias", "real"),
                    path("tools/real/child"), fileTool("bin/real/child"),
                    path("tools/real/empty"),
                    new Tool(
                        Kind.EMPTY,
                        null,
                        null,
                        ByteString.copyFrom(Hashing.sha256().hashBytes(new byte[0]).asBytes())))));
  }

  @Test
  public void directoryAliasRejectsFileAsTarget() {
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new ToolBootstrapSnapshot(
                Map.of(
                    path("tools/alias"), dirLink("bin/alias", "real"),
                    path("tools/real"), fileTool("bin/real"))));
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new ToolBootstrapSnapshot(
                Map.of(
                    path("tools/alias"), dirLink("bin/alias", "real"),
                    path("tools/real"), fileTool("bin/real"),
                    path("tools/real/child"), fileTool("bin/real/child"))));
  }

  @Test
  public void directoryAliasRejectsLinkOutsideToolsRoot() {
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new ToolBootstrapSnapshot(
                Map.of(
                    path("tools/alias"), dirLink("bin/alias", "../../outside"),
                    path("tools/real/child"), fileTool("bin/real/child"))));
  }

  @Test
  public void directoryAliasLinkChangeInvalidatesManifestAndKey() {
    Map<PathFragment, Tool> files =
        Map.of(
            path("tools/first/child"), fileTool("bin/first/child"),
            path("tools/second/child"), fileTool("bin/second/child"));
    ToolBootstrapSnapshot original =
        new ToolBootstrapSnapshot(
            Map.of(
                path("tools/alias"), dirLink("bin/alias", "first"),
                path("tools/first/child"), files.get(path("tools/first/child")),
                path("tools/second/child"), files.get(path("tools/second/child"))));
    ToolBootstrapSnapshot changed =
        new ToolBootstrapSnapshot(
            Map.of(
                path("tools/alias"), dirLink("bin/alias", "second"),
                path("tools/first/child"), files.get(path("tools/first/child")),
                path("tools/second/child"), files.get(path("tools/second/child"))));
    WorkerKey ordinary = WorkerTestUtils.createWorkerKey(fs, false, true, false);
    Label target = Label.parseCanonicalUnchecked("//pkg:first");

    assertThat(original.sameManifest(changed)).isFalse();
    assertThat(original.sameSourceLocations(changed)).isFalse();
    assertThat(ordinary.forClonePrivateTarget(target, "cfg-a", original))
        .isNotEqualTo(ordinary.forClonePrivateTarget(target, "cfg-a", changed));
  }

  @Test
  public void modeOnlyChangeInvalidatesWorkerManifest() {
    PathFragment name = path("tools/node");
    Map<PathFragment, Tool> files = Map.of(name, fileTool("bin/node"));
    ToolBootstrapSnapshot nonExecutable =
        new ToolBootstrapSnapshot(files, Map.of(name, 0100644));
    ToolBootstrapSnapshot executable =
        new ToolBootstrapSnapshot(files, Map.of(name, 0100755));
    WorkerKey ordinary = WorkerTestUtils.createWorkerKey(fs, false, true, false);
    Label target = Label.parseCanonicalUnchecked("//pkg:first");
    WorkerKey launched = ordinary.forClonePrivateTarget(target, "cfg-a", nonExecutable);
    WorkerKey current = ordinary.forClonePrivateTarget(target, "cfg-a", executable);

    assertThat(launched).isEqualTo(current);
    assertThat(nonExecutable.sameManifest(executable)).isFalse();
    Worker worker = mock(Worker.class);
    when(worker.getWorkerKey()).thenReturn(launched);
    assertThat(new WorkerFactory(fs.getPath("/workers"), WorkerOptions.DEFAULTS)
        .validateWorker(current, worker)).isFalse();
  }

  private static PathFragment path(String value) {
    return PathFragment.create(value);
  }

  private static Tool fileTool(String source) {
    return new Tool(Kind.FILE, path(source), null, ByteString.copyFrom(new byte[32]));
  }

  private static Tool dirLink(String source, String link) {
    return new Tool(
        Kind.DIR_LINK,
        path(source),
        path(link),
        ByteString.copyFrom(Hashing.sha256().hashString(link, UTF_8).asBytes()));
  }

  private static ToolBootstrapSnapshot snapshot(String source, byte[] digest) {
    return new ToolBootstrapSnapshot(Map.of(
        PathFragment.create("tools/node"),
        new Tool(Kind.FILE, PathFragment.create(source), null, ByteString.copyFrom(digest))));
  }
}
