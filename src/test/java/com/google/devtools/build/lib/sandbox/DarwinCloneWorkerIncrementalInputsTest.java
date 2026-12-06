// Copyright 2026 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.sandbox;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerInputs.WorkspaceSource;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerIncrementalInputs.Manifest;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerIncrementalInputs.PreparedStage;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Focused APFS staging checks; no persistent worker is started. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerIncrementalInputsTest {
  private Path base;
  private Path worker;
  private Path host;

  @Before
  public void setUp() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    Path root = new UnixFileSystem(DigestHashFunction.SHA256, "")
        .getPath(Files.createTempDirectory(tmp, "incremental-worker-").toString())
        .resolveSymbolicLinks();
    base = root.getChild("base");
    base.createDirectory();
    worker = base.getChild("worker");
    worker.createDirectory();
    worker.getChild("inputs").createDirectory();
    host = root.getChild("host");
    host.createDirectory();
  }

  private static SandboxInputs files(Map<PathFragment, Path> paths) {
    return new SandboxInputs(paths, ImmutableMap.of(), ImmutableMap.of());
  }

  private static SandboxInputs links(
      Map<PathFragment, Path> paths, Map<PathFragment, PathFragment> links) {
    return new SandboxInputs(paths, ImmutableMap.of(), links);
  }

  private static void write(Path path, String value) throws IOException {
    path.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContent(path, value.getBytes(UTF_8));
  }

  private static String read(Path path) throws IOException {
    return new String(path.getInputStream().readAllBytes(), UTF_8);
  }

  private PreparedStage full(SandboxInputs inputs) throws Exception {
    PreparedStage stage = DarwinCloneWorkerIncrementalInputs.stageFullWithManifest(
        true, base, worker, host, inputs);
    DarwinCloneWorkerInputSwap.publish(base, worker, stage.stagedInputs());
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage.stagedInputs());
    return stage;
  }

  private PreparedStage next(PreparedStage previous, SandboxInputs inputs) throws Exception {
    return DarwinCloneWorkerIncrementalInputs.stageIncrementally(
        true, base, worker, host, previous.manifest(), inputs);
  }

  private static byte[] sha256(String value) throws Exception {
    return MessageDigest.getInstance("SHA-256").digest(value.getBytes(UTF_8));
  }

  private static byte[] snapshotBytes(String... names) {
    int size = Integer.BYTES;
    for (String name : names) {
      size += 2 * Integer.BYTES + name.getBytes(StandardCharsets.ISO_8859_1).length
          + 7 * Long.BYTES;
    }
    ByteBuffer buffer = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);
    buffer.putInt(names.length);
    for (String name : names) {
      byte[] raw = name.getBytes(StandardCharsets.ISO_8859_1);
      buffer.putInt(raw.length).put(raw);
      for (int i = 0; i < 7; i++) {
        buffer.putLong(i + 1);
      }
      buffer.putInt(-1);
    }
    return buffer.array();
  }

  private PreparedStage trustedFull(SandboxInputs inputs, Map<PathFragment, byte[]> digests)
      throws Exception {
    PreparedStage stage = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, digests);
    DarwinCloneWorkerInputSwap.publish(base, worker, stage.stagedInputs());
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage.stagedInputs());
    return stage;
  }

  private PreparedStage trustedNext(
      PreparedStage previous, SandboxInputs inputs, Map<PathFragment, byte[]> digests)
      throws Exception {
    return DarwinCloneWorkerIncrementalInputs.stageIncrementallyWithTrustedDigests(
        true, base, worker, host, previous.manifest(), inputs, digests);
  }

  private DarwinCloneWorkerIncrementalInputs.Manifest updateLinks(
      DarwinCloneWorkerIncrementalInputs.Manifest previous, SandboxInputs inputs,
      Map<PathFragment, byte[]> digests) throws Exception {
    return DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigestsAndLinks(
        true, base, worker, host, previous, inputs, digests, ImmutableMap.of());
  }

  private record StableLinks(
      PreparedStage stage, SandboxInputs inputs, Map<PathFragment, byte[]> digests) {}

  private StableLinks stableLinks() throws Exception {
    Path source = host.getChild("source");
    write(source, "original");
    PathFragment file = PathFragment.create("pkg/file");
    SandboxInputs inputs = links(ImmutableMap.of(file, source), ImmutableMap.of(
        PathFragment.create("aliases/entry"), PathFragment.create("../pkg/file")));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(file, sha256("original"));
    return new StableLinks(trustedFull(inputs, digests), inputs, digests);
  }

  private void rejectStableLinksTamper(StableLinks fixture) throws Exception {
    assertThrows(IOException.class,
        () -> updateLinks(fixture.stage().manifest(), fixture.inputs(), fixture.digests()));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void stoppedSameLinksRejectsExtraLeaf() throws Exception {
    StableLinks fixture = stableLinks();
    write(worker.getRelative("inputs/pkg/extra"), "extra");
    rejectStableLinksTamper(fixture);
  }

  @Test
  public void stoppedSameLinksRejectsReplacedFileInode() throws Exception {
    StableLinks fixture = stableLinks();
    Path privateFile = worker.getRelative("inputs/pkg/file");
    privateFile.delete();
    write(privateFile, "original");
    rejectStableLinksTamper(fixture);
  }

  @Test
  public void stoppedSameLinksRejectsInPlaceFileEdit() throws Exception {
    StableLinks fixture = stableLinks();
    write(worker.getRelative("inputs/pkg/file"), "tampered");
    rejectStableLinksTamper(fixture);
  }

  @Test
  public void stoppedSameLinksRejectsRetargetedLink() throws Exception {
    StableLinks fixture = stableLinks();
    Path link = worker.getRelative("inputs/aliases/entry");
    link.delete();
    link.createSymbolicLink(PathFragment.create("../pkg/nope"));
    rejectStableLinksTamper(fixture);
  }

  @Test
  public void stoppedSameLinksRejectsDirectoryStampDrift() throws Exception {
    StableLinks fixture = stableLinks();
    java.nio.file.Path directory = worker.getRelative("inputs/pkg").getPathFile().toPath();
    Files.setLastModifiedTime(directory, java.nio.file.attribute.FileTime.fromMillis(1));
    rejectStableLinksTamper(fixture);
  }

  @Test
  public void nativeTreeScanIncludesUnicodeAndDoesNotDescendThroughLinks() throws Exception {
    Path inputs = worker.getChild("inputs");
    java.nio.file.Path unicodeDirectory = inputs.getPathFile().toPath().resolve("caf\u00e9");
    Files.createDirectory(unicodeDirectory);
    Files.writeString(unicodeDirectory.resolve("item.txt"), "declared");
    write(host.getChild("secret"), "outside");
    inputs.getChild("alias").createSymbolicLink(host.asFragment());

    var snapshot = DarwinCloneWorkerTreeScan.scan(inputs);
    String rawName = new String("caf\u00e9".getBytes(UTF_8), java.nio.charset.StandardCharsets.ISO_8859_1);
    assertThat(snapshot.keySet()).containsExactly("", rawName, rawName + "/item.txt", "alias");
    assertThat(snapshot.containsKey("alias/secret")).isFalse();
    assertThat(snapshot.get("alias").linkText()).isEqualTo(host.getPathString());
    assertThat(snapshot.get(rawName + "/item.txt").linkText()).isNull();
    Path substitutedRoot = base.getChild("substituted-root");
    substitutedRoot.createSymbolicLink(inputs.asFragment());
    assertThrows(IOException.class, () -> DarwinCloneWorkerTreeScan.scan(substitutedRoot));
    Path substitutedParent = base.getChild("substituted-worker");
    substitutedParent.createSymbolicLink(worker.asFragment());
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTreeScan.scan(substitutedParent.getChild("inputs")));
  }

  @Test
  public void nativeTreeVisitorIncludesUnexpectedLeavesWithoutFollowingLinks() throws Exception {
    Path inputs = worker.getChild("inputs");
    write(inputs.getRelative("pkg/expected"), "expected");
    write(inputs.getRelative("pkg/unexpected"), "unexpected");
    write(host.getChild("secret"), "outside");
    inputs.getRelative("pkg/alias").createSymbolicLink(host.asFragment());

    Map<String, DarwinCloneWorkerTreeScan.Metadata> seen = new HashMap<>();
    DarwinCloneWorkerTreeScan.visit(
        inputs, (relative, metadata) -> seen.putIfAbsent(relative, metadata) == null);
    assertThat(seen.keySet()).containsExactly(
        "", "pkg", "pkg/expected", "pkg/unexpected", "pkg/alias");
    assertThat(seen).doesNotContainKey("pkg/alias/secret");
    assertThat(seen).isEqualTo(DarwinCloneWorkerTreeScan.scan(inputs));
  }

  @Test
  public void nativeTreeDecoderRejectsDuplicateMissingAndMalformedRecords() throws Exception {
    Map<String, DarwinCloneWorkerTreeScan.Metadata> seen = new HashMap<>();
    DarwinCloneWorkerTreeScan.RecordVisitor visitor =
        (relative, metadata) -> seen.putIfAbsent(relative, metadata) == null;
    DarwinCloneWorkerTreeScan.decode(snapshotBytes("", "pkg/file"), visitor);
    assertThat(seen.keySet()).containsExactly("", "pkg/file");

    seen.clear();
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTreeScan.decode(snapshotBytes("", "pkg", "pkg"), visitor));
    seen.clear();
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTreeScan.decode(snapshotBytes("pkg/file"), visitor));
    seen.clear();
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTreeScan.decode(snapshotBytes("", "pkg/../file"), visitor));
    seen.clear();
    byte[] complete = snapshotBytes("", "pkg/file");
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTreeScan.decode(
            Arrays.copyOf(complete, complete.length - 1), visitor));
    seen.clear();
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTreeScan.decode(
            Arrays.copyOf(complete, complete.length + 1), visitor));
    seen.clear();
    byte[] excessiveCount = snapshotBytes("");
    ByteBuffer.wrap(excessiveCount).order(ByteOrder.LITTLE_ENDIAN).putInt(2 * 131_072 + 2);
    assertThrows(IOException.class, () -> DarwinCloneWorkerTreeScan.decode(excessiveCount, visitor));
    seen.clear();
    byte[] negativeLength = snapshotBytes("");
    ByteBuffer.wrap(negativeLength).order(ByteOrder.LITTLE_ENDIAN).putInt(Integer.BYTES, -1);
    assertThrows(IOException.class, () -> DarwinCloneWorkerTreeScan.decode(negativeLength, visitor));
    seen.clear();
    byte[] invalidLinkLength = snapshotBytes("");
    ByteBuffer.wrap(invalidLinkLength).order(ByteOrder.LITTLE_ENDIAN)
        .putInt(invalidLinkLength.length - Integer.BYTES, 0);
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTreeScan.decode(invalidLinkLength, visitor));
  }

  @Test
  public void stoppedTreeBudgetRejectsOversizedEntryAndByteEstimates() throws Exception {
    // 90,000 leaves with two distinct parent directories each exceed the native entry limit.
    DarwinCloneWorkerIncrementalInputs.checkTreeScanBudget(262_145, 4L + 262_145L * 60);
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerIncrementalInputs.checkTreeScanBudget(
            270_001, 4L + 270_001L * 60));
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerIncrementalInputs.checkTreeScanBudget(
            10, DarwinCloneWorkerTreeScan.MAX_BYTES + 1L));
  }

  @Test
  public void mappedTopologyRejectsTooManyDistinctParentDirectories() throws Exception {
    Set<PathFragment> files = new HashSet<>();
    for (int i = 0; i < 90_000; i++) {
      files.add(PathFragment.create("a" + i + "/b" + i + "/file"));
    }
    IOException failure = assertThrows(IOException.class,
        () -> DarwinCloneWorkerIncrementalInputs.checkLinkTopology(files, Map.of()));
    assertThat(failure).hasMessageThat().contains("exceeds stopped scan budget");
  }

  @Test
  public void mappedTopologyAccountsForLinkTargetBytes() throws Exception {
    String suffix = ("a".repeat(180) + "/").repeat(18) + "file";
    PathFragment file = PathFragment.create("pkg/" + suffix);
    PathFragment target = PathFragment.create("../pkg/" + suffix);
    Map<PathFragment, PathFragment> links = new HashMap<>();
    for (int i = 0; i < 23_000; i++) {
      links.put(PathFragment.create("node_modules/alias" + i), target);
    }
    IOException failure = assertThrows(IOException.class,
        () -> DarwinCloneWorkerIncrementalInputs.checkLinkTopology(Set.of(file), links));
    assertThat(failure).hasMessageThat().contains("exceeds stopped scan budget");
  }

  @Test
  public void stoppedTreeDepthRejectsBeforeStagingOrOpeningTooManyDirectories() throws Exception {
    String deep = "a/".repeat(DarwinCloneWorkerTreeScan.MAX_DIRECTORY_DEPTH) + "file";
    PathFragment name = PathFragment.create(deep);
    IOException preflight = assertThrows(IOException.class,
        () -> DarwinCloneWorkerIncrementalInputs.checkLinkTopology(Set.of(name), Map.of()));
    assertThat(preflight).hasMessageThat().contains("exceeds stopped scan depth");

    Path source = host.getChild("source");
    write(source, "safe");
    assertThrows(IOException.class,
        () -> trustedFull(files(ImmutableMap.of(name, source)),
            ImmutableMap.of(name, sha256("safe"))));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);

    Path directory = worker.getChild("inputs");
    for (int i = 0; i < DarwinCloneWorkerTreeScan.MAX_DIRECTORY_DEPTH; i++) {
      directory = directory.getChild("a");
      directory.createDirectory();
    }
    assertThrows(IOException.class, () -> DarwinCloneWorkerTreeScan.scan(worker.getChild("inputs")));
  }

  @Test
  public void stoppedTreeDepthReservesAbsoluteComponentsForNativeDigest() throws Exception {
    int rootDepth = worker.getChild("inputs").asFragment().segmentCount();
    Path source = host.getChild("source");
    write(source, "safe");
    PathFragment rejected = PathFragment.create("a/".repeat(127 - rootDepth) + "file");
    assertThrows(IOException.class,
        () -> trustedFull(files(ImmutableMap.of(rejected, source)),
            ImmutableMap.of(rejected, sha256("safe"))));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);

    PathFragment accepted = PathFragment.create("a/".repeat(126 - rootDepth) + "file");
    SandboxInputs inputs = links(ImmutableMap.of(accepted, source), ImmutableMap.of(
        PathFragment.create("alias"), accepted));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(accepted, sha256("safe"));
    PreparedStage stage = trustedFull(inputs, digests);
    assertThat(updateLinks(stage.manifest(), inputs, digests)).isNotNull();
  }

  @Test
  public void stoppedTreeDepthRejectsDeepMappedLinkBeforeStaging() throws Exception {
    int rootDepth = worker.getChild("inputs").asFragment().segmentCount();
    Path source = host.getChild("source");
    write(source, "safe");
    PathFragment file = PathFragment.create("pkg/file");
    PathFragment link = PathFragment.create("a/".repeat(127 - rootDepth) + "link");
    IOException failure = assertThrows(IOException.class,
        () -> trustedFull(links(ImmutableMap.of(file, source), ImmutableMap.of(
            link, PathFragment.create("../pkg/file"))),
            ImmutableMap.of(file, sha256("safe"))));
    assertThat(failure).hasMessageThat().contains("Unsafe mapped worker input link");
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void emptyMappingRejectsRootBeyondNativeScanDepth() throws Exception {
    int extra = 128 - worker.getChild("inputs").asFragment().segmentCount();
    for (int i = 0; i < extra; i++) {
      base = base.getChild("a");
      base.createDirectory();
    }
    worker = base.getChild("worker");
    worker.createDirectory();
    worker.getChild("inputs").createDirectory();
    IOException failure = assertThrows(IOException.class,
        () -> trustedFull(files(ImmutableMap.of()), ImmutableMap.of()));
    assertThat(failure).hasMessageThat().contains("exceeds native scan depth");
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void nativeChangedFileDigestRejectsSymlinkParentAndStaleFile() throws Exception {
    Path inputs = worker.getChild("inputs");
    Path directory = inputs.getChild("pkg");
    directory.createDirectory();
    Path file = directory.getChild("item.ts");
    write(file, "declared");
    inputs.getChild("alias").createSymbolicLink(PathFragment.create("pkg"));
    var snapshot = DarwinCloneWorkerTreeScan.scan(inputs);
    PathFragment name = PathFragment.create("pkg/item.ts");
    assertThat(DarwinCloneWorkerTreeScan.digest(
        inputs, name, snapshot.get(""), snapshot.get(name.getPathString())))
        .isEqualTo(java.util.HexFormat.of().formatHex(sha256("declared")));
    assertThrows(IOException.class, () -> DarwinCloneWorkerTreeScan.digest(
        inputs, PathFragment.create("alias/item.ts"), snapshot.get(""),
        snapshot.get(name.getPathString())));
    write(file, "changed");
    assertThrows(IOException.class, () -> DarwinCloneWorkerTreeScan.digest(
        inputs, name, snapshot.get(""), snapshot.get(name.getPathString())));
  }

  @Test
  public void stoppedUpdateReusesPrivateFileWhenTrustedDigestAndSourcePathAreUnchanged()
      throws Exception {
    Path source = host.getChild("source");
    write(source, "same bytes");
    PathFragment name = PathFragment.create("pkg/file.ts");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(name, sha256("same bytes"));
    PreparedStage first = trustedFull(inputs, digests);
    Path privateFile = worker.getRelative("inputs/pkg/file.ts");
    Object privateInode = Files.getAttribute(privateFile.getPathFile().toPath(), "unix:ino");

    source.delete();
    write(source, "same bytes");
    var updated = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, first.manifest(), inputs, digests);
    assertThat(read(privateFile)).isEqualTo("same bytes");
    assertThat(Files.getAttribute(privateFile.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(privateInode);
    assertThat(DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, updated, inputs, digests)).isNotNull();
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void unusedHardlinkedSourceCannotEnterPrivateTreeOnChangedDigest() throws Exception {
    Path source = host.getChild("source");
    write(source, "old");
    PathFragment name = PathFragment.create("pkg/file.ts");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(name, sha256("old")));
    Path privateFile = worker.getRelative("inputs/pkg/file.ts");
    Object privateInode = Files.getAttribute(privateFile.getPathFile().toPath(), "unix:ino");
    Files.createLink(host.getChild("source-alias").getPathFile().toPath(),
        source.getPathFile().toPath());

    var reused = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, first.manifest(), inputs,
        ImmutableMap.of(name, sha256("old")));
    assertThat(Files.getAttribute(privateFile.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(privateInode);
    write(source, "new");
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, reused, inputs, ImmutableMap.of(name, sha256("new"))));
    assertThat(read(privateFile)).isEqualTo("old");
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void stoppedNativeBindAcceptsDeclaredUtf8Filename() throws Exception {
    Path source = host.getChild("unicode-source");
    write(source, "old");
    String rawDirectory = new String("r\u00e9sum\u00e9".getBytes(UTF_8),
        java.nio.charset.StandardCharsets.ISO_8859_1);
    String rawName = new String("caf\u00e9.ts".getBytes(UTF_8),
        java.nio.charset.StandardCharsets.ISO_8859_1);
    PathFragment name = PathFragment.create("pkg/" + rawDirectory + "/" + rawName);
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage initial = trustedFull(inputs, ImmutableMap.of(name, sha256("old")));

    write(source, "new");
    var updated = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, initial.manifest(), inputs,
        ImmutableMap.of(name, sha256("new")));
    assertThat(read(worker.getChild("inputs").getRelative(name))).isEqualTo("new");
    assertThat(DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, updated, inputs, ImmutableMap.of(name, sha256("new"))))
        .isNotNull();
  }

  @Test
  public void stoppedNativeBindChecksAllIndexedFilesAndRejectsUnexpectedLeaf() throws Exception {
    Map<PathFragment, Path> sources = new HashMap<>();
    Map<PathFragment, byte[]> digests = new HashMap<>();
    for (int i = 0; i < 64; i++) {
      PathFragment name = PathFragment.create("pkg/group_" + (i % 4) + "/item_" + i);
      Path source = host.getChild("source_" + i);
      write(source, "value_" + i);
      sources.put(name, source);
      digests.put(name, sha256("value_" + i));
    }
    SandboxInputs inputs = files(sources);
    PreparedStage first = trustedFull(inputs, digests);
    PathFragment stable = PathFragment.create("pkg/group_0/item_0");
    PathFragment changed = PathFragment.create("pkg/group_1/item_21");
    Path privateStable = worker.getChild("inputs").getRelative(stable);
    Object stableInode = Files.getAttribute(privateStable.getPathFile().toPath(), "unix:ino");

    write(sources.get(changed), "updated");
    digests.put(changed, sha256("updated"));
    var updated = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, first.manifest(), inputs, digests);
    assertThat(read(worker.getChild("inputs").getRelative(changed))).isEqualTo("updated");
    assertThat(Files.getAttribute(privateStable.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(stableInode);

    write(worker.getRelative("inputs/pkg/group_1/undeclared"), "extra");
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, updated, inputs, digests));
  }

  @Test
  public void stoppedNativeBindRejectsUnexpectedDirectory() throws Exception {
    Path source = host.getChild("source");
    write(source, "old");
    PathFragment name = PathFragment.create("pkg/file");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(name, sha256("old")));

    worker.getRelative("inputs/pkg/rogue").createDirectory();
    write(source, "new");
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(name, sha256("new"))));
  }

  @Test
  public void trustedUnicodeLinkTargetsDeclaredUnicodeDirectory() throws Exception {
    Path source = host.getChild("unicode-source");
    write(source, "old");
    String rawPackage = new String("caf\u00e9".getBytes(UTF_8),
        java.nio.charset.StandardCharsets.ISO_8859_1);
    PathFragment file = PathFragment.create("pkg/" + rawPackage + "/file.ts");
    PathFragment link = PathFragment.create("node_modules/" + rawPackage);
    SandboxInputs inputs = links(ImmutableMap.of(file, source),
        ImmutableMap.of(link, PathFragment.create("../pkg/" + rawPackage)));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(file, sha256("old")));
    assertThat(read(worker.getRelative("inputs").getRelative(link).getChild("file.ts")))
        .isEqualTo("old");

    write(source, "new");
    var updated = updateLinks(first.manifest(), inputs, ImmutableMap.of(file, sha256("new")));
    assertThat(read(worker.getRelative("inputs").getRelative(link).getChild("file.ts")))
        .isEqualTo("new");
    assertThat(updateLinks(updated, inputs, ImmutableMap.of(file, sha256("new")))).isNotNull();
  }

  @Test
  public void trustedPhysicalStageRejectsSourceParentSymlink() throws Exception {
    Path outside = host.getParentDirectory().getChild("outside");
    Path secret = outside.getChild("secret");
    write(secret, "same digest");
    Path alias = host.getChild("alias");
    alias.createSymbolicLink(outside.asFragment());
    PathFragment name = PathFragment.create("pkg/input");
    assertThrows(IOException.class, () -> DarwinCloneWorkerInputs
        .stageForLiveWorkerWithWorkspaceSources(base, worker, host,
            files(ImmutableMap.of(name, alias.getChild("secret"))), ImmutableMap.of()));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void trustedPhysicalStageRejectsCaseFoldedEmptyFileCollision() throws Exception {
    Path probe = host.getChild("CaseProbe");
    write(probe, "probe");
    assumeTrue(host.getChild("caseprobe").exists(Symlinks.NOFOLLOW));
    Path source = host.getChild("source");
    write(source, "regular");
    Map<PathFragment, Path> mapped = new HashMap<>();
    mapped.put(PathFragment.create("foo"), source);
    mapped.put(PathFragment.create("FOO"), null);
    assertThrows(IOException.class, () -> DarwinCloneWorkerInputs
        .stageForLiveWorkerWithWorkspaceSources(base, worker, host,
            files(mapped), ImmutableMap.of()));
    assertThat(read(source)).isEqualTo("regular");
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void trustedPhysicalStageClonesLargeDeclaredSet() throws Exception {
    var mapped = ImmutableMap.<PathFragment, Path>builderWithExpectedSize(1024);
    for (int i = 0; i < 1024; i++) {
      Path source = host.getChild("source-" + i);
      write(source, "source-" + i);
      mapped.put(PathFragment.create("dir/file-" + i), source);
    }
    Path stage = DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
        base, worker, host, files(mapped.buildOrThrow()), ImmutableMap.of());
    assertThat(read(stage.getRelative("dir/file-0"))).isEqualTo("source-0");
    assertThat(read(stage.getRelative("dir/file-1023"))).isEqualTo("source-1023");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage);
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void selectedStageReplacesFullTreeWithoutRetainingUnselectedFilesOrLinks()
      throws Exception {
    Path first = host.getChild("first");
    Path second = host.getChild("second");
    write(first, "old");
    write(second, "unselected");
    PathFragment firstName = PathFragment.create("pkg/first");
    PathFragment secondName = PathFragment.create("pkg/second");
    PathFragment alias = PathFragment.create("node_modules/pkg");
    SandboxInputs declared = links(
        ImmutableMap.of(firstName, first, secondName, second),
        ImmutableMap.of(alias, PathFragment.create("../pkg")));
    PreparedStage full = trustedFull(
        declared, ImmutableMap.of(firstName, sha256("old"), secondName, sha256("unselected")));

    write(first, "edited");
    PreparedStage sparse = DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
        true, base, worker, host, declared,
        ImmutableMap.of(firstName, sha256("edited"), secondName, sha256("unselected")),
        ImmutableMap.of(), Set.of(firstName));
    assertThat(read(sparse.stagedInputs().getRelative(firstName))).isEqualTo("edited");
    assertThat(sparse.stagedInputs().getRelative(secondName).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(sparse.stagedInputs().getRelative(alias).exists(Symlinks.NOFOLLOW)).isFalse();

    DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, full.manifest(), sparse);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, sparse.stagedInputs());
    assertThat(read(worker.getRelative("inputs/pkg/first"))).isEqualTo("edited");
    assertThat(worker.getRelative("inputs/pkg/second").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(worker.getRelative("inputs/node_modules/pkg").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void sparseReplacementPreservesNextStoppedUpdateAndFullRetry() throws Exception {
    Path edited = host.getChild("edited");
    Path unused = host.getChild("unused");
    write(edited, "first");
    write(unused, "unused");
    PathFragment editedName = PathFragment.create("pkg/edited");
    PathFragment unusedName = PathFragment.create("pkg/unused");
    SandboxInputs declared = files(ImmutableMap.of(editedName, edited, unusedName, unused));
    Map<PathFragment, byte[]> firstDigests =
        ImmutableMap.of(editedName, sha256("first"), unusedName, sha256("unused"));

    PreparedStage initial = DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
        true, base, worker, host, declared, firstDigests, ImmutableMap.of(),
        Set.of(editedName, unusedName));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, initial);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, initial.stagedInputs());

    write(edited, "second");
    Map<PathFragment, byte[]> secondDigests =
        ImmutableMap.of(editedName, sha256("second"), unusedName, sha256("unused"));
    PreparedStage replacement = DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
        true, base, worker, host, declared, secondDigests, ImmutableMap.of(),
        Set.of(editedName));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, initial.manifest(), replacement);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, replacement.stagedInputs());
    assertThat(read(worker.getRelative("inputs/pkg/edited"))).isEqualTo("second");
    assertThat(worker.getRelative("inputs/pkg/unused").exists(Symlinks.NOFOLLOW)).isFalse();

    write(edited, "third");
    Map<PathFragment, byte[]> thirdDigests =
        ImmutableMap.of(editedName, sha256("third"), unusedName, sha256("unused"));
    Manifest updated = DarwinCloneWorkerIncrementalInputs.updateStoppedSubsetWithTrustedDigests(
        true, base, worker, host, replacement.manifest(), declared, thirdDigests,
        ImmutableMap.of(), Set.of(editedName));
    assertThat(read(worker.getRelative("inputs/pkg/edited"))).isEqualTo("third");

    PreparedStage fullRetry = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, declared, thirdDigests);
    DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, updated, fullRetry);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, fullRetry.stagedInputs());
    assertThat(read(worker.getRelative("inputs/pkg/edited"))).isEqualTo("third");
    assertThat(read(worker.getRelative("inputs/pkg/unused"))).isEqualTo("unused");
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void selectedStageRejectsUndeclaredFilesEscapingLinksAndBadDigests()
      throws Exception {
    Path source = host.getChild("source");
    write(source, "declared");
    PathFragment file = PathFragment.create("pkg/file");
    PathFragment alias = PathFragment.create("node_modules/pkg");
    SandboxInputs inputs = links(ImmutableMap.of(file, source),
        ImmutableMap.of(alias, PathFragment.create("../pkg")));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(file, sha256("declared"));

    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .stageSubsetWithTrustedDigests(true, base, worker, host, inputs, digests,
            ImmutableMap.of(), Set.of(PathFragment.create("undeclared"))));
    SandboxInputs escaping = links(ImmutableMap.of(file, source),
        ImmutableMap.of(alias, PathFragment.create("../../../host-only")));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .stageSubsetWithTrustedDigests(true, base, worker, host, escaping, digests,
            ImmutableMap.of(), Set.of(file)));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .stageSubsetWithTrustedDigests(true, base, worker, host, inputs,
            ImmutableMap.of(file, sha256("wrong")), ImmutableMap.of(), Set.of(file)));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void selectedStageDoesNotStatUnselectedSourcesButFullRetryDoes() throws Exception {
    Path present = host.getChild("present");
    Path absent = host.getChild("absent");
    write(present, "selected");
    PathFragment chosen = PathFragment.create("pkg/chosen");
    PathFragment unused = PathFragment.create("pkg/unused");
    SandboxInputs declared = files(ImmutableMap.of(chosen, present, unused, absent));
    Map<PathFragment, byte[]> digests =
        ImmutableMap.of(chosen, sha256("selected"), unused, sha256("missing"));

    PreparedStage sparse = DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
        true, base, worker, host, declared, digests, ImmutableMap.of(), Set.of(chosen));
    assertThat(read(sparse.stagedInputs().getRelative(chosen))).isEqualTo("selected");
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .stageFullWithTrustedDigests(true, base, worker, host, declared, digests));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .stageSubsetWithTrustedDigests(true, base, worker, host, declared, digests,
            ImmutableMap.of(), Set.of(unused)));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .stageSubsetWithTrustedDigests(true, base, worker, host, declared,
            ImmutableMap.of(chosen, sha256("selected")), ImmutableMap.of(), Set.of(chosen)));
  }

  @Test
  public void sparseAdmissionNeverClonesAnUnselectedEscapingSource() throws Exception {
    Path selected = host.getChild("selected");
    write(selected, "safe");
    Path outside = host.getParentDirectory().getChild("outside");
    Path secret = outside.getChild("secret");
    write(secret, "secret");
    Path alias = host.getChild("alias");
    alias.createSymbolicLink(outside.asFragment());
    PathFragment chosen = PathFragment.create("pkg/selected");
    PathFragment escaped = PathFragment.create("pkg/escaped");
    SandboxInputs declared = files(ImmutableMap.of(
        chosen, selected, escaped, alias.getChild("secret")));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(
        chosen, sha256("safe"), escaped, sha256("secret"));

    PreparedStage stage = DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
        true, base, worker, host, declared, digests, ImmutableMap.of(), Set.of(chosen));
    assertThat(read(stage.stagedInputs().getRelative(chosen))).isEqualTo("safe");
    assertThat(stage.stagedInputs().getRelative(escaped).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .stageSubsetWithTrustedDigests(true, base, worker, host, declared, digests,
            ImmutableMap.of(), Set.of(chosen, escaped)));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .stageFullWithTrustedDigests(true, base, worker, host, declared, digests));
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage.stagedInputs());
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void stoppedSubsetReusesIdenticalFilesAndReplacesChangedSource() throws Exception {
    Path edited = host.getChild("edited");
    Path stable = host.getChild("stable");
    write(edited, "old");
    write(stable, "stable");
    PathFragment editedName = PathFragment.create("pkg/edited");
    PathFragment stableName = PathFragment.create("pkg/stable");
    SandboxInputs declared = files(ImmutableMap.of(editedName, edited, stableName, stable));
    Map<PathFragment, byte[]> digests =
        ImmutableMap.of(editedName, sha256("old"), stableName, sha256("stable"));
    PreparedStage sparse = DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
        true, base, worker, host, declared, digests, ImmutableMap.of(),
        Set.of(editedName, stableName));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, sparse);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, sparse.stagedInputs());
    Path active = worker.getChild("inputs");
    Path privateEdited = active.getRelative(editedName);
    Path privateStable = active.getRelative(stableName);
    Object rootIno = Files.getAttribute(active.getPathFile().toPath(), "unix:ino");
    Object editedIno = Files.getAttribute(privateEdited.getPathFile().toPath(), "unix:ino");
    Object stableIno = Files.getAttribute(privateStable.getPathFile().toPath(), "unix:ino");

    var reused = DarwinCloneWorkerIncrementalInputs.updateStoppedSubsetWithTrustedDigests(
        true, base, worker, host, sparse.manifest(), declared, digests, ImmutableMap.of(),
        Set.of(editedName, stableName));
    assertThat(Files.getAttribute(privateEdited.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(editedIno);
    assertThat(Files.getAttribute(privateStable.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(stableIno);

    write(edited, "new");
    var updated = DarwinCloneWorkerIncrementalInputs.updateStoppedSubsetWithTrustedDigests(
        true, base, worker, host, reused, declared,
        ImmutableMap.of(editedName, sha256("new"), stableName, sha256("stable")),
        ImmutableMap.of(), Set.of(editedName, stableName));
    assertThat(updated).isNotNull();
    assertThat(read(privateEdited)).isEqualTo("new");
    assertThat(Files.getAttribute(privateEdited.getPathFile().toPath(), "unix:ino"))
        .isNotEqualTo(editedIno);
    assertThat(Files.getAttribute(privateStable.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(stableIno);
    assertThat(Files.getAttribute(active.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(rootIno);
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void stoppedSubsetChangesMembershipAndDropsStaleFilesWithoutLinks() throws Exception {
    Path first = host.getChild("first");
    Path second = host.getChild("second");
    Path stable = host.getChild("stable");
    Path added = host.getChild("added");
    write(first, "first");
    write(second, "second");
    write(stable, "stable");
    write(added, "added");
    PathFragment firstName = PathFragment.create("gone/first");
    PathFragment secondName =
        PathFragment.create(StringEncoding.unicodeToInternal("gone/caf\u00e9"));
    PathFragment stableName = PathFragment.create("pkg/stable");
    PathFragment addedName = PathFragment.create("new/added");
    PathFragment alias = PathFragment.create("node_modules/pkg");
    SandboxInputs declared = links(
        ImmutableMap.of(
            firstName, first, secondName, second, stableName, stable, addedName, added),
        ImmutableMap.of(alias, PathFragment.create("../pkg")));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(
        firstName, sha256("first"), secondName, sha256("second"),
        stableName, sha256("stable"), addedName, sha256("added"));
    PreparedStage sparse = DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
        true, base, worker, host, declared, digests, ImmutableMap.of(),
        Set.of(firstName, secondName, stableName));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, sparse);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, sparse.stagedInputs());
    Path active = worker.getChild("inputs");
    Object stableIno = Files.getAttribute(
        active.getRelative(stableName).getPathFile().toPath(), "unix:ino");

    var updated = DarwinCloneWorkerIncrementalInputs.updateStoppedSubsetWithTrustedDigests(
        true, base, worker, host, sparse.manifest(), declared, digests, ImmutableMap.of(),
        Set.of(stableName, addedName));
    assertThat(active.getRelative(firstName).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(active.getRelative(secondName).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(active.getChild("gone").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(active.getRelative(addedName))).isEqualTo("added");
    assertThat(active.getRelative(alias).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(Files.getAttribute(active.getRelative(stableName).getPathFile().toPath(), "unix:ino"))
        .isEqualTo(stableIno);

    var narrowed = DarwinCloneWorkerIncrementalInputs.updateStoppedSubsetWithTrustedDigests(
        true, base, worker, host, updated, declared, digests, ImmutableMap.of(), Set.of(addedName));
    assertThat(narrowed).isNotNull();
    assertThat(active.getRelative(stableName).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(active.getChild("pkg").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(active.getRelative(addedName))).isEqualTo("added");
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void stoppedSubsetPrunesOnlyEmptyDroppedAncestors() throws Exception {
    Path gone = host.getChild("gone");
    Path kept = host.getChild("kept");
    write(gone, "gone");
    write(kept, "kept");
    PathFragment goneName = PathFragment.create("shared/deep/gone");
    PathFragment keptName = PathFragment.create("shared/kept");
    SandboxInputs declared = files(ImmutableMap.of(goneName, gone, keptName, kept));
    Map<PathFragment, byte[]> digests =
        ImmutableMap.of(goneName, sha256("gone"), keptName, sha256("kept"));
    PreparedStage sparse = DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
        true, base, worker, host, declared, digests, ImmutableMap.of(),
        Set.of(goneName, keptName));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, sparse);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, sparse.stagedInputs());
    Path active = worker.getChild("inputs");
    Object rootIno = Files.getAttribute(active.getPathFile().toPath(), "unix:ino");
    Object sharedIno = Files.getAttribute(
        active.getChild("shared").getPathFile().toPath(), "unix:ino");

    var updated = DarwinCloneWorkerIncrementalInputs.updateStoppedSubsetWithTrustedDigests(
        true, base, worker, host, sparse.manifest(), declared, digests, ImmutableMap.of(),
        Set.of(keptName));
    assertThat(updated).isNotNull();
    assertThat(active.getRelative("shared/deep").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(active.getRelative(keptName))).isEqualTo("kept");
    assertThat(Files.getAttribute(active.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(rootIno);
    assertThat(Files.getAttribute(active.getChild("shared").getPathFile().toPath(), "unix:ino"))
        .isEqualTo(sharedIno);
  }

  @Test
  public void stoppedPruningLeavesUnexpectedEntriesForFullTreeVerification() throws Exception {
    Path source = host.getChild("source");
    write(source, "source");
    PathFragment name = PathFragment.create("gone/deep/file");
    SandboxInputs declared = files(ImmutableMap.of(name, source));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(name, sha256("source"));
    PreparedStage sparse = DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
        true, base, worker, host, declared, digests, ImmutableMap.of(), Set.of(name));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, sparse);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, sparse.stagedInputs());
    Path active = worker.getChild("inputs");
    Path unexpected = active.getRelative("gone/deep/unexpected");
    write(unexpected, "unexpected");

    DarwinCloneWorkerIncrementalInputs.pruneStoppedEmptyDirectories(
        active, sparse.manifest(), Set.of(name));
    assertThat(read(unexpected)).isEqualTo("unexpected");
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedSubsetWithTrustedDigests(
            true, base, worker, host, sparse.manifest(), declared, digests, ImmutableMap.of(),
            Set.of()));
    assertThat(read(unexpected)).isEqualTo("unexpected");
  }

  @Test
  public void stoppedPruningRejectsSymlinkedParentWithoutTouchingTarget() throws Exception {
    Path source = host.getChild("source");
    write(source, "source");
    PathFragment name = PathFragment.create("gone/branch/deep/file");
    PreparedStage sparse = DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
        true, base, worker, host, files(ImmutableMap.of(name, source)),
        ImmutableMap.of(name, sha256("source")), ImmutableMap.of(), Set.of(name));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, sparse);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, sparse.stagedInputs());
    Path active = worker.getChild("inputs");
    Path target = host.getRelative("deep/sentinel");
    write(target, "outside");
    active.getRelative(name).delete();
    active.getRelative("gone/branch/deep").delete();
    Path branch = active.getRelative("gone/branch");
    branch.delete();
    branch.createSymbolicLink(host.asFragment());

    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.pruneStoppedEmptyDirectories(
            active, sparse.manifest(), Set.of(name)));
    assertThat(branch.isSymbolicLink()).isTrue();
    assertThat(read(target)).isEqualTo("outside");
  }

  @Test
  public void stoppedSubsetRejectsInvalidSelectionAndNonSparseProvenance() throws Exception {
    Path source = host.getChild("source");
    Path absent = host.getChild("absent");
    write(source, "original");
    PathFragment name = PathFragment.create("pkg/file");
    PathFragment missing = PathFragment.create("pkg/missing");
    PathFragment alias = PathFragment.create("node_modules/pkg");
    SandboxInputs declared = links(
        ImmutableMap.of(name, source, missing, absent),
        ImmutableMap.of(alias, PathFragment.create("../pkg")));
    Map<PathFragment, byte[]> digests =
        ImmutableMap.of(name, sha256("original"), missing, sha256("absent"));
    PreparedStage fullWithLinks = trustedFull(
        links(ImmutableMap.of(name, source),
            ImmutableMap.of(alias, PathFragment.create("../pkg"))),
        ImmutableMap.of(name, sha256("original")));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .updateStoppedSubsetWithTrustedDigests(true, base, worker, host,
            fullWithLinks.manifest(), declared, digests, ImmutableMap.of(), Set.of(name)));
    PreparedStage fullWithoutLinks = trustedFull(
        files(ImmutableMap.of(name, source)), ImmutableMap.of(name, sha256("original")));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .updateStoppedSubsetWithTrustedDigests(true, base, worker, host,
            fullWithoutLinks.manifest(), declared, digests, ImmutableMap.of(), Set.of(name)));

    PreparedStage sparse = DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
        true, base, worker, host, declared, digests, ImmutableMap.of(), Set.of(name));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, fullWithoutLinks.manifest(), sparse);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, sparse.stagedInputs());
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .updateStoppedSubsetWithTrustedDigests(true, base, worker, host,
            sparse.manifest(), declared, digests, ImmutableMap.of(),
            Set.of(PathFragment.create("undeclared"))));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .updateStoppedSubsetWithTrustedDigests(true, base, worker, host,
            sparse.manifest(), declared, digests, ImmutableMap.of(), Set.of(missing)));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .updateStoppedSubsetWithTrustedDigests(true, base, worker, host,
            sparse.manifest(), declared, ImmutableMap.of(name, sha256("original")),
            ImmutableMap.of(), Set.of(name)));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .updateStoppedSubsetWithTrustedDigests(true, base, worker, host,
            sparse.manifest(), links(declared.getFiles(),
                ImmutableMap.of(alias, PathFragment.create("../../../host-only"))),
            digests, ImmutableMap.of(), Set.of(name)));
    assertThat(read(worker.getRelative("inputs/pkg/file"))).isEqualTo("original");
    assertThat(worker.getRelative("inputs/pkg/missing").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(worker.getRelative(alias).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void unchangedLinkFastPathPreservesInodesAndRejectsLinkTamper() throws Exception {
    Path source = host.getChild("source");
    Path secret = host.getChild("secret");
    write(source, "declared");
    write(secret, "host-only");
    PathFragment file = PathFragment.create("pkg/file");
    PathFragment alias = PathFragment.create("node_modules/entry");
    SandboxInputs inputs = links(ImmutableMap.of(file, source),
        ImmutableMap.of(alias, PathFragment.create("../pkg/file")));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(file, sha256("declared"));
    PreparedStage first = trustedFull(inputs, digests);
    Path active = worker.getChild("inputs");
    Path privateFile = active.getRelative(file);
    Path privateLink = active.getRelative(alias);
    Object rootIno = Files.getAttribute(active.getPathFile().toPath(), "unix:ino");
    Object fileIno = Files.getAttribute(privateFile.getPathFile().toPath(), "unix:ino");
    Object linkIno = Files.getAttribute(privateLink.getPathFile().toPath(), "unix:ino",
        java.nio.file.LinkOption.NOFOLLOW_LINKS);

    var reused = updateLinks(first.manifest(), inputs, digests);
    assertThat(reused).isSameInstanceAs(first.manifest());
    assertThat(Files.getAttribute(active.getPathFile().toPath(), "unix:ino")).isEqualTo(rootIno);
    assertThat(Files.getAttribute(privateFile.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(fileIno);
    assertThat(Files.getAttribute(privateLink.getPathFile().toPath(), "unix:ino",
        java.nio.file.LinkOption.NOFOLLOW_LINKS)).isEqualTo(linkIno);
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
    assertThat(updateLinks(reused, inputs, digests)).isNotNull();

    privateLink.delete();
    privateLink.createSymbolicLink(secret.asFragment());
    assertThrows(IOException.class, () -> updateLinks(reused, inputs, digests));
    assertThat(read(secret)).isEqualTo("host-only");
    assertThat(read(privateFile)).isEqualTo("declared");
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void unchangedLinkFastPathReverifiesWorkspaceAlias() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment sourceName = PathFragment.create("sources/file.ts");
    Path source = workspace.getRelative(sourceName);
    write(source, "unchanged");
    Path hostAlias = host.getChild("sources");
    Files.createSymbolicLink(hostAlias.getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, sourceName, source);
    PathFragment file = PathFragment.create("pkg/file.ts");
    SandboxInputs inputs = links(ImmutableMap.of(file, source), ImmutableMap.of(
        PathFragment.create("node_modules/entry"), PathFragment.create("../pkg/file.ts")));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(file, sha256("unchanged"));
    PreparedStage first = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, digests, ImmutableMap.of(file, proof));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, first);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, first.stagedInputs());

    hostAlias.delete();
    Files.createSymbolicLink(hostAlias.getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigestsAndLinks(
            true, base, worker, host, first.manifest(), inputs, digests,
            ImmutableMap.of(file, proof)));
    WorkspaceSource refreshed = WorkspaceSource.capture(host, workspace, sourceName, source);
    var reused = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigestsAndLinks(
        true, base, worker, host, first.manifest(), inputs, digests,
        ImmutableMap.of(file, refreshed));
    assertThat(reused).isNotSameInstanceAs(first.manifest());
    assertThat(DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigestsAndLinks(
        true, base, worker, host, reused, inputs, digests, ImmutableMap.of(file, refreshed)))
        .isNotNull();
    assertThat(read(worker.getRelative("inputs/node_modules/entry"))).isEqualTo("unchanged");
  }

  @Test
  public void sharedSourceParentCacheRejectsLeafAndParentSymlinks() throws Exception {
    Path sourceParent = host.getChild("sources");
    Path first = sourceParent.getChild("first");
    Path second = sourceParent.getChild("second");
    write(first, "first");
    write(second, "second");
    PathFragment firstName = PathFragment.create("pkg/first");
    PathFragment secondName = PathFragment.create("pkg/second");
    SandboxInputs inputs = links(
        ImmutableMap.of(firstName, first, secondName, second),
        ImmutableMap.of(PathFragment.create("node_modules/pkg"), PathFragment.create("../pkg")));
    Map<PathFragment, byte[]> digests =
        ImmutableMap.of(firstName, sha256("first"), secondName, sha256("second"));
    PreparedStage staged = trustedFull(inputs, digests);

    second.delete();
    Files.createSymbolicLink(second.getPathFile().toPath(), first.getPathFile().toPath());
    assertThrows(IOException.class, () -> updateLinks(staged.manifest(), inputs, digests));
    second.delete();
    write(second, "second");

    Path relocated = host.getChild("relocated");
    Files.move(sourceParent.getPathFile().toPath(), relocated.getPathFile().toPath());
    Files.createSymbolicLink(sourceParent.getPathFile().toPath(), relocated.getPathFile().toPath());
    assertThrows(IOException.class, () -> updateLinks(staged.manifest(), inputs, digests));
    assertThat(read(worker.getRelative("inputs/node_modules/pkg/first"))).isEqualTo("first");
    assertThat(read(worker.getRelative("inputs/node_modules/pkg/second"))).isEqualTo("second");
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void uniqueSourceParentCannotRetargetToMatchingHostFile() throws Exception {
    Path parent = host.getChild("source-parent");
    Path source = parent.getChild("only");
    write(source, "declared");
    PathFragment file = PathFragment.create("pkg/only");
    PathFragment alias = PathFragment.create("node_modules/only");
    SandboxInputs inputs = links(ImmutableMap.of(file, source),
        ImmutableMap.of(alias, PathFragment.create("../pkg/only")));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(file, sha256("declared"));
    PreparedStage staged = trustedFull(inputs, digests);

    Path outside = host.getChild("outside");
    write(outside.getChild("only"), "declared");
    Files.move(parent.getPathFile().toPath(), host.getChild("relocated").getPathFile().toPath());
    Files.createSymbolicLink(parent.getPathFile().toPath(), outside.getPathFile().toPath());

    assertThrows(IOException.class, () -> updateLinks(staged.manifest(), inputs, digests));
    assertThat(read(worker.getRelative("inputs/node_modules/only"))).isEqualTo("declared");
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void trustedLinksStageAndStoppedReuseRetargetAndRemove() throws Exception {
    Path first = host.getChild("first");
    Path second = host.getChild("second");
    write(first, "first");
    write(second, "second");
    PathFragment firstName = PathFragment.create("pkg/first");
    PathFragment secondName = PathFragment.create("pkg/second");
    PathFragment alias = PathFragment.create("node_modules/pkg");
    Map<PathFragment, Path> sources = ImmutableMap.of(firstName, first, secondName, second);
    Map<PathFragment, byte[]> digests =
        ImmutableMap.of(firstName, sha256("first"), secondName, sha256("second"));
    PreparedStage staged = trustedFull(links(
        sources, ImmutableMap.of(alias, PathFragment.create("../pkg"))), digests);
    assertThat(read(worker.getRelative("inputs/node_modules/pkg/first"))).isEqualTo("first");
    Object originalRoot = Files.getAttribute(
        worker.getChild("inputs").getPathFile().toPath(), "unix:ino");

    var reused = updateLinks(staged.manifest(), links(
        sources, ImmutableMap.of(alias, PathFragment.create("../pkg"))), digests);
    assertThat(read(worker.getRelative("inputs/node_modules/pkg/second"))).isEqualTo("second");
    assertThat(Files.getAttribute(worker.getChild("inputs").getPathFile().toPath(), "unix:ino"))
        .isEqualTo(originalRoot);

    PathFragment fileAlias = PathFragment.create("node_modules/entry");
    var retargeted = updateLinks(reused, links(sources,
        ImmutableMap.of(alias, PathFragment.create("../pkg"),
            fileAlias, PathFragment.create("../pkg/second"))), digests);
    assertThat(read(worker.getRelative("inputs/node_modules/entry"))).isEqualTo("second");
    assertThat(Files.getAttribute(worker.getChild("inputs").getPathFile().toPath(), "unix:ino"))
        .isNotEqualTo(originalRoot);
    var chained = updateLinks(retargeted, links(sources,
        ImmutableMap.of(alias, PathFragment.create("../pkg"),
            fileAlias, PathFragment.create("pkg/second"))), digests);
    assertThat(read(worker.getRelative("inputs/node_modules/entry"))).isEqualTo("second");
    var removed = updateLinks(chained, files(sources), digests);
    assertThat(worker.getRelative("inputs/node_modules").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(updateLinks(removed, files(sources), digests)).isNotNull();
  }

  @Test
  public void unchangedLinksKeepTheirInodesDuringStoppedFileReplacement() throws Exception {
    Path edited = host.getChild("edited");
    Path stable = host.getChild("stable");
    write(edited, "old");
    write(stable, "stable");
    PathFragment editedName = PathFragment.create("pkg/edited");
    PathFragment stableName = PathFragment.create("pkg/stable");
    PathFragment link = PathFragment.create("node_modules/pkg");
    SandboxInputs inputs = links(
        ImmutableMap.of(editedName, edited, stableName, stable),
        ImmutableMap.of(link, PathFragment.create("../pkg")));
    Map<PathFragment, byte[]> initial =
        ImmutableMap.of(editedName, sha256("old"), stableName, sha256("stable"));
    PreparedStage first = trustedFull(inputs, initial);
    Object rootIno = Files.getAttribute(worker.getChild("inputs").getPathFile().toPath(), "unix:ino");
    Object linkIno = Files.getAttribute(
        worker.getRelative("inputs/node_modules/pkg").getPathFile().toPath(), "unix:ino",
        java.nio.file.LinkOption.NOFOLLOW_LINKS);
    Object stableIno = Files.getAttribute(
        worker.getRelative("inputs/pkg/stable").getPathFile().toPath(), "unix:ino");
    var unchanged = updateLinks(first.manifest(), inputs, initial);
    write(edited, "new");
    var updated = updateLinks(unchanged, inputs,
        ImmutableMap.of(editedName, sha256("new"), stableName, sha256("stable")));
    assertThat(read(worker.getRelative("inputs/node_modules/pkg/edited"))).isEqualTo("new");
    assertThat(Files.getAttribute(worker.getChild("inputs").getPathFile().toPath(), "unix:ino"))
        .isEqualTo(rootIno);
    assertThat(Files.getAttribute(
        worker.getRelative("inputs/node_modules/pkg").getPathFile().toPath(), "unix:ino",
        java.nio.file.LinkOption.NOFOLLOW_LINKS)).isEqualTo(linkIno);
    assertThat(Files.getAttribute(worker.getRelative("inputs/pkg/stable").getPathFile().toPath(),
        "unix:ino")).isEqualTo(stableIno);
    assertThat(updateLinks(updated, inputs,
        ImmutableMap.of(editedName, sha256("new"), stableName, sha256("stable"))))
        .isNotNull();
    assertThrows(IOException.class, () -> updateLinks(first.manifest(), inputs, initial));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void stableLinkWithChangedMappedPathsUsesWholeTreeSwap() throws Exception {
    Path source = host.getChild("source");
    write(source, "file");
    PathFragment firstName = PathFragment.create("pkg/first");
    PathFragment secondName = PathFragment.create("pkg/second");
    PathFragment link = PathFragment.create("node_modules/pkg");
    SandboxInputs firstInputs = links(ImmutableMap.of(firstName, source),
        ImmutableMap.of(link, PathFragment.create("../pkg")));
    PreparedStage first = trustedFull(firstInputs, ImmutableMap.of(firstName, sha256("file")));
    Object rootIno = Files.getAttribute(worker.getChild("inputs").getPathFile().toPath(), "unix:ino");
    SandboxInputs nextInputs = links(ImmutableMap.of(secondName, source),
        ImmutableMap.of(link, PathFragment.create("../pkg")));
    var next = updateLinks(first.manifest(), nextInputs,
        ImmutableMap.of(secondName, sha256("file")));
    assertThat(Files.getAttribute(worker.getChild("inputs").getPathFile().toPath(), "unix:ino"))
        .isNotEqualTo(rootIno);
    assertThat(read(worker.getRelative("inputs/node_modules/pkg/second"))).isEqualTo("file");
    assertThat(worker.getRelative("inputs/pkg/first").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(updateLinks(next, nextInputs, ImmutableMap.of(secondName, sha256("file"))))
        .isNotNull();
  }

  @Test
  public void deeplyNestedRelativeLinkResolvesToSynthesizedDeclaredDirectory()
      throws Exception {
    Path source = host.getChild("source");
    write(source, "nested");
    PathFragment file = PathFragment.create("package/subdir/file");
    PathFragment link = PathFragment.create(
        "node_modules/.store/foo/node_modules/pkg/alias");
    SandboxInputs inputs = links(ImmutableMap.of(file, source), ImmutableMap.of(
        link, PathFragment.create("../../../../../package/subdir")));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(file, sha256("nested")));
    assertThat(read(worker.getRelative("inputs/node_modules/.store/foo/node_modules/pkg/alias/file")))
        .isEqualTo("nested");
    assertThat(updateLinks(first.manifest(), inputs, ImmutableMap.of(file, sha256("nested"))))
        .isNotNull();
  }

  @Test
  public void trustedLinksBindChangedTargetBytesAndRejectWrongDigest() throws Exception {
    Path source = host.getChild("source");
    write(source, "old");
    PathFragment target = PathFragment.create("package/file");
    PathFragment link = PathFragment.create("node_modules/entry");
    SandboxInputs inputs = links(ImmutableMap.of(target, source),
        ImmutableMap.of(link, PathFragment.create("../package/file")));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(target, sha256("old")));
    write(source, "new");
    assertThrows(IOException.class,
        () -> updateLinks(first.manifest(), inputs, ImmutableMap.of(target, sha256("wrong"))));
    assertThat(read(worker.getRelative("inputs/node_modules/entry"))).isEqualTo("old");
    var updated = updateLinks(first.manifest(), inputs, ImmutableMap.of(target, sha256("new")));
    assertThat(read(worker.getRelative("inputs/node_modules/entry"))).isEqualTo("new");
    assertThat(updateLinks(updated, inputs, ImmutableMap.of(target, sha256("new"))))
        .isNotNull();
  }

  @Test
  public void linkCanTargetDeferredWorkspaceFileAndBeAddedAfterFileOnlyStage()
      throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment sourceName = PathFragment.create("sources/file.ts");
    Path source = workspace.getRelative(sourceName);
    write(source, "workspace");
    Files.createSymbolicLink(host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, sourceName, source);
    PathFragment mapped = PathFragment.create("package/file.ts");
    SandboxInputs fileOnly = files(ImmutableMap.of(mapped, source));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(mapped, sha256("workspace"));
    PreparedStage first = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, fileOnly, digests, ImmutableMap.of(mapped, proof));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, first);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, first.stagedInputs());

    PathFragment alias = PathFragment.create("node_modules/entry");
    SandboxInputs withLink = links(ImmutableMap.of(mapped, source),
        ImmutableMap.of(alias, PathFragment.create("../package/file.ts")));
    var updated = DarwinCloneWorkerIncrementalInputs
        .updateStoppedInputsWithTrustedDigestsAndLinks(
            true, base, worker, host, first.manifest(), withLink, digests,
            ImmutableMap.of(mapped, proof));
    assertThat(read(worker.getRelative("inputs/node_modules/entry"))).isEqualTo("workspace");
    assertThat(DarwinCloneWorkerIncrementalInputs
        .updateStoppedInputsWithTrustedDigestsAndLinks(
            true, base, worker, host, updated, withLink, digests,
            ImmutableMap.of(mapped, proof))).isNotNull();
  }

  @Test
  public void stableLinkReplacesWorkspaceBackedTargetWithoutSwappingInputs() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment sourceName = PathFragment.create("sources/file.ts");
    Path source = workspace.getRelative(sourceName);
    write(source, "old");
    Path alias = host.getChild("sources");
    Files.createSymbolicLink(alias.getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, sourceName, source);
    PathFragment mapped = PathFragment.create("package/file.ts");
    PathFragment link = PathFragment.create("node_modules/entry");
    SandboxInputs inputs = links(ImmutableMap.of(mapped, source),
        ImmutableMap.of(link, PathFragment.create("../package/file.ts")));
    PreparedStage first = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, ImmutableMap.of(mapped, sha256("old")),
        ImmutableMap.of(mapped, proof));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, first);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, first.stagedInputs());
    Object rootIno = Files.getAttribute(worker.getChild("inputs").getPathFile().toPath(), "unix:ino");

    write(source, "new");
    alias.delete();
    Files.createSymbolicLink(alias.getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource refreshed = WorkspaceSource.capture(host, workspace, sourceName, source);
    var updated = DarwinCloneWorkerIncrementalInputs
        .updateStoppedInputsWithTrustedDigestsAndLinks(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(mapped, sha256("new")), ImmutableMap.of(mapped, refreshed));
    assertThat(read(worker.getRelative("inputs/node_modules/entry"))).isEqualTo("new");
    assertThat(Files.getAttribute(worker.getChild("inputs").getPathFile().toPath(), "unix:ino"))
        .isEqualTo(rootIno);
    assertThat(DarwinCloneWorkerIncrementalInputs
        .updateStoppedInputsWithTrustedDigestsAndLinks(
            true, base, worker, host, updated, inputs,
            ImmutableMap.of(mapped, sha256("new")), ImmutableMap.of(mapped, refreshed)))
        .isNotNull();
  }

  @Test
  public void trustedLinksRejectEscapeCyclesAndUndeclaredTargets() throws Exception {
    Path source = host.getChild("source");
    write(source, "safe");
    PathFragment file = PathFragment.create("package/file");
    PathFragment alias = PathFragment.create("node_modules/alias");
    Map<PathFragment, Path> sources = ImmutableMap.of(file, source);
    Map<PathFragment, byte[]> digests = ImmutableMap.of(file, sha256("safe"));
    for (String target : new String[] {
        "../../../../host/source", "../missing", "../package/file/child", "alias",
        "/private/etc/passwd"}) {
      assertThrows(IOException.class, () ->
          DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
              true, base, worker, host,
              links(sources, ImmutableMap.of(alias, PathFragment.create(target))), digests));
      assertThat(base.getDirectoryEntries()).containsExactly(worker);
    }
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
            true, base, worker, host,
            links(sources, ImmutableMap.of(
                PathFragment.create("package"), PathFragment.create("file"))), digests));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void trustedLinksRejectNonUtf8TargetBeforeStaging() throws Exception {
    Path source = host.getChild("source");
    write(source, "safe");
    PathFragment file = PathFragment.create("package/file");
    PathFragment alias = PathFragment.create("node_modules/alias");
    SandboxInputs inputs = links(ImmutableMap.of(file, source), ImmutableMap.of(
        alias, PathFragment.create("../package/\u00ff")));
    assertThrows(IOException.class, () -> trustedFull(inputs, ImmutableMap.of(file, sha256("safe"))));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void trustedLinksRejectOversizedTargetBeforeStaging() throws Exception {
    Path source = host.getChild("source");
    write(source, "safe");
    PathFragment file = PathFragment.create("package/file");
    PathFragment alias = PathFragment.create("node_modules/alias");
    String oversizedTarget = "../package/" + ("a".repeat(180) + "/").repeat(23) + "file";
    SandboxInputs inputs = links(ImmutableMap.of(file, source), ImmutableMap.of(
        alias, PathFragment.create(oversizedTarget)));
    assertThrows(IOException.class, () -> trustedFull(inputs, ImmutableMap.of(file, sha256("safe"))));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void stoppedLinkReuseRejectsChangedTextOrUnexpectedPrivateTree() throws Exception {
    Path source = host.getChild("source");
    Path secret = host.getChild("secret");
    write(source, "safe");
    write(secret, "host-only");
    PathFragment file = PathFragment.create("package/file");
    PathFragment alias = PathFragment.create("node_modules/alias");
    Map<PathFragment, byte[]> digests = ImmutableMap.of(file, sha256("safe"));
    SandboxInputs inputs = links(ImmutableMap.of(file, source),
        ImmutableMap.of(alias, PathFragment.create("../package/file")));
    PreparedStage first = trustedFull(inputs, digests);
    Path privateLink = worker.getRelative("inputs/node_modules/alias");
    privateLink.delete();
    privateLink.createSymbolicLink(secret.asFragment());
    assertThrows(IOException.class, () -> updateLinks(first.manifest(), inputs, digests));
    assertThat(read(secret)).isEqualTo("host-only");
    privateLink.delete();
    privateLink.createSymbolicLink(PathFragment.create("../package/file"));
    assertThrows(IOException.class, () -> updateLinks(first.manifest(), inputs, digests));
    PreparedStage fresh = trustedFull(inputs, digests);
    write(worker.getRelative("inputs/node_modules/unexpected"), "extra");
    assertThrows(IOException.class, () -> updateLinks(fresh.manifest(), inputs, digests));
    assertThat(read(secret)).isEqualTo("host-only");
  }

  @Test
  public void stoppedLinkReuseRejectsSymlinkedWorkerAncestor() throws Exception {
    Path source = host.getChild("source");
    write(source, "safe");
    PathFragment file = PathFragment.create("package/file");
    PathFragment alias = PathFragment.create("node_modules/alias");
    Map<PathFragment, byte[]> digests = ImmutableMap.of(file, sha256("safe"));
    SandboxInputs inputs = links(ImmutableMap.of(file, source),
        ImmutableMap.of(alias, PathFragment.create("../package/file")));
    PreparedStage first = trustedFull(inputs, digests);

    Path relocated = base.getChild("relocated-worker");
    worker.renameTo(relocated);
    worker.createSymbolicLink(relocated.asFragment());
    assertThrows(IOException.class, () -> updateLinks(first.manifest(), inputs, digests));
    assertThat(read(source)).isEqualTo("safe");
  }

  @Test
  public void stoppedLinkUpdateRejectsSymlinkedWorkerAncestorBeforeMovingFile() throws Exception {
    Path source = host.getChild("source");
    write(source, "old");
    PathFragment file = PathFragment.create("package/file");
    PathFragment alias = PathFragment.create("node_modules/alias");
    SandboxInputs inputs = links(ImmutableMap.of(file, source), ImmutableMap.of(
        alias, PathFragment.create("../package/file")));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(file, sha256("old")));

    Path relocated = base.getChild("relocated-worker");
    worker.renameTo(relocated);
    worker.createSymbolicLink(relocated.asFragment());
    write(source, "new");
    assertThrows(IOException.class,
        () -> updateLinks(first.manifest(), inputs, ImmutableMap.of(file, sha256("new"))));
    assertThat(read(relocated.getRelative("inputs/package/file"))).isEqualTo("old");
    assertThat(read(source)).isEqualTo("new");
  }

  @Test
  public void stoppedLinkReuseResolvesChainedDirectoryAndFileLinks() throws Exception {
    Path source = host.getChild("source");
    write(source, "safe");
    PathFragment file = PathFragment.create("package/file");
    PathFragment directoryLink = PathFragment.create("node_modules/package");
    PathFragment fileLink = PathFragment.create("node_modules/entry");
    Map<PathFragment, byte[]> digests = ImmutableMap.of(file, sha256("safe"));
    SandboxInputs inputs = links(ImmutableMap.of(file, source), ImmutableMap.of(
        directoryLink, PathFragment.create("../package"),
        fileLink, PathFragment.create("package/file")));
    PreparedStage first = trustedFull(inputs, digests);

    var reused = updateLinks(first.manifest(), inputs, digests);
    assertThat(read(worker.getRelative("inputs/node_modules/entry"))).isEqualTo("safe");
    assertThat(updateLinks(reused, inputs, digests)).isNotNull();
  }

  @Test
  public void stoppedLinkReuseResolvesUtf8MappedPaths() throws Exception {
    Path source = host.getChild("source");
    write(source, "safe");
    String directory = new String("caf\u00e9".getBytes(UTF_8),
        java.nio.charset.StandardCharsets.ISO_8859_1);
    PathFragment file = PathFragment.create("package/" + directory + "/file");
    PathFragment link = PathFragment.create("node_modules/entry");
    Map<PathFragment, byte[]> digests = ImmutableMap.of(file, sha256("safe"));
    SandboxInputs inputs = links(ImmutableMap.of(file, source), ImmutableMap.of(
        link, PathFragment.create("../package/" + directory + "/file")));
    PreparedStage first = trustedFull(inputs, digests);

    assertThat(updateLinks(first.manifest(), inputs, digests)).isNotNull();
    assertThat(read(worker.getRelative("inputs/node_modules/entry"))).isEqualTo("safe");
  }

  @Test
  public void stoppedLinkReuseAuthenticatesOldPrivateFileBeforeSwap() throws Exception {
    Path source = host.getChild("source");
    write(source, "original");
    PathFragment file = PathFragment.create("package/file");
    PathFragment link = PathFragment.create("node_modules/entry");
    SandboxInputs inputs = links(ImmutableMap.of(file, source),
        ImmutableMap.of(link, PathFragment.create("../package/file")));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(file, sha256("original"));
    PreparedStage first = trustedFull(inputs, digests);
    write(worker.getRelative("inputs/package/file"), "tampered");
    assertThrows(IOException.class, () -> updateLinks(first.manifest(), inputs, digests));
    assertThat(read(source)).isEqualTo("original");
    assertThat(read(worker.getRelative("inputs/node_modules/entry"))).isEqualTo("tampered");
  }

  @Test
  public void stableLinkReuseRejectsTamperedUnchangedFileBeforeMovingChangedFile()
      throws Exception {
    Path edited = host.getChild("edited");
    Path stable = host.getChild("stable");
    write(edited, "old");
    write(stable, "stable");
    PathFragment editedName = PathFragment.create("pkg/edited");
    PathFragment stableName = PathFragment.create("pkg/stable");
    PathFragment alias = PathFragment.create("node_modules/pkg");
    SandboxInputs inputs = links(
        ImmutableMap.of(editedName, edited, stableName, stable),
        ImmutableMap.of(alias, PathFragment.create("../pkg")));
    PreparedStage first =
        trustedFull(inputs,
            ImmutableMap.of(editedName, sha256("old"), stableName, sha256("stable")));

    write(worker.getRelative("inputs/pkg/stable"), "unsafe");
    write(edited, "new");
    assertThrows(IOException.class, () ->
        updateLinks(first.manifest(), inputs,
            ImmutableMap.of(editedName, sha256("new"), stableName, sha256("stable"))));
    assertThat(read(worker.getRelative("inputs/node_modules/pkg/edited"))).isEqualTo("old");
    assertThat(read(worker.getRelative("inputs/node_modules/pkg/stable"))).isEqualTo("unsafe");
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void trustedWorkspaceSourceClonesDirectlyAndReplacesEditedBytes() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment name = PathFragment.create("sources/entry.ts");
    Path source = workspace.getRelative(name);
    write(source, "old");
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, name, source);
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage first = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, ImmutableMap.of(name, sha256("old")),
        ImmutableMap.of(name, proof));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, null, first);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, first.stagedInputs());
    assertThat(read(worker.getRelative("inputs/sources/entry.ts"))).isEqualTo("old");

    write(source, "new");
    host.getChild("sources").delete();
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource refreshed = WorkspaceSource.capture(host, workspace, name, source);
    var updated = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, first.manifest(), inputs,
        ImmutableMap.of(name, sha256("new")), ImmutableMap.of(name, refreshed));
    assertThat(updated).isNotNull();
    assertThat(read(worker.getRelative("inputs/sources/entry.ts"))).isEqualTo("new");
    assertThat(source.isSymbolicLink()).isFalse();
  }

  @Test
  public void trustedWorkspaceSourceRejectsDigestMismatchAndSwappedAlias() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment name = PathFragment.create("sources/entry.ts");
    Path source = workspace.getRelative(name);
    write(source, "old");
    Path alias = host.getChild("sources");
    Files.createSymbolicLink(
        alias.getPathFile().toPath(), workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, name, source);
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
            true, base, worker, host, inputs, ImmutableMap.of(name, sha256("wrong")),
            ImmutableMap.of(name, proof)));
    PreparedStage first = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, ImmutableMap.of(name, sha256("old")),
        ImmutableMap.of(name, proof));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, null, first);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, first.stagedInputs());

    write(source, "new");
    alias.delete();
    Path other = host.getParentDirectory().getChild("other");
    write(other.getRelative(name), "host-only");
    Files.createSymbolicLink(
        alias.getPathFile().toPath(), other.getChild("sources").getPathFile().toPath());
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(name, sha256("new")), ImmutableMap.of(name, proof)));
    assertThat(read(worker.getRelative("inputs/sources/entry.ts"))).isEqualTo("old");
    assertThat(read(other.getRelative(name))).isEqualTo("host-only");
  }

  @Test
  public void rootWorkspaceSourceClonesAndRefreshesWithoutFollowingHostLinks() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment name = PathFragment.create(".swcrc");
    Path source = workspace.getChild(".swcrc");
    Path alias = host.getChild(".swcrc");
    write(source, "old");
    Files.createSymbolicLink(alias.getPathFile().toPath(), source.getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, name, source);
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage first = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, ImmutableMap.of(name, sha256("old")),
        ImmutableMap.of(name, proof));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, first);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, first.stagedInputs());
    Path privateConfig = worker.getRelative("inputs/.swcrc");
    assertThat(privateConfig.isSymbolicLink()).isFalse();
    assertThat(read(privateConfig)).isEqualTo("old");
    assertThat(Files.getAttribute(privateConfig.getPathFile().toPath(), "unix:ino"))
        .isNotEqualTo(Files.getAttribute(source.getPathFile().toPath(), "unix:ino"));

    write(source, "new");
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(name, sha256("wrong")), ImmutableMap.of(name, proof)));
    assertThat(read(privateConfig)).isEqualTo("old");
    var updated = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, first.manifest(), inputs,
        ImmutableMap.of(name, sha256("new")), ImmutableMap.of(name, proof));
    assertThat(updated).isNotNull();
    assertThat(read(privateConfig)).isEqualTo("new");

    Path secret = host.getParentDirectory().getChild("secret");
    write(secret, "host-only");
    alias.delete();
    Files.createSymbolicLink(alias.getPathFile().toPath(), secret.getPathFile().toPath());
    assertThrows(IOException.class, proof::verify);
    assertThrows(IOException.class, () -> WorkspaceSource.capture(host, workspace, name, source));
    assertThat(read(privateConfig)).isEqualTo("new");
    assertThat(read(secret)).isEqualTo("host-only");

    alias.delete();
    Files.createSymbolicLink(alias.getPathFile().toPath(), source.getPathFile().toPath());
    source.delete();
    Files.createSymbolicLink(source.getPathFile().toPath(), secret.getPathFile().toPath());
    assertThrows(IOException.class, () -> WorkspaceSource.capture(host, workspace, name, source));
    assertThat(read(privateConfig)).isEqualTo("new");
  }

  @Test
  public void workspaceSourceRejectsNestedAndHostFileLinks() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment name = PathFragment.create("sources/nested/entry.ts");
    Path source = workspace.getRelative(name);
    write(source, "original");
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    assertThat(WorkspaceSource.capture(host, workspace, name, source)).isNotNull();
    Path nested = workspace.getRelative("sources/nested");
    nested.getRelative("entry.ts").delete();
    nested.delete();
    Path outside = host.getParentDirectory().getChild("outside");
    write(outside.getChild("entry.ts"), "secret");
    Files.createSymbolicLink(nested.getPathFile().toPath(), outside.getPathFile().toPath());
    assertThrows(IOException.class, () -> WorkspaceSource.capture(
        host, workspace, name, source));
    nested.delete();
    nested.createDirectory();
    Files.createSymbolicLink(
        source.getPathFile().toPath(), outside.getChild("entry.ts").getPathFile().toPath());
    assertThrows(IOException.class, () -> WorkspaceSource.capture(host, workspace, name, source));
  }

  @Test
  public void workspaceSourceSupportsDistinctMappedDestination() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment sourceName = PathFragment.create("sources/entry.ts");
    PathFragment destination = PathFragment.create("mapped/entry.ts");
    Path source = workspace.getRelative(sourceName);
    write(source, "mapped");
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, sourceName, source);
    PreparedStage stage = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, files(ImmutableMap.of(destination, source)),
        ImmutableMap.of(destination, sha256("mapped")), ImmutableMap.of(destination, proof));
    assertThat(read(stage.stagedInputs().getRelative(destination))).isEqualTo("mapped");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage.stagedInputs());
  }

  @Test
  public void largeWorkspaceStageChecksAllParallelClonesAndCleansUpOnBadDigest()
      throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    workspace.getChild("sources").createDirectory();
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    var group = DarwinCloneWorkerInputs.WorkspaceSource.CaptureGroup.capture(
        host, workspace, PathFragment.create("sources/input_0.ts"));
    var files = ImmutableMap.<PathFragment, Path>builderWithExpectedSize(1024);
    var proofs = ImmutableMap.<PathFragment, WorkspaceSource>builderWithExpectedSize(1024);
    var digests = ImmutableMap.<PathFragment, byte[]>builderWithExpectedSize(1024);
    for (int i = 0; i < 1024; i++) {
      PathFragment sourceName = PathFragment.create("sources/input_" + i + ".ts");
      PathFragment destination = PathFragment.create("mapped/input_" + i + ".ts");
      Path source = workspace.getRelative(sourceName);
      write(source, "value-" + i);
      files.put(destination, source);
      proofs.put(destination, group.captureSource(sourceName, source));
      digests.put(destination, sha256("value-" + i));
    }
    SandboxInputs inputs = files(files.buildOrThrow());
    ImmutableMap<PathFragment, WorkspaceSource> workspaceSources = proofs.buildOrThrow();
    ImmutableMap<PathFragment, byte[]> expected = digests.buildOrThrow();
    PreparedStage stage = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, expected, workspaceSources);
    assertThat(read(stage.stagedInputs().getRelative("mapped/input_0.ts"))).isEqualTo("value-0");
    assertThat(read(stage.stagedInputs().getRelative("mapped/input_1023.ts")))
        .isEqualTo("value-1023");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage.stagedInputs());

    Path extraLink = workspace.getRelative("sources/extra-hardlink.ts");
    Files.createLink(
        extraLink.getPathFile().toPath(),
        workspace.getRelative("sources/input_0.ts").getPathFile().toPath());
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
            base, worker, host, inputs, workspaceSources));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
    extraLink.delete();

    var wrong = ImmutableMap.<PathFragment, byte[]>builderWithExpectedSize(1024);
    for (var item : expected.entrySet()) {
      wrong.put(item.getKey(), item.getKey().equals(PathFragment.create("mapped/input_0.ts"))
          ? sha256("incorrect") : item.getValue());
    }
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
            true, base, worker, host, inputs, wrong.buildOrThrow(), workspaceSources));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void sharedWorkspaceAliasRejectsNestedLinksAndRechecksAlias() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment firstName = PathFragment.create("sources/first.ts");
    PathFragment secondName = PathFragment.create("sources/nested/second.ts");
    Path first = workspace.getRelative(firstName);
    Path second = workspace.getRelative(secondName);
    write(first, "first");
    write(second, "second");
    Path alias = host.getChild("sources");
    Files.createSymbolicLink(
        alias.getPathFile().toPath(), workspace.getChild("sources").getPathFile().toPath());

    var group = DarwinCloneWorkerInputs.WorkspaceSource.CaptureGroup.capture(
        host, workspace, firstName);
    WorkspaceSource firstProof = group.captureSource(firstName, first);
    WorkspaceSource secondProof = group.captureSource(secondName, second);
    assertThat(firstProof.aliasIno()).isEqualTo(secondProof.aliasIno());
    group.verify();

    Path nested = workspace.getRelative("sources/nested");
    second.delete();
    nested.delete();
    Path outside = host.getParentDirectory().getChild("outside");
    write(outside.getChild("second.ts"), "host-only");
    Files.createSymbolicLink(nested.getPathFile().toPath(), outside.getPathFile().toPath());
    assertThrows(IOException.class, () -> group.captureSource(secondName, second));

    alias.delete();
    Files.createSymbolicLink(alias.getPathFile().toPath(), outside.getPathFile().toPath());
    assertThrows(IOException.class, group::verify);
  }

  @Test
  public void workspaceSourceCannotCloneFromWorkerBase() throws Exception {
    PathFragment name = PathFragment.create("sources/entry.ts");
    Path source = worker.getRelative(name);
    write(source, "private");
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        worker.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, worker, name, source);
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
            base, worker, host, files(ImmutableMap.of(name, source)),
            ImmutableMap.of(name, proof)));
    assertThat(read(source)).isEqualTo("private");
  }

  @Test
  public void siblingWorkspaceSourcesRejectInconsistentAliasIdentity() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment firstName = PathFragment.create("sources/first.ts");
    PathFragment secondName = PathFragment.create("sources/second.ts");
    Path first = workspace.getRelative(firstName);
    Path second = workspace.getRelative(secondName);
    write(first, "first");
    write(second, "second");
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, firstName, first);
    WorkspaceSource sibling = WorkspaceSource.capture(host, workspace, secondName, second);
    WorkspaceSource forged = new WorkspaceSource(
        sibling.workspaceRoot(), sibling.relative(), sibling.alias(), sibling.physical(),
        sibling.rootDev(), sibling.rootIno(), sibling.aliasDev(), sibling.aliasIno() + 1,
        sibling.aliasCtime());
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
            true, base, worker, host,
            files(ImmutableMap.of(firstName, first, secondName, second)),
            ImmutableMap.of(firstName, sha256("first"), secondName, sha256("second")),
            ImmutableMap.of(firstName, proof, secondName, forged)));
  }

  @Test
  public void stoppedUpdateReplacesOnlyChangedFilesAndBindsTheActiveTree() throws Exception {
    Path changed = host.getChild("changed");
    Path stable = host.getChild("stable");
    write(changed, "old");
    write(stable, "stable");
    PathFragment changedName = PathFragment.create("dir/changed");
    PathFragment stableName = PathFragment.create("dir/stable");
    SandboxInputs inputs = files(ImmutableMap.of(changedName, changed, stableName, stable));
    PreparedStage first = trustedFull(
        inputs, ImmutableMap.of(changedName, sha256("old"), stableName, sha256("stable")));
    Object stableNode = Files.getAttribute(
        worker.getRelative("inputs/dir/stable").getPathFile().toPath(), "unix:ino");

    write(changed, "new");
    var updated = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, first.manifest(), inputs,
        ImmutableMap.of(changedName, sha256("new"), stableName, sha256("stable")));
    assertThat(read(worker.getRelative("inputs/dir/changed"))).isEqualTo("new");
    assertThat(Files.getAttribute(
        worker.getRelative("inputs/dir/stable").getPathFile().toPath(), "unix:ino"))
        .isEqualTo(stableNode);
    assertThat(DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, updated, inputs,
        ImmutableMap.of(changedName, sha256("new"), stableName, sha256("stable"))))
        .isNotNull();
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(changedName, sha256("new"), stableName, sha256("stable"))));
  }

  @Test
  public void stoppedUpdateRejectsIncorrectDigestWithoutChangingPublishedInputs() throws Exception {
    Path changed = host.getChild("changed");
    write(changed, "old");
    PathFragment name = PathFragment.create("dir/changed");
    SandboxInputs inputs = files(ImmutableMap.of(name, changed));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(name, sha256("old")));

    write(changed, "new");
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(name, sha256("incorrect"))));
    assertThat(read(worker.getRelative("inputs/dir/changed"))).isEqualTo("old");
  }

  @Test
  public void stoppedUpdateRejectsReplacedUnchangedPrivateInode() throws Exception {
    Path changed = host.getChild("changed");
    Path stable = host.getChild("stable");
    write(changed, "old");
    write(stable, "stable");
    PathFragment changedName = PathFragment.create("dir/changed");
    PathFragment stableName = PathFragment.create("dir/stable");
    SandboxInputs inputs = files(ImmutableMap.of(changedName, changed, stableName, stable));
    PreparedStage first = trustedFull(
        inputs, ImmutableMap.of(changedName, sha256("old"), stableName, sha256("stable")));

    Path privateStable = worker.getRelative("inputs/dir/stable");
    privateStable.delete();
    write(privateStable, "stable");
    write(changed, "new");
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(changedName, sha256("new"), stableName, sha256("stable"))));
  }

  @Test
  public void stoppedUpdateRejectsInPlaceChangeToUnchangedPrivateFile() throws Exception {
    Path changed = host.getChild("changed");
    Path stable = host.getChild("stable");
    write(changed, "old");
    write(stable, "stable");
    PathFragment changedName = PathFragment.create("dir/changed");
    PathFragment stableName = PathFragment.create("dir/stable");
    SandboxInputs inputs = files(ImmutableMap.of(changedName, changed, stableName, stable));
    PreparedStage first = trustedFull(inputs,
        ImmutableMap.of(changedName, sha256("old"), stableName, sha256("stable")));
    Path privateStable = worker.getRelative("inputs/dir/stable");
    Object inode = Files.getAttribute(privateStable.getPathFile().toPath(), "unix:ino");

    write(privateStable, "unsafe");
    assertThat(Files.getAttribute(privateStable.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(inode);
    write(changed, "new");
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(changedName, sha256("new"), stableName, sha256("stable"))));
    assertThat(read(stable)).isEqualTo("stable");
  }

  @Test
  public void stoppedUpdateRejectsUnmanifestedParentOfAddedFile() throws Exception {
    Path original = host.getChild("original");
    Path added = host.getChild("added");
    write(original, "original");
    write(added, "added");
    PathFragment firstName = PathFragment.create("dir/original");
    PathFragment addedName = PathFragment.create("newdir/added");
    SandboxInputs firstInputs = files(ImmutableMap.of(firstName, original));
    PreparedStage first = trustedFull(firstInputs, ImmutableMap.of(firstName, sha256("original")));
    worker.getRelative("inputs/newdir").createDirectory();

    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(),
            files(ImmutableMap.of(firstName, original, addedName, added)),
            ImmutableMap.of(firstName, sha256("original"), addedName, sha256("added"))));
    assertThat(worker.getRelative("inputs/newdir/added").exists()).isFalse();
  }

  @Test
  public void stoppedUpdateRejectsPriorDirectoryMetadataDrift() throws Exception {
    Path changed = host.getChild("changed");
    write(changed, "old");
    PathFragment name = PathFragment.create("dir/changed");
    SandboxInputs inputs = files(ImmutableMap.of(name, changed));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(name, sha256("old")));
    Path rogue = worker.getRelative("inputs/dir/rogue");
    write(rogue, "unexpected");
    rogue.delete();
    write(changed, "new");

    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(name, sha256("new"))));
    assertThat(read(worker.getRelative("inputs/dir/changed"))).isEqualTo("old");
  }

  @Test
  public void stoppedUpdateRejectsPrivateInputLinkWithoutTouchingHostFile() throws Exception {
    Path source = host.getChild("source");
    Path secret = host.getChild("secret");
    write(source, "old");
    write(secret, "host-only");
    PathFragment name = PathFragment.create("dir/input");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(name, sha256("old")));
    Path privateFile = worker.getRelative("inputs/dir/input");
    privateFile.delete();
    Files.createSymbolicLink(privateFile.getPathFile().toPath(), secret.getPathFile().toPath());

    write(source, "new");
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(name, sha256("new"))));
    assertThat(read(secret)).isEqualTo("host-only");
    assertThat(privateFile.isSymbolicLink()).isTrue();
  }

  @Test
  public void trustedStageRejectsHardlinkedSource() throws Exception {
    Path source = host.getChild("input");
    write(source, "declared");
    Files.createLink(host.getChild("alias").getPathFile().toPath(), source.getPathFile().toPath());
    PathFragment name = PathFragment.create("input");

    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
            true, base, worker, host, files(ImmutableMap.of(name, source)),
            ImmutableMap.of(name, sha256("declared"))));
  }

  @Test
  public void publishPreparedBindsTheExactStageAndPreviousActiveTree() throws Exception {
    Path source = host.getChild("input");
    write(source, "old");
    PathFragment name = PathFragment.create("input");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage first = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, ImmutableMap.of(name, sha256("old")));
    PreparedStage other = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, ImmutableMap.of(name, sha256("old")));

    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, null, new PreparedStage(other.stagedInputs(), first.manifest())));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, first);
    assertThat(read(worker.getRelative("inputs/input"))).isEqualTo("old");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, first.stagedInputs());

    write(source, "new");
    PreparedStage changed = trustedNext(
        first, inputs, ImmutableMap.of(name, sha256("new")));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, other.manifest(), changed));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, first.manifest(), changed);
    assertThat(read(worker.getRelative("inputs/input"))).isEqualTo("new");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, changed.stagedInputs());
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, other.stagedInputs());
  }

  @Test
  public void trustedSameStampReusesImmutableInput() throws Exception {
    Path source = host.getChild("input");
    write(source, "unchanged");
    PathFragment name = PathFragment.create("dir/input");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(name, sha256("unchanged"));
    PreparedStage previous = trustedFull(inputs, digests);

    PreparedStage stage = trustedNext(previous, inputs, digests);
    assertThat(read(stage.stagedInputs().getRelative(name))).isEqualTo("unchanged");
    assertThat(read(worker.getRelative("inputs/dir/input"))).isEqualTo("unchanged");
    DarwinCloneWorkerInputSwap.publish(base, worker, stage.stagedInputs());
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage.stagedInputs());
    assertThat(read(trustedNext(stage, inputs, digests).stagedInputs().getRelative(name)))
        .isEqualTo("unchanged");
  }

  @Test
  public void conservativeTrustedSnapshotStillChecksAndBindsForNextRequest() throws Exception {
    Path source = host.getChild("input");
    write(source, "original");
    PathFragment name = PathFragment.create("dir/input");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(name, sha256("original")));

    PreparedStage conservative =
        DarwinCloneWorkerIncrementalInputs.stageIncrementallyWithTrustedDigestsConservative(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(name, sha256("original")));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, first.manifest(), conservative);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, conservative.stagedInputs());

    write(source, "changed");
    PreparedStage next = trustedNext(
        conservative, inputs, ImmutableMap.of(name, sha256("changed")));
    assertThat(read(next.stagedInputs().getRelative(name))).isEqualTo("changed");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, next.stagedInputs());
  }

  @Test
  public void trustedChangedDigestAndSourceMustCloneAndMatchMetadata() throws Exception {
    Path first = host.getChild("first");
    Path second = host.getChild("second");
    write(first, "original");
    write(second, "new data");
    PathFragment name = PathFragment.create("input");
    PreparedStage previous = trustedFull(
        files(ImmutableMap.of(name, first)), ImmutableMap.of(name, sha256("original")));
    SandboxInputs switched = files(ImmutableMap.of(name, second));

    assertThrows(IOException.class, () -> trustedNext(
        previous, files(ImmutableMap.of(name, first)),
        ImmutableMap.of(name, sha256("different"))));
    assertThrows(IOException.class, () -> trustedNext(
        previous, switched, ImmutableMap.of(name, sha256("original"))));
    PreparedStage replaced = trustedNext(
        previous, switched, ImmutableMap.of(name, sha256("new data")));
    assertThat(read(replaced.stagedInputs().getChild("input"))).isEqualTo("new data");
    DarwinCloneWorkerInputSwap.publish(base, worker, replaced.stagedInputs());
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, replaced.stagedInputs());
    write(second, "updated!");
    assertThrows(IOException.class, () -> trustedNext(
        replaced, switched, ImmutableMap.of(name, sha256("new data"))));
    assertThat(read(trustedNext(
        replaced, switched, ImmutableMap.of(name, sha256("updated!")))
        .stagedInputs().getChild("input"))).isEqualTo("updated!");
  }

  @Test
  public void trustedDroppedPathRemovesFileAndParent() throws Exception {
    Path source = host.getChild("input");
    write(source, "old");
    PathFragment name = PathFragment.create("gone/input");
    PreparedStage previous = trustedFull(
        files(ImmutableMap.of(name, source)), ImmutableMap.of(name, sha256("old")));

    PreparedStage stage = trustedNext(previous, SandboxInputs.getEmptyInputs(), ImmutableMap.of());
    assertThat(stage.stagedInputs().getChild("gone").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(worker.getRelative("inputs/gone/input"))).isEqualTo("old");
  }

  @Test
  public void trustedAddedPathRequiresMatchingPrivateBytes() throws Exception {
    PreparedStage previous = trustedFull(SandboxInputs.getEmptyInputs(), ImmutableMap.of());
    Path source = host.getChild("added");
    write(source, "added");
    PathFragment name = PathFragment.create("new/added");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    assertThrows(IOException.class, () -> trustedNext(
        previous, inputs, ImmutableMap.of(name, sha256("wrong"))));
    assertThat(read(trustedNext(previous, inputs, ImmutableMap.of(name, sha256("added")))
        .stagedInputs().getRelative(name))).isEqualTo("added");
  }

  @Test
  public void trustedRejectsSourceSymlinkAndPrivateMutation() throws Exception {
    Path source = host.getChild("input");
    write(source, "trusted");
    PathFragment name = PathFragment.create("dir/input");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(name, sha256("trusted"));
    PreparedStage previous = trustedFull(inputs, digests);
    Path alias = host.getChild("alias");
    alias.createSymbolicLink(source.asFragment());
    assertThrows(IOException.class, () -> trustedNext(
        previous, files(ImmutableMap.of(name, alias)), digests));

    write(worker.getRelative("inputs/dir/input"), "tamper!");
    assertThrows(IOException.class, () -> trustedNext(previous, inputs, digests));
    assertThat(read(source)).isEqualTo("trusted");
  }

  @Test
  public void trustedRejectsPrivateTopologyAndMissingDigest() throws Exception {
    Path source = host.getChild("input");
    write(source, "trusted");
    PathFragment name = PathFragment.create("dir/input");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(name, sha256("trusted"));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .stageFullWithTrustedDigests(true, base, worker, host, inputs, ImmutableMap.of()));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .stageFullWithTrustedDigests(true, base, worker, host, inputs,
            ImmutableMap.of(name, sha256("not trusted"))));
    PreparedStage previous = trustedFull(inputs, digests);
    assertThrows(IOException.class, () -> trustedNext(previous, inputs, ImmutableMap.of()));
    write(worker.getRelative("inputs/dir/extra"), "extra");
    assertThrows(IOException.class, () -> trustedNext(previous, inputs, digests));
    worker.getRelative("inputs/dir/extra").delete();
    Path secret = host.getChild("secret");
    write(secret, "secret");
    worker.getRelative("inputs/dir/input").delete();
    worker.getRelative("inputs/dir/input").createSymbolicLink(secret.asFragment());
    assertThrows(IOException.class, () -> trustedNext(previous, inputs, digests));
    assertThat(read(secret)).isEqualTo("secret");
  }

  @Test
  public void editsOneFileWithoutRecloningUnchangedInput() throws Exception {
    Path first = host.getChild("first");
    Path second = host.getChild("second");
    write(first, "old");
    write(second, "keep");
    SandboxInputs inputs = files(ImmutableMap.of(
        PathFragment.create("dir/first"), first, PathFragment.create("dir/second"), second));
    PreparedStage previous = full(inputs);
    long oldInode = ((Number) Files.getAttribute(
        worker.getRelative("inputs/dir/second").getPathFile().toPath(), "unix:ino")).longValue();
    write(first, "new");

    PreparedStage next = next(previous, inputs);
    Path stage = next.stagedInputs();
    assertThat(read(stage.getRelative("dir/first"))).isEqualTo("new");
    assertThat(read(stage.getRelative("dir/second"))).isEqualTo("keep");
    assertThat(((Number) Files.getAttribute(
        stage.getRelative("dir/second").getPathFile().toPath(), "unix:ino")).longValue())
        .isNotEqualTo(oldInode);
    assertThat(read(worker.getRelative("inputs/dir/first"))).isEqualTo("old");
    DarwinCloneWorkerInputSwap.publish(base, worker, stage);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage);
    Path repeated = next(next, inputs).stagedInputs();
    assertThat(read(repeated.getRelative("dir/first"))).isEqualTo("new");
  }

  @Test
  public void removesDroppedInputAndItsEmptyParent() throws Exception {
    Path old = host.getChild("old");
    write(old, "old");
    PreparedStage previous = full(files(ImmutableMap.of(PathFragment.create("gone/old"), old)));

    Path stage = next(previous, SandboxInputs.getEmptyInputs()).stagedInputs();
    assertThat(stage.getChild("gone").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(worker.getRelative("inputs/gone/old"))).isEqualTo("old");
  }

  @Test
  public void addsNewFileUnderNewParent() throws Exception {
    PreparedStage previous = full(SandboxInputs.getEmptyInputs());
    Path added = host.getChild("added");
    write(added, "new");

    Path stage = next(previous, files(ImmutableMap.of(
        PathFragment.create("new-parent/added"), added))).stagedInputs();
    assertThat(read(stage.getRelative("new-parent/added"))).isEqualTo("new");
    assertThat(worker.getRelative("inputs/new-parent").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void moveRejectsSubstitutedStageParent() throws Exception {
    Path donor = base.getChild(".bazel-clone-worker-inputs-stage-donor");
    Path stage = base.getChild(".bazel-clone-worker-inputs-stage-target");
    donor.createDirectory();
    stage.createDirectory();
    write(donor.getRelative("dir/input"), "private");
    Path outside = host.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("input"), "outside");
    stage.getChild("dir").createSymbolicLink(outside.asFragment());

    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs.moveNofollow(
        base, donor, stage, PathFragment.create("dir/input")));
    assertThat(read(outside.getChild("input"))).isEqualTo("outside");
    assertThat(read(donor.getRelative("dir/input"))).isEqualTo("private");
    assertThat(stage.getChild("dir").isSymbolicLink()).isTrue();
  }

  @Test
  public void moveRejectsSubstitutedDonorParent() throws Exception {
    Path donor = base.getChild(".bazel-clone-worker-inputs-stage-donor");
    Path stage = base.getChild(".bazel-clone-worker-inputs-stage-target");
    donor.createDirectory();
    stage.createDirectory();
    stage.getChild("dir").createDirectory();
    Path outside = host.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("input"), "outside");
    donor.getChild("dir").createSymbolicLink(outside.asFragment());

    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs.moveNofollow(
        base, donor, stage, PathFragment.create("dir/input")));
    assertThat(read(outside.getChild("input"))).isEqualTo("outside");
    assertThat(stage.getRelative("dir/input").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(donor.getChild("dir").isSymbolicLink()).isTrue();
  }

  @Test
  public void unchangedInputStillRequiresPrivateByteProof() throws Exception {
    Path source = host.getChild("input");
    write(source, "trusted");
    SandboxInputs inputs = files(ImmutableMap.of(PathFragment.create("input"), source));
    PreparedStage previous = full(inputs);
    Path stage = next(previous, inputs).stagedInputs();
    assertThat(read(stage.getChild("input"))).isEqualTo("trusted");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage);
    write(worker.getRelative("inputs/input"), "tampered");

    assertThrows(IOException.class, () -> next(previous, inputs));
  }

  @Test
  public void rejectsInvalidPrivateStampEvenWithUnchangedBytes() throws Exception {
    Path source = host.getChild("input");
    write(source, "trusted");
    SandboxInputs inputs = files(ImmutableMap.of(PathFragment.create("input"), source));
    PreparedStage previous = full(inputs);
    java.nio.file.Path active = worker.getRelative("inputs/input").getPathFile().toPath();
    Files.setPosixFilePermissions(active, java.nio.file.attribute.PosixFilePermissions.fromString("r--r--r--"));

    assertThrows(IOException.class, () -> next(previous, inputs));
    assertThat(read(source)).isEqualTo("trusted");
  }

  @Test
  public void rejectsSymlinkEscapeBeforeSnapshot() throws Exception {
    Path source = host.getChild("input");
    write(source, "trusted");
    SandboxInputs inputs = files(ImmutableMap.of(PathFragment.create("input"), source));
    PreparedStage previous = full(inputs);
    Path secret = host.getChild("secret");
    write(secret, "private");
    worker.getRelative("inputs/input").delete();
    worker.getRelative("inputs/input").createSymbolicLink(secret.asFragment());

    assertThrows(IOException.class, () -> next(previous, inputs));
    assertThat(read(secret)).isEqualTo("private");
    assertThat(worker.getRelative("inputs/input").isSymbolicLink()).isTrue();
  }

  @Test
  public void rejectsMissingManifestAndWrongPublishedStage() throws Exception {
    Path source = host.getChild("input");
    write(source, "trusted");
    SandboxInputs inputs = files(ImmutableMap.of(PathFragment.create("input"), source));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs.stageIncrementally(
        true, base, worker, host, null, inputs));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs.stageFullWithManifest(
        false, base, worker, host, inputs));
    PreparedStage unexchanged = DarwinCloneWorkerIncrementalInputs.stageFullWithManifest(
        true, base, worker, host, inputs);

    assertThrows(IOException.class, () -> next(unexchanged, inputs));
    assertThat(read(host.getChild("input"))).isEqualTo("trusted");
  }
}
