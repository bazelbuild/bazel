// Copyright 2025 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.rules.repository;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.rules.repository.RepoRecordedInput.WithValue.parse;
import static com.google.devtools.build.lib.rules.repository.RepoRecordedInput.WithValue.splitIntoBatches;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.io.BaseEncoding;
import com.google.devtools.build.lib.actions.FileContentsProxy;
import com.google.devtools.build.lib.actions.FileStateValue;
import com.google.devtools.build.lib.actions.FileStateValue.RegularFileStateValueWithContentsProxy;
import com.google.devtools.build.lib.actions.FileStateValue.RegularFileStateValueWithDigest;
import com.google.devtools.build.lib.actions.FileValue;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.cmdline.LabelSyntaxException;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.rules.repository.RepoRecordedInput.RepoCacheFriendlyPath;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.DigestUtils;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.RootedPath;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.IOException;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;
import org.mockito.Mockito;

/** Test class for {@link RepoRecordedInput}. */
@RunWith(JUnit4.class)
public class RepoRecordedInputTest extends BuildViewTestCase {
  private static void assertMarkerFileEscaping(String testCase) {
    String escaped = RepoRecordedInput.escape(testCase);
    assertThat(RepoRecordedInput.unescape(escaped)).isEqualTo(testCase);
  }

  @Test
  public void testRepositoryRoundTrip() throws Exception {
    var input = new RepoRecordedInput.Repository(RepositoryName.create("+ext+repo"));

    assertThat(input.toString()).startsWith("REPO:");
    assertThat(RepoRecordedInput.parse(input.toString())).isEqualTo(input);
  }

  @Test
  public void testMarkerFileEscaping() {
    assertMarkerFileEscaping(null);
    assertMarkerFileEscaping("\\0");
    assertMarkerFileEscaping("a\\0");
    assertMarkerFileEscaping("a b");
    assertMarkerFileEscaping("a b c");
    assertMarkerFileEscaping("a \\b");
    assertMarkerFileEscaping("a \\nb");
    assertMarkerFileEscaping("a \\\\nb");
    assertMarkerFileEscaping("a \\\nb");
    assertMarkerFileEscaping("a \nb");
  }

  @Test
  public void testParseRoundTrip_fileWithSpace() {
    var input =
        new RepoRecordedInput.File(
            RepoCacheFriendlyPath.createInsideWorkspace(
                RepositoryName.MAIN, PathFragment.create("input with space.txt")));
    assertThat(RepoRecordedInput.parse(input.toString())).isEqualTo(input);
  }

  @Test
  public void testRecordedInputRoundTrip() throws Exception {
    for (String name :
        ImmutableList.of("plain", "with space", "with\\backslash", "with\nnewline")) {
      var path =
          new RepoRecordedInput.RepoCacheFriendlyPath(
              Optional.of(RepositoryName.create("repo")), PathFragment.create(name));
      for (var input :
          ImmutableList.of(
              new RepoRecordedInput.File(path),
              new RepoRecordedInput.Dirents(path),
              new RepoRecordedInput.DirTree(path, ImmutableList.of()),
              new RepoRecordedInput.DirTree(
                  path, ImmutableList.of("excluded directory/**", "file,with,commas")))) {
        assertThat(RepoRecordedInput.parse(input.toString())).isEqualTo(input);
        var withValue = new RepoRecordedInput.WithValue(input, "value with\\escapes\n");
        assertThat(parse(withValue.toString())).hasValue(withValue);
      }
    }
  }

  @Test
  public void testFileValueToMarkerValue() throws Exception {
    RootedPath path =
        RootedPath.toRootedPath(Root.fromPath(rootDirectory), scratch.file("foo", "bar"));

    // Digest should be returned if the FileValue has it.
    FileValue fv = new RegularFileStateValueWithDigest(3, new byte[] {1, 2, 3, 4});
    assertThat(RepoRecordedInput.File.fileValueToMarkerValue(path, fv)).isEqualTo("01020304");

    // Digest should also be returned if the FileStateValue doesn't have it.
    FileStatus status = Mockito.mock(FileStatus.class);
    when(status.getLastChangeTimeNanos()).thenReturn(100L);
    when(status.getNodeId()).thenReturn(200L);
    fv = new RegularFileStateValueWithContentsProxy(3, FileContentsProxy.create(status));
    String expectedDigest = BaseEncoding.base16().lowerCase().encode(path.asPath().getDigest());
    assertThat(RepoRecordedInput.File.fileValueToMarkerValue(path, fv)).isEqualTo(expectedDigest);
  }

  @Test
  public void testFileValueToMarkerValue_usesDigestCache() throws Exception {
    var getDigestCounter = new AtomicInteger();
    var statCounter = new AtomicInteger();
    var tracingFileSystem =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public byte[] getDigest(PathFragment path) throws IOException {
            getDigestCounter.incrementAndGet();
            return super.getDigest(path);
          }

          @Override
          public FileStatus stat(PathFragment path, boolean followSymlinks) throws IOException {
            statCounter.incrementAndGet();
            return super.stat(path, followSymlinks);
          }
        };
    var file = tracingFileSystem.getPath("/file.txt");
    FileSystemUtils.writeContentAsLatin1(file, "some contents");
    var path = RootedPath.toRootedPath(Root.absoluteRoot(tracingFileSystem), file);
    var fv = FileStateValue.create(path, SyscallCache.NO_CACHE, /* tsgm= */ null);
    assertThat(fv.getDigest()).isNull();

    DigestUtils.configureCache(/* maximumSize= */ 100);
    try {
      String expectedDigest = BaseEncoding.base16().lowerCase().encode(file.getDigest());
      getDigestCounter.set(0);
      statCounter.set(0);

      assertThat(RepoRecordedInput.File.fileValueToMarkerValue(path, fv)).isEqualTo(expectedDigest);
      assertThat(RepoRecordedInput.File.fileValueToMarkerValue(path, fv)).isEqualTo(expectedDigest);
      assertThat(getDigestCounter.get()).isEqualTo(1);
      // The cache key is derived from the FileValue's contents proxy.
      assertThat(statCounter.get()).isEqualTo(0);
    } finally {
      DigestUtils.configureCache(/* maximumSize= */ 0);
    }
  }

  @Test
  public void testSplitIntoBatches() {
    assertThat(splitIntoBatches(ImmutableList.of())).isEmpty();
    assertThat(
            splitIntoBatches(
                ImmutableList.of(
                    parse("FILE:@@//foo:bar abc").orElseThrow(),
                    parse("FILE:@@//:baz cba").orElseThrow(),
                    parse("FILE:@@foo//:baz bac").orElseThrow(),
                    parse("ENV:KEY value").orElseThrow())))
        .containsExactly(
            ImmutableList.of(
                parse("FILE:@@//foo:bar abc").orElseThrow(),
                parse("FILE:@@//:baz cba").orElseThrow()),
            ImmutableList.of(
                parse("FILE:@@foo//:baz bac").orElseThrow(), parse("ENV:KEY value").orElseThrow()));
  }

  @Test
  public void testSplitIntoBatches_inputsInAlreadyRequestedRepo() {
    var inputs =
        ImmutableList.of(
            parse("FILE:@@//main.txt 0").orElseThrow(),
            // Batch 2: A dependency on a repo starts a new batch, but files in the repo can be
            // requested together with it.
            parse("REPO:foo ").orElseThrow(),
            parse("FILE:@@foo//a.txt 1").orElseThrow(),
            parse("ENV:KEY value").orElseThrow(),
            parse("FILE:@@foo//b.txt 2").orElseThrow(),
            // Batch 3: Without a preceding dependency on the repo, the first file in it starts a
            // new batch, but further files in it and a dependency on it can be requested together
            // with it.
            parse("FILE:@@bar//a.txt 3").orElseThrow(),
            parse("REPO:bar ").orElseThrow(),
            parse("FILE:@@bar//b.txt 4").orElseThrow(),
            parse("FILE:@@foo//dir DIR").orElseThrow(),
            // Batch 4: The directory listing is requested after all inputs up to the next new repo,
            // since both @@foo and @@bar have already been requested.
            parse("DIRENTS:@@foo//dir 5").orElseThrow(),
            parse("FILE:@@foo//dir/c.txt 6").orElseThrow(),
            parse("FILE:@@bar//c.txt 7").orElseThrow(),
            parse("FILE:@@//other.txt 8").orElseThrow(),
            // Batch 5: A dependency on a new repo starts a new batch.
            parse("REPO:baz ").orElseThrow(),
            parse("FILE:@@baz//a.txt 9").orElseThrow());

    assertThat(splitIntoBatches(inputs))
        .containsExactly(
            inputs.subList(0, 1),
            inputs.subList(1, 5),
            ImmutableList.builder()
                .addAll(inputs.subList(5, 9))
                .addAll(inputs.subList(10, 13))
                .build(),
            inputs.subList(9, 10),
            inputs.subList(13, 15))
        .inOrder();
  }

  @Test
  public void testSplitIntoBatches_directoryListings() {
    var files = ImmutableList.<RepoRecordedInput.WithValue>builder();
    var listings = ImmutableList.<RepoRecordedInput.WithValue>builder();
    var inputs = ImmutableList.<RepoRecordedInput.WithValue>builder();
    String path = "dir";
    for (int i = 0; i < 100; i++) {
      var file = parse("FILE:@@//%s DIR".formatted(path)).orElseThrow();
      var listing =
          parse("%s:@@//%s %d".formatted(i % 2 == 0 ? "DIRENTS" : "DIRTREE", path, i))
              .orElseThrow();
      files.add(file);
      listings.add(listing);
      inputs.add(file, listing);
      path += "/dir";
    }

    // No directory is listed before all of them are known to still be directories.
    assertThat(splitIntoBatches(inputs.build()))
        .containsExactly(files.build(), listings.build())
        .inOrder();
  }

  @Test
  public void testSplitIntoBatches_newRepoAfterDirectoryListing() {
    var inputs =
        ImmutableList.of(
            parse("FILE:@@//dir DIR").orElseThrow(),
            parse("DIRENTS:@@//dir 0").orElseThrow(),
            // The listing may have determined that @@foo is needed.
            parse("REPO:foo ").orElseThrow(),
            parse("FILE:@@foo//dir DIR").orElseThrow(),
            parse("DIRENTS:@@foo//dir 1").orElseThrow(),
            // The current batch only consists of a listing.
            parse("FILE:@@bar//a.txt 2").orElseThrow());

    assertThat(splitIntoBatches(inputs))
        .containsExactly(
            inputs.subList(0, 1),
            inputs.subList(1, 2),
            inputs.subList(2, 4),
            inputs.subList(4, 5),
            inputs.subList(5, 6))
        .inOrder();
  }

  @Test
  public void testParse_rejectsInvalidRepoCacheFriendlyPaths() {
    for (String rawPath :
        ImmutableList.of(
            "@@//../outside.txt",
            "@@//a/../../outside.txt",
            "@@foo//../outside.txt",
            "@@///outside.txt",
            "@foo",
            "relative/outside.txt")) {
      assertThrows(LabelSyntaxException.class, () -> RepoCacheFriendlyPath.parse(rawPath));
    }
    // Recorded inputs that fail to parse are dropped from marker files and lockfiles.
    for (String rawInput :
        ImmutableList.of(
            "FILE:@@//../outside.txt",
            "FILE:@foo",
            "DIRENTS:@@//../outside",
            "DIRTREE:@@//../outside?/../excludes=*.tmp")) {
      assertThat(parse(rawInput + " 00")).isEmpty();
    }
  }

  @Test
  public void testCreateInsideWorkspace_rejectsUplevelReferences() {
    PathFragment path = PathFragment.create("../outside.txt");
    assertThrows(
        IllegalArgumentException.class,
        () -> RepoCacheFriendlyPath.createInsideWorkspace(RepositoryName.MAIN, path));
  }

  @Test
  public void testParse_acceptsValidWorkspaceAndOutsidePaths() {
    assertThat(RepoRecordedInput.parse("FILE:@@//a/../b.txt"))
        .isEqualTo(
            new RepoRecordedInput.File(
                RepoCacheFriendlyPath.createInsideWorkspace(
                    RepositoryName.MAIN, PathFragment.create("b.txt"))));
    assertThat(RepoRecordedInput.parse("FILE:/outside.txt"))
        .isEqualTo(
            new RepoRecordedInput.File(
                RepoCacheFriendlyPath.createOutsideWorkspace(PathFragment.create("/outside.txt"))));
  }
}
