// Copyright 2019 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.bazel.repository;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import com.github.difflib.patch.PatchFailedException;
import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.vfs.util.FileSystems;
import java.io.IOException;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link PatchUtil}. */
@RunWith(JUnit4.class)
public final class PatchUtilTest {

  @Rule public final TemporaryFolder tempFolder = new TemporaryFolder();

  private final FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
  private final Scratch scratch = new Scratch(fs, "/root");
  private Path root;

  @Before
  public void createRoot() throws Exception {
    root = scratch.dir("/root");
  }

  @Test
  public void testAddFile() throws IOException, PatchFailedException {
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/newfile b/newfile",
            "new file mode 100544",
            "index 0000000..f742c88",
            "--- /dev/null",
            "+++ b/newfile",
            "@@ -0,0 +1,2 @@",
            "+I'm a new file",
            "+hello, world",
            "-- ",
            "2.21.0.windows.1");
    PatchUtil.apply(patchFile, 1, root);
    Path newFile = root.getRelative("newfile");
    ImmutableList<String> newFileContent = ImmutableList.of("I'm a new file", "hello, world");
    assertThat(FileSystemUtils.readLines(newFile, UTF_8)).isEqualTo(newFileContent);
    // Make sure file permission is set as specified.
    assertThat(newFile.isReadable()).isTrue();
    assertThat(newFile.isWritable()).isFalse();
    assertThat(newFile.isExecutable()).isTrue();
  }

  @Test
  public void testAddOneLineFile() throws IOException, PatchFailedException {
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/newfile b/newfile",
            "new file mode 100644",
            "index 0000000..f742c88",
            "--- /dev/null",
            "+++ b/newfile",
            "@@ -0,0 +1 @@", // diff will produce such chunk header for one line file.
            "+hello, world");
    PatchUtil.apply(patchFile, 1, root);
    Path newFile = root.getRelative("newfile");
    ImmutableList<String> newFileContent = ImmutableList.of("hello, world");
    assertThat(FileSystemUtils.readLines(newFile, UTF_8)).isEqualTo(newFileContent);
  }

  @Test
  public void testDeleteFile() throws IOException, PatchFailedException {
    Path oldFile = scratch.file("/root/oldfile", "I'm an old file", "bye, world");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- a/oldfile",
            "+++ /dev/null",
            "@@ -1,2 +0,0 @@",
            "-I'm an old file",
            "-bye, world");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(oldFile.exists()).isFalse();
  }

  @Test
  public void testDeleteOneLineFile() throws IOException, PatchFailedException {
    Path oldFile = scratch.file("/root/oldfile", "bye, world");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- a/oldfile",
            "+++ /dev/null",
            "@@ -1 +0,0 @@", // diff will produce such chunk header for one line file.
            "-bye, world");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(oldFile.exists()).isFalse();
  }

  @Test
  public void testDeleteAllContentButNotFile() throws IOException, PatchFailedException {
    // If newfile is not /dev/null, we don't delete the file even it's empty after patching,
    // this is the behavior of patch command line tool.
    Path oldFile = scratch.file("/root/oldfile", "I'm an old file", "bye, world");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- a/oldfile",
            "+++ b/oldfile",
            "@@ -1,2 +0,0 @@",
            "-I'm an old file",
            "-bye, world");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(oldFile.exists()).isTrue();
    assertThat(FileSystemUtils.readLines(oldFile, UTF_8)).isEmpty();
  }

  @Test
  public void testApplyToOldFile() throws IOException, PatchFailedException {
    // If both oldfile and newfile exist, we should patch the old file.
    Path oldFile = scratch.file("/root/oldfile", "line one");
    Path newFile = scratch.file("/root/newfile", "line one");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- oldfile",
            "+++ newfile",
            "@@ -1,1 +1,2 @@",
            " line one",
            "+line two");
    PatchUtil.apply(patchFile, 0, root);
    ImmutableList<String> newContent = ImmutableList.of("line one", "line two");
    assertThat(FileSystemUtils.readLines(oldFile, UTF_8)).isEqualTo(newContent);
    // new file should not change
    assertThat(FileSystemUtils.readLines(newFile, UTF_8)).containsExactly("line one");
  }

  @Test
  public void testApplyToNewFile() throws IOException, PatchFailedException {
    // If only newfile exists, we should patch the new file.
    Path newFile = scratch.file("/root/newfile", "line one");
    newFile.setReadable(true);
    newFile.setWritable(true);
    newFile.setExecutable(true);
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- oldfile",
            "+++ newfile",
            "@@ -1,1 +1,2 @@",
            " line one",
            "+line two");
    PatchUtil.apply(patchFile, 0, root);
    ImmutableList<String> newContent = ImmutableList.of("line one", "line two");
    assertThat(FileSystemUtils.readLines(newFile, UTF_8)).isEqualTo(newContent);
    // Make sure file permission is preserved.
    assertThat(newFile.isReadable()).isTrue();
    assertThat(newFile.isWritable()).isTrue();
    assertThat(newFile.isExecutable()).isTrue();
  }

  @Test
  public void testChangeFilePermission() throws IOException, PatchFailedException {
    Path myFile = scratch.file("/root/test.sh", "line one");
    myFile.setReadable(true);
    myFile.setWritable(true);
    myFile.setExecutable(false);
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/test.sh b/test.sh",
            "old mode 100644",
            "new mode 100755");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(FileSystemUtils.readLines(myFile, UTF_8)).containsExactly("line one");
    assertThat(myFile.isReadable()).isTrue();
    assertThat(myFile.isWritable()).isTrue();
    assertThat(myFile.isExecutable()).isTrue();
  }

  @Test
  public void testGitFormatPatching() throws IOException, PatchFailedException {
    Path foo =
        scratch.file(
            "/root/foo.cc",
            "#include <stdio.h>",
            "",
            "void main(){",
            "  printf(\"Hello foo\");",
            "}");
    Path bar = scratch.file("/root/bar.cc", "void lib(){", "  printf(\"Hello bar\");", "}");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "From d205551eab3350afdb380f90ef83442ffcc0e22b Mon Sep 17 00:00:00 2001",
            "From: Yun Peng <pcloudy@google.com>",
            "Date: Thu, 6 Jun 2019 11:34:08 +0200",
            "Subject: [PATCH] 2",
            "",
            "---",
            " bar.cc | 2 +-",
            " foo.cc | 1 +",
            " 2 files changed, 2 insertions(+), 1 deletion(-)",
            "",
            "diff --git a/bar.cc b/bar.cc",
            "index e77137b..36dc9ab 100644",
            "--- a/bar.cc",
            "+++ b/bar.cc",
            "@@ -1,3 +1,3 @@",
            " void lib(){",
            "-  printf(\"Hello bar\");",
            "+  printf(\"Hello patch\");",
            " }",
            "diff --git a/foo.cc b/foo.cc",
            "index f3008f9..ec4aaa0 100644",
            "--- a/foo.cc",
            "+++ b/foo.cc",
            "@@ -2,4 +2,5 @@",
            " ",
            " void main(){",
            "   printf(\"Hello foo\");",
            "+  printf(\"Hello from patch\");",
            " }",
            "-- ",
            "2.21.0.windows.1",
            "",
            "");
    PatchUtil.apply(patchFile, 1, root);
    ImmutableList<String> newFoo =
        ImmutableList.of(
            "#include <stdio.h>",
            "",
            "void main(){",
            "  printf(\"Hello foo\");",
            "  printf(\"Hello from patch\");",
            "}");
    ImmutableList<String> newBar =
        ImmutableList.of("void lib(){", "  printf(\"Hello patch\");", "}");
    assertThat(FileSystemUtils.readLines(foo, UTF_8)).isEqualTo(newFoo);
    assertThat(FileSystemUtils.readLines(bar, UTF_8)).isEqualTo(newBar);
  }

  @Test
  public void testGitFormatRenaming() throws IOException, PatchFailedException {
    Path foo =
        scratch.file(
            "/root/foo.cc",
            "#include <stdio.h>",
            "",
            "void main(){",
            "  printf(\"Hello foo\");",
            "}");
    Path bar = scratch.file("/root/bar.cc", "void lib(){", "  printf(\"Hello bar\");", "}");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/bar.cc b/bar.cpp",
            "similarity index 61%",
            "rename from bar.cc",
            "rename to bar.cpp",
            "index e77137b..9e35ee4 100644",
            "--- a/bar.cc",
            "+++ b/bar.cpp",
            "@@ -1,3 +1,4 @@",
            " void lib(){",
            "   printf(\"Hello bar\");",
            "+  printf(\"Hello cpp\");",
            " }",
            "diff --git a/foo.cc b/foo.cpp",
            "similarity index 100%",
            "rename from foo.cc",
            "rename to foo.cpp");
    PatchUtil.apply(patchFile, 1, root);
    ImmutableList<String> newFoo =
        ImmutableList.of("#include <stdio.h>", "", "void main(){", "  printf(\"Hello foo\");", "}");
    ImmutableList<String> newBar =
        ImmutableList.of(
            "void lib(){", "  printf(\"Hello bar\");", "  printf(\"Hello cpp\");", "}");
    Path fooCpp = root.getRelative("foo.cpp");
    Path barCpp = root.getRelative("bar.cpp");
    assertThat(foo.exists()).isFalse();
    assertThat(bar.exists()).isFalse();
    assertThat(FileSystemUtils.readLines(fooCpp, UTF_8)).isEqualTo(newFoo);
    assertThat(FileSystemUtils.readLines(barCpp, UTF_8)).isEqualTo(newBar);
  }

  @Test
  public void testMatchWithOffset() throws IOException, PatchFailedException {
    Path foo =
        scratch.file(
            "/root/foo.cc",
            "#include <stdio.h>",
            "",
            "void main(){",
            "  printf(\"Hello foo\");",
            "}");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo.cc b/foo.cc",
            "index f3008f9..ec4aaa0 100644",
            "--- a/foo.cc",
            "+++ b/foo.cc",
            "@@ -6,4 +6,5 @@", // Should match with offset -4, original is "@@ -2,4 +2,5 @@"
            " ",
            " void main(){",
            "   printf(\"Hello foo\");",
            "+  printf(\"Hello from patch\");",
            " }");
    PatchUtil.apply(patchFile, 1, root);
    ImmutableList<String> newFoo =
        ImmutableList.of(
            "#include <stdio.h>",
            "",
            "void main(){",
            "  printf(\"Hello foo\");",
            "  printf(\"Hello from patch\");",
            "}");
    assertThat(FileSystemUtils.readLines(foo, UTF_8)).isEqualTo(newFoo);
  }

  @Test
  // regression test for https://github.com/bazelbuild/bazel/issues/17897#issuecomment-1749389613
  public void testMultipleChunks() throws IOException, PatchFailedException {
    Path foo =
        scratch.file(
            "/root/foo",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "10",
            "11",
            "12",
            "13",
            "14",
            "15",
            "16",
            "17",
            "18");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo b/foo",
            "index c20ab12..b83bdb1 100644",
            "--- a/foo",
            "+++ b/foo",
            "@@ -1,12 +1,5 @@",
            " 1",
            " 2",
            "-3",
            "-4",
            "-5",
            "-6",
            "-7",
            "-8",
            "-9",
            " 10",
            " 11",
            " 12",
            "@@ -15,4 +8,7 @@",
            " 15",
            " 16",
            " 17",
            "+a",
            "+b",
            "+c",
            " 18");
    PatchUtil.apply(patchFile, 1, root);
    ImmutableList<String> newFoo =
        ImmutableList.of(
            "1", "2", "10", "11", "12", "13", "14", "15", "16", "17", "a", "b", "c", "18");
    assertThat(FileSystemUtils.readLines(foo, UTF_8)).isEqualTo(newFoo);
  }

  @Test
  public void testMultipleChunksWithDifferentOffset() throws IOException, PatchFailedException {
    Path foo =
        scratch.file("/root/foo", "1", "3", "4", "5", "6", "7", "8", "9", "10", "11", "13", "14");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo b/foo",
            "index c20ab12..b83bdb1 100644",
            "--- a/foo",
            "+++ b/foo",
            "@@ -3,4 +3,5 @@", // Should match with offset -2, original is "@@ -1,4 +1,5 @@"
            " 1",
            "+2",
            " 3",
            " 4",
            " 5",
            "@@ -4,5 +5,6 @@", // Should match with offset 4, original is "@@ -8,4 +9,5 @@"
            " 9",
            " 10",
            " 11",
            "+12",
            " 13",
            " 14");
    PatchUtil.apply(patchFile, 1, root);
    ImmutableList<String> newFoo =
        ImmutableList.of("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14");
    assertThat(FileSystemUtils.readLines(foo, UTF_8)).isEqualTo(newFoo);
  }

  @Test
  public void testFailedToGetFileName() throws IOException {
    scratch.file(
        "/root/foo.cc", "#include <stdio.h>", "", "void main(){", "  printf(\"Hello foo\");", "}");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo.cc b/foo.cc",
            "index f3008f9..ec4aaa0 100644",
            "--- a/foo.cc",
            "+++ b/foo.cc",
            "@@ -2,4 +2,5 @@",
            " ",
            " void main(){",
            "   printf(\"Hello foo\");",
            "+  printf(\"Hello from patch\");",
            " }");
    PatchFailedException expected =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(patchFile, 2, root)); // strip=2 is wrong
    assertThat(expected)
        .hasMessageThat()
        .contains("Cannot determine file name with strip = 2 at line 3:\n--- a/foo.cc");
  }

  @Test
  public void testPatchFileNotFound() {
    PatchFailedException expected =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(root.getRelative("patchfile"), 1, root));
    assertThat(expected).hasMessageThat().contains("Cannot find patch file: /root/patchfile");
  }

  @Test
  public void testCannotFindFileToPatch() throws IOException {
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo.cc b/foo.cc",
            "index f3008f9..ec4aaa0 100644",
            "--- a/foo.cc",
            "+++ /dev/null",
            "@@ -2,4 +2,5 @@",
            " ",
            " void main(){",
            "   printf(\"Hello foo\");",
            "+  printf(\"Hello from patch\");",
            " }");
    PatchFailedException expected =
        assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected)
        .hasMessageThat()
        .contains(
            "Cannot find file to patch (near line 3), old file name (foo.cc) doesn't exist, "
                + "new file name is not specified.");
  }

  @Test
  public void testCannotRenameFile() throws IOException {
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/bar.cc b/bar.cpp",
            "similarity index 61%",
            "rename from bar.cc",
            "rename to bar.cpp",
            "index e77137b..9e35ee4 100644",
            "--- a/bar.cc",
            "+++ b/bar.cpp",
            "@@ -1,3 +1,4 @@",
            " void lib(){",
            "   printf(\"Hello bar\");",
            "+  printf(\"Hello cpp\");",
            " }",
            "diff --git a/foo.cc b/foo.cpp",
            "similarity index 100%",
            "rename from foo.cc",
            "rename to foo.cpp");

    PatchFailedException expected;
    expected = assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected)
        .hasMessageThat()
        .contains("Cannot rename file (near line 6), old file name (bar.cc) doesn't exist.");

    scratch.file("/root/bar.cc", "void lib(){", "  printf(\"Hello bar\");", "}");
    scratch.file("/root/foo.cc");
    scratch.file("/root/foo.cpp");

    expected = assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected)
        .hasMessageThat()
        .contains("Cannot rename file (near line 17), new file name (foo.cpp) already exists.");
  }

  @Test
  public void testPatchOutsideOfRepository() throws IOException {
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo.cc b/foo.cc",
            "index f3008f9..ec4aaa0 100644",
            "--- a/../other_root/foo.cc",
            "+++ b/../other_root/foo.cc",
            "@@ -2,4 +2,5 @@",
            " ",
            " void main(){",
            "   printf(\"Hello foo\");",
            "+  printf(\"Hello from patch\");",
            " }");
    PatchFailedException expected =
        assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected)
        .hasMessageThat()
        .contains(
            "Cannot patch file outside of external repository (/root), "
                + "file path = \"../other_root/foo.cc\" at line 3");
  }

  @Test
  public void testChunkDoesNotMatch() throws IOException {
    scratch.file(
        "/root/foo.cc", "#include <stdio.h>", "", "void main(){", "  printf(\"Hello foo\");", "}");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo.cc b/foo.cc",
            "index f3008f9..ec4aaa0 100644",
            "--- a/foo.cc",
            "+++ b/foo.cc",
            "@@ -2,4 +2,5 @@",
            " ",
            " void main(){",
            "   printf(\"Hello bar\");", // Should be "Hello foo"
            "+  printf(\"Hello from patch\");",
            " }");
    PatchFailedException expected =
        assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected)
        .hasMessageThat()
        .contains(
            "in patch applied to /root/foo.cc: could not apply patch due to"
                + " CONTENT_DOES_NOT_MATCH_TARGET");
  }

  @Test
  public void testUnexpectedContextLine() throws IOException {
    scratch.file(
        "/root/foo.cc", "#include <stdio.h>", "", "void main(){", "  printf(\"Hello foo\");", "}");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo.cc b/foo.cc",
            "index f3008f9..ec4aaa0 100644",
            "--- a/foo.cc",
            "+++ b/foo.cc",
            "@@ -2,4 +2,5 @@",
            " ",
            " void main(){",
            "   printf(\"Hello foo\");",
            "+  printf(\"Hello from patch\");",
            "+", // Adding this line will cause the chunk body not matching the header "@@ -2,4 +2,5
            // @@"
            " }");
    PatchFailedException expected =
        assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected)
        .hasMessageThat()
        .contains("Wrong chunk detected near line 11:  }, does not expect a context line here.");
  }

  @Test
  public void testMissingContextLine() throws IOException {
    scratch.file(
        "/root/foo.cc", "#include <stdio.h>", "", "void main(){", "  printf(\"Hello foo\");", "}");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo.cc b/foo.cc",
            "index f3008f9..ec4aaa0 100644",
            "--- a/foo.cc",
            "+++ b/foo.cc",
            "@@ -2,4 +2,5 @@",
            " ",
            " void main(){",
            "   printf(\"Hello foo\");",
            "+  printf(\"Hello from patch\");");
    PatchFailedException expected =
        assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected).hasMessageThat().contains("Expecting more chunk line at line 10");
  }

  @Test
  public void testMissingChunkHeader() throws IOException {
    scratch.file(
        "/root/foo.cc", "#include <stdio.h>", "", "void main(){", "  printf(\"Hello foo\");", "}");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo.cc b/foo.cc",
            "index f3008f9..ec4aaa0 100644",
            "--- a/foo.cc",
            "+++ b/foo.cc",
            // Missing @@ -l,s +l,s @@ line
            " ",
            " void main(){",
            "   printf(\"Hello foo\");",
            "+  printf(\"Hello from patch\");",
            " }");
    PatchFailedException expected =
        assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected)
        .hasMessageThat()
        .contains("Looks like a unified diff at line 3, but no patch chunk was found.");
  }

  @Test
  public void testMissingPreludeLines() throws IOException {
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo.cc b/foo.cc",
            "index f3008f9..ec4aaa0 100644",
            // Missing "--- a/foo.cc",
            // Missing "+++ b/foo.cc",
            "@@ -2,4 +2,5 @@",
            " ",
            " void main(){",
            "   printf(\"Hello foo\");",
            "+  printf(\"Hello from patch\");",
            " }");
    PatchFailedException expected =
        assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected)
        .hasMessageThat()
        .contains("The patch content must start with ---/+++ prelude lines at line 3");
  }

  @Test
  public void testPatchFollowsDirectorySymlink_addFile() throws Exception {
    Path repoDir = scratch.dir("/root/repo");
    Path outsideDir = scratch.dir("/root/outside");
    repoDir.getRelative("link").createSymbolicLink(PathFragment.create("/root/outside"));

    Path patchFile =
        scratch.file(
            "/root/patchfile2",
            "--- /dev/null",
            "+++ a/link/foo.txt",
            "@@ -0,0 +1,2 @@",
            "+hello",
            "+world");

    PatchFailedException e =
        assertThrows(
            PatchFailedException.class,
            () ->
                PatchUtil.apply(
                    /* patchFile= */ patchFile, /* strip= */ 1, /* outputDirectory= */ repoDir));
    assertThat(e).hasMessageThat().contains("Cannot patch file outside of external repository");
    assertThat(outsideDir.getRelative("foo.txt").exists()).isFalse();
  }

  @Test
  public void testPatchFollowsDirectorySymlink_rename() throws Exception {
    Path repoDir = scratch.dir("/root/repo");
    Path outsideDir = scratch.dir("/root/outside");
    repoDir.getRelative("link").createSymbolicLink(PathFragment.create("/root/outside"));
    scratch.file("/root/outside/foo.txt", "content");

    Path patchFile =
        scratch.file(
            "/root/patchfile3",
            "diff --git a/link/foo.txt b/bar.txt",
            "similarity index 100%",
            "rename from link/foo.txt",
            "rename to bar.txt");

    PatchFailedException e =
        assertThrows(
            PatchFailedException.class,
            () ->
                PatchUtil.apply(
                    /* patchFile= */ patchFile, /* strip= */ 1, /* outputDirectory= */ repoDir));
    assertThat(e).hasMessageThat().contains("Cannot patch file outside of external repository");
    assertThat(outsideDir.getRelative("foo.txt").exists()).isTrue();
    assertThat(repoDir.getRelative("bar.txt").exists()).isFalse();
  }

  @Test
  public void testPatchFollowsRelativeSymlinkOutsideRepository() throws Exception {
    Path repoDir = scratch.dir("/root/repo");
    Path outsideDir = scratch.dir("/root/outside");
    repoDir.getRelative("link").createSymbolicLink(PathFragment.create("../outside"));

    Path patchFile =
        scratch.file(
            "/root/patchfile4",
            "--- /dev/null",
            "+++ a/link/foo.txt",
            "@@ -0,0 +1,2 @@",
            "+hello",
            "+world");

    PatchFailedException e =
        assertThrows(
            PatchFailedException.class,
            () ->
                PatchUtil.apply(
                    /* patchFile= */ patchFile, /* strip= */ 1, /* outputDirectory= */ repoDir));
    assertThat(e).hasMessageThat().contains("Cannot patch file outside of external repository");
    assertThat(outsideDir.getRelative("foo.txt").exists()).isFalse();
  }

  @Test
  public void testPatchIntermediateSymlinkPointingOutsideButLeafPointingInside() throws Exception {
    Path repoDir = scratch.dir("/root/repo");
    Path outsideDir = scratch.dir("/root/outside");
    scratch.dir("/root/repo/sub");
    repoDir.getRelative("link").createSymbolicLink(PathFragment.create("/root/outside"));
    outsideDir.getRelative("back").createSymbolicLink(PathFragment.create("/root/repo/sub"));

    Path patchFile =
        scratch.file(
            "/root/patchfile5",
            "--- /dev/null",
            "+++ a/link/back/foo.txt",
            "@@ -0,0 +1,2 @@",
            "+hello",
            "+world");

    PatchFailedException e =
        assertThrows(
            PatchFailedException.class,
            () ->
                PatchUtil.apply(
                    /* patchFile= */ patchFile, /* strip= */ 1, /* outputDirectory= */ repoDir));
    assertThat(e).hasMessageThat().contains("Cannot patch file outside of external repository");
    assertThat(outsideDir.getRelative("back/foo.txt").exists()).isFalse();
  }

  @Test
  public void testPatchIntraRepositorySymlink() throws Exception {
    Path repoDir = scratch.dir("/root/repo");
    scratch.dir("/root/repo/sub");
    repoDir.getRelative("link").createSymbolicLink(PathFragment.create("sub"));

    Path patchFile =
        scratch.file(
            "/root/patchfile6",
            "--- /dev/null",
            "+++ a/link/foo.txt",
            "@@ -0,0 +1,2 @@",
            "+hello",
            "+world");

    PatchUtil.apply(/* patchFile= */ patchFile, /* strip= */ 1, /* outputDirectory= */ repoDir);
    assertThat(repoDir.getRelative("sub/foo.txt").exists()).isTrue();
  }

  @Test
  public void testPatchOutputDirectoryIsSymlink() throws Exception {
    Path repoDirReal = scratch.dir("/root/repo_real");
    Path repoDirLink = scratch.dir("/root").getChild("repo_link");
    repoDirLink.createSymbolicLink(PathFragment.create("repo_real"));

    Path patchFile =
        scratch.file(
            "/root/patchfile7",
            "--- /dev/null",
            "+++ a/foo.txt",
            "@@ -0,0 +1,2 @@",
            "+hello",
            "+world");

    PatchUtil.apply(/* patchFile= */ patchFile, /* strip= */ 1, /* outputDirectory= */ repoDirLink);
    assertThat(repoDirReal.getRelative("foo.txt").exists()).isTrue();
  }

  @Test
  public void testPatchLeafSymlinkHandling() throws Exception {
    Path repoDir = scratch.dir("/root/repo");
    Path outsideDir = scratch.dir("/root/outside");
    scratch.file("/root/repo/src.txt", "source");
    Path intraTarget = scratch.file("/root/repo/intra_target.txt", "keep");
    repoDir
        .getRelative("dangling_outside")
        .createSymbolicLink(PathFragment.create("../outside/new.txt"));
    repoDir.getRelative("intra_dangling").createSymbolicLink(PathFragment.create("missing_inside"));
    Path intraLink = repoDir.getRelative("intra_link");
    intraLink.createSymbolicLink(PathFragment.create("intra_target.txt"));

    Path addOutsidePatch =
        scratch.file(
            "/root/add_outside.patch",
            "--- /dev/null",
            "+++ b/dangling_outside",
            "@@ -0,0 +1,1 @@",
            "+hello");
    PatchFailedException addOutsideEx =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(addOutsidePatch, /* strip= */ 1, repoDir));
    assertThat(addOutsideEx)
        .hasMessageThat()
        .contains("Cannot patch file outside of external repository");
    assertThat(outsideDir.getRelative("new.txt").exists()).isFalse();

    Path renameOutsidePatch =
        scratch.file(
            "/root/rename_outside.patch",
            "diff --git a/src.txt b/dangling_outside",
            "similarity index 100%",
            "rename from src.txt",
            "rename to dangling_outside");
    PatchFailedException renameOutsideEx =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(renameOutsidePatch, /* strip= */ 1, repoDir));
    assertThat(renameOutsideEx)
        .hasMessageThat()
        .contains("Cannot patch file outside of external repository");
    assertThat(outsideDir.getRelative("new.txt").exists()).isFalse();

    Path renameIntraDanglingPatch =
        scratch.file(
            "/root/rename_intra_dangling.patch",
            "diff --git a/src.txt b/intra_dangling",
            "similarity index 100%",
            "rename from src.txt",
            "rename to intra_dangling");
    PatchFailedException renameIntraEx =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(renameIntraDanglingPatch, /* strip= */ 1, repoDir));
    assertThat(renameIntraEx).hasMessageThat().contains("already exists");

    Path addIntraLinkPatch =
        scratch.file(
            "/root/add_intra_link.patch",
            "--- /dev/null",
            "+++ b/intra_link",
            "@@ -0,0 +1,1 @@",
            "+replaced");
    PatchUtil.apply(addIntraLinkPatch, /* strip= */ 1, repoDir);
    assertThat(intraLink.exists(Symlinks.NOFOLLOW)).isTrue();
    assertThat(intraLink.isSymbolicLink()).isFalse();
    assertThat(FileSystemUtils.readLines(intraLink, UTF_8)).containsExactly("replaced", "keep");
    assertThat(FileSystemUtils.readLines(intraTarget, UTF_8)).containsExactly("keep");

    Path addIntraDanglingPatch =
        scratch.file(
            "/root/add_intra_dangling.patch",
            "--- /dev/null",
            "+++ b/intra_dangling",
            "@@ -0,0 +1,1 @@",
            "+created");
    PatchUtil.apply(addIntraDanglingPatch, /* strip= */ 1, repoDir);
    Path intraDangling = repoDir.getRelative("intra_dangling");
    assertThat(intraDangling.exists(Symlinks.NOFOLLOW)).isTrue();
    assertThat(intraDangling.isSymbolicLink()).isFalse();
    assertThat(FileSystemUtils.readLines(intraDangling, UTF_8)).containsExactly("created");
  }

  @Test
  public void testPatchRejectsUnnormalizedSymlinkTraversalOnRealFs() throws Exception {
    FileSystem realFs = FileSystems.getNativeFileSystem();
    Path testRoot =
        realFs.getPath(tempFolder.newFolder("realfs").getCanonicalFile().getAbsolutePath());
    Path realRepoDir = testRoot.getChild("repo");
    realRepoDir.createDirectoryAndParents();
    Path outsideSubdir = testRoot.getRelative("outside/subdir");
    outsideSubdir.createDirectoryAndParents();
    Path outsideTarget = testRoot.getRelative("outside/target.txt");
    FileSystemUtils.writeContent(outsideTarget, UTF_8, "original\n");
    // Dummy file inside the repo so PathFragment normalization of "outside_dir/../target.txt" ->
    // "target.txt" would resolve to an existing intra-repo path if raw targets were not checked.
    FileSystemUtils.writeContent(realRepoDir.getChild("target.txt"), UTF_8, "dummy\n");

    java.nio.file.Path repoNio = java.nio.file.Path.of(realRepoDir.getPathString());
    Files.createSymbolicLink(
        repoNio.resolve("outside_dir"), java.nio.file.Path.of("../outside/subdir"));
    Files.createSymbolicLink(repoNio.resolve("rel_link"), java.nio.file.Path.of("outside_dir/.."));
    Files.createSymbolicLink(
        repoNio.resolve("leaf_link"), java.nio.file.Path.of("outside_dir/../target.txt"));
    realRepoDir.getChild("real_sub").createDirectory();
    Files.createSymbolicLink(
        repoNio.resolve("sub_link"), java.nio.file.Path.of("real_sub/../../outside"));
    Files.createSymbolicLink(
        repoNio.resolve("dot_link"), java.nio.file.Path.of("./../outside/target.txt"));

    List<String> linkDirs = new ArrayList<>();
    linkDirs.add("rel_link");
    linkDirs.add("sub_link");
    if (OS.getCurrent() != OS.WINDOWS) {
      Files.createSymbolicLink(
          repoNio.resolve("abs_link"),
          java.nio.file.Path.of(realRepoDir.getPathString(), "outside_dir/.."));
      linkDirs.add("abs_link");
    }

    for (String dir : linkDirs) {
      Path addPatch = testRoot.getChild("add_" + dir + ".patch");
      FileSystemUtils.writeLinesAs(
          addPatch, UTF_8, "--- /dev/null", "+++ b/" + dir + "/out.txt", "@@ -0,0 +1,1 @@", "+hello");
      PatchFailedException addEx =
          assertThrows(
              PatchFailedException.class,
              () -> PatchUtil.apply(addPatch, /* strip= */ 1, realRepoDir));
      assertThat(addEx)
          .hasMessageThat()
          .contains("Cannot patch file outside of external repository");
    }

    Path modifyPatch = testRoot.getChild("modify.patch");
    FileSystemUtils.writeLinesAs(
        modifyPatch,
        UTF_8,
        "--- a/rel_link/target.txt",
        "+++ b/rel_link/target.txt",
        "@@ -1 +1 @@",
        "-original",
        "+updated");
    PatchFailedException modifyEx =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(modifyPatch, /* strip= */ 1, realRepoDir));
    assertThat(modifyEx)
        .hasMessageThat()
        .contains("Cannot patch file outside of external repository");

    Path leafPatch = testRoot.getChild("leaf.patch");
    FileSystemUtils.writeLinesAs(
        leafPatch, UTF_8, "--- /dev/null", "+++ b/leaf_link", "@@ -0,0 +1,1 @@", "+updated");
    PatchFailedException leafEx =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(leafPatch, /* strip= */ 1, realRepoDir));
    assertThat(leafEx)
        .hasMessageThat()
        .contains("Cannot patch file outside of external repository");

    Path dotPatch = testRoot.getChild("dot.patch");
    FileSystemUtils.writeLinesAs(
        dotPatch, UTF_8, "--- /dev/null", "+++ b/dot_link", "@@ -0,0 +1,1 @@", "+updated");
    PatchFailedException dotEx =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(dotPatch, /* strip= */ 1, realRepoDir));
    assertThat(dotEx).hasMessageThat().contains("Cannot patch file outside of external repository");

    assertThat(testRoot.getRelative("outside/out.txt").exists()).isFalse();
    assertThat(new String(FileSystemUtils.readContent(outsideTarget), UTF_8))
        .isEqualTo("original\n");
  }

  @Test
  public void testPatchSymlinkChainAndLoopLimits() throws Exception {
    Path repoDir = scratch.dir("/root/chain_repo");
    scratch.dir("/root/chain_repo/real");
    // A chain of exactly MAX_SYMLINKS symlinks should succeed.
    String prev = "real";
    for (int i = 1; i <= FileSystem.MAX_SYMLINKS; i++) {
      String name = "link_" + i;
      repoDir.getRelative(name).createSymbolicLink(PathFragment.create(prev));
      prev = name;
    }
    Path okPatch =
        scratch.file(
            "/root/chain_ok.patch",
            "--- /dev/null",
            "+++ b/link_" + FileSystem.MAX_SYMLINKS + "/ok.txt",
            "@@ -0,0 +1,1 @@",
            "+hello");
    PatchUtil.apply(okPatch, /* strip= */ 1, repoDir);
    assertThat(repoDir.getRelative("real/ok.txt").exists()).isTrue();

    // Exceeding MAX_SYMLINKS must fail cleanly.
    String tooLong = "link_" + (FileSystem.MAX_SYMLINKS + 1);
    repoDir.getRelative(tooLong).createSymbolicLink(PathFragment.create(prev));
    Path loopPatch =
        scratch.file(
            "/root/chain_fail.patch",
            "--- /dev/null",
            "+++ b/" + tooLong + "/fail.txt",
            "@@ -0,0 +1,1 @@",
            "+nope");
    PatchFailedException loopEx =
        assertThrows(
            PatchFailedException.class, () -> PatchUtil.apply(loopPatch, /* strip= */ 1, repoDir));
    assertThat(loopEx).hasMessageThat().contains("Too many levels of symbolic links");
  }

  @Test
  public void testPatchRejectsCaseMismatchedAbsoluteSymlink() throws Exception {
    // A case-sensitive file system that, like case-sensitive volumes on macOS, still reports that it
    // may be case-insensitive. A case-only match of the root must not be trusted.
    FileSystem caseSensitiveFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public boolean mayBeCaseOrNormalizationInsensitive() {
            return true;
          }
        };
    Path repoDir = caseSensitiveFs.getPath("/root/repo");
    repoDir.createDirectoryAndParents();
    Path siblingDir = caseSensitiveFs.getPath("/root/Repo");
    siblingDir.createDirectoryAndParents();
    repoDir.getRelative("abs_case").createSymbolicLink(PathFragment.create("/root/Repo"));

    Path patch = caseSensitiveFs.getPath("/root/case.patch");
    FileSystemUtils.writeLinesAs(
        patch, UTF_8, "--- /dev/null", "+++ b/abs_case/out.txt", "@@ -0,0 +1,1 @@", "+hello");
    PatchFailedException ex =
        assertThrows(
            PatchFailedException.class, () -> PatchUtil.apply(patch, /* strip= */ 1, repoDir));
    assertThat(ex).hasMessageThat().contains("Cannot patch file outside of external repository");
    assertThat(siblingDir.getRelative("out.txt").exists()).isFalse();
  }
}
