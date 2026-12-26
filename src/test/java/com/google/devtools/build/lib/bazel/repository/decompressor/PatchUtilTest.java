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

package com.google.devtools.build.lib.bazel.repository.decompressor;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static com.google.devtools.build.lib.util.StringEncoding.unicodeToInternal;
import static java.nio.charset.StandardCharsets.ISO_8859_1;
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
  public void testPatchKeepsCrlfLineEndings() throws IOException, PatchFailedException {
    Path oldFile = scratch.file("/root/foo.txt");
    FileSystemUtils.writeContent(oldFile, ISO_8859_1, "line1\r\nline2\r\nline3\r\n");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- a/foo.txt",
            "+++ b/foo.txt",
            "@@ -1,3 +1,3 @@",
            " line1",
            "-line2",
            "+changed",
            " line3");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(FileSystemUtils.readContent(oldFile, ISO_8859_1))
        .isEqualTo("line1\r\nchanged\r\nline3\r\n");
  }

  @Test
  public void testPatchKeepsLfLineEndings() throws IOException, PatchFailedException {
    Path oldFile = scratch.file("/root/foo.txt", "line1", "line2", "line3");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- a/foo.txt",
            "+++ b/foo.txt",
            "@@ -1,3 +1,3 @@",
            " line1",
            "-line2",
            "+changed",
            " line3");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(FileSystemUtils.readContent(oldFile, ISO_8859_1))
        .isEqualTo("line1\nchanged\nline3\n");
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
  public void testAddTwoFilesWithoutSeparator() throws IOException, PatchFailedException {
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- a/newfile\t1969-12-31 16:00:00.000000000 -0800",
            "+++ b/newfile\t2019-11-18 09:41:29.206408378 -0800",
            "@@ -0,0 +1,2 @@",
            "+I'm a new file",
            "+hello, world",
            "--- a/newfile2\t1969-12-31 16:00:00.000000000 -0800",
            "+++ b/newfile2\t2019-11-18 09:46:48.146505886 -0800",
            "@@ -0,0 +1,2 @@",
            "+foo",
            "+bar");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(FileSystemUtils.readLines(root.getRelative("newfile"), UTF_8))
        .containsExactly("I'm a new file", "hello, world")
        .inOrder();
    assertThat(FileSystemUtils.readLines(root.getRelative("newfile2"), UTF_8))
        .containsExactly("foo", "bar")
        .inOrder();
  }

  @Test
  public void testPatchTwoFilesWithoutSeparator() throws IOException, PatchFailedException {
    Path foo = scratch.file("/root/foo.cc", "#include <stdio.h>", "", "void main(){", "}");
    Path bar = scratch.file("/root/bar.cc", "void lib(){", "}");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- a/foo.cc",
            "+++ b/foo.cc",
            "@@ -1,4 +1,5 @@",
            " #include <stdio.h>",
            " ",
            " void main(){",
            "+  printf(\"Hello foo\");",
            " }",
            "--- a/bar.cc",
            "+++ b/bar.cc",
            "@@ -1,2 +1,3 @@",
            " void lib(){",
            "+  printf(\"Hello bar\");",
            " }");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(FileSystemUtils.readLines(foo, UTF_8))
        .containsExactly("#include <stdio.h>", "", "void main(){", "  printf(\"Hello foo\");", "}")
        .inOrder();
    assertThat(FileSystemUtils.readLines(bar, UTF_8))
        .containsExactly("void lib(){", "  printf(\"Hello bar\");", "}")
        .inOrder();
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
  public void testDeleteFilesWithoutChunk() throws IOException, PatchFailedException {
    Path first = scratch.file("/root/first", "I'm an old file");
    Path second = scratch.file("/root/dir/second file", "bye, world");
    // The first word of the path above, which must not be mistaken for the whole path.
    Path other = scratch.file("/root/dir/second", "still here");
    Path empty = scratch.file("/root/third");
    Path changed = scratch.file("/root/zoo", "one");
    // Created with `git diff --irreversible-delete`. The entry of an empty file always looks so.
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/first b/first",
            "deleted file mode 100644",
            "index 3eac351..0000000",
            "diff --git a/dir/second file b/dir/second file",
            "deleted file mode 100644",
            "index 5a4e5ad..0000000",
            "diff --git a/zoo b/zoo",
            "index 5626abf..814f4a4 100644",
            "--- a/zoo",
            "+++ b/zoo",
            "@@ -1 +1,2 @@",
            " one",
            "+two",
            "diff --git a/third b/third",
            "deleted file mode 100644",
            "index e69de29..0000000");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(first.exists()).isFalse();
    assertThat(second.exists()).isFalse();
    assertThat(other.exists()).isTrue();
    assertThat(empty.exists()).isFalse();
    assertThat(FileSystemUtils.readLines(changed, UTF_8)).containsExactly("one", "two").inOrder();
  }

  @Test
  public void testCannotFindFileToDeleteWithoutChunk() throws IOException {
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/oldfile b/oldfile",
            "deleted file mode 100644",
            "index 3eac351..0000000");
    PatchFailedException expected =
        assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected)
        .hasMessageThat()
        .contains(
            "Cannot find file to patch (near line 4), old file name (oldfile) doesn't exist, "
                + "new file name is not specified.");
  }

  @Test
  public void testAddEmptyFile() throws IOException, PatchFailedException {
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/dir/empty file b/dir/empty file",
            "new file mode 100755",
            "index 0000000..e69de29");
    PatchUtil.apply(patchFile, 1, root);
    Path newFile = root.getRelative("dir/empty file");
    assertThat(FileSystemUtils.readContent(newFile)).isEmpty();
    assertThat(newFile.isExecutable()).isTrue();
  }

  @Test
  public void testDeleteFileWithSpaceWithoutPrefix() throws IOException, PatchFailedException {
    Path file = scratch.file("/root/foo bar", "bye, world");
    Path other = scratch.file("/root/foo", "still here");
    // Created with `git diff --no-prefix --irreversible-delete`.
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git foo bar foo bar",
            "deleted file mode 100644",
            "index 5a4e5ad..0000000");
    PatchUtil.apply(patchFile, 0, root);
    assertThat(file.exists()).isFalse();
    assertThat(other.exists()).isTrue();
  }

  @Test
  public void testAmbiguousGitHeader() throws IOException {
    Path other = scratch.file("/root/dir/foo", "still here");
    // The prefixes have different lengths, so that strip = 1 is wrong for the old path.
    for (String header :
        ImmutableList.of(
            "diff --git old/dir/foo bar new/foo bar", "diff --git old/dir/foo new/foo")) {
      Path patchFile =
          scratch.overwriteFile(
              "/root/patchfile", header, "deleted file mode 100644", "index 5a4e5ad..0000000");
      PatchFailedException expected =
          assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
      assertThat(expected)
          .hasMessageThat()
          .contains("Cannot determine file name with strip = 1 at line 1:\n" + header);
      assertThat(other.exists()).isTrue();
    }
  }

  @Test
  public void testQuotedPaths() throws IOException, PatchFailedException {
    // Bazel represents each byte of a path as one char, here the UTF-8 encoding of an e with acute.
    String name = "caf\u00c3\u00a9";
    Path deleted = scratch.file("/root/deleted " + name);
    Path renamed = scratch.file("/root/old name", "content");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git \"a/deleted caf\\303\\251\" \"b/deleted caf\\303\\251\"",
            "deleted file mode 100644",
            "index e69de29..0000000",
            "diff --git \"a/empty caf\\303\\251\" \"b/empty caf\\303\\251\"",
            "new file mode 100644",
            "index 0000000..e69de29",
            "diff --git \"a/\\\"caf\\303\\251\\\"\" \"b/\\\"caf\\303\\251\\\"\"",
            "new file mode 100644",
            "index 0000000..5626abf",
            "--- /dev/null",
            "+++ \"b/\\\"caf\\303\\251\\\"\"",
            "@@ -0,0 +1 @@",
            "+one",
            "diff --git a/old name \"b/renamed caf\\303\\251\"",
            "similarity index 100%",
            "rename from old name",
            "rename to \"renamed caf\\303\\251\"");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(deleted.exists()).isFalse();
    assertThat(FileSystemUtils.readContent(root.getRelative("empty " + name))).isEmpty();
    assertThat(FileSystemUtils.readLines(root.getRelative("\"" + name + "\""), UTF_8))
        .containsExactly("one");
    assertThat(renamed.exists()).isFalse();
    assertThat(FileSystemUtils.readLines(root.getRelative("renamed " + name), UTF_8))
        .containsExactly("content");
  }

  @Test
  public void testRenameFileWithSpaces() throws IOException, PatchFailedException {
    Path oldFile = scratch.file("/root/pkg/foo bar", "content");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/dir/pkg/foo bar b/dir/pkg/new foo bar",
            "similarity index 100%",
            "rename from dir/pkg/foo bar",
            "rename to dir/pkg/new foo bar");
    PatchUtil.apply(patchFile, 2, root);
    assertThat(oldFile.exists()).isFalse();
    assertThat(FileSystemUtils.readLines(root.getRelative("pkg/new foo bar"), UTF_8))
        .containsExactly("content");
  }

  @Test
  public void testRenameToFirstWordAndBack() throws IOException, PatchFailedException {
    Path longName = scratch.file("/root/LICENSE copy", "content");
    Path shortName = root.getRelative("LICENSE");
    Path toShortName =
        scratch.file(
            "/root/short.patch",
            "diff --git a/LICENSE copy b/LICENSE",
            "similarity index 100%",
            "rename from LICENSE copy",
            "rename to LICENSE");
    Path toLongName =
        scratch.file(
            "/root/long.patch",
            "diff --git a/LICENSE b/LICENSE copy",
            "similarity index 100%",
            "rename from LICENSE",
            "rename to LICENSE copy");

    PatchUtil.apply(toShortName, 1, root);
    assertThat(longName.exists()).isFalse();
    assertThat(FileSystemUtils.readLines(shortName, UTF_8)).containsExactly("content");

    PatchUtil.apply(toLongName, 1, root);
    assertThat(shortName.exists()).isFalse();
    assertThat(FileSystemUtils.readLines(longName, UTF_8)).containsExactly("content");
  }

  @Test
  public void testRenameWithoutPrefix() throws IOException, PatchFailedException {
    Path oldFile = scratch.file("/root/foo bar", "content");
    // Created with `git diff --no-prefix` in the parent directory.
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git pkg/foo bar pkg/foo",
            "similarity index 100%",
            "rename from pkg/foo bar",
            "rename to pkg/foo");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(oldFile.exists()).isFalse();
    assertThat(FileSystemUtils.readLines(root.getRelative("foo"), UTF_8))
        .containsExactly("content");
  }

  /**
   * A rename as `git diff` prints it. The header paths have prefixes unless `--no-prefix` was used.
   */
  private record QuotedRename(
      int strip,
      String oldHeaderPath,
      String newHeaderPath,
      String renameFrom,
      String renameTo,
      String oldFile,
      String newFile) {}

  @Test
  public void testRenameWithQuotedPaths() throws IOException, PatchFailedException {
    // Bazel represents each byte of a path as one char, here the UTF-8 encoding of an e with acute.
    String cafe = "caf\u00c3\u00a9";
    String quotedCafe = "\"caf\\303\\251\"";
    String quotedMyCafe = "\"my caf\\303\\251\"";
    ImmutableList<QuotedRename> renames =
        ImmutableList.of(
            // Without prefixes.
            new QuotedRename(0, quotedCafe, "new", quotedCafe, "new", cafe, "new"),
            new QuotedRename(0, "old", quotedCafe, "old", quotedCafe, "old", cafe),
            new QuotedRename(
                0, quotedCafe, quotedMyCafe, quotedCafe, quotedMyCafe, cafe, "my " + cafe),
            new QuotedRename(
                0, quotedMyCafe, "my new", quotedMyCafe, "my new", "my " + cafe, "my new"),
            new QuotedRename(0, "\"my \\\"x\"", "x", "\"my \\\"x\"", "x", "my \"x", "x"),
            // Without prefixes, in the parent directory.
            new QuotedRename(
                1,
                "\"pkg/my caf\\303\\251\"",
                "pkg/my new",
                "\"pkg/my caf\\303\\251\"",
                "pkg/my new",
                "my " + cafe,
                "my new"),
            // With prefixes.
            new QuotedRename(
                1, "\"a/caf\\303\\251\"", "b/new", quotedCafe, "new", cafe, "new"),
            new QuotedRename(
                1, "a/my old", "\"b/caf\\303\\251\"", "my old", quotedCafe, "my old", cafe),
            new QuotedRename(
                1,
                "\"a/caf\\303\\251\"",
                "\"b/my caf\\303\\251\"",
                quotedCafe,
                quotedMyCafe,
                cafe,
                "my " + cafe));
    for (QuotedRename rename : renames) {
      ImmutableList<String> pureRename =
          ImmutableList.of(
              "diff --git " + rename.oldHeaderPath() + " " + rename.newHeaderPath(),
              "similarity index 100%",
              "rename from " + rename.renameFrom(),
              "rename to " + rename.renameTo());
      ImmutableList<String> renameWithChange =
          ImmutableList.<String>builder()
              .addAll(pureRename)
              .add("--- " + rename.oldHeaderPath())
              .add("+++ " + rename.newHeaderPath())
              .add("@@ -1 +1 @@", "-one", "+two")
              .build();
      for (ImmutableList<String> lines : ImmutableList.of(pureRename, renameWithChange)) {
        String description = String.join("\n", lines);
        Path dir = root.getRelative("repo");
        dir.createDirectoryAndParents();
        Path oldFile = scratch.overwriteFile("/root/repo/" + rename.oldFile(), "one");
        Path newFile = dir.getRelative(rename.newFile());
        Path patchFile = scratch.overwriteFile("/root/patchfile", lines.toArray(new String[0]));

        PatchUtil.apply(patchFile, rename.strip(), dir);

        assertWithMessage(description).that(oldFile.exists()).isFalse();
        assertWithMessage(description)
            .that(FileSystemUtils.readLines(newFile, UTF_8))
            .containsExactly(lines == pureRename ? "one" : "two");
        dir.deleteTree();
      }
    }
  }

  @Test
  public void testBinaryPatchIsNotSupported() throws IOException {
    Path logo = scratch.file("/root/my logo.png", "old");
    ImmutableList<ImmutableList<String>> entries =
        ImmutableList.of(
            ImmutableList.of(
                "index bdc955b..8835708 100644",
                "GIT binary patch",
                "literal 2",
                "JcmZQz00961",
                "",
                "literal 2",
                "JcmZQz00961"),
            ImmutableList.of(
                "index bdc955b..8835708 100644",
                "Binary files a/my logo.png and b/my logo.png differ"),
            ImmutableList.of(
                "deleted file mode 100644", "Binary files a/my logo.png and /dev/null differ"));
    for (ImmutableList<String> entry : entries) {
      Path patchFile =
          scratch.overwriteFile(
              "/root/patchfile",
              ImmutableList.<String>builder()
                  .add("diff --git a/my logo.png b/my logo.png")
                  .addAll(entry)
                  .build());
      PatchFailedException expected =
          assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
      assertThat(expected)
          .hasMessageThat()
          .contains("Cannot patch my logo.png at line 3, binary patches are not supported.");
      assertThat(FileSystemUtils.readLines(logo, UTF_8)).containsExactly("old");
    }
  }

  @Test
  public void testCopyIsNotSupported() throws IOException {
    scratch.file("/root/foo bar", "line one");
    // Created with `git diff --find-copies-harder`.
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo bar b/baz",
            "similarity index 100%",
            "copy from foo bar",
            "copy to baz");
    PatchFailedException expected =
        assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected)
        .hasMessageThat()
        .contains("Cannot create baz at line 4, copying a file is not supported.");
  }

  @Test
  public void testApplyToSingleFileSkipsUnsupportedEntriesOfOtherFiles()
      throws IOException, PatchFailedException {
    Path moduleFile = scratch.file("/root/MODULE.bazel", "module()");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo b/bar",
            "similarity index 100%",
            "copy from foo",
            "copy to bar",
            "diff --git a/logo.png b/logo.png",
            "index bdc955b..8835708 100644",
            "Binary files a/logo.png and b/logo.png differ",
            "diff --git a/MODULE.bazel b/MODULE.bazel",
            "index 5626abf..814f4a4 100644",
            "--- a/MODULE.bazel",
            "+++ b/MODULE.bazel",
            "@@ -1 +1,2 @@",
            " module()",
            "+# patched");
    PatchUtil.applyToSingleFile(patchFile, 1, root, moduleFile);
    assertThat(FileSystemUtils.readLines(moduleFile, UTF_8))
        .containsExactly("module()", "# patched")
        .inOrder();
  }

  @Test
  public void testApplyToSingleFileSkipsDeletionOfOtherFile()
      throws IOException, PatchFailedException {
    Path moduleFile = scratch.file("/root/MODULE.bazel", "module()");
    Path other = scratch.file("/root/deleted", "still here");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/deleted b/deleted",
            "deleted file mode 100644",
            "index 3eac351..0000000",
            "diff --git a/MODULE.bazel b/MODULE.bazel",
            "index 5626abf..814f4a4 100644",
            "--- a/MODULE.bazel",
            "+++ b/MODULE.bazel",
            "@@ -1 +1,2 @@",
            " module()",
            "+# patched");
    PatchUtil.applyToSingleFile(patchFile, 1, root, moduleFile);
    assertThat(FileSystemUtils.readLines(moduleFile, UTF_8))
        .containsExactly("module()", "# patched")
        .inOrder();
    assertThat(other.exists()).isTrue();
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
  public void testNonAsciiFileNameAndContent() throws IOException, PatchFailedException {
    // A single 0xE4 byte, which isn't valid UTF-8.
    String latin1Line = "line \u00e4";
    Path file =
        scratch.file(unicodeToInternal("/root/fïlé.txt"), latin1Line, unicodeToInternal("old ü"));
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            unicodeToInternal("--- a/fïlé.txt"),
            unicodeToInternal("+++ b/fïlé.txt"),
            "@@ -1,2 +1,2 @@",
            " " + latin1Line,
            unicodeToInternal("-old ü"),
            unicodeToInternal("+new €"));
    PatchUtil.apply(patchFile, 1, root);
    assertThat(FileSystemUtils.readLinesAsLatin1(file))
        .containsExactly(latin1Line, unicodeToInternal("new €"))
        .inOrder();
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
  public void testTruncatedNewFileModeRaisesPatchFailed() throws IOException {
    // Regression test: a "new file mode" line shorter than 18 characters
    // (the index PatchUtil.applyInternal reaches with charAt(17)) must
    // produce a declared PatchFailedException, not an uncaught
    // StringIndexOutOfBoundsException.
    Path patchFile = scratch.file("/root/patchfile", "diff --git a/foo b/foo", "new file mode 1");
    PatchFailedException expected =
        assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected).hasMessageThat().contains("Truncated file mode");
  }

  @Test
  public void testTruncatedNewModeRaisesPatchFailed() throws IOException {
    // Regression test: a "new mode" line shorter than 13 characters
    // (the index PatchUtil.applyInternal reaches with charAt(12)) must
    // produce a declared PatchFailedException, not an uncaught
    // StringIndexOutOfBoundsException.
    Path patchFile = scratch.file("/root/patchfile", "diff --git a/foo b/foo", "new mode 1");
    PatchFailedException expected =
        assertThrows(PatchFailedException.class, () -> PatchUtil.apply(patchFile, 1, root));
    assertThat(expected).hasMessageThat().contains("Truncated file mode");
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
        "/root/foo.cc", "line1", "line2", "line3", "line4", "line5", "line6", "line7", "line8");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo.cc b/foo.cc",
            "index f3008f9..ec4aaa0 100644",
            "--- a/foo.cc",
            "+++ b/foo.cc",
            "@@ -1,8 +1,9 @@",
            " line1",
            " line2",
            " line3",
            " WRONG", // Should be "line4", in the middle so fuzz can't help
            " ALSO WRONG", // Should be "line5"
            " line6",
            "+inserted",
            " line7",
            " line8");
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
  public void testMatchWithFuzz() throws IOException, PatchFailedException {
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
            "@@ -2,4 +2,5 @@",
            " ",
            " void main(){",
            "   printf(\"Hello foo\");",
            "+  printf(\"Hello from patch\");",
            " WRONG CONTEXT LINE"); // Last context line doesn't match, but fuzz can drop it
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
  public void testApplyPatchWithNoNewlineAtEndOfFile_addNewline()
      throws IOException, PatchFailedException {
    // Regression test for https://github.com/bazelbuild/bazel/issues/17376
    Path foo =
        scratch.file(
            "/root/FormatTokenSource.h",
            "class IndexedTokenSource : public FormatTokenSource {",
            "",
            "#undef DEBUG_TYPE",
            "",
            "#endif");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- FormatTokenSource.h",
            "+++ FormatTokenSource.h",
            "@@ -1,5 +1,5 @@",
            "-class IndexedTokenSource : public FormatTokenSource {",
            "+class LLVM_GSL_POINTER IndexedTokenSource : public FormatTokenSource {",
            " ",
            " #undef DEBUG_TYPE",
            " ",
            "-#endif",
            "\\ No newline at end of file",
            "+#endif");
    PatchUtil.apply(patchFile, 0, root);
    ImmutableList<String> expected =
        ImmutableList.of(
            "class LLVM_GSL_POINTER IndexedTokenSource : public FormatTokenSource {",
            "",
            "#undef DEBUG_TYPE",
            "",
            "#endif");
    assertThat(FileSystemUtils.readLines(foo, UTF_8)).isEqualTo(expected);
  }

  @Test
  public void testApplyPatchWithNoNewlineAtEndOfFile_stillNoNewline()
      throws IOException, PatchFailedException {
    Path foo = scratch.file("/root/foo.txt", "line1", "line2", "#endif");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- a/foo.txt",
            "+++ b/foo.txt",
            "@@ -1,3 +1,3 @@",
            " line1",
            " line2",
            "-#endif",
            "\\ No newline at end of file",
            "+#endif_modified",
            "\\ No newline at end of file");
    PatchUtil.apply(patchFile, 1, root);
    ImmutableList<String> expected = ImmutableList.of("line1", "line2", "#endif_modified");
    assertThat(FileSystemUtils.readLines(foo, UTF_8)).isEqualTo(expected);
  }

  @Test
  public void testApplyPatchWithNoNewlineAtEndOfFile_contextLine()
      throws IOException, PatchFailedException {
    Path foo = scratch.file("/root/foo.txt", "old", "tail");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- a/foo.txt",
            "+++ b/foo.txt",
            "@@ -1,2 +1,2 @@",
            "-old",
            "+new",
            " tail",
            "\\ No newline at end of file");
    PatchUtil.apply(patchFile, 1, root);
    ImmutableList<String> expected = ImmutableList.of("new", "tail");
    assertThat(FileSystemUtils.readLines(foo, UTF_8)).isEqualTo(expected);
  }

  @Test
  public void testApplyPatchWithNoNewlineAtEndOfFile_addFile()
      throws IOException, PatchFailedException {
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/newfile b/newfile",
            "new file mode 100644",
            "--- /dev/null",
            "+++ b/newfile",
            "@@ -0,0 +1 @@",
            "+hello, world",
            "\\ No newline at end of file");
    PatchUtil.apply(patchFile, 1, root);
    Path newFile = root.getRelative("newfile");
    assertThat(FileSystemUtils.readLines(newFile, UTF_8)).containsExactly("hello, world");
  }

  @Test
  public void testApplyPatchWithNoNewlineAtEndOfFile_deleteFile()
      throws IOException, PatchFailedException {
    Path oldFile = scratch.file("/root/oldfile", "bye, world");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "--- a/oldfile",
            "+++ /dev/null",
            "@@ -1 +0,0 @@",
            "-bye, world",
            "\\ No newline at end of file");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(oldFile.exists()).isFalse();
  }

  @Test
  public void testApplyPatchWithNoNewlineAtEndOfFile_multipleFiles()
      throws IOException, PatchFailedException {
    Path foo = scratch.file("/root/foo.txt", "foo_old");
    Path bar = scratch.file("/root/bar.txt", "bar_old");
    Path patchFile =
        scratch.file(
            "/root/patchfile",
            "diff --git a/foo.txt b/foo.txt",
            "--- a/foo.txt",
            "+++ b/foo.txt",
            "@@ -1 +1 @@",
            "-foo_old",
            "\\ No newline at end of file",
            "+foo_new",
            "diff --git a/bar.txt b/bar.txt",
            "--- a/bar.txt",
            "+++ b/bar.txt",
            "@@ -1 +1 @@",
            "-bar_old",
            "+bar_new",
            "\\ No newline at end of file");
    PatchUtil.apply(patchFile, 1, root);
    assertThat(FileSystemUtils.readLines(foo, UTF_8)).containsExactly("foo_new");
    assertThat(FileSystemUtils.readLines(bar, UTF_8)).containsExactly("bar_new");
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
        .getRelative("dangling_escape")
        .createSymbolicLink(PathFragment.create("../outside/new.txt"));
    repoDir.getRelative("intra_dangling").createSymbolicLink(PathFragment.create("missing_inside"));
    Path intraLink = repoDir.getRelative("intra_link");
    intraLink.createSymbolicLink(PathFragment.create("intra_target.txt"));

    Path addEscapePatch =
        scratch.file(
            "/root/add_escape.patch",
            "--- /dev/null",
            "+++ b/dangling_escape",
            "@@ -0,0 +1,1 @@",
            "+pwn");
    PatchFailedException addEscapeEx =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(addEscapePatch, /* strip= */ 1, repoDir));
    assertThat(addEscapeEx)
        .hasMessageThat()
        .contains("Cannot patch file outside of external repository");
    assertThat(outsideDir.getRelative("new.txt").exists()).isFalse();

    Path renameEscapePatch =
        scratch.file(
            "/root/rename_escape.patch",
            "diff --git a/src.txt b/dangling_escape",
            "similarity index 100%",
            "rename from src.txt",
            "rename to dangling_escape");
    PatchFailedException renameEscapeEx =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(renameEscapePatch, /* strip= */ 1, repoDir));
    assertThat(renameEscapeEx)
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
    Path outsideSecret = testRoot.getRelative("outside/secret.txt");
    FileSystemUtils.writeContent(outsideSecret, UTF_8, "original\n");
    // Dummy file inside the repo so PathFragment normalization of "escape_dir/../secret.txt" ->
    // "secret.txt" would resolve to an existing intra-repo path if raw targets were not checked.
    FileSystemUtils.writeContent(realRepoDir.getChild("secret.txt"), UTF_8, "dummy\n");

    java.nio.file.Path repoNio = java.nio.file.Path.of(realRepoDir.getPathString());
    Files.createSymbolicLink(
        repoNio.resolve("escape_dir"), java.nio.file.Path.of("../outside/subdir"));
    Files.createSymbolicLink(repoNio.resolve("rel_escape"), java.nio.file.Path.of("escape_dir/.."));
    Files.createSymbolicLink(
        repoNio.resolve("leaf_escape"), java.nio.file.Path.of("escape_dir/../secret.txt"));
    realRepoDir.getChild("real_sub").createDirectory();
    Files.createSymbolicLink(
        repoNio.resolve("sub_escape"), java.nio.file.Path.of("real_sub/../../outside"));
    Files.createSymbolicLink(
        repoNio.resolve("dot_escape"), java.nio.file.Path.of("./../outside/secret.txt"));

    List<String> escapeDirs = new ArrayList<>();
    escapeDirs.add("rel_escape");
    escapeDirs.add("sub_escape");
    if (OS.getCurrent() != OS.WINDOWS) {
      Files.createSymbolicLink(
          repoNio.resolve("abs_escape"),
          java.nio.file.Path.of(realRepoDir.getPathString(), "escape_dir/.."));
      escapeDirs.add("abs_escape");
    }

    for (String dir : escapeDirs) {
      Path addPatch = testRoot.getChild("add_" + dir + ".patch");
      FileSystemUtils.writeLinesAs(
          addPatch, UTF_8, "--- /dev/null", "+++ b/" + dir + "/pwn.txt", "@@ -0,0 +1,1 @@", "+pwn");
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
        "--- a/rel_escape/secret.txt",
        "+++ b/rel_escape/secret.txt",
        "@@ -1 +1 @@",
        "-original",
        "+pwned");
    PatchFailedException modifyEx =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(modifyPatch, /* strip= */ 1, realRepoDir));
    assertThat(modifyEx)
        .hasMessageThat()
        .contains("Cannot patch file outside of external repository");

    Path leafPatch = testRoot.getChild("leaf.patch");
    FileSystemUtils.writeLinesAs(
        leafPatch, UTF_8, "--- /dev/null", "+++ b/leaf_escape", "@@ -0,0 +1,1 @@", "+pwned");
    PatchFailedException leafEx =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(leafPatch, /* strip= */ 1, realRepoDir));
    assertThat(leafEx)
        .hasMessageThat()
        .contains("Cannot patch file outside of external repository");

    Path dotPatch = testRoot.getChild("dot.patch");
    FileSystemUtils.writeLinesAs(
        dotPatch, UTF_8, "--- /dev/null", "+++ b/dot_escape", "@@ -0,0 +1,1 @@", "+pwned");
    PatchFailedException dotEx =
        assertThrows(
            PatchFailedException.class,
            () -> PatchUtil.apply(dotPatch, /* strip= */ 1, realRepoDir));
    assertThat(dotEx).hasMessageThat().contains("Cannot patch file outside of external repository");

    assertThat(testRoot.getRelative("outside/pwn.txt").exists()).isFalse();
    assertThat(new String(FileSystemUtils.readContent(outsideSecret), UTF_8))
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
    // A case-sensitive file system that, like case-sensitive volumes on macOS, still reports that
    // it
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
        patch, UTF_8, "--- /dev/null", "+++ b/abs_case/pwn.txt", "@@ -0,0 +1,1 @@", "+pwn");
    PatchFailedException ex =
        assertThrows(
            PatchFailedException.class, () -> PatchUtil.apply(patch, /* strip= */ 1, repoDir));
    assertThat(ex).hasMessageThat().contains("Cannot patch file outside of external repository");
    assertThat(siblingDir.getRelative("pwn.txt").exists()).isFalse();
  }
}

