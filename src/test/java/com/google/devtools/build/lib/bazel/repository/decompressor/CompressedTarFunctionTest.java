// Copyright 2016 The Bazel Authors. All rights reserved.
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
import static com.google.devtools.build.lib.bazel.repository.decompressor.TestArchiveDescriptor.INNER_FOLDER_NAME;
import static com.google.devtools.build.lib.bazel.repository.decompressor.TestArchiveDescriptor.ROOT_FOLDER_NAME;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystem.NotASymlinkException;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.vfs.util.FileSystems;
import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.util.HashMap;
import java.util.zip.GZIPInputStream;
import org.apache.commons.compress.archivers.tar.TarArchiveEntry;
import org.apache.commons.compress.archivers.tar.TarArchiveOutputStream;
import org.apache.commons.compress.compressors.gzip.GzipCompressorOutputStream;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.rules.TestName;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests decompressing archives. */
@RunWith(JUnit4.class)
public class CompressedTarFunctionTest {
  @Rule public TestName name = new TestName();
  @Rule public TemporaryFolder folder = new TemporaryFolder();

  /* Tarball, created by "tar -czf <ARCHIVE_NAME> <files...>" */
  private static final String ARCHIVE_NAME = "test_decompress_archive.tar.gz";

  private TestArchiveDescriptor archiveDescriptor;

  /** Provides a test filesystem descriptor for a test. NOTE: unique per individual test ONLY. */
  @Before
  public void setUpFs() {
    archiveDescriptor =
        new TestArchiveDescriptor(
            ARCHIVE_NAME,
            /* outDirName= */ this.getClass().getSimpleName() + "_" + name.getMethodName(),
            true);
  }

  /**
   * Test decompressing a tar.gz file with hard link file and symbolic link file inside without
   * stripping a prefix
   */
  @Test
  public void testDecompressWithoutPrefix() throws Exception {
    Path outputDir = decompress(archiveDescriptor.createDescriptorBuilder().build());

    archiveDescriptor.assertOutputFiles(outputDir, ROOT_FOLDER_NAME, INNER_FOLDER_NAME);
  }

  /**
   * Test decompressing a tar.gz file with hard link file and symbolic link file inside and
   * stripping a prefix
   */
  @Test
  public void testDecompressWithPrefix() throws Exception {
    DecompressorDescriptor.Builder descriptorBuilder =
        archiveDescriptor.createDescriptorBuilder().setPrefix(ROOT_FOLDER_NAME);
    Path outputDir = decompress(descriptorBuilder.build());

    archiveDescriptor.assertOutputFiles(outputDir, INNER_FOLDER_NAME);
  }

  /**
   * Test decompressing a tar.gz file with hard link file and symbolic link file inside and
   * stripping the first component.
   */
  @Test
  public void testDecompressWithStripComponents() throws Exception {
    DecompressorDescriptor.Builder descriptorBuilder =
        archiveDescriptor.createDescriptorBuilder().setStripComponents(1);
    Path outputDir = decompress(descriptorBuilder.build());

    archiveDescriptor.assertOutputFiles(outputDir, INNER_FOLDER_NAME);
  }

  /**
   * Test decompressing a tar.gz file, with some entries being renamed during the extraction
   * process.
   */
  @Test
  public void testDecompressWithRenamedFiles() throws Exception {
    String innerDirName = ROOT_FOLDER_NAME + "/" + INNER_FOLDER_NAME;

    HashMap<String, String> renameFiles = new HashMap<>();
    renameFiles.put(innerDirName + "/hardLinkFile", innerDirName + "/renamedFile");
    DecompressorDescriptor.Builder descriptorBuilder =
        archiveDescriptor.createDescriptorBuilder().setRenameFiles(renameFiles);
    Path outputDir = decompress(descriptorBuilder.build());

    Path innerDir = outputDir.getRelative(ROOT_FOLDER_NAME).getRelative(INNER_FOLDER_NAME);
    assertThat(innerDir.getRelative("renamedFile").exists()).isTrue();
  }

  /** Test that entry renaming is applied prior to prefix stripping. */
  @Test
  public void testDecompressWithRenamedFilesAndPrefix() throws Exception {
    String innerDirName = ROOT_FOLDER_NAME + "/" + INNER_FOLDER_NAME;

    HashMap<String, String> renameFiles = new HashMap<>();
    renameFiles.put(innerDirName + "/hardLinkFile", innerDirName + "/renamedFile");
    DecompressorDescriptor.Builder descriptorBuilder =
        archiveDescriptor
            .createDescriptorBuilder()
            .setPrefix(ROOT_FOLDER_NAME)
            .setRenameFiles(renameFiles);
    Path outputDir = decompress(descriptorBuilder.build());

    Path innerDir = outputDir.getRelative(INNER_FOLDER_NAME);
    assertThat(innerDir.getRelative("renamedFile").exists()).isTrue();
  }

  /** Test that entry renaming is applied prior to component stripping. */
  @Test
  public void testDecompressWithRenamedFilesAndStripComponents() throws Exception {
    String innerDirName = ROOT_FOLDER_NAME + "/" + INNER_FOLDER_NAME;

    HashMap<String, String> renameFiles = new HashMap<>();
    renameFiles.put(innerDirName + "/hardLinkFile", innerDirName + "/renamedFile");
    DecompressorDescriptor.Builder descriptorBuilder =
        archiveDescriptor
            .createDescriptorBuilder()
            .setStripComponents(1)
            .setRenameFiles(renameFiles);
    Path outputDir = decompress(descriptorBuilder.build());

    Path innerDir = outputDir.getRelative(INNER_FOLDER_NAME);
    assertThat(innerDir.getRelative("renamedFile").exists()).isTrue();
  }

  private Path decompress(DecompressorDescriptor descriptor) throws Exception {
    return new CompressedTarFunction() {
      @Override
      protected InputStream getDecompressorStream(BufferedInputStream compressedInputStream)
          throws IOException {
        return new GZIPInputStream(compressedInputStream);
      }
    }.decompress(descriptor);
  }

  @Test
  public void testDecompressTarWithUpLevelReference() throws Exception {
    FileSystem fs = FileSystems.getNativeFileSystem();
    File tarGzFile = folder.newFile("malicious.tar.gz");
    try (FileOutputStream fos = new FileOutputStream(tarGzFile);
        GzipCompressorOutputStream gzos = new GzipCompressorOutputStream(fos);
        TarArchiveOutputStream tos = new TarArchiveOutputStream(gzos)) {
      TarArchiveEntry entry = new TarArchiveEntry("../foo");
      entry.setSize(3);
      tos.putArchiveEntry(entry);
      tos.write("bar".getBytes(UTF_8));
      tos.closeArchiveEntry();
    }
    Path tarGzPath = fs.getPath(tarGzFile.getAbsolutePath());

    DecompressorDescriptor descriptor =
        DecompressorDescriptor.builder()
            .setArchivePath(tarGzPath)
            .setDestinationPath(tarGzPath.getParentDirectory().getRelative("out"))
            .build();
    IOException thrown = assertThrows(IOException.class, () -> decompress(descriptor));
    assertThat(thrown).hasMessageThat().contains("path is escaping the destination directory");
  }

  @Test
  public void testDecompressTarWithSymlinkEscape() throws Exception {
    FileSystem fs = FileSystems.getNativeFileSystem();
    File tarGzFile = folder.newFile("malicious_symlink.tar.gz");
    try (FileOutputStream fos = new FileOutputStream(tarGzFile);
        GzipCompressorOutputStream gzos = new GzipCompressorOutputStream(fos);
        TarArchiveOutputStream tos = new TarArchiveOutputStream(gzos)) {
      TarArchiveEntry entry = new TarArchiveEntry("link", TarArchiveEntry.LF_SYMLINK);
      entry.setLinkName("../foo");
      entry.setIds(0, 0);
      entry.setNames("user", "group");
      tos.putArchiveEntry(entry);
      tos.closeArchiveEntry();
    }
    Path tarGzPath = fs.getPath(tarGzFile.getAbsolutePath());

    DecompressorDescriptor descriptor =
        DecompressorDescriptor.builder()
            .setArchivePath(tarGzPath)
            .setDestinationPath(tarGzPath.getParentDirectory().getRelative("out"))
            .build();
    IOException thrown = assertThrows(IOException.class, () -> decompress(descriptor));
    assertThat(thrown)
        .hasMessageThat()
        .contains("Tar entries cannot refer to files outside of their directory");
  }

  @Test
  public void testDecompressTarWithHardLinkEscape() throws Exception {
    FileSystem fs = FileSystems.getNativeFileSystem();
    File victimFile = new File(folder.newFolder("victim"), "precious.txt");
    Files.writeString(victimFile.toPath(), "precious");
    File tarGzFile = folder.newFile("malicious_hardlink.tar.gz");
    try (FileOutputStream fos = new FileOutputStream(tarGzFile);
        GzipCompressorOutputStream gzos = new GzipCompressorOutputStream(fos);
        TarArchiveOutputStream tos = new TarArchiveOutputStream(gzos)) {
      // A hard link to a file outside of the destination directory...
      TarArchiveEntry link = new TarArchiveEntry("pwn", TarArchiveEntry.LF_LINK);
      link.setLinkName("../victim/precious.txt");
      tos.putArchiveEntry(link);
      tos.closeArchiveEntry();

      // ...followed by a regular file of the same name, which would be written through the link.
      TarArchiveEntry regularFile = new TarArchiveEntry("pwn");
      byte[] regularFileContents = "overwritten".getBytes(UTF_8);
      regularFile.setSize(regularFileContents.length);
      tos.putArchiveEntry(regularFile);
      tos.write(regularFileContents);
      tos.closeArchiveEntry();
    }
    Path tarGzPath = fs.getPath(tarGzFile.getAbsolutePath());

    DecompressorDescriptor descriptor =
        DecompressorDescriptor.builder()
            .setArchivePath(tarGzPath)
            .setDestinationPath(tarGzPath.getParentDirectory().getRelative("out"))
            .build();
    IOException thrown = assertThrows(IOException.class, () -> decompress(descriptor));
    assertThat(thrown)
        .hasMessageThat()
        .contains("Tar entries cannot refer to files outside of their directory");
    assertThat(Files.readString(victimFile.toPath())).isEqualTo("precious");
  }

  @Test
  public void testDecompressTarWithHardLinkWithUpLevelReferenceInsideDestination()
      throws Exception {
    FileSystem fs = FileSystems.getNativeFileSystem();
    File tarGzFile = folder.newFile("hardlink.tar.gz");
    try (FileOutputStream fos = new FileOutputStream(tarGzFile);
        GzipCompressorOutputStream gzos = new GzipCompressorOutputStream(fos);
        TarArchiveOutputStream tos = new TarArchiveOutputStream(gzos)) {
      TarArchiveEntry regularFile = new TarArchiveEntry("file");
      byte[] regularFileContents = "hello".getBytes(UTF_8);
      regularFile.setSize(regularFileContents.length);
      tos.putArchiveEntry(regularFile);
      tos.write(regularFileContents);
      tos.closeArchiveEntry();

      // The link target contains an up-level reference, but doesn't escape the destination.
      TarArchiveEntry link = new TarArchiveEntry("link", TarArchiveEntry.LF_LINK);
      link.setLinkName("dir/../file");
      tos.putArchiveEntry(link);
      tos.closeArchiveEntry();
    }
    Path tarGzPath = fs.getPath(tarGzFile.getAbsolutePath());

    DecompressorDescriptor descriptor =
        DecompressorDescriptor.builder()
            .setArchivePath(tarGzPath)
            .setDestinationPath(tarGzPath.getParentDirectory().getRelative("out"))
            .build();
    Path outputDir = decompress(descriptor);

    assertThat(Files.readString(java.nio.file.Paths.get(outputDir.getRelative("link").toString())))
        .isEqualTo("hello");
  }

  @Test
  public void testDecompressTarWithChainedSymlinkEscape() throws Exception {
    FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Path outDir = fs.getPath("/out");
    Path tarGzPath = fs.getPath("/chained_symlink.tar.gz");

    // Symlink entries in the tar archive are processed in deterministic insertion order
    // (guaranteed by LinkedHashMap in CompressedTarFunction).
    String a = "a";
    String b = "b";
    String w = "w";
    String x = "x";

    try (OutputStream os = tarGzPath.getOutputStream();
        GzipCompressorOutputStream gzos = new GzipCompressorOutputStream(os);
        TarArchiveOutputStream tos = new TarArchiveOutputStream(gzos)) {

      // E1: a -> .
      TarArchiveEntry e1 = new TarArchiveEntry(a, TarArchiveEntry.LF_SYMLINK);
      e1.setLinkName(".");
      tos.putArchiveEntry(e1);
      tos.closeArchiveEntry();

      // E2: a/b -> ..
      TarArchiveEntry e2 = new TarArchiveEntry(a + "/" + b, TarArchiveEntry.LF_SYMLINK);
      e2.setLinkName("..");
      tos.putArchiveEntry(e2);
      tos.closeArchiveEntry();

      // E3: w/x -> ../b
      TarArchiveEntry e3 = new TarArchiveEntry(w + "/" + x, TarArchiveEntry.LF_SYMLINK);
      e3.setLinkName("../" + b);
      tos.putArchiveEntry(e3);
      tos.closeArchiveEntry();

      // E4: w/x/target -> escaped
      TarArchiveEntry e4 = new TarArchiveEntry(w + "/" + x + "/target", TarArchiveEntry.LF_SYMLINK);
      e4.setLinkName("escaped");
      tos.putArchiveEntry(e4);
      tos.closeArchiveEntry();
    }

    DecompressorDescriptor descriptor =
        DecompressorDescriptor.builder()
            .setArchivePath(tarGzPath)
            .setDestinationPath(outDir)
            .build();

    // With the fix, this should throw NotASymlinkException because E1 (or E3)
    // will try to overwrite an existing directory with a symlink.
    assertThrows(NotASymlinkException.class, () -> decompress(descriptor));

    // Verify that the escape link was NOT created.
    Path escapeLink = outDir.getParentDirectory().getRelative("target");
    assertThat(escapeLink.exists()).isFalse();
  }

  @Test
  public void decompressTarWithSymlinkSharingStripPrefix() throws Exception {
    // Creates the example archive described in https://github.com/bazelbuild/bazel/issues/30015.
    // Also includes an absolute symlink to show it's deprefixed correctly.
    FileSystem fs = FileSystems.getNativeFileSystem();
    File archive = folder.newFile("symlink_with_same_strip_prefix.tar.gz");
    try (FileOutputStream fos = new FileOutputStream(archive);
        GzipCompressorOutputStream gzos = new GzipCompressorOutputStream(fos);
        TarArchiveOutputStream tos = new TarArchiveOutputStream(gzos)) {

      // Create two directory entries:
      //  - a_prefix
      //  - a_prefix/a_prefix
      TarArchiveEntry directory = new TarArchiveEntry("a_prefix/");
      tos.putArchiveEntry(directory);
      tos.closeArchiveEntry();
      TarArchiveEntry subdirectory = new TarArchiveEntry("a_prefix/a_prefix/");
      tos.putArchiveEntry(subdirectory);
      tos.closeArchiveEntry();

      // Create the two regular files:
      // - a_prefix/regular_file
      // - a_prefix/a_prefix/other_file
      TarArchiveEntry regularFile = new TarArchiveEntry("a_prefix/regular_file");
      byte[] regularFileContents = "hello".getBytes();
      regularFile.setSize(regularFileContents.length);
      tos.putArchiveEntry(regularFile);
      tos.write(regularFileContents);
      tos.closeArchiveEntry();

      TarArchiveEntry otherFile = new TarArchiveEntry("a_prefix/a_prefix/other_file");
      byte[] otherFileContents = "world".getBytes();
      otherFile.setSize(otherFileContents.length);
      tos.putArchiveEntry(otherFile);
      tos.write(otherFileContents);
      tos.closeArchiveEntry();

      // Create the symbolic link pointing to other_file:
      // - a_prefix/symbolic_file -> a_prefix/other_file
      TarArchiveEntry symbolicFile =
          new TarArchiveEntry("a_prefix/symbolic_file", TarArchiveEntry.LF_SYMLINK);
      symbolicFile.setLinkName("a_prefix/other_file");
      symbolicFile.setSize(0);
      tos.putArchiveEntry(symbolicFile);
      tos.closeArchiveEntry();

      // Create an absolute symbolic link pointing to other_file:
      // - a_prefix/abs_symbolic_file -> /a_prefix/a_prefix/other_file
      TarArchiveEntry absSymbolicFile =
          new TarArchiveEntry("a_prefix/abs_symbolic_file", TarArchiveEntry.LF_SYMLINK);
      absSymbolicFile.setLinkName("/a_prefix/a_prefix/other_file");
      absSymbolicFile.setSize(0);
      tos.putArchiveEntry(absSymbolicFile);
      tos.closeArchiveEntry();
    }
    Path archivePath = fs.getPath(archive.getAbsolutePath());
    Path extractPath = fs.getPath(folder.newFolder().getAbsolutePath());

    DecompressorDescriptor descriptor =
        DecompressorDescriptor.builder()
            .setArchivePath(archivePath)
            .setDestinationPath(extractPath)
            .setPrefix("a_prefix")
            .build();
    Path outputDir = decompress(descriptor);

    // Verify the relative symbolic link.
    Path outputSymbolicFile = outputDir.getRelative("symbolic_file");
    assertWithMessage("symbolic_file should exist")
        .that(outputSymbolicFile.exists(Symlinks.NOFOLLOW))
        .isTrue();

    Path symlinkTarget = outputDir.getRelative(outputSymbolicFile.readSymbolicLink());
    assertWithMessage("symbolic_file target should exist: %s", symlinkTarget)
        .that(symlinkTarget.exists())
        .isTrue();

    assertWithMessage("a_prefix/other_file and symbolic_file should be the same file")
        .that(
            Files.isSameFile(
                java.nio.file.Paths.get(outputDir.getRelative("a_prefix/other_file").toString()),
                java.nio.file.Paths.get(outputDir.getRelative("symbolic_file").toString())))
        .isTrue();

    // Verify the absolute symbolic link.
    Path outputAbsSymbolicFile = outputDir.getRelative("abs_symbolic_file");
    assertWithMessage("abs_symbolic_file should exist")
        .that(outputSymbolicFile.exists(Symlinks.NOFOLLOW))
        .isTrue();

    Path absSymlinkTarget = outputDir.getRelative(outputAbsSymbolicFile.readSymbolicLink());
    assertWithMessage("abs_symbolic_file target should exist: %s", absSymlinkTarget)
        .that(absSymlinkTarget.exists())
        .isTrue();

    assertWithMessage("a_prefix/other_file and abs_symbolic_file should be the same file")
        .that(
            Files.isSameFile(
                java.nio.file.Paths.get(outputDir.getRelative("a_prefix/other_file").toString()),
                java.nio.file.Paths.get(outputDir.getRelative("abs_symbolic_file").toString())))
        .isTrue();
  }

  @Test
  public void testDecompressTarAfterHardLinkDeletesParentSymlink() throws Exception {
    FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Path archive = fs.getPath("/archive.tar.gz");
    Path output = fs.getPath("/out");
    output.getChild("empty").createDirectoryAndParents();
    Path directory = output.getChild("d");
    directory.createSymbolicLink(output);
    byte[] contents = "data".getBytes(UTF_8);

    try (GzipCompressorOutputStream gzip =
            new GzipCompressorOutputStream(archive.getOutputStream());
        TarArchiveOutputStream tar = new TarArchiveOutputStream(gzip)) {
      // d/d names the preexisting symlink after resolving its parent.
      TarArchiveEntry link = new TarArchiveEntry("d/d", TarArchiveEntry.LF_LINK);
      link.setLinkName("empty");
      tar.putArchiveEntry(link);
      tar.closeArchiveEntry();

      TarArchiveEntry file = new TarArchiveEntry("d/file");
      file.setSize(contents.length);
      tar.putArchiveEntry(file);
      tar.write(contents);
      tar.closeArchiveEntry();
    }

    var unused =
        decompress(
            DecompressorDescriptor.builder()
                .setArchivePath(archive)
                .setDestinationPath(output)
                .build());
    assertThat(FileSystemUtils.readContent(directory.getChild("file"), UTF_8)).isEqualTo("data");
  }

  /**
   * Verifies that a hard link entry cannot delete and replace a placeholder directory created for a
   * nested symlink entry (whether targeting a regular file or an empty directory), preventing
   * chained symlinks from modifying files outside the destination directory.
   */
  @Test
  public void testDecompressTarWithHardLinkReplacingPlaceholderDirectory() throws Exception {
    for (String linkTarget : ImmutableList.of("foo.txt", "empty")) {
      FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
      Path workDir = fs.getPath("/work");
      workDir.createDirectoryAndParents();
      Path outDir = workDir.getRelative("out");
      Path outsideFile = workDir.getRelative("outside.txt");
      FileSystemUtils.writeContent(outsideFile, UTF_8, "initial");
      Path tarGzPath = workDir.getRelative("archive.tar.gz");

      try (OutputStream os = tarGzPath.getOutputStream();
          GzipCompressorOutputStream gzos = new GzipCompressorOutputStream(os);
          TarArchiveOutputStream tos = new TarArchiveOutputStream(gzos)) {
        TarArchiveEntry regularFile = new TarArchiveEntry("foo.txt");
        byte[] contents = "hello".getBytes(UTF_8);
        regularFile.setSize(contents.length);
        tos.putArchiveEntry(regularFile);
        tos.write(contents);
        tos.closeArchiveEntry();

        TarArchiveEntry emptyDir = new TarArchiveEntry("empty/");
        tos.putArchiveEntry(emptyDir);
        tos.closeArchiveEntry();

        TarArchiveEntry symlinkA = new TarArchiveEntry("a", TarArchiveEntry.LF_SYMLINK);
        symlinkA.setLinkName(".");
        tos.putArchiveEntry(symlinkA);
        tos.closeArchiveEntry();

        // Creating "a/b" creates the empty placeholder directory "a".
        TarArchiveEntry symlinkAb = new TarArchiveEntry("a/b", TarArchiveEntry.LF_SYMLINK);
        symlinkAb.setLinkName("..");
        tos.putArchiveEntry(symlinkAb);
        tos.closeArchiveEntry();

        // Replacing placeholder directory "a" with a hard link would otherwise let deferred symlink
        // materialization overwrite "a" with a symlink.
        TarArchiveEntry hardLinkA = new TarArchiveEntry("a", TarArchiveEntry.LF_LINK);
        hardLinkA.setLinkName(linkTarget);
        tos.putArchiveEntry(hardLinkA);
        tos.closeArchiveEntry();

        TarArchiveEntry symlinkOutside =
            new TarArchiveEntry("b/outside.txt", TarArchiveEntry.LF_SYMLINK);
        symlinkOutside.setLinkName("bar");
        tos.putArchiveEntry(symlinkOutside);
        tos.closeArchiveEntry();

        TarArchiveEntry hardLinkB = new TarArchiveEntry("b", TarArchiveEntry.LF_LINK);
        hardLinkB.setLinkName(linkTarget);
        tos.putArchiveEntry(hardLinkB);
        tos.closeArchiveEntry();
      }

      DecompressorDescriptor descriptor =
          DecompressorDescriptor.builder()
              .setArchivePath(tarGzPath)
              .setDestinationPath(outDir)
              .build();

      IOException thrown = assertThrows(IOException.class, () -> decompress(descriptor));
      assertThat(thrown).hasMessageThat().contains("cannot replace directory with hard link");
      assertThat(outsideFile.isSymbolicLink()).isFalse();
      assertThat(FileSystemUtils.readContent(outsideFile, UTF_8)).isEqualTo("initial");
    }
  }
}
