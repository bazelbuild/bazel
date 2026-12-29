// Copyright 2022 The Bazel Authors. All rights reserved.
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
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.util.FileSystems;
import com.google.devtools.build.runfiles.Runfiles;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.util.HashMap;
import org.apache.commons.compress.archivers.ar.ArArchiveEntry;
import org.apache.commons.compress.archivers.ar.ArArchiveOutputStream;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests decompressing archives. */
@RunWith(JUnit4.class)
public class ArFunctionTest {
  @Rule public TemporaryFolder folder = new TemporaryFolder();

  /*
   * .ar archive created with ar cr test_files.ar archived_first.txt archived_second.md
   * The files contain short UTF-8 encoded strings.
   */
  private static final String ARCHIVE_NAME = "test_files.ar";
  private static final String PATH_TO_TEST_ARCHIVE =
      "/com/google/devtools/build/lib/bazel/repository/decompressor/";
  private static final String FIRST_FILE_NAME = "archived_first.txt";
  private static final String SECOND_FILE_NAME = "archived_second.md";

  @Test
  public void testDecompress() throws Exception {
    Path outputDir = decompress(createDescriptorBuilder().build());

    assertThat(outputDir.exists()).isTrue();
    Path firstFile = outputDir.getRelative(FIRST_FILE_NAME);
    assertThat(firstFile.exists()).isTrue();
    // There are 20 bytes in the content "this is test file 1"
    assertThat(firstFile.getFileSize()).isEqualTo(20);
    assertThat(firstFile.isSymbolicLink()).isFalse();

    Path secondFile = outputDir.getRelative(SECOND_FILE_NAME);
    assertThat(secondFile.exists()).isTrue();
    // There are 20 bytes in the content "this is the second test file"
    assertThat(secondFile.getFileSize()).isEqualTo(29);
    assertThat(secondFile.isSymbolicLink()).isFalse();
  }

  /**
   * Test decompressing an ar file, with some entries being renamed during the extraction process.
   */
  @Test
  public void testDecompressWithRenamedFiles() throws Exception {
    HashMap<String, String> renameFiles = new HashMap<>();
    renameFiles.put("archived_first.txt", "renamed_file.txt");
    DecompressorDescriptor.Builder descriptorBuilder =
        createDescriptorBuilder().setRenameFiles(renameFiles);
    Path outputDir = decompress(descriptorBuilder.build());

    assertThat(outputDir.exists()).isTrue();
    Path renamedFile = outputDir.getRelative("renamed_file.txt");
    assertThat(renamedFile.exists()).isTrue();
  }

  private Path decompress(DecompressorDescriptor descriptor) throws Exception {
    return new ArFunction().decompress(descriptor);
  }

  /**
   * Test decompressing a BSD ar archive (as created by the macOS ar and ranlib) with long names
   * ("#1/len") that are padded with NUL bytes.
   */
  @Test
  public void testDecompressBsdLongNamesWithNulPadding() throws Exception {
    FileSystem fs = FileSystems.getNativeFileSystem();
    File arFile = folder.newFile("bsd.ar");
    try (FileOutputStream out = new FileOutputStream(arFile)) {
      out.write("!<arch>\n".getBytes(UTF_8));
      writeBsdLongNameMember(out, "__.SYMDEF SORTED\0\0\0\0", new byte[8]);
      writeBsdLongNameMember(out, "a_long_object_name.o\0\0\0\0", "content".getBytes(UTF_8));
    }
    Path arPath = fs.getPath(arFile.getAbsolutePath());
    Path outDir = arPath.getParentDirectory().getRelative("out");

    Path outputDir =
        decompress(
            DecompressorDescriptor.builder()
                .setArchivePath(arPath)
                .setDestinationPath(outDir)
                .build());

    assertThat(outputDir.getRelative("__.SYMDEF SORTED").exists()).isTrue();
    Path objectFile = outputDir.getRelative("a_long_object_name.o");
    assertThat(objectFile.exists()).isTrue();
    assertThat(objectFile.getFileSize()).isEqualTo(7);
  }

  private static void writeBsdLongNameMember(FileOutputStream out, String name, byte[] data)
      throws IOException {
    int size = name.length() + data.length;
    String header =
        String.format(
            "%-16s%-12s%-6s%-6s%-8s%-10s`\n", "#1/" + name.length(), "0", "0", "0", "644", size);
    out.write(header.getBytes(UTF_8));
    out.write(name.getBytes(UTF_8));
    out.write(data);
    if (size % 2 != 0) {
      out.write('\n');
    }
  }

  @Test
  public void testDecompressArWithUpLevelReference() throws IOException {
    FileSystem fs = TestArchiveDescriptor.getFileSystem();
    File arFile = folder.newFile("malicious.ar");
    try (ArArchiveOutputStream aos = new ArArchiveOutputStream(new FileOutputStream(arFile))) {
      ArArchiveEntry entry = new ArArchiveEntry("../foo", 3);
      aos.putArchiveEntry(entry);
      aos.write("bar".getBytes(UTF_8));
      aos.closeArchiveEntry();
    }
    Path arPath = fs.getPath(arFile.getAbsolutePath());

    DecompressorDescriptor descriptor =
        DecompressorDescriptor.builder()
            .setArchivePath(arPath)
            .setDestinationPath(arPath.getParentDirectory().getRelative("out"))
            .build();
    IOException thrown = assertThrows(IOException.class, () -> decompress(descriptor));
    assertThat(thrown).hasMessageThat().contains("path is escaping the destination directory");
  }

  private DecompressorDescriptor.Builder createDescriptorBuilder() throws IOException {
    // This was cribbed from TestArchiveDescriptor
    FileSystem testFS =
        OS.getCurrent() == OS.WINDOWS
            ? new JavaIoFileSystem(DigestHashFunction.SHA256)
            : new UnixFileSystem(DigestHashFunction.SHA256, /*hashAttributeName=*/ "");

    // do not rely on TestConstants.JAVATESTS_ROOT end with slash, but ensure separators
    // are not duplicated
    String path =
        (TestConstants.JAVATESTS_ROOT + PATH_TO_TEST_ARCHIVE + ARCHIVE_NAME).replace("//", "/");
    Path tarballPath = testFS.getPath(Runfiles.create().rlocation(path));

    Path workingDir = testFS.getPath(new File(TestUtils.tmpDir()).getCanonicalPath());
    Path outDir = workingDir.getRelative("out");

    return DecompressorDescriptor.builder().setDestinationPath(outDir).setArchivePath(tarballPath);
  }
}
