// Copyright 2007 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.runtime.commands;

import static com.google.common.truth.Truth.assertThat;
import static java.util.Arrays.asList;

import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.runtime.BlazeCommandDispatcher;
import com.google.devtools.build.lib.runtime.BlazeCommandResult;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.util.ExitCode;
import com.google.devtools.build.lib.util.io.RecordingOutErr;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Tests {@link CleanCommand}.
 */
@RunWith(JUnit4.class)
public class CleanCommandTest {

  private CleanCommand clean = new CleanCommand();
  private Scratch scratch = new Scratch();
  private RecordingOutErr outErr = new RecordingOutErr();
  private BlazeCommandDispatcher dispatcher;

  @Before
  public final void createDispatcher() throws Exception  {
    dispatcher = BlazeDispatchTester.newDispatcher(scratch, clean);
  }

  /**
   * The output path is the path of the root of the blaze output files
   * hierarchy.
   */
  private Path getOutputPath() {
    return dispatcher.getRuntime().getWorkspace().getDirectories().getOutputPath();
  }

  private Path getOutputBase() {
    return dispatcher.getRuntime().getWorkspace().getOutputBase();
  }

  @Test
  public void testDoesNotFollowSymlinks() throws Exception {
    Path outputPath = getOutputPath();
    outputPath.createDirectoryAndParents();

    Path fileTargetPath = scratch.file("/external_file");
    Path dirTargetPath = scratch.dir("/external_dir");

    Path fileLinkPath = outputPath.getRelative("filesym");
    fileLinkPath.createSymbolicLink(fileTargetPath);

    Path dirLinkPath = outputPath.getRelative("dirsym");
    dirLinkPath.createSymbolicLink(dirTargetPath);

    BlazeCommandResult result = dispatcher.exec(asList("clean"), "test", outErr);

    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    assertThat(fileLinkPath.exists()).isFalse();
    assertThat(fileTargetPath.exists()).isTrue();
    assertThat(dirLinkPath.exists()).isFalse();
    assertThat(dirTargetPath.exists()).isTrue();
  }

  @Test
  public void testDeletesOutputDirectory() throws Exception {
    Path outputPath = getOutputPath();
    outputPath.createDirectoryAndParents();
    assertThat(outputPath.isDirectory()).isTrue();

    BlazeCommandResult result = dispatcher.exec(asList("clean"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    assertThat(outputPath.exists()).isFalse();
  }

  @Test
  public void testWipesSubdirsInOutputDirectory() throws Exception {
    Path outputDir = getOutputPath();

    // We create a file in the output path, and observe how clean wipes it.
    Path baz = scratch.file(outputDir.getRelative("foo/bar/baz.txt").getPathString());
    assertThat(baz.isFile()).isTrue();

    BlazeCommandResult result = dispatcher.exec(asList("clean"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    assertThat(baz.exists()).isFalse();
  }

  private static Path outputFilePath(Path outputBase) {
    return outputBase.getRelative(
        "execroot/"
            + LabelConstants.MAIN_REPO_DIR_NAME
            + "/"
            + TestConstants.PRODUCT_NAME
            + "-out/foo/bar/baz.txt");
  }

  private void createAndVerifyFiles(Path... paths) throws Exception {
    for (Path path : paths) {
      scratch.file(path.getPathString());
      assertThat(path.isFile()).isTrue();
    }
  }

  @Test
  public void testWipesSubdirsInOutputBase() throws Exception {
    Path outputBase = getOutputBase();

    // We create files below the cleanable directories, and observe how clean wipes it.
    Path output = outputFilePath(outputBase);
    Path cacheDir = outputBase.getRelative("action_cache");
    Path fakeActionCache = cacheDir.getRelative("foo/bar/baz.txt");
    Path realActionCache = cacheDir.getRelative("action_cache_v5.blaze");
    Path metadataCache = cacheDir.getRelative("metadataCache_v2.blaze");
    // This directory should not get removed by clean.
    Path server = outputBase.getRelative("server/server.log");

    createAndVerifyFiles(output, fakeActionCache, realActionCache, metadataCache, server);

    BlazeCommandResult result = dispatcher.exec(asList("clean"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    assertThat(output.exists()).isFalse();
    assertThat(cacheDir.exists()).isFalse();
    assertThat(server.exists()).isTrue();
  }

  @Test
  public void testCompleteWipesAllSubdirsInOutputBase() throws Exception {
    Path outputBase = getOutputBase();

    // We create files below the cleanable directories, and observe how clean wipes it.
    Path output = outputFilePath(outputBase);
    Path fakeActionCache = outputBase.getRelative("action_cache/foo/bar/baz.txt");
    Path realActionCache = outputBase.getRelative("action_cache/action_cache_v5.blaze");
    Path metadataCache = outputBase.getRelative("action_cache/metadataCache_v2.blaze");
    // This directory should not get removed by clean.
    Path server = outputBase.getRelative("server/server.log");

    createAndVerifyFiles(output, fakeActionCache, realActionCache, metadataCache, server);

    BlazeCommandResult result = dispatcher.exec(asList("clean", "--expunge"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    assertThat(result.shutdown()).isTrue();
    for (Path path : asList(output, fakeActionCache, realActionCache, metadataCache, server)) {
      assertThat(path.exists()).isFalse();
    }
  }

  @Test
  public void testCompleteWithExpungeThrowsException() throws Exception {
    BlazeCommandResult result = dispatcher.exec(asList("clean", "--expunge"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    assertThat(result.shutdown()).isTrue();
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    assertThat(outErr.outAsLatin1()).isEmpty();
    assertThat(outErr.errAsLatin1()).containsMatch(".*Starting clean .*");
  }

  @Test
  public void testSucceedsIfNothingToClean() throws Exception {
    Path outputPath = getOutputPath();
    assertThat(outputPath.exists()).isFalse();

    BlazeCommandResult result = dispatcher.exec(asList("clean"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    assertThat(outputPath.exists()).isFalse();
  }

  void checkLinksWithPrefix(String prefix) throws Exception {
    Path workspace = dispatcher.getRuntime().getWorkspace().getWorkspace();
    Path outputBase = dispatcher.getRuntime().getWorkspace().getOutputBase();

    Path outLink = workspace.getRelative(prefix + "out");
    Path g3Link = workspace.getRelative(prefix + LabelConstants.MAIN_REPO_DIR_NAME);
    Path binLink = workspace.getRelative(prefix + "bin");
    Path genfilesLink = workspace.getRelative(prefix + "genfiles");
    Path testlogsLink = workspace.getRelative(prefix + "testlogs");

    FileSystemUtils.ensureSymbolicLink(outLink, outputBase);
    FileSystemUtils.ensureSymbolicLink(g3Link, outputBase);
    FileSystemUtils.ensureSymbolicLink(binLink, outputBase);
    FileSystemUtils.ensureSymbolicLink(genfilesLink, outputBase);
    FileSystemUtils.ensureSymbolicLink(testlogsLink, outputBase);

    assertThat(outLink.isSymbolicLink()).isTrue();
    assertThat(g3Link.isSymbolicLink()).isTrue();
    assertThat(binLink.isSymbolicLink()).isTrue();
    assertThat(genfilesLink.isSymbolicLink()).isTrue();
    assertThat(testlogsLink.isSymbolicLink()).isTrue();

    BlazeCommandResult result = dispatcher.exec(
        asList("clean", "--symlink_prefix=" + prefix), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);

    assertThat(outLink.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(g3Link.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(binLink.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(genfilesLink.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(testlogsLink.exists(Symlinks.NOFOLLOW)).isFalse();
  }

  void checkLinksWithPrefixAllSymlinks(String prefix) throws Exception {
    Path workspace = dispatcher.getRuntime().getWorkspace().getWorkspace();
    Path outputBase = dispatcher.getRuntime().getWorkspace().getOutputBase();

    // These should all be deleted.
    Path outLink = workspace.getRelative(prefix + "out");
    Path g3Link = workspace.getRelative(prefix + LabelConstants.MAIN_REPO_DIR_NAME);
    Path binLink = workspace.getRelative(prefix + "bin");
    Path genfilesLink = workspace.getRelative(prefix + "genfiles");
    Path testlogsLink = workspace.getRelative(prefix + "testlogs");

    // This should not be deleted because the prefix doesn't match.
    Path noPrefix = workspace.getRelative("prefix-testlogs");

    // This should not be deleted because it's further down in the workspace.
    Path fartherDownInWorkspace = workspace.getRelative("boo/foo/" + prefix + "testlogs");

    // Standard symlinks
    FileSystemUtils.ensureSymbolicLink(outLink, outputBase);
    FileSystemUtils.ensureSymbolicLink(g3Link, outputBase);
    FileSystemUtils.ensureSymbolicLink(binLink, outputBase);
    FileSystemUtils.ensureSymbolicLink(genfilesLink, outputBase);
    FileSystemUtils.ensureSymbolicLink(testlogsLink, outputBase);

    // These point to the output base but do not match the prefix
    FileSystemUtils.ensureSymbolicLink(noPrefix, outputBase);
    FileSystemUtils.ensureSymbolicLink(fartherDownInWorkspace, outputBase);

    assertThat(outLink.isSymbolicLink()).isTrue();
    assertThat(g3Link.isSymbolicLink()).isTrue();
    assertThat(binLink.isSymbolicLink()).isTrue();
    assertThat(genfilesLink.isSymbolicLink()).isTrue();
    assertThat(testlogsLink.isSymbolicLink()).isTrue();
    assertThat(noPrefix.isSymbolicLink()).isTrue();
    assertThat(fartherDownInWorkspace.isSymbolicLink()).isTrue();

    BlazeCommandResult result =
        dispatcher.exec(asList("clean", "--symlink_prefix=" + prefix), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);

    assertThat(outLink.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(g3Link.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(binLink.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(genfilesLink.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(testlogsLink.exists(Symlinks.NOFOLLOW)).isFalse();

    // These should still exist because the prefix doesn't match
    assertThat(noPrefix.exists(Symlinks.NOFOLLOW)).isTrue();
    assertThat(fartherDownInWorkspace.exists(Symlinks.NOFOLLOW)).isTrue();
  }

  @Test
  public void testRemovesConvenienceLinks() throws Exception {
    checkLinksWithPrefix(TestConstants.PRODUCT_NAME + "-");
    checkLinksWithPrefix("blah");
    checkLinksWithPrefix("foo/bar");
    checkLinksWithPrefix("boo/baz/");
  }

  @Test
  public void testRemovesAllConvenienceLinksWithAllSymlinksFlag() throws Exception {
    checkLinksWithPrefixAllSymlinks(TestConstants.PRODUCT_NAME + "-");
    checkLinksWithPrefixAllSymlinks("blah");
    checkLinksWithPrefixAllSymlinks("foo/bar");
    checkLinksWithPrefixAllSymlinks("boo/baz/");
  }

  @Test
  public void testDoesNotDeleteConvenienceLinksWhenPrefixIsSlash() throws Exception {
    Path workspace = dispatcher.getRuntime().getWorkspace().getWorkspace();
    Path outputBase = dispatcher.getRuntime().getWorkspace().getOutputBase();
    String prefix = "/";

    Path outLink = workspace.getRelative(TestConstants.PRODUCT_NAME + "-" + "out");
    FileSystemUtils.ensureSymbolicLink(outLink, outputBase);
    assertThat(outLink.isSymbolicLink()).isTrue();

    BlazeCommandResult result =
        dispatcher.exec(asList("clean", "--symlink_prefix=" + prefix), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);

    assertThat(outLink.exists(Symlinks.NOFOLLOW)).isTrue();
  }

  @Test
  public void testOptionsArentBoolean() throws Exception {
    Path outputPath = getOutputPath();
    outputPath.createDirectoryAndParents();
    assertThat(outputPath.isDirectory()).isTrue();

    BlazeCommandResult result = dispatcher.exec(
        asList("clean", "--clean_style=fake_clean_style", "--noasync"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
  }

  @Test
  public void testErrorsOnNonStarlarkFlagResidue() throws Exception {
    BlazeCommandResult result =
        dispatcher.exec(
            asList(
                "clean",
                "--//starlarlark/flag/looking/residue",
                "--no//foo:bar",
                "some-other-residue"),
            "test",
            outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(outErr.toString()).contains("ERROR: Unrecognized arguments: some-other-residue");
  }
}
