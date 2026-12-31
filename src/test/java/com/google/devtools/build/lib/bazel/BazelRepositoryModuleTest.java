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
package com.google.devtools.build.lib.bazel;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.util.io.CommandExtensionReporter.NO_OP_COMMAND_EXTENSION_REPORTER;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ServerDirectories;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.test.TestConfiguration.TestOptions;
import com.google.devtools.build.lib.authandtls.AuthAndTLSOptions;
import com.google.devtools.build.lib.authandtls.credentialhelper.CredentialModule;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions;
import com.google.devtools.build.lib.bazel.repository.cache.LocalRepoContentsCache;
import com.google.devtools.build.lib.bazel.repository.cache.LocalRepoContentsCache.CandidateRepo;
import com.google.devtools.build.lib.exec.BinTools;
import com.google.devtools.build.lib.exec.ExecutionOptions;
import com.google.devtools.build.lib.pkgcache.PackageOptions;
import com.google.devtools.build.lib.runtime.BlazeCommand;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.runtime.BlazeServerStartupOptions;
import com.google.devtools.build.lib.runtime.BlazeWorkspace;
import com.google.devtools.build.lib.runtime.ClientOptions;
import com.google.devtools.build.lib.runtime.Command;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.CommonCommandOptions;
import com.google.devtools.build.lib.runtime.ConfigFlagDefinitions;
import com.google.devtools.build.lib.runtime.commands.BuildCommand;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.common.options.OptionsParser;
import java.io.IOException;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.UUID;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link BazelRepositoryModule}. */
@RunWith(JUnit4.class)
public final class BazelRepositoryModuleTest {
  private static final String ENTRY_HASH = "a".repeat(64);

  private final BazelRepositoryModule module = new BazelRepositoryModule(ImmutableMap.of());
  private boolean diskIsFull;
  private Path cachePath;
  private BlazeWorkspace workspace;

  @Before
  public void setUp() throws Exception {
    Path root =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public OutputStream getOutputStream(
                  PathFragment path, boolean append, boolean internal) throws IOException {
                if (diskIsFull) {
                  throw new IOException(path + " (No space left on device)");
                }
                return super.getOutputStream(path, append, internal);
              }
            });
    cachePath = root.getChild("repo_contents_cache");
    var serverDirectories =
        new ServerDirectories(
            createDirectory(root.getChild("install_base")),
            createDirectory(root.getChild("output_base")),
            createDirectory(root.getChild("output_user_root")));
    var runtime =
        new BlazeRuntime.Builder()
            .setProductName(TestConstants.PRODUCT_NAME)
            .setFileSystem(root.getFileSystem())
            .setServerDirectories(serverDirectories)
            .setStartupOptionsProvider(
                OptionsParser.builder().optionsClasses(BlazeServerStartupOptions.class).build())
            .addBlazeModule(new CredentialModule())
            .addBlazeModule(module)
            .build();
    var directories =
        new BlazeDirectories(
            serverDirectories,
            createDirectory(root.getChild("workspace")),
            TestConstants.PRODUCT_NAME);
    workspace = runtime.initWorkspace(directories, BinTools.empty(directories));
  }

  private static Path createDirectory(Path path) throws IOException {
    path.createDirectoryAndParents();
    return path;
  }

  private CommandEnvironment initCommand(
      Class<? extends BlazeCommand> commandClass, String... args) throws Exception {
    var options =
        OptionsParser.builder()
            .optionsClasses(
                AuthAndTLSOptions.class,
                ClientOptions.class,
                CommonCommandOptions.class,
                CoreOptions.class,
                ExecutionOptions.class,
                PackageOptions.class,
                RepositoryOptions.class,
                TestOptions.class)
            .build();
    options.parse(args);
    return workspace.initCommand(
        commandClass.getAnnotation(Command.class),
        options,
        InvocationPolicy.getDefaultInstance(),
        /* warnings= */ new ArrayList<>(),
        /* waitTimeInMs= */ 0,
        /* commandStartTime= */ 0,
        /* idleTaskResultsFromPreviousIdlePeriod= */ ImmutableList.of(),
        /* shutdownReasonConsumer= */ s -> {},
        /* commandExtensions= */ ImmutableList.of(),
        NO_OP_COMMAND_EXTENSION_REPORTER,
        /* attemptNumber= */ 1,
        /* buildRequestIdOverride= */ null,
        ConfigFlagDefinitions.NONE);
  }

  private String cacheOption() {
    return "--repo_contents_cache=" + cachePath;
  }

  /** Adds an entry that was last used a long time ago to the repo contents cache. */
  private CandidateRepo addEntry() throws IOException {
    Path entryDir = cachePath.getRelative(LocalRepoContentsCache.LAYOUT_DIR).getChild(ENTRY_HASH);
    String name = UUID.randomUUID().toString();
    Path contentsDir = createDirectory(entryDir.getChild(name));
    FileSystemUtils.writeContentAsLatin1(contentsDir.getChild("data"), "data");
    Path recordedInputs =
        entryDir.getChild(name + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX);
    FileSystemUtils.writeContentAsLatin1(recordedInputs, "inputs");
    recordedInputs.setLastModifiedTimeNanos(1);
    return new CandidateRepo(recordedInputs, contentsDir);
  }

  @Test
  public void fullDisk_repoContentsCacheStillFreesSpace() throws Exception {
    var entry = addEntry();
    var env =
        initCommand(
            BuildCommand.class,
            cacheOption(),
            "--repo_contents_cache_gc_min_free_space=" + Long.MAX_VALUE);

    diskIsFull = true;
    assertThrows(AbruptExitException.class, () -> module.beforeCommand(env));
    module.afterCommand();

    ImmutableList<IdleTask> freeSpaceTasks =
        env.getIdleTasks().stream()
            .filter(task -> task.displayName().equals("Repo contents cache free disk space check"))
            .collect(toImmutableList());
    assertThat(freeSpaceTasks).hasSize(1);
    freeSpaceTasks.get(0).run();
    assertThat(entry.contentsDir().exists()).isFalse();
  }
}
