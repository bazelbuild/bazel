// Copyright 2017 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.actions;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.actions.util.ActionsTestUtil.NULL_ACTION_OWNER;
import static com.google.devtools.build.lib.actions.util.ActionsTestUtil.NULL_ARTIFACT_OWNER;
import static com.google.devtools.build.lib.actions.util.ActionsTestUtil.createArtifact;
import static com.google.devtools.build.lib.actions.util.ActionsTestUtil.createTreeArtifactWithGeneratingAction;
import static com.google.devtools.build.lib.vfs.FileSystemUtils.readContent;
import static com.google.devtools.build.lib.vfs.FileSystemUtils.writeIsoLatin1;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.argThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.actions.ActionCacheChecker.Token;
import com.google.devtools.build.lib.actions.Artifact.ArchivedTreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.ConstantMetadataArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.FileArtifactValue.ProxyFileArtifactValue;
import com.google.devtools.build.lib.actions.cache.ActionCache;
import com.google.devtools.build.lib.actions.cache.ActionCache.Entry.SerializableTreeArtifactValue;
import com.google.devtools.build.lib.actions.cache.CompactPersistentActionCache;
import com.google.devtools.build.lib.actions.cache.Protos.ActionCacheStatistics;
import com.google.devtools.build.lib.actions.cache.Protos.ActionCacheStatistics.MissDetail;
import com.google.devtools.build.lib.actions.cache.Protos.ActionCacheStatistics.MissReason;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil.FakeArtifactResolverBase;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil.FakeInputMetadataHandlerBase;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil.MissDetailsBuilder;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil.NullAction;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.events.NullEventHandler;
import com.google.devtools.build.lib.skyframe.ActionInputMetadataProvider;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.testutil.ManualClock;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.DigestUtils;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.OutputPermissions;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.PrintStream;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Predicate;
import javax.annotation.Nullable;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

@RunWith(TestParameterInjector.class)
public final class ActionCacheCheckerTest {
  private static final OutputChecker CHECK_TTL =
      (file, metadata) ->
          metadata.getExpirationTime() == null
              || metadata.getExpirationTime().isAfter(Instant.now());

  private CorruptibleActionCache cache;
  private ActionCacheChecker cacheChecker;
  private Set<Path> filesToDelete;
  private DigestHashFunction digestHashFunction;
  private FileSystem fileSystem;
  private Path execRoot;
  private ArtifactRoot artifactRoot;
  private final ProxyMetadataFactory proxyMetadataFactory = mock(ProxyMetadataFactory.class);

  @Before
  public void setupCache() throws Exception {
    Scratch scratch = new Scratch();
    Clock clock = new ManualClock();
    Path cacheRoot = scratch.resolve("/cache_root");
    Path corruptedCacheRoot = scratch.resolve("/corrupted_cache_root");
    Path tmpDir = scratch.resolve("/cache_tmp_dir");

    execRoot = scratch.resolve("/output");
    cache = new CorruptibleActionCache(cacheRoot, corruptedCacheRoot, tmpDir, clock);
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ false);
    digestHashFunction = DigestHashFunction.SHA256;
    fileSystem = new InMemoryFileSystem(digestHashFunction);
    artifactRoot = ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, "bin");
  }

  private byte[] digest(byte[] content) {
    return digestHashFunction.getHashFunction().hashBytes(content).asBytes();
  }

  private ActionCacheChecker createActionCacheChecker(boolean storeOutputMetadata) {
    return createActionCacheChecker(
        storeOutputMetadata, /* reconstructOutputMetadata= */ false, ImmutableSet.of());
  }

  private ActionCacheChecker createActionCacheChecker(
      boolean storeOutputMetadata, ImmutableSet<Label> bustActionCachesTargets) {
    return createActionCacheChecker(
        storeOutputMetadata, /* reconstructOutputMetadata= */ false, bustActionCachesTargets);
  }

  private ActionCacheChecker createActionCacheChecker(
      boolean storeOutputMetadata,
      boolean reconstructOutputMetadata,
      ImmutableSet<Label> bustActionCachesTargets) {
    return new ActionCacheChecker(
        cache,
        new FakeArtifactResolverBase(),
        new ActionKeyContext(),
        action -> true,
        proxyMetadataFactory,
        ActionCacheChecker.CacheConfig.builder()
            .setEnabled(true)
            .setStoreOutputMetadata(storeOutputMetadata)
            .setReconstructOutputMetadata(reconstructOutputMetadata)
            .setBustActionCachesTargets(bustActionCachesTargets)
            .build());
  }

  private static ActionOwner createActionOwner(Label label) {
    return ActionOwner.create(
        label,
        NULL_ACTION_OWNER.getLocation(),
        NULL_ACTION_OWNER.getTargetKind(),
        NULL_ACTION_OWNER.getBuildConfigurationInfo(),
        NULL_ACTION_OWNER.getExecutionPlatform(),
        NULL_ACTION_OWNER.getAspectDescriptors(),
        NULL_ACTION_OWNER.getExecProperties());
  }

  @Before
  public void clearFilesToDeleteAfterTest() {
    filesToDelete = new HashSet<>();
  }

  @After
  public void deleteFilesCreatedDuringTest() throws Exception {
    for (Path path : filesToDelete) {
      if (path.isDirectory()) {
        path.deleteTree();
      } else {
        path.delete();
      }
    }
  }

  /** "Executes" the given action from the point of view of the cache's lifecycle. */
  private void runAction(Action action) throws Exception {
    runAction(action, ImmutableMap.of());
  }

  private void runAction(
      Action action,
      InputMetadataProvider inputMetadataProvider,
      OutputMetadataStore outputMetadataStore)
      throws Exception {
    runAction(action, ImmutableMap.of(), "", inputMetadataProvider, outputMetadataStore);
  }

  /**
   * "Executes" the given action from the point of view of the cache's lifecycle with a custom
   * client environment.
   */
  private void runAction(Action action, ImmutableMap<String, String> clientEnv) throws Exception {
    runAction(action, clientEnv, "");
  }

  private void runAction(
      Action action, ImmutableMap<String, String> clientEnv, String actionExecutionSalt)
      throws Exception {
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();
    runAction(action, clientEnv, actionExecutionSalt, metadataHandler, metadataHandler);
  }

  private void runAction(
      Action action,
      ImmutableMap<String, String> clientEnv,
      String actionExecutionSalt,
      InputMetadataProvider inputMetadataProvider,
      OutputMetadataStore outputMetadataStore)
      throws Exception {
    runAction(
        action,
        clientEnv,
        actionExecutionSalt,
        inputMetadataProvider,
        outputMetadataStore,
        OutputChecker.TRUST_ALL);
  }

  private void runAction(
      Action action,
      ImmutableMap<String, String> clientEnv,
      String actionExecutionSalt,
      InputMetadataProvider inputMetadataProvider,
      OutputMetadataStore outputMetadataStore,
      OutputChecker outputChecker)
      throws Exception {
    runAction(
        action,
        clientEnv,
        actionExecutionSalt,
        inputMetadataProvider,
        outputMetadataStore,
        outputChecker,
        /* useArchivedTreeArtifacts= */ false);
  }

  private void runAction(
      Action action,
      ImmutableMap<String, String> clientEnv,
      String actionExecutionSalt,
      InputMetadataProvider inputMetadataProvider,
      OutputMetadataStore outputMetadataStore,
      OutputChecker outputChecker,
      boolean useArchivedTreeArtifacts)
      throws Exception {
    Token token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            clientEnv,
            OutputPermissions.READONLY,
            /* handler= */ null,
            inputMetadataProvider,
            outputMetadataStore,
            actionExecutionSalt,
            outputChecker,
            /* useArchivedTreeArtifacts= */ useArchivedTreeArtifacts);
    runAction(
        action,
        clientEnv,
        actionExecutionSalt,
        inputMetadataProvider,
        outputMetadataStore,
        token,
        useArchivedTreeArtifacts);
  }

  private void runAction(
      Action action,
      ImmutableMap<String, String> clientEnv,
      String actionExecutionSalt,
      InputMetadataProvider inputMetadataProvider,
      OutputMetadataStore outputMetadataStore,
      @Nullable Token token)
      throws Exception {
    runAction(
        action,
        clientEnv,
        actionExecutionSalt,
        inputMetadataProvider,
        outputMetadataStore,
        token,
        /* useArchivedTreeArtifacts= */ false);
  }

  private void runAction(
      Action action,
      ImmutableMap<String, String> clientEnv,
      String actionExecutionSalt,
      InputMetadataProvider inputMetadataProvider,
      OutputMetadataStore outputMetadataStore,
      @Nullable Token token,
      boolean useArchivedTreeArtifacts)
      throws Exception {
    if (token != null) {
      for (Artifact artifact : action.getOutputs()) {
        Path path = artifact.getPath();

        // Record all action outputs as files to be deleted across tests to prevent cross-test
        // pollution.  We need to do this on a path basis because we don't know upfront which file
        // system they live in so we cannot just recreate the file system.  (E.g. all NullActions
        // share an in-memory file system to hold dummy outputs.)
        filesToDelete.add(path);

        Path parent = path.getParentDirectory();
        if (parent != null) {
          parent.createDirectoryAndParents();
        }
      }

      // Real action execution would happen here.
      ActionExecutionContext context = mock(ActionExecutionContext.class);
      when(context.getInputMetadataProvider()).thenReturn(inputMetadataProvider);
      when(context.getOutputMetadataStore()).thenReturn(outputMetadataStore);
      ActionResult result = action.execute(context);

      cacheChecker.updateActionCache(
          action,
          token,
          inputMetadataProvider,
          outputMetadataStore,
          clientEnv,
          OutputPermissions.READONLY,
          actionExecutionSalt,
          useArchivedTreeArtifacts,
          result != null ? result.discoveredSchedulingDependencies() : ImmutableSet.of());
    }
  }

  /** Ensures that the cache statistics match exactly the given values. */
  private void assertStatistics(int hits, Iterable<MissDetail> misses) {
    ActionCacheStatistics.Builder builder = ActionCacheStatistics.newBuilder();
    cache.mergeIntoActionCacheStatistics(builder);
    ActionCacheStatistics stats = builder.build();

    assertThat(stats.getHits()).isEqualTo(hits);
    assertThat(stats.getMissDetailsList()).containsExactlyElementsIn(misses);
  }

  private void doTestNotCached(Action action, MissReason missReason) throws Exception {
    runAction(action);

    assertStatistics(0, new MissDetailsBuilder().set(missReason, 1).build());
  }

  private void doTestCached(Action action, MissReason missReason) throws Exception {
    int runs = 5;
    for (int i = 0; i < runs; i++) {
      runAction(action);
    }

    assertStatistics(runs - 1, new MissDetailsBuilder().set(missReason, 1).build());
  }

  private void doTestCorruptedCacheEntry(Action action) throws Exception {
    cache.corruptAllEntries();
    runAction(action);

    assertStatistics(
        0,
        new MissDetailsBuilder().set(MissReason.CORRUPTED_CACHE_ENTRY, 1).build());
  }

  @Test
  public void testNoActivity() {
    assertStatistics(0, new MissDetailsBuilder().build());
  }

  @Test
  public void testNotCached() throws Exception {
    doTestNotCached(new WriteEmptyOutputAction(), MissReason.NOT_CACHED);
  }

  @Test
  public void testCached() throws Exception {
    doTestCached(new WriteEmptyOutputAction(), MissReason.NOT_CACHED);
  }

  @Test
  public void testCorruptedCacheEntry() throws Exception {
    doTestCorruptedCacheEntry(new WriteEmptyOutputAction());
  }

  @Test
  public void testDifferentActionKey() throws Exception {
    Action action =
        new WriteEmptyOutputAction() {
          @Override
          protected void computeKey(
              ActionKeyContext actionKeyContext,
              @Nullable InputMetadataProvider inputMetadataProvider,
              Fingerprint fp) {
            fp.addString("key1");
          }
        };
    runAction(action);
    action =
        new NullAction() {
          @Override
          protected void computeKey(
              ActionKeyContext actionKeyContext,
              @Nullable InputMetadataProvider inputMetadataProvider,
              Fingerprint fp) {
            fp.addString("key2");
          }
        };
    runAction(action);

    assertStatistics(
        0,
        new MissDetailsBuilder()
            .set(MissReason.DIGEST_MISMATCH, 1)
            .set(MissReason.NOT_CACHED, 1)
            .build());
  }

  @Test
  public void testDifferentEnvironment() throws Exception {
    Action action =
        new WriteEmptyOutputAction() {
          @Override
          public ImmutableList<String> getClientEnvironmentVariables() {
            return ImmutableList.of("used-var");
          }
        };

    runAction(action, ImmutableMap.of("unused-var", "1")); // Not cached.
    runAction(
        action, ImmutableMap.of()); // Cache hit because we only modified uninteresting variables.
    runAction(
        action, ImmutableMap.of("used-var", "2")); // Cache miss because of different environment.
    runAction(
        action, ImmutableMap.of("used-var", "2")); // Cache hit because we did not change anything.

    assertStatistics(
        2,
        new MissDetailsBuilder()
            .set(MissReason.DIGEST_MISMATCH, 1)
            .set(MissReason.NOT_CACHED, 1)
            .build());
  }

  @Test
  public void testDifferentSalt() throws Exception {
    Action action = new WriteEmptyOutputAction();
    ImmutableMap<String, String> env = ImmutableMap.of("unused-var", "1");

    // Not cached.
    runAction(action, env, "foo");
    // Cache hit because actionExecutionSalt did not change.
    runAction(action, env, "foo");
    // Cache miss because actionExecutionSalt changed.
    runAction(action, env, "bar");

    assertStatistics(
        1,
        new MissDetailsBuilder()
            .set(MissReason.DIGEST_MISMATCH, 1)
            .set(MissReason.NOT_CACHED, 1)
            .build());
  }

  @Test
  public void testDifferentFiles() throws Exception {
    Action action = new WriteEmptyOutputAction();
    runAction(action); // Not cached.
    assertThat(readContent(action.getPrimaryOutput().getPath(), UTF_8)).isEmpty();
    writeContentAsLatin1(action.getPrimaryOutput().getPath(), "modified");
    runAction(action); // Cache miss because output files were modified.

    assertStatistics(
        0,
        new MissDetailsBuilder()
            .set(MissReason.DIGEST_MISMATCH, 1)
            .set(MissReason.NOT_CACHED, 1)
            .build());
  }

  @Test
  public void testUnconditionalExecution() throws Exception {
    Action action =
        new WriteEmptyOutputAction() {
          @Override
          public boolean executeUnconditionally() {
            return true;
          }

          @Override
          public boolean isVolatile() {
            return true;
          }
        };

    int runs = 5;
    for (int i = 0; i < runs; i++) {
      runAction(action);
    }

    assertStatistics(
        0, new MissDetailsBuilder().set(MissReason.UNCONDITIONAL_EXECUTION, runs).build());
  }

  @Test
  public void bustActionCaches_skipsCacheHitForMatchingTarget() throws Exception {
    Label target = Label.parseCanonicalUnchecked("//pkg:target");
    cacheChecker =
        createActionCacheChecker(/* storeOutputMetadata= */ true, ImmutableSet.of(target));
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    Action action = new WriteEmptyOutputAction(createActionOwner(target), output);

    runAction(action);
    runAction(action);

    assertStatistics(
        0, new MissDetailsBuilder().set(MissReason.UNCONDITIONAL_EXECUTION, 2).build());
  }

  @Test
  public void bustActionCaches_acceptsCacheHitForNonMatchingTarget() throws Exception {
    Label target = Label.parseCanonicalUnchecked("//pkg:target");
    cacheChecker =
        createActionCacheChecker(/* storeOutputMetadata= */ true, ImmutableSet.of(target));
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    Action action =
        new WriteEmptyOutputAction(
            createActionOwner(Label.parseCanonicalUnchecked("//pkg:other")), output);

    doTestCached(action, MissReason.NOT_CACHED);
  }

  @Test
  public void bustActionCaches_multipleTargets() throws Exception {
    Label target1 = Label.parseCanonicalUnchecked("//pkg:target1");
    Label target2 = Label.parseCanonicalUnchecked("//pkg:target2");
    Label other = Label.parseCanonicalUnchecked("//pkg:other");
    cacheChecker =
        createActionCacheChecker(
            /* storeOutputMetadata= */ true, ImmutableSet.of(target1, target2));
    Action action1 =
        new WriteEmptyOutputAction(
            createActionOwner(target1), createArtifact(artifactRoot, "bin/out1"));
    Action action2 =
        new WriteEmptyOutputAction(
            createActionOwner(target2), createArtifact(artifactRoot, "bin/out2"));
    Action otherAction =
        new WriteEmptyOutputAction(
            createActionOwner(other), createArtifact(artifactRoot, "bin/other"));

    runAction(action1);
    runAction(action1);
    runAction(action2);
    runAction(action2);
    runAction(otherAction);
    runAction(otherAction);

    assertStatistics(
        1,
        new MissDetailsBuilder()
            .set(MissReason.UNCONDITIONAL_EXECUTION, 4)
            .set(MissReason.NOT_CACHED, 1)
            .build());
  }

  @Test
  public void testDeletedConstantMetadataOutputCausesReexecution() throws Exception {
    ConstantMetadataArtifact output =
        ConstantMetadataArtifact.create(
            artifactRoot, PathFragment.create("bin/dummy"), NULL_ARTIFACT_OWNER);
    output.getPath().getParentDirectory().createDirectoryAndParents();
    Action action = new WriteEmptyOutputAction(output);
    runAction(action);
    output.getPath().delete();
    FakeInputMetadataHandler fakeMetadataHandler = new FakeInputMetadataHandler();
    assertThat(
            cacheChecker.getTokenIfNeedToExecute(
                action,
                /* resolvedCacheArtifacts= */ null,
                /* clientEnv= */ ImmutableMap.of(),
                OutputPermissions.READONLY,
                /* handler= */ null,
                fakeMetadataHandler,
                fakeMetadataHandler,
                /* actionExecutionSalt= */ "",
                OutputChecker.TRUST_ALL,
                /* useArchivedTreeArtifacts= */ false))
        .isNotNull();
  }

  private static ProxyFileArtifactValue createProxyMetadata(Artifact artifact, String content)
      throws IOException {
    artifact.getPath().getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(artifact.getPath(), content);
    return new ProxyFileArtifactValue(
        FileArtifactValue.createForTesting(artifact), artifact.getPath());
  }

  private FileArtifactValue createRemoteMetadata(String content) {
    return createRemoteMetadata(content, /* resolvedPath= */ null);
  }

  private FileArtifactValue createRemoteMetadata(
      String content, @Nullable PathFragment resolvedPath) {
    byte[] bytes = content.getBytes(UTF_8);
    FileArtifactValue metadata =
        FileArtifactValue.createForRemoteFileWithMaterializationData(
            digest(bytes),
            bytes.length,
            1,
            /* expirationTime= */ null,
            /* inMemoryOutput= */ false);
    if (resolvedPath != null) {
      metadata = FileArtifactValue.createFromExistingWithResolvedPath(metadata, resolvedPath);
    }
    return metadata;
  }

  private FileArtifactValue createRemoteMetadata(
      String content, @Nullable Instant expirationTime, @Nullable PathFragment resolvedPath) {
    byte[] bytes = content.getBytes(UTF_8);
    FileArtifactValue metadata =
        FileArtifactValue.createForRemoteFileWithMaterializationData(
            digest(bytes), bytes.length, 1, expirationTime, /* inMemoryOutput= */ false);
    if (resolvedPath != null) {
      metadata = FileArtifactValue.createFromExistingWithResolvedPath(metadata, resolvedPath);
    }
    return metadata;
  }

  private static TreeArtifactValue createTreeMetadata(
      TreeArtifact parent,
      ImmutableMap<String, ? extends FileArtifactValue> children,
      Optional<FileArtifactValue> archivedArtifactValue,
      Optional<PathFragment> resolvedPath) {
    TreeArtifactValue.Builder builder = TreeArtifactValue.newBuilder(parent);
    for (Map.Entry<String, ? extends FileArtifactValue> entry : children.entrySet()) {
      builder.putChild(
          Artifact.TreeFileArtifact.createTreeOutput(parent, entry.getKey()), entry.getValue());
    }
    archivedArtifactValue.ifPresent(
        metadata -> {
          ArchivedTreeArtifact artifact = ArchivedTreeArtifact.createForTree(parent);
          builder.setArchivedRepresentation(
              TreeArtifactValue.ArchivedRepresentation.create(artifact, metadata));
        });
    resolvedPath.ifPresent(builder::setResolvedPath);
    return builder.build();
  }

  @Test
  public void saveOutputMetadata_remoteFileMetadataSaved() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content = "content";
    Action action = new InjectOutputFileMetadataAction(output, createRemoteMetadata(content));

    // Not cached.
    runAction(action);

    assertThat(output.getPath().exists()).isFalse();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputFile(output)).isEqualTo(createRemoteMetadata(content));
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
  }

  @Test
  public void saveOutputMetadata_localFileMetadataNotSaved() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    Action action = new WriteEmptyOutputAction(output);
    output.getPath().delete();

    runAction(action);

    assertThat(output.getPath().exists()).isTrue();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputFile(output)).isNull();
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
  }

  @Test
  public void saveOutputMetadata_remoteMetadataInjectedAndLocalFilesStored() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    Action action =
        new WriteEmptyOutputAction(output) {
          @Override
          public ActionResult execute(ActionExecutionContext actionExecutionContext) {
            actionExecutionContext
                .getOutputMetadataStore()
                .injectFile(output, createRemoteMetadata(""));
            return super.execute(actionExecutionContext);
          }
        };
    output.getPath().delete();

    runAction(action);

    assertThat(output.getPath().exists()).isTrue();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputFile(output)).isEqualTo(createRemoteMetadata(""));
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
  }

  @Test
  public void saveOutputMetadata_notSavedIfDisabled() throws Exception {
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content = "content";
    Action action = new InjectOutputFileMetadataAction(output, createRemoteMetadata(content));

    runAction(action);

    assertThat(output.getPath().exists()).isFalse();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputFile(output)).isNull();
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
  }

  @Test
  public void saveOutputMetadata_remoteFileMetadataLoaded() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content = "content";
    Action action = new InjectOutputFileMetadataAction(output, createRemoteMetadata(content));
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();

    runAction(action);
    Token token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            /* clientEnv= */ ImmutableMap.of(),
            OutputPermissions.READONLY,
            /* handler= */ null,
            metadataHandler,
            metadataHandler,
            /* actionExecutionSalt= */ "",
            OutputChecker.TRUST_ALL,
            /* useArchivedTreeArtifacts= */ false);

    assertThat(output.getPath().exists()).isFalse();
    assertThat(token).isNull();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputFile(output)).isEqualTo(createRemoteMetadata(content));
    assertThat(metadataHandler.getOutputMetadata(output)).isEqualTo(createRemoteMetadata(content));
  }

  @Test
  public void saveOutputMetadata_remoteFileExpired_remoteFileMetadataNotLoaded() throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content = "content";
    Action action =
        new InjectOutputFileMetadataAction(
            output,
            createRemoteMetadata(
                content, /* expirationTime= */ Instant.ofEpochMilli(1), /* resolvedPath= */ null));
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();

    runAction(action);
    Token token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            /* clientEnv= */ ImmutableMap.of(),
            OutputPermissions.READONLY,
            /* handler= */ null,
            metadataHandler,
            metadataHandler,
            /* actionExecutionSalt= */ "",
            CHECK_TTL,
            /* useArchivedTreeArtifacts= */ false);

    assertThat(output.getPath().exists()).isFalse();
    assertThat(token).isNotNull();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNull();
  }

  @Test
  public void saveOutputMetadata_storeOutputMetadataDisabled_remoteFileMetadataNotLoaded()
      throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ false);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content = "content";
    Action action = new InjectOutputFileMetadataAction(output, createRemoteMetadata(content));
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();

    runAction(action);
    Token token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            /* clientEnv= */ ImmutableMap.of(),
            OutputPermissions.READONLY,
            /* handler= */ null,
            metadataHandler,
            metadataHandler,
            /* actionExecutionSalt= */ "",
            /* outputChecker= */ null,
            /* useArchivedTreeArtifacts= */ false);

    assertThat(output.getPath().exists()).isFalse();
    assertThat(token).isNotNull();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNull();
  }

  @Test
  public void saveOutputMetadata_localMetadataIsSameAsRemoteMetadata_cached(
      @TestParameter boolean hasResolvedPath) throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content = "content";
    PathFragment resolvedPath =
        hasResolvedPath ? execRoot.getRelative("some/path").asFragment() : null;
    Action action =
        new InjectOutputFileMetadataAction(output, createRemoteMetadata(content, resolvedPath));
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    writeContentAsLatin1(output.getPath(), content);
    // Cached since local metadata is same as remote metadata
    runAction(action);

    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputFile(output)).isEqualTo(createRemoteMetadata(content, resolvedPath));
  }

  @Test
  public void saveOutputMetadata_localMetadataIsDifferentFromRemoteMetadata_notCached()
      throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content1 = "content1";
    String content2 = "content2";
    Action action =
        new InjectOutputFileMetadataAction(
            output, createRemoteMetadata(content1), createRemoteMetadata(content2));
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    writeContentAsLatin1(output.getPath(), content2);

    // Assert that if local file exists, shouldTrustArtifact is not called for the remote
    // metadata.
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();
    var outputChecker = mock(OutputChecker.class);
    var token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            /* clientEnv= */ ImmutableMap.of(),
            OutputPermissions.READONLY,
            /* handler= */ null,
            metadataHandler,
            metadataHandler,
            /* actionExecutionSalt= */ "",
            outputChecker,
            /* useArchivedTreeArtifacts= */ false);
    verify(outputChecker)
        .shouldTrustCachedMetadata(
            argThat(arg -> arg.getExecPathString().endsWith("bin/dummy")), any());
    // Not cached since local file changed
    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        metadataHandler,
        metadataHandler,
        token);

    assertStatistics(
        0,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputFile(output)).isEqualTo(createRemoteMetadata(content2));
  }

  @Test
  public void saveOutputMetadata_trustedRemoteMetadataFromOutputStore_cached() throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content = "content";
    FileArtifactValue metadata = createRemoteMetadata(content);
    Action action = new InjectOutputFileMetadataAction(output, metadata, metadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    FakeInputMetadataHandler fakeOutputMetadataStore = new FakeInputMetadataHandler();
    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        fakeOutputMetadataStore);
    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
    assertThat(fakeOutputMetadataStore.fileMetadata).containsExactly(output, metadata);

    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputFile(output)).isEqualTo(metadata);
  }

  @Test
  public void saveOutputMetadata_untrustedRemoteMetadataFromOutputStore_notCached()
      throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content = "content";
    FileArtifactValue metadata = createRemoteMetadata(content);
    Action action = new InjectOutputFileMetadataAction(output, metadata, metadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    OutputChecker outputChecker = mock(OutputChecker.class);
    when(outputChecker.shouldTrustCachedMetadata(any(), any())).thenReturn(false);

    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        new FakeInputMetadataHandler(),
        outputChecker);

    assertStatistics(
        0,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());

    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputFile(output)).isEqualTo(metadata);
  }

  @Test
  public void saveOutputMetadata_treeMetadata_remoteFileMetadataSaved() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    ImmutableMap<String, FileArtifactValue> children =
        ImmutableMap.of(
            "file1", createRemoteMetadata("content1"),
            "file2", createRemoteMetadata("content2"));
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output,
                children,
                /* archivedArtifactValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()));

    runAction(action);

    assertThat(output.getPath().exists()).isFalse();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(output))
        .isEqualTo(
            new SerializableTreeArtifactValue(
                children,
                /* archivedFileValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()));
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
  }

  @Test
  public void saveOutputMetadata_treeMetadata_remoteArchivedArtifactSaved() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output,
                ImmutableMap.of(),
                Optional.of(createRemoteMetadata("content")),
                /* resolvedPath= */ Optional.empty()));

    runAction(action);

    assertThat(output.getPath().exists()).isFalse();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(output))
        .isEqualTo(
            new SerializableTreeArtifactValue(
                /* childValues= */ ImmutableMap.of(),
                /* archivedFileValue= */ Optional.of(createRemoteMetadata("content")),
                /* resolvedPath= */ Optional.empty()));
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
  }

  @Test
  public void saveOutputMetadata_treeMetadata_resolvedPathSaved() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output,
                ImmutableMap.of(),
                /* archivedArtifactValue= */ Optional.empty(),
                Optional.of(execRoot.getRelative("some/path").asFragment())));

    runAction(action);

    assertThat(output.getPath().exists()).isFalse();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(output))
        .isEqualTo(
            new SerializableTreeArtifactValue(
                /* childValues= */ ImmutableMap.of(),
                /* archivedFileValue= */ Optional.empty(),
                Optional.of(execRoot.getRelative("some/path").asFragment())));
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
  }

  @Test
  public void saveOutputMetadata_emptyTreeMetadata_saved() throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    TreeArtifactValue treeMetadata =
        createTreeMetadata(
            output,
            /* children= */ ImmutableMap.of(),
            /* archivedArtifactValue= */ Optional.empty(),
            /* resolvedPath= */ Optional.empty());
    Action action = new InjectOutputTreeMetadataAction(output, treeMetadata);
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();

    runAction(action);
    Token token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            /* clientEnv= */ ImmutableMap.of(),
            OutputPermissions.READONLY,
            /* handler= */ null,
            metadataHandler,
            metadataHandler,
            /* actionExecutionSalt= */ "",
            OutputChecker.TRUST_ALL,
            /* useArchivedTreeArtifacts= */ false);

    assertThat(token).isNull();
    assertThat(output.getPath().exists()).isFalse();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(output))
        .isEqualTo(
            new SerializableTreeArtifactValue(
                /* childValues= */ ImmutableMap.of(),
                /* archivedFileValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()));
    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
  }

  @Test
  public void saveOutputMetadata_treeMetadata_localFileMetadataNotSaved() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    writeIsoLatin1(fileSystem.getPath("/file2"), "");
    ImmutableMap<String, FileArtifactValue> children =
        ImmutableMap.of(
            "file1", createRemoteMetadata("content1"),
            "file2", FileArtifactValue.createForTesting(fileSystem.getPath("/file2")));
    fileSystem.getPath("/file2").delete();
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output,
                children,
                /* archivedArtifactValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()));

    runAction(action);

    assertThat(output.getPath().exists()).isFalse();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(output))
        .isEqualTo(
            new SerializableTreeArtifactValue(
                ImmutableMap.of("file1", createRemoteMetadata("content1")),
                /* archivedFileValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()));
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
  }

  @Test
  public void saveOutputMetadata_treeMetadata_localArchivedArtifactNotSaved() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    writeIsoLatin1(fileSystem.getPath("/archive"), "");
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output,
                /* children= */ ImmutableMap.of(),
                Optional.of(FileArtifactValue.createForTesting(fileSystem.getPath("/archive"))),
                /* resolvedPath= */ Optional.empty()));
    fileSystem.getPath("/archive").delete();

    runAction(action);

    assertThat(output.getPath().exists()).isFalse();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(output).archivedFileValue()).isEmpty();
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
  }

  @Test
  public void saveOutputMetadata_treeMetadata_remoteFileMetadataLoaded() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    ImmutableMap<String, FileArtifactValue> children =
        ImmutableMap.of(
            "file1", createRemoteMetadata("content1"),
            "file2", createRemoteMetadata("content2"));
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output,
                children,
                /* archivedArtifactValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()));
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();

    runAction(action);
    Token token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            /* clientEnv= */ ImmutableMap.of(),
            OutputPermissions.READONLY,
            /* handler= */ null,
            metadataHandler,
            metadataHandler,
            /* actionExecutionSalt= */ "",
            OutputChecker.TRUST_ALL,
            /* useArchivedTreeArtifacts= */ false);

    TreeArtifactValue expectedMetadata =
        createTreeMetadata(
            output,
            children,
            /* archivedArtifactValue= */ Optional.empty(),
            /* resolvedPath= */ Optional.empty());
    assertThat(token).isNull();
    assertThat(output.getPath().exists()).isFalse();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(output))
        .isEqualTo(SerializableTreeArtifactValue.create(expectedMetadata));
    assertThat(metadataHandler.getTreeArtifactValue(output)).isEqualTo(expectedMetadata);
  }

  @Test
  public void saveOutputMetadata_treeMetadata_localFileMetadataLoaded() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    ImmutableMap<String, FileArtifactValue> children1 =
        ImmutableMap.of(
            "file1", createRemoteMetadata("content1"),
            "file2", createRemoteMetadata("content2"));
    ImmutableMap<String, FileArtifactValue> children2 =
        ImmutableMap.of(
            "file1", createRemoteMetadata("content1"),
            "file2", createRemoteMetadata("modified_remote"));
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output,
                children1,
                /* archivedArtifactValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()),
            createTreeMetadata(
                output,
                children2,
                /* archivedArtifactValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()));
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();

    runAction(action);
    writeIsoLatin1(output.getPath().getRelative("file2"), "modified_local");
    var outputChecker = mock(OutputChecker.class);
    when(outputChecker.shouldTrustCachedMetadata(any(), any())).thenReturn(true);
    var token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            /* clientEnv= */ ImmutableMap.of(),
            OutputPermissions.READONLY,
            /* handler= */ null,
            metadataHandler,
            metadataHandler,
            /* actionExecutionSalt= */ "",
            outputChecker,
            /* useArchivedTreeArtifacts= */ false);
    verify(outputChecker)
        .shouldTrustCachedMetadata(
            argThat(arg -> arg.getExecPathString().endsWith("file1")), any());
    verify(outputChecker)
        .shouldTrustCachedMetadata(
            argThat(arg -> arg.getExecPathString().endsWith("file2")), any());
    // Not cached since local file changed
    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        metadataHandler,
        metadataHandler,
        token);

    assertStatistics(
        0,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());
    assertThat(output.getPath().exists()).isTrue();
    TreeArtifactValue expectedMetadata =
        createTreeMetadata(
            output,
            ImmutableMap.of(
                "file1", createRemoteMetadata("content1"),
                "file2", createRemoteMetadata("modified_remote")),
            /* archivedArtifactValue= */ Optional.empty(),
            /* resolvedPath= */ Optional.empty());
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(output))
        .isEqualTo(SerializableTreeArtifactValue.create(expectedMetadata));
    assertThat(metadataHandler.getTreeArtifactValue(output)).isEqualTo(expectedMetadata);
  }

  @Test
  public void saveOutputMetadata_treeMetadata_localArchivedArtifactLoaded() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output,
                /* children= */ ImmutableMap.of(),
                /* archivedArtifactValue= */ Optional.of(createRemoteMetadata("content")),
                /* resolvedPath= */ Optional.empty()),
            createTreeMetadata(
                output,
                /* children= */ ImmutableMap.of(),
                /* archivedArtifactValue= */ Optional.of(createRemoteMetadata("modified")),
                /* resolvedPath= */ Optional.empty()));
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();

    runAction(action);
    output.getPath().createDirectoryAndParents();
    writeIsoLatin1(ArchivedTreeArtifact.createForTree(output).getPath(), "modified");

    var outputChecker = mock(OutputChecker.class);
    when(outputChecker.shouldTrustCachedMetadata(any(), any())).thenReturn(true);
    var token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            /* clientEnv= */ ImmutableMap.of(),
            OutputPermissions.READONLY,
            /* handler= */ null,
            metadataHandler,
            metadataHandler,
            /* actionExecutionSalt= */ "",
            outputChecker,
            /* useArchivedTreeArtifacts= */ false);
    when(outputChecker.shouldTrustCachedMetadata(any(), any())).thenReturn(true);
    // Not cached since local file changed
    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        metadataHandler,
        metadataHandler,
        token);

    assertStatistics(
        0,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());
    TreeArtifactValue expectedMetadata =
        createTreeMetadata(
            output,
            ImmutableMap.of(),
            Optional.of(createRemoteMetadata("modified")),
            /* resolvedPath= */ Optional.empty());
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(output))
        .isEqualTo(SerializableTreeArtifactValue.create(expectedMetadata));
    assertThat(metadataHandler.getTreeArtifactValue(output)).isEqualTo(expectedMetadata);
  }

  @Test
  public void saveOutputMetadata_treeFileExpired_treeMetadataNotLoaded() throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    ImmutableMap<String, FileArtifactValue> children =
        ImmutableMap.of(
            "file1", createRemoteMetadata("content1"),
            "file2",
                createRemoteMetadata(
                    "content2",
                    /* expirationTime= */ Instant.ofEpochMilli(1),
                    /* resolvedPath= */ null));
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output,
                children,
                /* archivedArtifactValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()));
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();

    runAction(action);
    Token token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            /* clientEnv= */ ImmutableMap.of(),
            OutputPermissions.READONLY,
            /* handler= */ null,
            metadataHandler,
            metadataHandler,
            /* actionExecutionSalt= */ "",
            CHECK_TTL,
            /* useArchivedTreeArtifacts= */ false);

    assertThat(output.getPath().exists()).isFalse();
    assertThat(token).isNotNull();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNull();
  }

  @Test
  public void saveOutputMetadata_archivedRepresentationExpired_treeMetadataNotLoaded()
      throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    ImmutableMap<String, FileArtifactValue> children =
        ImmutableMap.of(
            "file1", createRemoteMetadata("content1"),
            "file2", createRemoteMetadata("content2"));
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output,
                children,
                /* archivedArtifactValue= */ Optional.of(
                    createRemoteMetadata(
                        "archived",
                        /* expirationTime= */ Instant.ofEpochMilli(1),
                        /* resolvedPath= */ null)),
                /* resolvedPath= */ Optional.empty()));
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();

    runAction(action);
    Token token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            /* clientEnv= */ ImmutableMap.of(),
            OutputPermissions.READONLY,
            /* handler= */ null,
            metadataHandler,
            metadataHandler,
            /* actionExecutionSalt= */ "",
            CHECK_TTL,
            /* useArchivedTreeArtifacts= */ false);

    assertThat(output.getPath().exists()).isFalse();
    assertThat(token).isNotNull();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNull();
  }

  @Test
  public void saveOutputMetadata_toggleArchivedTreeArtifacts_notLoaded(
      @TestParameter boolean initiallyEnabled) throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    ImmutableMap<String, FileArtifactValue> children =
        ImmutableMap.of(
            "file1", createRemoteMetadata("content1"),
            "file2", createRemoteMetadata("content2"));
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output,
                children,
                /* archivedArtifactValue= */ initiallyEnabled
                    ? Optional.of(createRemoteMetadata("archived"))
                    : Optional.empty(),
                /* resolvedPath= */ Optional.empty()));
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();

    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        metadataHandler,
        metadataHandler,
        OutputChecker.TRUST_ALL,
        initiallyEnabled);

    assertThat(cache.get(output.getExecPath())).isNotNull();

    Token token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            /* clientEnv= */ ImmutableMap.of(),
            OutputPermissions.READONLY,
            /* handler= */ null,
            metadataHandler,
            metadataHandler,
            /* actionExecutionSalt= */ "",
            CHECK_TTL,
            !initiallyEnabled);

    assertThat(token).isNotNull();
    assertThat(cache.get(output.getExecPath())).isNull();
  }

  private static void writeContentAsLatin1(Path path, String content) throws IOException {
    Path parent = path.getParentDirectory();
    if (parent != null) {
      parent.createDirectoryAndParents();
    }
    FileSystemUtils.writeContentAsLatin1(path, content);
  }

  @Test
  public void saveOutputMetadata_treeMetadataWithSameLocalFileMetadata_cached() throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    ImmutableMap<String, FileArtifactValue> children =
        ImmutableMap.of(
            "file1", createRemoteMetadata("content1"),
            "file2", createRemoteMetadata("content2"));
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output, children, /* archivedArtifactValue= */ Optional.empty(), Optional.empty()));
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();

    runAction(action);
    writeContentAsLatin1(output.getPath().getRelative("file1"), "content1");
    // Cache hit
    Token token =
        cacheChecker.getTokenIfNeedToExecute(
            action,
            /* resolvedCacheArtifacts= */ null,
            /* clientEnv= */ ImmutableMap.of(),
            OutputPermissions.READONLY,
            /* handler= */ null,
            metadataHandler,
            metadataHandler,
            /* actionExecutionSalt= */ "",
            OutputChecker.TRUST_ALL,
            /* useArchivedTreeArtifacts= */ false);

    assertThat(token).isNull();
    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
    assertThat(output.getPath().exists()).isTrue();
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(output))
        .isEqualTo(
            new SerializableTreeArtifactValue(
                children, /* archivedFileValue= */ Optional.empty(), Optional.empty()));

    assertThat(metadataHandler.getTreeArtifactValue(output))
        .isEqualTo(
            createTreeMetadata(
                output,
                ImmutableMap.of(
                    "file1",
                    FileArtifactValue.createForTesting(output.getPath().getRelative("file1")),
                    "file2",
                    createRemoteMetadata("content2")),
                /* archivedArtifactValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()));
  }

  @Test
  public void saveOutputMetadata_treeMetadataWithSameLocalArchivedArtifact_cached()
      throws Exception {
    cacheChecker = createActionCacheChecker(/*storeOutputMetadata=*/ true);
    TreeArtifact output =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    Action action =
        new InjectOutputTreeMetadataAction(
            output,
            createTreeMetadata(
                output,
                /* children= */ ImmutableMap.of(),
                /* archivedArtifactValue= */ Optional.of(createRemoteMetadata("content")),
                /* resolvedPath= */ Optional.empty()));
    ArchivedTreeArtifact archivedArtifact = ArchivedTreeArtifact.createForTree(output);
    FakeInputMetadataHandler metadataHandler = new FakeInputMetadataHandler();

    runAction(action);
    output.getPath().createDirectoryAndParents();
    writeContentAsLatin1(archivedArtifact.getPath(), "content");
    // Cache hit
    runAction(action, metadataHandler, metadataHandler);

    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(output))
        .isEqualTo(
            new SerializableTreeArtifactValue(
                /* childValues= */ ImmutableMap.of(),
                /* archivedFileValue= */ Optional.of(createRemoteMetadata("content")),
                /* resolvedPath= */ Optional.empty()));
    assertThat(metadataHandler.getTreeArtifactValue(output))
        .isEqualTo(
            createTreeMetadata(
                output,
                /* children= */ ImmutableMap.of(),
                Optional.of(FileArtifactValue.createForTesting(archivedArtifact)),
                /* resolvedPath= */ Optional.empty()));
  }

  @Test
  public void saveOutputMetadata_trustedRemoteTreeMetadataFromOutputStore_cached()
      throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    TreeArtifact tree =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    ImmutableMap<String, FileArtifactValue> children =
        ImmutableMap.of("file", createRemoteMetadata("content"));
    TreeArtifactValue treeMetadata =
        createTreeMetadata(
            tree,
            children,
            /* archivedArtifactValue= */ Optional.empty(),
            /* resolvedPath= */ Optional.empty());
    Action action = new InjectOutputTreeMetadataAction(tree, treeMetadata, treeMetadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    FakeInputMetadataHandler fakeOutputMetadataStore = new FakeInputMetadataHandler();
    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        fakeOutputMetadataStore);

    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
    assertThat(fakeOutputMetadataStore.treeMetadata).containsExactly(tree, treeMetadata);

    ActionCache.Entry entry = cache.get(tree.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(tree))
        .isEqualTo(
            new SerializableTreeArtifactValue(
                children,
                /* archivedFileValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()));
  }

  @Test
  public void saveOutputMetadata_emptyTreeMetadataFromOutputStore_cached() throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    TreeArtifact tree =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    TreeArtifactValue treeMetadata =
        createTreeMetadata(
            tree,
            /* children= */ ImmutableMap.of(),
            /* archivedArtifactValue= */ Optional.empty(),
            /* resolvedPath= */ Optional.empty());
    Action action = new InjectOutputTreeMetadataAction(tree, treeMetadata, treeMetadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    FakeInputMetadataHandler fakeOutputMetadataStore = new FakeInputMetadataHandler();
    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        fakeOutputMetadataStore);

    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
    assertThat(fakeOutputMetadataStore.treeMetadata).containsExactly(tree, treeMetadata);

    ActionCache.Entry entry = cache.get(tree.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(tree))
        .isEqualTo(
            new SerializableTreeArtifactValue(
                /* childValues= */ ImmutableMap.of(),
                /* archivedFileValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()));
  }

  @Test
  public void saveOutputMetadata_untrustedRemoteTreeMetadataFromOutputStore_notCached()
      throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    TreeArtifact tree =
        createTreeArtifactWithGeneratingAction(artifactRoot, PathFragment.create("bin/dummy"));
    ImmutableMap<String, FileArtifactValue> children =
        ImmutableMap.of("file", createRemoteMetadata("content"));
    TreeArtifactValue treeMetadata =
        createTreeMetadata(
            tree,
            children,
            /* archivedArtifactValue= */ Optional.empty(),
            /* resolvedPath= */ Optional.empty());
    Action action = new InjectOutputTreeMetadataAction(tree, treeMetadata, treeMetadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    OutputChecker outputChecker = mock(OutputChecker.class);
    when(outputChecker.shouldTrustCachedMetadata(any(), any())).thenReturn(false);

    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        new FakeInputMetadataHandler(),
        outputChecker);

    assertStatistics(
        0,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());

    ActionCache.Entry entry = cache.get(tree.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputTree(tree))
        .isEqualTo(
            new SerializableTreeArtifactValue(
                children,
                /* archivedFileValue= */ Optional.empty(),
                /* resolvedPath= */ Optional.empty()));
  }

  @Test
  public void saveOutputMetadata_sameProxyMetadata_cachedAndInjected() throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content = "content";
    ProxyFileArtifactValue metadata = createProxyMetadata(output, content);
    Action action = new InjectOutputFileMetadataAction(output, metadata, metadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    when(proxyMetadataFactory.createProxyMetadata(output)).thenReturn(metadata);
    FakeInputMetadataHandler fakeOutputMetadataStore = new FakeInputMetadataHandler();

    // Hide the local metadata from the OutputMetadataStore, emulating an action file system.
    fakeOutputMetadataStore.fileMetadata.put(output, null);

    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        fakeOutputMetadataStore);

    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
    assertThat(fakeOutputMetadataStore.fileMetadata).containsExactly(output, metadata);

    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getProxyOutputs()).containsExactly(output.getExecPath());
  }

  @Test
  public void saveOutputMetadata_differentProxyMetadata_notCached() throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content = "content";
    ProxyFileArtifactValue metadata = createProxyMetadata(output, content);
    Action action = new InjectOutputFileMetadataAction(output, metadata, metadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    when(proxyMetadataFactory.createProxyMetadata(output))
        .thenReturn(createProxyMetadata(output, "changed"));
    FakeInputMetadataHandler fakeOutputMetadataStore = new FakeInputMetadataHandler();

    // Hide the local metadata from the OutputMetadataStore, emulating an action file system.
    fakeOutputMetadataStore.fileMetadata.put(output, null);

    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        fakeOutputMetadataStore);

    assertStatistics(
        0,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());

    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getProxyOutputs()).containsExactly(output.getExecPath());
  }

  @Test
  public void saveOutputMetadata_nullProxyMetadata_notCached() throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content = "content";
    ProxyFileArtifactValue metadata = createProxyMetadata(output, content);
    Action action = new InjectOutputFileMetadataAction(output, metadata, metadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    when(proxyMetadataFactory.createProxyMetadata(output)).thenReturn(null);
    FakeInputMetadataHandler fakeOutputMetadataStore = new FakeInputMetadataHandler();

    // Hide the local metadata from the OutputMetadataStore, emulating an action file system.
    fakeOutputMetadataStore.fileMetadata.put(output, null);

    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        fakeOutputMetadataStore);

    assertStatistics(
        0,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());

    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getProxyOutputs()).containsExactly(output.getExecPath());
  }

  @Test
  public void saveOutputMetadata_ioExceptionProxyMetadata_notCached() throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    Artifact output = createArtifact(artifactRoot, "bin/dummy");
    String content = "content";
    ProxyFileArtifactValue metadata = createProxyMetadata(output, content);
    Action action = new InjectOutputFileMetadataAction(output, metadata, metadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    when(proxyMetadataFactory.createProxyMetadata(output)).thenThrow(new IOException("IO error"));
    FakeInputMetadataHandler fakeOutputMetadataStore = new FakeInputMetadataHandler();

    // Hide the local metadata from the OutputMetadataStore, emulating an action file system.
    fakeOutputMetadataStore.fileMetadata.put(output, null);

    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        fakeOutputMetadataStore);

    assertStatistics(
        0,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());

    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getProxyOutputs()).containsExactly(output.getExecPath());
  }

  @Test
  public void saveOutputMetadata_constantMetadataRemoteOutput_cachedAndInjected() throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    ConstantMetadataArtifact output =
        ConstantMetadataArtifact.create(
            artifactRoot, PathFragment.create("bin/volatile"), NULL_ARTIFACT_OWNER);
    FileArtifactValue metadata = createRemoteMetadata("content");
    Action action = new InjectOutputFileMetadataAction(output, metadata, metadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getOutputFile(output)).isEqualTo(metadata);

    FakeInputMetadataHandler fakeOutputMetadataStore = new FakeInputMetadataHandler();
    // Hide the local metadata from the OutputMetadataStore, emulating an action file system.
    fakeOutputMetadataStore.fileMetadata.put(output, null);

    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        fakeOutputMetadataStore);

    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
    assertThat(fakeOutputMetadataStore.fileMetadata).containsExactly(output, metadata);
  }

  @Test
  public void saveOutputMetadata_constantMetadataRemoteOutput_untrusted_notCached()
      throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    ConstantMetadataArtifact output =
        ConstantMetadataArtifact.create(
            artifactRoot, PathFragment.create("bin/volatile"), NULL_ARTIFACT_OWNER);
    FileArtifactValue metadata = createRemoteMetadata("content");
    Action action = new InjectOutputFileMetadataAction(output, metadata, metadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    OutputChecker outputChecker = mock(OutputChecker.class);
    when(outputChecker.shouldTrustCachedMetadata(output, metadata)).thenReturn(false);
    FakeInputMetadataHandler fakeOutputMetadataStore = new FakeInputMetadataHandler();
    fakeOutputMetadataStore.fileMetadata.put(output, null);

    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        fakeOutputMetadataStore,
        outputChecker);

    assertStatistics(
        0,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());
    verify(outputChecker).shouldTrustCachedMetadata(output, metadata);
  }

  @Test
  public void saveOutputMetadata_constantMetadataProxyOutput_modifiedContent_cachedAndInjected()
      throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    ConstantMetadataArtifact output =
        ConstantMetadataArtifact.create(
            artifactRoot, PathFragment.create("bin/volatile"), NULL_ARTIFACT_OWNER);
    ProxyFileArtifactValue originalMetadata = createProxyMetadata(output, "content");
    Action action = new InjectOutputFileMetadataAction(output, originalMetadata, originalMetadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getProxyOutputs()).containsExactly(output.getExecPath());

    // Modified content on disk should still be an action cache hit for constant metadata, with the
    // updated proxy metadata injected.
    ProxyFileArtifactValue updatedMetadata = createProxyMetadata(output, "changed");
    when(proxyMetadataFactory.createProxyMetadata(output)).thenReturn(updatedMetadata);
    FakeInputMetadataHandler fakeOutputMetadataStore = new FakeInputMetadataHandler();
    // Hide the local metadata from the OutputMetadataStore, emulating an action file system.
    fakeOutputMetadataStore.fileMetadata.put(output, null);

    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        fakeOutputMetadataStore);

    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
    assertThat(fakeOutputMetadataStore.fileMetadata).containsExactly(output, updatedMetadata);
  }

  @Test
  public void saveOutputMetadata_constantMetadataProxyOutput_missing_notCached() throws Exception {
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    ConstantMetadataArtifact output =
        ConstantMetadataArtifact.create(
            artifactRoot, PathFragment.create("bin/volatile"), NULL_ARTIFACT_OWNER);
    ProxyFileArtifactValue metadata = createProxyMetadata(output, "content");
    Action action = new InjectOutputFileMetadataAction(output, metadata, metadata);
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    when(proxyMetadataFactory.createProxyMetadata(output)).thenThrow(new IOException("missing"));
    FakeInputMetadataHandler fakeOutputMetadataStore = new FakeInputMetadataHandler();
    fakeOutputMetadataStore.fileMetadata.put(output, null);

    runAction(
        action,
        /* clientEnv= */ ImmutableMap.of(),
        /* actionExecutionSalt= */ "",
        new FakeInputMetadataHandler(),
        fakeOutputMetadataStore);

    assertStatistics(
        0,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());
    verify(proxyMetadataFactory).createProxyMetadata(output);
  }

  /**
   * {@code ActionCache.Entry.Builder} digests input and output metadata into separate maps and
   * combines the two results, rather than digesting one combined map. That rewrite is only
   * digest-preserving because {@link MetadataDigestUtils#fromMetadata} is an unordered sum whose
   * empty value is an additive identity, so pin that property here: if it ever stops holding, every
   * entry in every existing on-disk action cache silently stops matching and all users get a
   * one-time full rebuild (which would require bumping {@code
   * CompactPersistentActionCache.VERSION}).
   */
  @Test
  public void metadataDigest_splitIntoInputsAndOutputs_matchesSingleCombinedMap() {
    ImmutableMap<PathFragment, FileArtifactValue> outputs =
        ImmutableMap.of(
            PathFragment.create("bin/out1"), createRemoteMetadata("out1_content"),
            PathFragment.create("bin/out2"), createRemoteMetadata("out2_content"));
    ImmutableMap<PathFragment, FileArtifactValue> inputs =
        ImmutableMap.of(
            PathFragment.create("bin/in1"), createRemoteMetadata("in1_content"),
            PathFragment.create("bin/in2"), createRemoteMetadata("in2_content"));
    ImmutableMap<PathFragment, FileArtifactValue> noneAtAll = ImmutableMap.of();

    // All four emptiness permutations: an empty map digests to a single zero byte rather than a
    // full-length digest, so the combination has to absorb it as an identity.
    assertThat(splitDigest(outputs, inputs)).isEqualTo(combinedDigest(outputs, inputs));
    assertThat(splitDigest(noneAtAll, inputs)).isEqualTo(combinedDigest(noneAtAll, inputs));
    assertThat(splitDigest(outputs, noneAtAll)).isEqualTo(combinedDigest(outputs, noneAtAll));
    assertThat(splitDigest(noneAtAll, noneAtAll)).isEqualTo(combinedDigest(noneAtAll, noneAtAll));
  }

  /** Digests outputs and inputs separately and combines them, as {@code Entry.Builder} does. */
  private static byte[] splitDigest(
      Map<PathFragment, FileArtifactValue> outputs, Map<PathFragment, FileArtifactValue> inputs) {
    byte[] outputDigest = MetadataDigestUtils.fromMetadata(outputs);
    byte[] inputDigest = MetadataDigestUtils.fromMetadata(inputs);
    return outputDigest.length >= inputDigest.length
        ? DigestUtils.combineUnordered(outputDigest, inputDigest)
        : DigestUtils.combineUnordered(inputDigest, outputDigest);
  }

  /** Digests outputs and inputs as one map, the way the action cache did before they were split. */
  private static byte[] combinedDigest(
      Map<PathFragment, FileArtifactValue> outputs, Map<PathFragment, FileArtifactValue> inputs) {
    Map<PathFragment, FileArtifactValue> combined = new HashMap<>();
    combined.putAll(outputs);
    combined.putAll(inputs);
    return MetadataDigestUtils.fromMetadata(combined);
  }

  private static ActionCache.Entry.Builder entryBuilder() {
    return new ActionCache.Entry.Builder(
        "key",
        /* discoversInputs= */ false,
        ImmutableMap.of(),
        "salt",
        OutputPermissions.READONLY,
        /* useArchivedTreeArtifacts= */ false);
  }

  @Test
  public void cacheCheckDigestsLastInputForEachExecPath(
      @TestParameter boolean writeWithDuplicate, @TestParameter boolean lookupChildThroughTree)
      throws Exception {
    var file = createArtifact(artifactRoot, "dirAa/file");
    var tree = createTreeArtifactWithGeneratingAction(artifactRoot, "dirBB");
    var child = Artifact.TreeFileArtifact.createTreeOutput(tree, "file");
    assertThat(file.getExecPath().hashCode()).isEqualTo(child.getExecPath().hashCode());

    var map = new ActionInputMap(3);
    map.put(file, createRemoteMetadata("file"));
    var childMetadata = createRemoteMetadata("child");
    if (lookupChildThroughTree) {
      map.putTreeArtifact(
          tree, TreeArtifactValue.newBuilder(tree).putChild(child, childMetadata).build());
    } else {
      map.put(child, childMetadata);
    }
    // Even with room for all three inputs, the index cannot represent two at the same path.
    map.put(createArtifact(artifactRoot, "unrelated"), childMetadata);
    var provider = new ActionInputMetadataProvider(map);
    var forWrite =
        new DelegatingPairInputMetadataProvider(provider, new FakeInputMetadataHandler());

    var alias =
        ConstantMetadataArtifact.create(artifactRoot, file.getExecPath(), NULL_ARTIFACT_OWNER);
    var aliasFirst = ImmutableList.of(alias, file, child);
    var unique = ImmutableList.of(child, file);
    assertThat(forWrite.canProveUniqueExecPaths(aliasFirst)).isFalse();
    if (!lookupChildThroughTree) {
      assertThat(forWrite.canProveUniqueExecPaths(unique)).isTrue();
    }

    var output = createArtifact(artifactRoot, "bin/output");
    writeContentAsLatin1(output.getPath(), "output");
    var writer = new NullAction(writeWithDuplicate ? aliasFirst : unique, output);
    var reader = new NullAction(writeWithDuplicate ? unique : aliasFirst, output);
    runAction(writer, forWrite, new FakeInputMetadataHandler());
    runAction(reader, provider, new FakeInputMetadataHandler());
    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    // With alias last, the constant metadata replaces file's metadata at the same exec path.
    var aliasLast = new NullAction(ImmutableList.of(file, child, alias), output);
    runAction(aliasLast, provider, new FakeInputMetadataHandler());
    assertStatistics(
        1,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());
  }

  /**
   * Writing an entry from a precomputed input digest (what happens when the cache check already
   * hashed the inputs) must produce the same entry digest as adding the input files directly.
   */
  @Test
  public void setInputDigest_matchesAddingInputFilesDirectly() throws Exception {
    Artifact output1 = createArtifact(artifactRoot, "bin/out1");
    Artifact output2 = createArtifact(artifactRoot, "bin/out2");
    Artifact input1 = createArtifact(artifactRoot, "bin/in1");
    Artifact input2 = createArtifact(artifactRoot, "bin/in2");
    FileArtifactValue outMeta1 = createRemoteMetadata("out1_content");
    FileArtifactValue outMeta2 = createRemoteMetadata("out2_content");
    FileArtifactValue inMeta1 = createRemoteMetadata("in1_content");
    FileArtifactValue inMeta2 = createRemoteMetadata("in2_content");

    ActionCache.Entry.Builder direct = entryBuilder();
    direct.addOutputFile(output1, outMeta1);
    direct.addOutputFile(output2, outMeta2);
    direct.addInputFile(input1, inMeta1);
    direct.addInputFile(input2, inMeta2);

    ActionCache.Entry.Builder inputsOnly = entryBuilder();
    inputsOnly.addInputFile(input1, inMeta1);
    inputsOnly.addInputFile(input2, inMeta2);

    ActionCache.Entry.Builder precomputed = entryBuilder();
    precomputed.addOutputFile(output1, outMeta1);
    precomputed.addOutputFile(output2, outMeta2);
    precomputed.setInputDigest(inputsOnly.getInputDigest());

    assertThat(precomputed.build().getDigest()).isEqualTo(direct.build().getDigest());
  }

  @Test
  public void setInputDigest_noOutputs_matchesAddingInputFilesDirectly() throws Exception {
    Artifact input = createArtifact(artifactRoot, "bin/in1");
    FileArtifactValue inMeta = createRemoteMetadata("in1_content");

    ActionCache.Entry.Builder direct = entryBuilder();
    direct.addInputFile(input, inMeta);

    ActionCache.Entry.Builder inputsOnly = entryBuilder();
    inputsOnly.addInputFile(input, inMeta);

    ActionCache.Entry.Builder precomputed = entryBuilder();
    precomputed.setInputDigest(inputsOnly.getInputDigest());

    assertThat(precomputed.build().getDigest()).isEqualTo(direct.build().getDigest());
  }

  /**
   * An empty metadata map digests to a single byte rather than a full-length digest, so an action
   * with no inputs exercises the branch where the input digest is the shorter of the two.
   */
  @Test
  public void setInputDigest_noInputs_matchesAddingNoInputFiles() throws Exception {
    Artifact output = createArtifact(artifactRoot, "bin/out1");
    FileArtifactValue outMeta = createRemoteMetadata("out1_content");

    ActionCache.Entry.Builder direct = entryBuilder();
    direct.addOutputFile(output, outMeta);

    ActionCache.Entry.Builder precomputed = entryBuilder();
    precomputed.addOutputFile(output, outMeta);
    precomputed.setInputDigest(entryBuilder().getInputDigest());

    assertThat(precomputed.build().getDigest()).isEqualTo(direct.build().getDigest());
  }

  @Test
  public void setInputDigest_noInputsOrOutputs_matchesEmptyBuilder() {
    ActionCache.Entry.Builder precomputed = entryBuilder();
    precomputed.setInputDigest(entryBuilder().getInputDigest());

    assertThat(precomputed.build().getDigest()).isEqualTo(entryBuilder().build().getDigest());
  }

  /**
   * The input digest travels from the cache check through {@link ActionCacheChecker.Token} into the
   * builder that writes the entry. Since {@code DigestUtils.combineUnordered} clobbers one of its
   * arguments, building must leave the caller's array alone and must stay repeatable.
   */
  @Test
  public void setInputDigest_buildLeavesCallerArrayIntact() throws Exception {
    Artifact output = createArtifact(artifactRoot, "bin/out1");
    Artifact input = createArtifact(artifactRoot, "bin/in1");

    ActionCache.Entry.Builder inputsOnly = entryBuilder();
    inputsOnly.addInputFile(input, createRemoteMetadata("in1_content"));
    byte[] inputDigest = inputsOnly.getInputDigest();
    byte[] expected = inputDigest.clone();

    ActionCache.Entry.Builder builder = entryBuilder();
    builder.addOutputFile(output, createRemoteMetadata("out1_content"));
    builder.setInputDigest(inputDigest);

    byte[] firstDigest = builder.build().getDigest();
    assertThat(inputDigest).isEqualTo(expected);
    assertThat(builder.build().getDigest()).isEqualTo(firstDigest);
    assertThat(inputDigest).isEqualTo(expected);
  }

  @Test
  public void testRebuildWithInputDigestOptimization_producesBitIdenticalCacheEntry()
      throws Exception {
    Artifact input = createArtifact(artifactRoot, "bin/input");
    Artifact output = createArtifact(artifactRoot, "bin/output");
    writeContentAsLatin1(input.getPath(), "initial_input");
    writeContentAsLatin1(output.getPath(), "initial_output");

    Action action = new NullAction(ImmutableList.of(input), output);

    // Initial execution: miss (not cached) -> cached via clean-build fallback
    runAction(action);
    assertStatistics(0, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
    ActionCache.Entry entryV1 = cache.get(output.getExecPath());
    assertThat(entryV1).isNotNull();

    // Immediate rerun: hit
    runAction(action);
    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());

    // Modify input: cache miss (digest mismatch), token.inputDigest populated during isUpToDate
    writeContentAsLatin1(input.getPath(), "modified_input");
    runAction(action);
    assertStatistics(
        1,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());
    ActionCache.Entry entryV2 = cache.get(output.getExecPath());
    assertThat(entryV2).isNotNull();
    assertThat(entryV2.getDigest()).isNotEqualTo(entryV1.getDigest());

    // Next rerun: immediate hit on entry created with token.inputDigest
    runAction(action);
    assertStatistics(
        2,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());
  }

  /**
   * Actions that discover inputs must not use the input digest stashed on the token: their
   * discovered exec paths have to be recorded individually so they can be resolved on the next
   * build. Asserting on those paths is what distinguishes the fallback branch, which records them,
   * from the precomputed-digest branch, which does not.
   */
  @Test
  public void updateActionCache_discoversInputs_recordsDiscoveredInputPaths() throws Exception {
    Artifact mandatoryInput = createArtifact(artifactRoot, "bin/mandatory");
    Artifact discoveredInput = createArtifact(artifactRoot, "bin/discovered");
    Artifact output = createArtifact(artifactRoot, "bin/discovers_output");

    writeContentAsLatin1(mandatoryInput.getPath(), "mandatory");
    writeContentAsLatin1(discoveredInput.getPath(), "discovered");
    writeContentAsLatin1(output.getPath(), "output");

    Action action =
        new NullAction(ImmutableList.of(mandatoryInput, discoveredInput), output) {
          @Override
          public boolean discoversInputs() {
            return true;
          }

          @Override
          protected boolean inputsDiscovered() {
            return true;
          }

          @Override
          public NestedSet<Artifact> getMandatoryInputs() {
            return NestedSetBuilder.create(Order.STABLE_ORDER, mandatoryInput);
          }
        };

    runAction(action);

    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.discoversInputs()).isTrue();
    // Mandatory inputs are derivable from the action itself and are deliberately not stored.
    assertThat(entry.getDirectDiscoveredInputPaths())
        .containsExactly(discoveredInput.getExecPath());
    assertThat(entry.getSchedulingDepDiscoveredInputPaths()).isEmpty();
  }

  @Test
  public void updateActionCache_discoversInputs_separatesSchedulingDepDiscoveredInputs()
      throws Exception {
    Artifact mandatoryInput = createArtifact(artifactRoot, "bin/mandatory");
    Artifact sched1 = createArtifact(artifactRoot, "bin/sched1");
    Artifact sched2 = createArtifact(artifactRoot, "bin/sched2");
    Artifact otherDiscovered = createArtifact(artifactRoot, "bin/other");
    Artifact output = createArtifact(artifactRoot, "bin/sched_output");

    writeContentAsLatin1(mandatoryInput.getPath(), "mandatory");
    writeContentAsLatin1(sched1.getPath(), "sched1");
    writeContentAsLatin1(sched2.getPath(), "sched2");
    writeContentAsLatin1(otherDiscovered.getPath(), "other");
    writeContentAsLatin1(output.getPath(), "output");

    NestedSet<Artifact> schedulingDeps =
        NestedSetBuilder.create(Order.STABLE_ORDER, sched1, sched2);
    Action action =
        new NullAction(ImmutableList.of(mandatoryInput, sched1, sched2, otherDiscovered), output) {
          @Override
          public boolean discoversInputs() {
            return true;
          }

          @Override
          protected boolean inputsDiscovered() {
            return true;
          }

          @Override
          public NestedSet<Artifact> getMandatoryInputs() {
            return NestedSetBuilder.create(Order.STABLE_ORDER, mandatoryInput);
          }

          @Override
          public NestedSet<Artifact> getSchedulingDependencies() {
            return schedulingDeps;
          }

          @Override
          public ActionResult execute(ActionExecutionContext actionExecutionContext) {
            return ActionResult.create(ImmutableList.of(), ImmutableSet.of(mandatoryInput, sched1));
          }
        };

    runAction(action);

    ActionCache.Entry entry = cache.get(output.getExecPath());
    assertThat(entry).isNotNull();
    assertThat(entry.getSchedulingDepDiscoveredInputPaths()).containsExactly(sched1.getExecPath());
    assertThat(entry.getDirectDiscoveredInputPaths())
        .containsExactly(sched2.getExecPath(), otherDiscovered.getExecPath());
  }

  @Test
  public void reconstructOutputFileMetadata() throws Exception {
    cacheChecker =
        createActionCacheChecker(
            /* storeOutputMetadata= */ true,
            /* reconstructOutputMetadata= */ true,
            ImmutableSet.of());
    Artifact input = createArtifact(ArtifactRoot.asSourceRoot(Root.fromPath(execRoot)), "src.txt");
    writeContentAsLatin1(input.getPath(), "v1");
    Artifact output = createArtifact(artifactRoot, "out.link");
    final class FakeSymlinkAction extends NullAction implements SymlinkOutputAction {
      FakeSymlinkAction() {
        super(ImmutableList.of(input), output);
      }

      @Override
      public ActionResult execute(ActionExecutionContext ctx) {
        try {
          ctx.getOutputMetadataStore()
              .injectFile(
                  output, reconstructOutputFileMetadata(output, ctx.getInputMetadataProvider()));
        } catch (IOException e) {
          throw new IllegalStateException(e);
        }
        return super.execute(ctx);
      }
    }
    Action action = new FakeSymlinkAction();

    // Populate the cache; non-remote resolved metadata is not stored in the cache entry.
    runAction(action);
    assertThat(cache.get(output.getExecPath()).getOutputFile(output)).isNull();

    // Cold reload with missing output on filesystem reconstructs metadata and hits the cache.
    FakeInputMetadataHandler coldOutput = new FakeInputMetadataHandler();
    coldOutput.fileMetadata.put(output, null);
    runAction(action, new FakeInputMetadataHandler(), coldOutput);
    assertStatistics(1, new MissDetailsBuilder().set(MissReason.NOT_CACHED, 1).build());
    assertThat(coldOutput.fileMetadata)
        .containsExactly(
            output,
            FileArtifactValue.createFromExistingWithResolvedPath(
                FileArtifactValue.createForTesting(input), input.getPath().asFragment()));

    // With reconstruction disabled, the missing output misses the cache.
    cacheChecker = createActionCacheChecker(/* storeOutputMetadata= */ true);
    FakeInputMetadataHandler disabledOutput = new FakeInputMetadataHandler();
    disabledOutput.fileMetadata.put(output, null);
    runAction(action, new FakeInputMetadataHandler(), disabledOutput);
    assertStatistics(
        1,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 1)
            .build());

    // Editing the source input invalidates the entry even with reconstruction enabled.
    cacheChecker =
        createActionCacheChecker(
            /* storeOutputMetadata= */ true,
            /* reconstructOutputMetadata= */ true,
            ImmutableSet.of());
    writeContentAsLatin1(input.getPath(), "v2");
    FakeInputMetadataHandler modifiedOutput = new FakeInputMetadataHandler();
    modifiedOutput.fileMetadata.put(output, null);
    runAction(action, new FakeInputMetadataHandler(), modifiedOutput);
    assertStatistics(
        1,
        new MissDetailsBuilder()
            .set(MissReason.NOT_CACHED, 1)
            .set(MissReason.DIGEST_MISMATCH, 2)
            .build());
  }

  // TODO(tjgq): Add tests for cached tree artifacts with a materialization path. They should take
  // into account every combination of entirely/partially remote metadata and symlink present/not
  // present in the filesystem.

  /** An {@link ActionCache} that allows injecting corruption for testing. */
  private static final class CorruptibleActionCache implements ActionCache {
    private final CompactPersistentActionCache delegate;
    private boolean corrupted = false;

    CorruptibleActionCache(Path cacheRoot, Path corruptedCacheRoot, Path tmpDir, Clock clock)
        throws IOException {
      this.delegate =
          CompactPersistentActionCache.create(
              cacheRoot, corruptedCacheRoot, tmpDir, clock, NullEventHandler.INSTANCE);
    }

    void corruptAllEntries() {
      corrupted = true;
    }

    @Override
    public Entry get(PathFragment key) {
      return corrupted ? ActionCache.Entry.CORRUPTED : delegate.get(key);
    }

    @Override
    public void put(PathFragment key, Entry entry) {
      delegate.put(key, entry);
    }

    @Override
    public void remove(PathFragment key) {
      delegate.remove(key);
    }

    @Override
    public void removeIf(Predicate<Entry> predicate) {
      delegate.removeIf(predicate);
    }

    @Override
    public long save() throws IOException {
      return delegate.save();
    }

    @Override
    public void clear() {
      delegate.clear();
    }

    @Override
    public ActionCache trim(float threshold, Duration maxAge)
        throws IOException, InterruptedException {
      return delegate.trim(threshold, maxAge);
    }

    @Override
    public void dump(PrintStream out) {
      delegate.dump(out);
    }

    @Override
    public int size() {
      return delegate.size();
    }

    @Override
    public void accountHit() {
      delegate.accountHit();
    }

    @Override
    public void accountMiss(MissReason reason) {
      delegate.accountMiss(reason);
    }

    @Override
    public void mergeIntoActionCacheStatistics(ActionCacheStatistics.Builder builder) {
      delegate.mergeIntoActionCacheStatistics(builder);
    }

    @Override
    public void resetStatistics() {
      delegate.resetStatistics();
    }
  }

  /** A fake metadata handler that is able to obtain metadata from the file system. */
  private static final class FakeInputMetadataHandler extends FakeInputMetadataHandlerBase {
    private final Map<Artifact, FileArtifactValue> fileMetadata = new HashMap<>();
    private final Map<TreeArtifact, TreeArtifactValue> treeMetadata = new HashMap<>();

    @Override
    public void injectFile(Artifact output, FileArtifactValue metadata) {
      fileMetadata.put(output, metadata);
    }

    @Override
    public void injectTree(TreeArtifact treeArtifact, TreeArtifactValue tree) {
      treeMetadata.put(treeArtifact, tree);
    }

    @Override
    public FileArtifactValue getInputMetadata(ActionInput input) throws IOException {
      if (!(input instanceof Artifact)) {
        return null;
      }

      return FileArtifactValue.createForTesting((Artifact) input);
    }

    @Override
    public FileArtifactValue getOutputMetadata(Artifact output)
        throws IOException, InterruptedException {
      if (output instanceof TreeArtifact treeOutput) {
        TreeArtifactValue treeArtifactValue = getTreeArtifactValue(treeOutput);
        if (treeArtifactValue != null) {
          return treeArtifactValue.getMetadata();
        } else {
          return null;
        }
      }

      if (fileMetadata.containsKey(output)) {
        return fileMetadata.get(output);
      }
      return FileArtifactValue.createForTesting(output);
    }

    @Override
    public TreeArtifactValue getTreeArtifactValue(TreeArtifact output)
        throws IOException, InterruptedException {
      if (treeMetadata.containsKey(output)) {
        return treeMetadata.get(output);
      }

      Path treeDir = output.getPath();
      if (!treeDir.exists()) {
        throw new FileNotFoundException(output + " does not exist");
      }

      TreeArtifactValue.Builder tree = TreeArtifactValue.newBuilder(output);
      TreeArtifactValue.visitTree(
          treeDir,
          (parentRelativePath, type, traversedSymlink) -> {
            if (type == Dirent.Type.DIRECTORY) {
              return;
            }
            Artifact.TreeFileArtifact child =
                Artifact.TreeFileArtifact.createTreeOutput(output, parentRelativePath);
            FileArtifactValue metadata =
                FileArtifactValue.createForTesting(treeDir.getRelative(parentRelativePath));
            synchronized (tree) {
              tree.putChild(child, metadata);
            }
          });

      ArchivedTreeArtifact archivedTreeArtifact = ArchivedTreeArtifact.createForTree(output);
      if (archivedTreeArtifact.getPath().exists()) {
        tree.setArchivedRepresentation(
            archivedTreeArtifact,
            FileArtifactValue.createForTesting(archivedTreeArtifact.getPath()));
      }

      return tree.build();
    }
  }

  private static class WriteEmptyOutputAction extends NullAction {
    WriteEmptyOutputAction() {}

    WriteEmptyOutputAction(Artifact... outputs) {
      super(outputs);
    }

    WriteEmptyOutputAction(ActionOwner owner, Artifact... outputs) {
      super(owner, outputs);
    }

    @Override
    public ActionResult execute(ActionExecutionContext actionExecutionContext) {
      for (Artifact output : getOutputs()) {
        Path path = output.getPath();
        try {
          writeContentAsLatin1(path, "");
        } catch (IOException e) {
          throw new IllegalStateException("Failed to create output", e);
        }
      }

      return super.execute(actionExecutionContext);
    }
  }

  private static class InjectOutputFileMetadataAction extends NullAction {
    private final Artifact output;
    private final Deque<FileArtifactValue> metadataDeque;

    InjectOutputFileMetadataAction(Artifact output, FileArtifactValue... metadata) {
      super(output);

      this.output = output;
      this.metadataDeque = new ArrayDeque<>(ImmutableList.copyOf(metadata));
    }

    @Override
    public ActionResult execute(ActionExecutionContext actionExecutionContext) {
      actionExecutionContext.getOutputMetadataStore().injectFile(output, metadataDeque.pop());
      return super.execute(actionExecutionContext);
    }
  }

  private static final class InjectOutputTreeMetadataAction extends NullAction {
    private final TreeArtifact output;
    private final Deque<TreeArtifactValue> metadataDeque;

    InjectOutputTreeMetadataAction(TreeArtifact output, TreeArtifactValue... metadata) {
      super(output);

      this.output = output;
      this.metadataDeque = new ArrayDeque<>(ImmutableList.copyOf(metadata));
    }

    @Override
    public ActionResult execute(ActionExecutionContext actionExecutionContext) {
      actionExecutionContext.getOutputMetadataStore().injectTree(output, metadataDeque.pop());
      return super.execute(actionExecutionContext);
    }
  }
}
