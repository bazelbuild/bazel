// Copyright 2024 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.skyframe.serialization.analysis;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static com.google.devtools.build.lib.cmdline.Label.parseCanonicalUnchecked;
import static java.util.concurrent.ForkJoinPool.commonPool;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.actions.ActionLookupData;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ConfiguredObjectValue;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.FilesToRunProvider;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.concurrent.safeexecutor.SafeExecutor;
import com.google.devtools.build.lib.concurrent.safeexecutor.SafeExecutorOwner;
import com.google.devtools.build.lib.packages.Package;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.WorkspaceBuilder;
import com.google.devtools.build.lib.skyframe.AspectKeyCreator.AspectKey;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import com.google.devtools.build.lib.skyframe.SkyFunctions;
import com.google.devtools.build.lib.skyframe.WorkspaceStatusValue;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueService;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.InMemoryFingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.KeyBytesProvider;
import com.google.devtools.build.lib.skyframe.serialization.SerializationModule;
import com.google.devtools.build.lib.skyframe.serialization.WriteStatus;
import com.google.devtools.build.lib.skyframe.serialization.WriteStatuses;
import com.google.devtools.build.lib.skyframe.serialization.analysis.proto.MissReason;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.versioning.LongVersionGetter;
import com.google.protobuf.ByteString;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Test;
import org.junit.runner.RunWith;

@RunWith(TestParameterInjector.class)
public final class BazelSkycacheIntegrationTest extends SkycacheIntegrationTestBase {
  private boolean allowExternalRepositories = true;
  private final LongVersionGetter versionGetter = mock(LongVersionGetter.class);
  private final FailingFingerprintValueStore failingStore = new FailingFingerprintValueStore();

  private static class FailingFingerprintValueStore implements FingerprintValueStore {
    private final ConcurrentHashMap<ByteString, ByteString> entries = new ConcurrentHashMap<>();
    private final FingerprintValueStore delegate =
        new InMemoryFingerprintValueStore(entries, /* useNullForMissingValues= */ false);
    private final AtomicBoolean shouldFail = new AtomicBoolean();
    private final AtomicInteger failCounter = new AtomicInteger();
    private final AtomicReference<KeyBytesProvider> lastFailedKey = new AtomicReference<>();

    // This store assumes no file changes between upload and download.
    private LookupResult lookup(ByteString key) throws IOException {
      var bytes = entries.get(key);
      if (bytes == null) {
        return LookupResult.forMiss(MissReason.MISS_REASON_SKYVALUE_MISS);
      }
      var entry = GraphDumper.parseSkyValueEntry(bytes);
      var deps = entry.dependencyFingerprint();
      return LookupResult.forHit(
          entry.rawValueBytes(), deps == null ? null : ByteString.copyFrom(deps.toBytes()));
    }

    private void failNextPut() {
      shouldFail.set(true);
    }

    private int getFailCounter() {
      return failCounter.get();
    }

    private KeyBytesProvider getFailedKey() {
      return lastFailedKey.get();
    }

    @Override
    public WriteStatus put(KeyBytesProvider fingerprint, byte[] serializedBytes) {
      if (shouldFail.getAndSet(false)) {
        failCounter.getAndIncrement();
        lastFailedKey.set(fingerprint);
        return WriteStatuses.immediateFailedWriteStatus(
            new IOException("Simulated write failure for " + fingerprint));
      }
      return delegate.put(fingerprint, serializedBytes);
    }

    @Override
    public ListenableFuture<byte[]> get(KeyBytesProvider fingerprint) throws IOException {
      return delegate.get(fingerprint);
    }
  }

  private class ModuleWithOverrides extends SerializationModule {
    @Override
    public void workspaceInit(
        BlazeRuntime runtime, BlazeDirectories directories, WorkspaceBuilder builder) {
      super.workspaceInit(runtime, directories, builder);
      builder.allowExternalRepositories(allowExternalRepositories);
    }

    @Override
    public void commandStart(CommandEnvironment env) {
      env.setVersionGetter(versionGetter);
    }

    @Override
    protected RemoteAnalysisCachingServicesSupplier getAnalysisCachingServicesSupplier(
        BlazeRuntime runtime) {
      return new TestServicesSupplier(failingStore);
    }
  }

  private static class TestServicesSupplier implements RemoteAnalysisCachingServicesSupplier {
    private final ListenableFuture<FingerprintValueStore> fingerprintValueStore;
    private final RemoteAnalysisCacheClient client = mock(RemoteAnalysisCacheClient.class);

    /** This is safe and does not leak because the underlying commonPool is never shut down. */
    private final SafeExecutorOwner commandExecutor = new SafeExecutorOwner(commonPool());

    private TestServicesSupplier(FailingFingerprintValueStore failingStore) {
      this.fingerprintValueStore = immediateFuture(failingStore);
      when(client.getStats()).thenReturn(RemoteAnalysisCacheClient.EMPTY_STATS);
      when(client.lookup(any()))
          .thenAnswer(call -> immediateFuture(failingStore.lookup(call.getArgument(0))));
    }

    @Override
    public ListenableFuture<RemoteAnalysisCacheClient> getAnalysisCacheClient() {
      return immediateFuture(client);
    }

    @Override
    public ListenableFuture<FingerprintValueStore> getFingerprintValueStore() {
      return fingerprintValueStore;
    }

    @Override
    public SafeExecutor getCommandExecutor() {
      return commandExecutor;
    }

    @Override
    public void resetCommandState() {}
  }

  @Override
  protected BlazeRuntime.Builder getRuntimeBuilder() throws Exception {
    return super.getRuntimeBuilder().addBlazeModule(new ModuleWithOverrides());
  }

  private void writeExternalAssets() throws Exception {
    write(
        "MODULE.bazel",
        "bazel_dep(name = 'assets')",
        "local_path_override(module_name = 'assets', path = 'assets')");
    write("assets/MODULE.bazel", "module(name = 'assets')");
    write("assets/BUILD", "exports_files(['data'])");
    write("assets/data", "contents");
    write("pkg/BUILD", "filegroup(name = 'assets', srcs = ['@assets//:data'])");
  }

  @Test
  public void cachedExternalArtifact_pointsIntoReaderOutputBase() throws Exception {
    writeExternalAssets();
    addOptions("--nobuild", "--noexperimental_merged_skyframe_analysis_execution");
    assertUploadSuccess("//pkg:assets");

    outputBaseName = "readerOutputBase";
    reinitializeAndPreserveOptions();
    writeExternalAssets();
    assertDownloadSuccess("//pkg:assets");

    var hits = getSkycacheListener().getCacheHits();
    assertThat(getLabels(filterKeys(hits, ConfiguredTargetKey.class)))
        .contains(parseCanonicalUnchecked("//pkg:assets"));
    var target = Iterables.getOnlyElement(getBuildResultListener().getAnalyzedTargets());
    var artifact = Iterables.getOnlyElement(getFilesToBuild(target).toList());
    assertThat(artifact.getPath()).isEqualTo(outputBase.getRelative("external/assets+/data"));
  }

  private void writeLibraryAndAspect() throws Exception {
    write("pkg/BUILD", "filegroup(name = 'lib')");
    write(
        "pkg/noop.bzl",
        "def _impl(target, ctx):",
        "    return []",
        "noop = aspect(implementation = _impl)");
  }

  @Test
  public void skycacheHitWithoutTransitivePackages_isAMissWhenReaderNeedsThem() throws Exception {
    allowExternalRepositories = false;
    reinitializeAndPreserveOptions();
    writeLibraryAndAspect();
    addOptions("--nobuild", "--aspects=//pkg:noop.bzl%noop");
    assertUploadSuccess("//pkg:lib");
    var uploaded = getSkycacheListener().getSerializedKeys();

    allowExternalRepositories = true;
    reinitializeAndPreserveOptions();
    writeLibraryAndAspect();
    addOptions(DOWNLOAD_MODE_OPTION);
    buildTarget("//pkg:lib");

    var listener = getSkycacheListener();
    assertThat(listener.getCacheMisses())
        .containsAnyIn(filterKeys(uploaded, ConfiguredTargetKey.class));
    assertThat(listener.getCacheMisses()).containsAnyIn(filterKeys(uploaded, AspectKey.class));
    assertThat(listener.getCacheHits()).containsNoneIn(uploaded);
    assertThat(listener.getMissesByReason())
        .containsKey(MissReason.MISS_REASON_MISSING_TRANSITIVE_PACKAGES);
  }

  @Test
  public void cachedPackagesInSameRepository_shareMappingWithoutPerPackageBlobs() throws Exception {
    write("first/BUILD", "filegroup(name = 'lib')");
    write("second/BUILD", "filegroup(name = 'lib')");
    addOptions("--nobuild");
    assertUploadSuccess("//first:lib", "//second:lib");

    // Write each package independently, as when two cache entries contain different packages.
    var store = new InMemoryFingerprintValueStore();
    var reader = FingerprintValueService.createForTesting(store);
    var first = roundTripPackage("first", store, reader);
    int blobs = store.fingerprintToContents.size();
    var second = roundTripPackage("second", store, reader);
    assertThat(second.repositoryMapping()).isSameInstanceAs(first.repositoryMapping());
    assertThat(store.fingerprintToContents).hasSize(blobs);
  }

  private Package.Metadata roundTripPackage(
      String name, InMemoryFingerprintValueStore store, FingerprintValueService reader)
      throws Exception {
    var pkg = getSkyframeExecutor().getExistingPackage(PackageIdentifier.createInMainRepo(name));
    var codecs = getLastSkycacheReaderDeps().getObjectCodecs();
    var encoded =
        codecs.serializeMemoizedAndBlocking(
            FingerprintValueService.createForTesting(store), pkg.getMetadata());
    if (encoded.getFutureToBlockWritesOn() != null) {
      encoded.getFutureToBlockWritesOn().get();
    }
    var decoded =
        (Package.Metadata) codecs.deserializeMemoizedAndBlocking(reader, encoded.getObject());
    assertThat(decoded).isEqualTo(pkg.getMetadata());
    return decoded;
  }

  private void writeAppWithExternalAspectData() throws Exception {
    write(
        "MODULE.bazel",
        "bazel_dep(name = 'aspect_data', repo_name = 'assets')",
        "local_path_override(module_name = 'aspect_data', path = 'fixture')");
    write("fixture/MODULE.bazel", "module(name = 'aspect_data')");
    write("fixture/only_aspect/BUILD", "exports_files(['data'])");
    write("fixture/only_aspect/data", "via the aspect");
    write(
        "lib/BUILD",
        """
        package(default_visibility = ["//visibility:public"])
        filegroup(name = "a")
        filegroup(name = "b")
        alias(name = "alias_b", actual = ":b")
        """);
    write(
        "app/defs.bzl",
        """
        Data = provider()
        def _aspect_impl(target, ctx):
            return [Data(file = ctx.file._data)]
        data_aspect = aspect(implementation = _aspect_impl, attrs = {
            "_data": attr.label(allow_single_file = True, default = "@assets//only_aspect:data"),
        })
        def _impl(ctx):
            out = ctx.outputs.executable
            data = ctx.attr.deps[1][Data].file
            ctx.actions.run_shell(
                inputs = [data],
                outputs = [out],
                arguments = [data.path, out.path],
                command = 'cat "$1" > "$2" && chmod +x "$2"',
                execution_requirements = {"local": "1"},
            )
            return [DefaultInfo(executable = out, runfiles = ctx.runfiles([ctx.attr.deps[1][Data].file]))]
        app = rule(executable = True, implementation = _impl, attrs = {
            "deps": attr.label_list(aspects = [data_aspect]),
        })
        """);
    write(
        "app/BUILD",
        """
        load(":defs.bzl", "app")
        app(name = "seed", deps = ["//lib:a", "//lib:alias_b"])
        app(name = "fresh", deps = ["//lib:a", "//lib:alias_b"])
        """);
  }

  @Test
  public void newAppGetsTransitivePackagesOfCachedLibrariesAndAspects(
      @TestParameter boolean mergedExecution) throws Exception {
    writeAppWithExternalAspectData();
    addOptions("--experimental_merged_skyframe_analysis_execution=" + mergedExecution);
    assertUploadSuccess("//app:seed");

    outputBaseName = "relocatedOutputBase";
    reinitializeAndPreserveOptions();
    writeAppWithExternalAspectData();
    assertThat(outputBase.getRelative("external/aspect_data+").exists()).isFalse();
    assertDownloadSuccess("//app:fresh");
    var hits = getSkycacheListener().getCacheHits();
    var libraries =
        ImmutableList.of(
            parseCanonicalUnchecked("//lib:a"), parseCanonicalUnchecked("//lib:alias_b"));
    assertThat(getLabels(filterKeys(hits, ConfiguredTargetKey.class)))
        .containsAtLeastElementsIn(libraries);
    assertThat(getLabels(filterKeys(hits, AspectKey.class))).containsAtLeastElementsIn(libraries);
    var app = Iterables.getOnlyElement(getBuildResultListener().getAnalyzedTargets());
    var mixed = transitivePackages(app);
    var external =
        Iterables.getOnlyElement(Iterables.filter(mixed, p -> p.getName().equals("only_aspect")));
    assertThat(external.sourceRoot().asPath().startsWith(outputBase)).isTrue();
    var manifest = repoMappings(app);
    assertThat(manifest).contains(",assets,aspect_data+");
    var executable = app.getProvider(FilesToRunProvider.class).getExecutable();
    assertThat(readContentAsByteArray(executable).toStringUtf8()).isEqualTo("via the aspect\n");

    addOptions(OFF_MODE_OPTION);
    getSkyframeExecutor().resetEvaluator();
    buildTarget("//app:fresh");
    var control = Iterables.getOnlyElement(getBuildResultListener().getAnalyzedTargets());
    assertThat(mixed).containsExactlyElementsIn(transitivePackages(control)).inOrder();
    assertThat(manifest).isEqualTo(repoMappings(control));
  }

  private String repoMappings(ConfiguredTarget target) throws Exception {
    var runfiles = target.getProvider(FilesToRunProvider.class).getRunfilesSupport();
    return readContentAsByteArray(runfiles.getRepoMappingManifest()).toStringUtf8();
  }

  private ImmutableList<Package.Metadata> transitivePackages(ConfiguredTarget target)
      throws Exception {
    var key = target.getLookupKey();
    var value = (ConfiguredObjectValue) getSkyframeExecutor().getEvaluator().getExistingValue(key);
    return value.getTransitivePackages().toList();
  }

  @Test
  public void buildCommand_uploadsFrontierBytesWithUploadMode() throws Exception {
    setupScenarioWithAspects();
    assertUploadSuccess("//bar:one");

    var listener = getSkycacheListener();
    assertThat(listener.getSerializedKeysCount()).isAtLeast(9); // for Bazel
    assertThat(listener.getSkyfunctionCounts().count(SkyFunctions.CONFIGURED_TARGET))
        .isAtLeast(9); // for Bazel
  }

  @Test
  public void buildCommand_withWriteFailure_reportsErrorAndCompletes() throws Exception {
    setupScenarioWithAspects();

    failingStore.failNextPut();

    addOptions(UPLOAD_MODE_OPTION);
    var thrown = assertThrows(AbruptExitException.class, () -> buildTarget("//bar:one"));
    assertThat(thrown)
        .hasMessageThat()
        .contains("Simulated write failure for " + failingStore.getFailedKey());

    assertThat(failingStore.getFailCounter()).isEqualTo(1);
    assertContainsEvent("Simulated write failure for " + failingStore.getFailedKey());
  }

  @Test
  public void download_afterReset_hitsUploadedTarget() throws Exception {
    write("pkg/BUILD", "filegroup(name = 'lib')");
    addOptions("--nobuild");
    assertUploadSuccess("//pkg:lib");
    var uploaded = filterKeys(getSkycacheListener().getSerializedKeys(), ConfiguredTargetKey.class);

    getSkyframeExecutor().resetEvaluator();
    assertDownloadSuccess("//pkg:lib");
    var hits = getSkycacheListener().getCacheHits();
    var roundTrip = uploaded.stream().filter(hits::contains).map(ConfiguredTargetKey::getLabel);
    assertThat(roundTrip.toList()).contains(parseCanonicalUnchecked("//pkg:lib"));
  }

  @Test
  public void treeArtifactCoverage() throws Exception {
    write(
        "tree/rule.bzl",
        """
        def _tree_rule_impl(ctx):
            dir = ctx.actions.declare_directory(ctx.attr.name + "_dir")
            ctx.actions.run_shell(
                outputs = [dir],
                command = "mkdir -p " + dir.path + " && touch " + dir.path + "/file.txt",
            )
            return [DefaultInfo(files = depset([dir]))]
        tree_rule = rule(
            implementation = _tree_rule_impl,
        )
        """);
    write(
        "tree/BUILD",
        """
        load("//tree:rule.bzl", "tree_rule")
        tree_rule(name = "my_tree")
        """);

    assertUploadSuccess("//tree:my_tree");

    var serializedKeys = getSkycacheListener().getSerializedKeys();

    // Verify that tree artifacts (which are DerivedArtifacts that do not have generating action
    // keys)
    // are serialized as TreeArtifact keys in the frontier.
    var treeArtifacts = filterKeys(serializedKeys, TreeArtifact.class);
    assertThat(treeArtifacts).isNotEmpty();
    assertThat(
            treeArtifacts.stream()
                .map(TreeArtifact::getRootRelativePathString)
                .collect(toImmutableList()))
        .containsExactly("tree/my_tree_dir");
  }

  @Test
  public void constantMetadataCoverage() throws Exception {
    write("bar/BUILD", "genrule(name = 'one', outs = ['one.txt'], cmd = 'touch $@')");
    var unused = getSkyframeExecutor().getWorkspaceStatusArtifacts(events.reporter());
    assertUploadSuccess("//bar:one");

    var serializedKeys = getSkycacheListener().getSerializedKeys();

    // Verify that unshareable artifacts/actions (such as constant metadata artifacts or status
    // actions) are NOT serialized, but they DO exist in the graph (proving we actually filtered
    // them).
    assertThat(
            filterKeys(serializedKeys, ActionLookupData.class).stream()
                .filter(data -> !data.valueIsShareable())
                .collect(toImmutableList()))
        .isEmpty();
    assertThat(
            filterKeys(
                    getSkyframeExecutor().getEvaluator().getInMemoryGraph().getValues().keySet(),
                    ActionLookupData.class)
                .stream()
                .filter(data -> !data.valueIsShareable())
                .collect(toImmutableList()))
        .containsExactly(ActionLookupData.create(WorkspaceStatusValue.BUILD_INFO_KEY, 0));
  }
}
