// Copyright 2015 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.rules.cpp;

import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.MoreCollectors.onlyElement;
import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static com.google.devtools.build.lib.actions.util.ActionsTestUtil.ensureMemoizedIsInitializedIsSet;
import static com.google.devtools.build.lib.skyframe.serialization.testutils.Dumper.dumpStructureWithEquivalenceReduction;
import static java.util.concurrent.TimeUnit.MILLISECONDS;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.fail;

import com.google.common.base.Joiner;
import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.collect.Sets;
import com.google.common.truth.Correspondence;
import com.google.devtools.build.lib.actions.Action;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.ActionExecutionException;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.DerivedArtifact;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.ArtifactFactory;
import com.google.devtools.build.lib.actions.ArtifactOwner;
import com.google.devtools.build.lib.actions.ArtifactResolver;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.CommandLineExpansionException;
import com.google.devtools.build.lib.actions.DiscoveredModulesPruner;
import com.google.devtools.build.lib.actions.ExecutionRequirements;
import com.google.devtools.build.lib.actions.Executor;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.PackageRootResolver;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.ResourceSet;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.extra.CppCompileInfo;
import com.google.devtools.build.lib.actions.extra.EnvironmentVariable;
import com.google.devtools.build.lib.actions.extra.ExtraActionInfo;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.OutputGroupInfo;
import com.google.devtools.build.lib.analysis.RuleContext;
import com.google.devtools.build.lib.analysis.actions.SpawnAction;
import com.google.devtools.build.lib.analysis.configuredtargets.RuleConfiguredTarget;
import com.google.devtools.build.lib.analysis.util.ActionTester;
import com.google.devtools.build.lib.analysis.util.AnalysisMock;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.bugreport.BugReporter;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.LabelSyntaxException;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.collect.nestedset.Depset;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.events.NullEventHandler;
import com.google.devtools.build.lib.exec.BlazeExecutor;
import com.google.devtools.build.lib.exec.ExecutionOptions;
import com.google.devtools.build.lib.exec.ModuleActionContextRegistry;
import com.google.devtools.build.lib.exec.SpawnStrategyRegistry;
import com.google.devtools.build.lib.packages.RuleClass.ConfiguredTargetFactory.RuleErrorException;
import com.google.devtools.build.lib.packages.StructProvider;
import com.google.devtools.build.lib.packages.semantics.BuildLanguageOptions;
import com.google.devtools.build.lib.packages.util.BazelMockAndroidSupport;
import com.google.devtools.build.lib.packages.util.Crosstool.CcToolchainConfig;
import com.google.devtools.build.lib.packages.util.MockCcSupport;
import com.google.devtools.build.lib.packages.util.MockObjcSupport;
import com.google.devtools.build.lib.packages.util.ResourceLoader;
import com.google.devtools.build.lib.rules.cpp.CcCompilationContext.HeaderInfo;
import com.google.devtools.build.lib.rules.cpp.CcToolchainFeatures.ExpansionException;
import com.google.devtools.build.lib.rules.cpp.CcToolchainFeatures.FeatureConfiguration;
import com.google.devtools.build.lib.skyframe.ActionExecutionValue;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import com.google.devtools.build.lib.skyframe.SkyFunctionEnvironmentForTesting;
import com.google.devtools.build.lib.skyframe.serialization.ArrayCodec;
import com.google.devtools.build.lib.skyframe.serialization.AutoRegistry;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueService;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecRegistry;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.SkyframeDependencyException;
import com.google.devtools.build.lib.skyframe.serialization.testutils.RoundTripping;
import com.google.devtools.build.lib.skyframe.serialization.testutils.RoundTripping.MissingResultException;
import com.google.devtools.build.lib.skyframe.serialization.testutils.SerializationDepsUtils;
import com.google.devtools.build.lib.testing.common.FakeOptions;
import com.google.devtools.build.lib.testutil.ManualClock;
import com.google.devtools.build.lib.testutil.MoreAsserts;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.Pair;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.skyframe.Differencer.DiffWithDelta.Delta;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import javax.annotation.Nullable;
import net.starlark.java.eval.Starlark;
import net.starlark.java.eval.StarlarkList;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests that the C++ rules create the proper {@link CppCompileAction} instances. */
@RunWith(TestParameterInjector.class)
public final class CppCompileActionTest extends BuildViewTestCase {


  private static final Depset EMPTY_DEPSET =
      Depset.of(Object.class, NestedSetBuilder.emptySet(Order.STABLE_ORDER));

  private static final CcCompilationContext EMPTY_CC_COMPILATION_CONTEXT =
      createTestCcCompilationContext(
          /* includeDirs= */ ImmutableList.of(),
          /* quoteIncludeDirs= */ ImmutableList.of(),
          /* defines= */ ImmutableList.of(),
          /* declaredIncludeSrcs= */ NestedSetBuilder.emptySet(Order.STABLE_ORDER));

  @Before
  public void createBasePkg() throws IOException {
    scratch.overwriteFile(
        "base/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")

        cc_library(
            name = "system_malloc",
            visibility = ["//visibility:public"],
        )
        """);
  }

  private void writeHelloLibraryFiles() throws IOException {
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
            copts = ["-Dhello"],
            malloc = "//base:system_malloc",
            deps = ["//hello_library"],
        )
        """);
    scratch.file(
        "hello_library/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")

        cc_library(
            name = "hello_library",
            srcs = ["hello_library.cc"],
            hdrs = ["hello_library.h"],
        )
        """);
  }

  @Test
  public void testCodec() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(MockCcSupport.HEADER_MODULES_FEATURES, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    writeHelloLibraryFiles();

    CppCompileAction compileMainBinary = findAction("//main:main", "main.pic.o");
    ensureMemoizedIsInitializedIsSet(compileMainBinary);
    String originalStructure = dumpStructureWithEquivalenceReduction(compileMainBinary);

    // Mutates the inputs to show that serialization resets them.
    ImmutableList<Artifact> originalInputs = compileMainBinary.getInputs().toList();
    compileMainBinary.updateInputs(
        NestedSetBuilder.create(Order.STABLE_ORDER, compileMainBinary.getPrimaryInput()));
    assertThat(compileMainBinary.getInputs().toList()).isNotEqualTo(originalInputs);

    CppCompileAction deserialized = (CppCompileAction) roundTripWithSkyframe(compileMainBinary);

    assertThat(dumpStructureWithEquivalenceReduction(deserialized)).isEqualTo(originalStructure);
  }

  @Test
  public void setAdditionalInputs_propagatesDiscoveredInputs() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));
    useConfiguration("--features=cc_include_scanning", "--cc_include_scanning");

    writeHelloLibraryFiles();

    CppCompileAction compileMainBinary = findAction("//main:main", "main.pic.o");
    ensureMemoizedIsInitializedIsSet(compileMainBinary);

    assertThrows(NullPointerException.class, () -> compileMainBinary.getAdditionalInputs());

    // Simulated discovered inputs on a previous pass
    NestedSet<Artifact> dummyDiscoveredInputs =
        NestedSetBuilder.create(
            Order.STABLE_ORDER, getSourceArtifact("x/simulated_discovered_input.S"));

    // Call the setAdditionalInputs() method on "restart" to propagate
    // discovered inputs back into the action
    compileMainBinary.setAdditionalInputs(dummyDiscoveredInputs);

    // Assert that the simulated discovered inputs are now the action's additional inputs.
    assertThat(compileMainBinary.getAdditionalInputs()).isEqualTo(dummyDiscoveredInputs);
  }

  private Object roundTripWithSkyframe(Object subject)
      throws SerializationException, SkyframeDependencyException, MissingResultException {
    return RoundTripping.roundTripWithSkyframe(
        createObjectCodecs(
            ImmutableClassToInstanceMap.builder()
                .putAll(getCommonSerializationDependencies())
                .putAll(SerializationDepsUtils.SERIALIZATION_DEPS_FOR_TEST)
                .build()),
        FingerprintValueService.createForTesting(),
        // Uses memoized skyframe values for resultProvider
        k -> {
          try {
            return skyframeExecutor.getEvaluator().getExistingValue(k);
          } catch (InterruptedException e) {
            throw new RuntimeException(e);
          }
        },
        subject);
  }

  private ObjectCodecs createObjectCodecs(ImmutableClassToInstanceMap<Object> dependencies) {
    ObjectCodecRegistry registry = AutoRegistry.get();
    ObjectCodecRegistry.Builder registryBuilder = registry.getBuilder();
    for (Object val : dependencies.values()) {
      registryBuilder.addReferenceConstant(val);
    }
    registryBuilder.add(ArrayCodec.forComponentType(Artifact.class));
    return new ObjectCodecs(registryBuilder.build(), dependencies);
  }

  @Test
  public void testModuleMapsAddedToMandatoryInputs() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(MockCcSupport.HEADER_MODULES_FEATURES, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    writeHelloLibraryFiles();

    CppCompileAction compileMainBinary = findAction("//main:main", "main.pic.o");
    NestedSet<Artifact> inputs = compileMainBinary.getMandatoryInputs();
    ArtifactRoot genfileRoot = getTargetConfiguration().getGenfilesDirectory();
    ArtifactOwner helloOwner =
        ConfiguredTargetKey.builder()
            .setLabel(Label.parseCanonical("//hello_library:hello_library"))
            .setConfiguration(getTargetConfiguration())
            .build();
    ArtifactOwner mainOwner =
        ConfiguredTargetKey.builder()
            .setLabel(compileMainBinary.getOwner().getLabel())
            .setConfiguration(getTargetConfiguration())
            .build();

    // Configuration of the true Artifact may diverge slightly (e.g. be trimmed) causing owners to
    // also diverge so just compare paths instead of the whole Artifact.
    ImmutableList<Path> paths =
        inputs.toList().stream().map(Artifact::getPath).collect(toImmutableList());

    assertThat(paths)
        .contains(
            view.getArtifactFactory()
                .getDerivedArtifact(
                    PathFragment.create("hello_library/hello_library.cppmap"),
                    genfileRoot,
                    helloOwner)
                .getPath());
    assertThat(paths)
        .contains(
            view.getArtifactFactory()
                .getDerivedArtifact(PathFragment.create("main/main.cppmap"), genfileRoot, mainOwner)
                .getPath());
  }

  @Test
  public void testModuleMapsNotAddedTransitively() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(MockCcSupport.HEADER_MODULES_FEATURES, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
        load("@rules_cc//cc:cc_library.bzl", "cc_library")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
            deps = [":first"],
        )

        cc_library(
            name = "first",
            hdrs = ["first.h"],
            deps = [":second"],
        )

        cc_library(
            name = "second",
            hdrs = ["second.h"],
        )
        """);

    CppCompileAction compileMainBinary = findAction("//main:main", "main.pic.o");
    NestedSet<Artifact> inputs = compileMainBinary.getMandatoryInputs();
    ArtifactRoot genfileRoot = getTargetConfiguration().getGenfilesDirectory();

    ArtifactOwner firstOwner =
        ConfiguredTargetKey.builder()
            .setLabel(Label.parseCanonical("//main:first"))
            .setConfiguration(getTargetConfiguration())
            .build();
    ArtifactOwner secondOwner =
        ConfiguredTargetKey.builder()
            .setLabel(Label.parseCanonical("//main:second"))
            .setConfiguration(getTargetConfiguration())
            .build();
    ArtifactOwner mainOwner =
        ConfiguredTargetKey.builder()
            .setLabel(Label.parseCanonical("//main:main"))
            .setConfiguration(getTargetConfiguration())
            .build();

    // Configuration of the true Artifact may diverge slightly (e.g. be trimmed) causing owners to
    // also diverge so just compare paths instead of the whole Artifact.
    ImmutableList<Path> paths =
        inputs.toList().stream().map(Artifact::getPath).collect(toImmutableList());

    assertThat(paths)
        .contains(
            view.getArtifactFactory()
                .getDerivedArtifact(
                    PathFragment.create("main/first.cppmap"), genfileRoot, firstOwner)
                .getPath());
    assertThat(paths)
        .doesNotContain(
            view.getArtifactFactory()
                .getDerivedArtifact(
                    PathFragment.create("main/second.cppmap"), genfileRoot, secondOwner)
                .getPath());
    assertThat(paths)
        .contains(
            view.getArtifactFactory()
                .getDerivedArtifact(PathFragment.create("main/main.cppmap"), genfileRoot, mainOwner)
                .getPath());
  }

  @Test
  public void testCcRuntimesAddedToInputs() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(MockCcSupport.HEADER_MODULES_FEATURES, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    MockCcSupport.writeCcRuntimeToolchains(scratch);
    useConfiguration("--extra_toolchains=//runtimes:toolchain");

    writeHelloLibraryFiles();

    CppCompileAction compileLibrary =
        findAction("//hello_library:hello_library", "hello_library.pic.o");
    assertThat(artifactsToStrings(compileLibrary.getCcCompilationContext().getDirectModuleMaps()))
        .contains("/ runtimes/runtime.cppmap");

    CppCompileAction compileMainBinary = findAction("//main:main", "main.pic.o");
    assertThat(
            artifactsToStrings(compileMainBinary.getCcCompilationContext().getDirectModuleMaps()))
        .contains("/ runtimes/runtime.cppmap");
  }

  @Test
  public void testCcRuntimeCoptsAddedToCopts() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(MockCcSupport.HEADER_MODULES_FEATURES, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    MockCcSupport.writeCcRuntimeToolchains(scratch);
    useConfiguration("--extra_toolchains=//runtimes:toolchain");

    writeHelloLibraryFiles();

    CppCompileAction compileLibrary =
        findAction("//hello_library:hello_library", "hello_library.pic.o");
    List<String> libraryCopts = compileLibrary.getCompilerOptions();
    assertThat(libraryCopts).contains("-Iruntimes");

    CppCompileAction compileMainBinary = findAction("//main:main", "main.pic.o");
    List<String> binaryCopts = compileMainBinary.getCompilerOptions();
    assertThat(binaryCopts).contains("-Iruntimes");
    assertThat(binaryCopts).contains("-Dhello");
    assertThat(binaryCopts.indexOf("-Dhello")).isEqualTo(binaryCopts.indexOf("-Iruntimes") + 1);
  }

  @Test
  public void testCrosstoolAddedToMandatoryInputs() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));
    writeHelloLibraryFiles();

    CppCompileAction compileMainBinary = findAction("//main:main", "main.pic.o");
    NestedSet<Artifact> inputs = compileMainBinary.getMandatoryInputs();
    assertThat(artifactsToStrings(inputs.toList()))
        .contains(
            AnalysisMock.get().isThisBazel()
                ? "src external/bazel_tools/tools/cpp/crosstool.cppmap"
                : "src "
                    + AnalysisMock.get().ccSupport().getMockCrosstoolPath()
                    + "/crosstool.cppmap");
  }

  @Test
  public void testPrimaryInputOutputArtifacts() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();
    writeHelloLibraryFiles();

    CppCompileAction compileMainBinary = findAction("//main:main", "main.pic.o");
    assertThat(compileMainBinary.getPrimaryInput()).isNotNull();
    assertThat(compileMainBinary.getPrimaryOutput()).isNotNull();
    assertThat(compileMainBinary.getPrimaryInput().prettyPrint()).contains("main.cc");
    assertThat(compileMainBinary.getPrimaryOutput().prettyPrint()).contains("main.pic.o");
  }

  @Test
  public void testExtraActionInfo() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();
    writeHelloLibraryFiles();

    CppCompileAction compileMainBinary = findAction("//main:main", "main.pic.o");

    ExtraActionInfo.Builder builder = compileMainBinary.getExtraActionInfo(actionKeyContext);
    ExtraActionInfo info = builder.build();
    assertThat(info.getMnemonic()).isEqualTo("CppCompile");

    CppCompileInfo cppCompileInfo = info.getExtension(CppCompileInfo.cppCompileInfo);

    assertThat(cppCompileInfo.getTool())
        .isEqualTo(compileMainBinary.compileCommandLine.getToolPath());

    assertThat(cppCompileInfo.getCompilerOptionList())
        .containsExactlyElementsIn(compileMainBinary.getCompilerOptions());

    assertThat(cppCompileInfo.getVariableList())
        .contains(
            AnalysisMock.get().isThisBazel()
                ? EnvironmentVariable.newBuilder().setName("LC_CTYPE").setValue("C.UTF-8").build()
                : EnvironmentVariable.newBuilder().setName("LANG").setValue("en_US").build());

    assertThat(cppCompileInfo.getSourceFile())
        .isEqualTo(compileMainBinary.getSourceFile().getExecPathString());
    assertThat(cppCompileInfo.getSourcesAndHeadersList())
        .containsExactly("main/main.cc", "hello_library/hello_library.h")
        .inOrder();
    assertThat(cppCompileInfo.getOutputFile())
        .isEqualTo(compileMainBinary.getPrimaryOutput().getExecPathString());
  }

  private void validateThatToolNameInCppCompileInfoIsCorrectForFeatureConfiguration(
      CppCompileAction action, String expectedTool)
      throws CommandLineExpansionException, InterruptedException {
    ExtraActionInfo.Builder builder = action.getExtraActionInfo(actionKeyContext);
    ExtraActionInfo info = builder.build();
    assertThat(info.getMnemonic()).isEqualTo("CppCompile");
    CppCompileInfo cppCompileInfo = info.getExtension(CppCompileInfo.cppCompileInfo);
    assertThat(cppCompileInfo.getTool()).endsWith("/" + expectedTool);
  }

  @Test
  public void testExtraActionInfoConfiguredToolName() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.NO_LEGACY_FEATURES, "change_tool")
                .withActionConfigs(
                    CppActionNames.CPP_LINK_STATIC_LIBRARY,
                    CppActionNames.CPP_LINK_EXECUTABLE,
                    CppActionNames.STRIP));

    writeHelloLibraryFiles();

    useConfiguration("--features=-supports_pic");
    validateThatToolNameInCppCompileInfoIsCorrectForFeatureConfiguration(
        findAction("//main:main", "main.o"), "DEFAULT_TOOL");

    useConfiguration("--features=-supports_pic", "--features=change_tool");
    validateThatToolNameInCppCompileInfoIsCorrectForFeatureConfiguration(
        findAction("//main:main", "main.o"), "SPECIAL_TOOL");
  }

  @Test
  public void testConcurrentInputsDiscoveredCheck() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();
    writeHelloLibraryFiles();
    final CppCompileAction compileMainBinary = findAction("//main:main", "main.pic.o");
    compileMainBinary.updateInputs(compileMainBinary.getInputs());
    assertThat(compileMainBinary.inputsKnown()).isTrue();

    Artifact dotdFile = ActionsTestUtil.getOutput(compileMainBinary, "main.pic.d");
    scratch.file(
        dotdFile.getPath().toString(),
        "main.pic.o" + ": \\",
        "  main/main.cc \\",
        "  hello_library/hello_library.h");
    final ArtifactFactory artifactFactory = view.getArtifactFactory();
    final AtomicBoolean actionInputsDiscovered = new AtomicBoolean(false);
    // This latch is used to make sure the inputsDiscoveredCheck thread can start before the main
    // thread finishes. It doesn't guarantee that compileMainBinary.inputsDiscovered() is actually
    // called concurrently, but it greatly increases the probability (no flaky passes in 100 runs
    // before the fix).
    final CountDownLatch inputsDiscoveredCheckThreadStarted = new CountDownLatch(1);
    final Thread inputsDiscoveredCheck =
        new Thread(
            () -> {
              inputsDiscoveredCheckThreadStarted.countDown();
              actionInputsDiscovered.set(compileMainBinary.inputsKnown());
            });
    // This artifact resolver allows us to observe when the action is actually updating its inputs
    // and start a concurrent thread accessing the action in response.
    ArtifactResolver threadSpawningResolver =
        new ArtifactResolver() {
          private final AtomicBoolean threadStarted = new AtomicBoolean(false);

          private void maybeStartThreadAndWait() {
            if (!threadStarted.getAndSet(true)) {
              inputsDiscoveredCheck.start();
            }
            try {
              inputsDiscoveredCheckThreadStarted.await(
                  TestUtils.WAIT_TIMEOUT_MILLISECONDS, MILLISECONDS);
            } catch (InterruptedException e) {
              throw new IllegalStateException(e);
            }
          }

          @Override
          public SourceArtifact getSourceArtifact(
              PathFragment execPath, Root root, ArtifactOwner owner) {
            maybeStartThreadAndWait();
            return artifactFactory.getSourceArtifact(execPath, root, owner);
          }

          @Override
          public SourceArtifact getSourceArtifact(PathFragment execPath, Root root) {
            maybeStartThreadAndWait();
            return artifactFactory.getSourceArtifact(execPath, root);
          }

          @Override
          public SourceArtifact resolveSourceArtifact(
              PathFragment execPath, RepositoryName repositoryName) {
            maybeStartThreadAndWait();
            return artifactFactory.resolveSourceArtifact(execPath, RepositoryName.MAIN);
          }

          @Nullable
          @Override
          public Map<PathFragment, SourceArtifact> resolveSourceArtifacts(
              Iterable<PathFragment> execPaths, PackageRootResolver resolver)
              throws PackageRootResolver.PackageRootException, InterruptedException {
            maybeStartThreadAndWait();
            return artifactFactory.resolveSourceArtifacts(execPaths, resolver);
          }

          @Override
          public Path getPathFromSourceExecPath(Path execRoot, PathFragment execPath) {
            return artifactFactory.getPathFromSourceExecPath(execRoot, execPath);
          }

          @Override
          public boolean isDerivedArtifact(PathFragment execPath) {
            return false;
          }

          @Override
          public ImmutableList<SourceArtifact> resolveSourceArtifactsAsciiCaseInsensitively(
              PathFragment execPath, RepositoryName repositoryName) {
            throw new UnsupportedOperationException();
          }
        };
    NestedSet<Artifact> discoveredInputs =
        compileMainBinary.discoverInputsFromDotdFiles(
            new ActionExecutionContextBuilder().build(),
            getExecRoot(),
            threadSpawningResolver,
            null,
            PathMapper.NOOP);
    compileMainBinary.updateActionInputs(discoveredInputs);
    assertWithMessage("inputsDiscovered-checking thread wasn't started")
        .that(inputsDiscoveredCheckThreadStarted.getCount())
        .isEqualTo(0L);
    inputsDiscoveredCheck.join(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
    assertWithMessage("inputsDiscovered-checking thread didn't die in time")
        .that(inputsDiscoveredCheck.isAlive())
        .isFalse();
    assertWithMessage("inputs were undiscovered after being discovered")
        .that(actionInputsDiscovered.get())
        .isTrue();
  }

  @Test
  public void testPerFileCOpts() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));
    useConfiguration(
        "--per_file_copt=//.*\\.cc,-//main:main\\.cc@-foo,-bar",
        "--per_file_copt=//.*\\.cc,-//hello_library:hello_library\\.cc@-baz");

    writeHelloLibraryFiles();

    CppCompileAction compileMainBinary = findAction("//main:main", "main.pic.o");
    assertThat(getUserCompileFlags(compileMainBinary)).doesNotContain("-foo");
    assertThat(getUserCompileFlags(compileMainBinary)).doesNotContain("-bar");
    assertThat(getUserCompileFlags(compileMainBinary)).contains("-baz");

    Artifact helloLibrary =
        getFilesToBuild(getConfiguredTarget("//hello_library:hello_library")).getSingleton();
    CppCompileAction compileHelloLibrary =
        (CppCompileAction)
            getGeneratingAction(
                ActionsTestUtil.getInput(getGeneratingAction(helloLibrary), "hello_library.pic.o"));
    assertThat(getUserCompileFlags(compileHelloLibrary)).contains("-foo");
    assertThat(getUserCompileFlags(compileHelloLibrary)).contains("-bar");
    assertThat(getUserCompileFlags(compileHelloLibrary)).doesNotContain("-baz");
  }

  private static ImmutableList<String> getUserCompileFlags(CppCompileAction compileMainBinary)
      throws ExpansionException {
    return CcToolchainVariables.toStringList(
        compileMainBinary.getCompileCommandLine().getVariables(),
        CompileBuildVariables.USER_COMPILE_FLAGS.getVariableName(),
        PathMapper.NOOP);
  }

  private CppCompileAction createGeneratedFileCppCompileAction() throws Exception {
    scratchRule(
        "foo",
        "foo",
        "genrule(name = 'foo',",
        "        outs = ['foo.cc'],",
        "        cmd = 'touch $@')");
    ConfiguredTarget target =
        scratchConfiguredTarget(
            "bar",
            "bar",
            "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
            "cc_library(name = 'bar',",
            "        srcs = ['//foo'])");

    Set<Artifact> artifacts = actionsTestUtil().artifactClosureOf(getFilesToBuild(target));
    Artifact objectFile = ActionsTestUtil.getFirstArtifactEndingWith(artifacts, ".o");
    return (CppCompileAction) getGeneratingAction(objectFile);
  }

  @Test
  public void testPerFileCOpts_generatedFiles() throws Exception {
    useConfiguration("--per_file_copt=//foo:foo@-baz");
    assertThat(createGeneratedFileCppCompileAction().getArguments()).contains("-baz");
  }

  @Test
  public void testPerFileCOpts_generatedFiles_badExtension() throws Exception {
    useConfiguration("--per_file_copt=//foo:.*\\.cc@-baz");
    assertThat(createGeneratedFileCppCompileAction().getArguments()).doesNotContain("-baz");
  }

  @Test
  public void testFdoInstrumentGccOptions() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));
    useConfiguration("--fdo_instrument=profiles");

    writeHelloLibraryFiles();

    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isTrue();

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, "main.pic.o");
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);

    MoreAsserts.assertContainsSublist(compile.getCompilerOptions(), "-fprofile-generate=profiles");
    MoreAsserts.assertContainsSublist(compile.getCompilerOptions(), "-fno-data-sections");
  }

  @Test
  public void testFdoInstrumentLLVMOptions() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));
    useConfiguration("--fdo_instrument=profile.profraw");

    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);

    ConfiguredTarget bin = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(bin)).isTrue();

    List<String> compileOptions = getCompileOptions("//main", "_objs/main/main.pic.o");

    assertThat(compileOptions).contains("-fprofile-generate=profile.profraw");
    assertThat(compileOptions).contains("-fno-data-sections");
  }

  @Test
  public void testFdoInstrumentLLVMOptionsForDotPath() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));
    useConfiguration("--fdo_instrument=.");

    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);

    List<String> compileOptions = getCompileOptions("//main", "_objs/main/main.pic.o");

    assertThat(compileOptions).contains("-fprofile-generate=.");
  }

  @Test
  public void testFdoOptimizeLLVMOptions() throws Exception {
    useConfiguration("--fdo_optimize=/profiles.profdata", "--compilation_mode=opt");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);

    ConfiguredTarget bin = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(bin)).isFalse();

    List<String> compileOptions = getCompileOptions("//main", "_objs/main/main.o");
    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch(
            "-fprofile-use=" + TestConstants.PRODUCT_NAME + "-out/.*/fdo/.*/profiles.profdata");
  }

  @Test
  public void testPropellerOptimizeCmdLineOptions() throws Exception {
    useConfiguration(
        "--compilation_mode=opt", "--propeller_optimize_absolute_cc_profile=/tmp/cc_profile.txt");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    List<String> compileOptions = getCompileOptions("//main", "_objs/main/main.o");
    String expectedCompilerFlag = "-fbasic-block-sections=list=.*/cc_profile.txt";
    assertThat(Joiner.on(" ").join(compileOptions)).containsMatch(expectedCompilerFlag);
    String expectedBuildTypeFlag = "-DBUILD_PROPELLER_ENABLED=1";
    assertThat(Joiner.on(" ").join(compileOptions)).containsMatch(expectedBuildTypeFlag);
  }

  @Test
  public void testPropellerOptimizeOptionsFromLabel() throws Exception {
    useConfiguration(
        "--compilation_mode=opt", "--propeller_optimize=//fdo:test_propeller_optimize");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);

    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:propeller_optimize.bzl", "propeller_optimize")

        propeller_optimize(
            name = "test_propeller_optimize",
            cc_profile = ":cc_profile.txt",
            ld_profile = ":ld_profile.txt",
        )
        """);

    List<String> compileOptions = getCompileOptions("//main", "_objs/main/main.o");
    String expectedCompilerFlag = "-fbasic-block-sections=list=.*/cc_profile.txt";
    assertThat(Joiner.on(" ").join(compileOptions)).containsMatch(expectedCompilerFlag);
    String expectedBuildTypeFlag = "-DBUILD_PROPELLER_ENABLED=1";
    assertThat(Joiner.on(" ").join(compileOptions)).containsMatch(expectedBuildTypeFlag);
  }

  @CanIgnoreReturnValue
  private List<String> testLLVMCachePrefetchOption(String extraConfig) throws Exception {
    useConfiguration(
        "--compilation_mode=opt", "--fdo_prefetch_hints=//fdo:test_profile", extraConfig);

    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_prefetch_hints.bzl", "fdo_prefetch_hints")

        fdo_prefetch_hints(name='test_profile', profile=':prefetch.afdo')
        """);

    List<String> compileOptions = getCompileOptions("//main", "_objs/main/main.o");
    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch("-mllvm -prefetch-hints-file=.*/prefetch.afdo");
    return compileOptions;
  }

  @Test
  public void testFdoCachePrefetchLLVMOptionsFromLabel() throws Exception {
    testLLVMCachePrefetchOption("");
  }

  @Test
  public void testFdoCachePrefetchAndProfDataLLVMOptionsFromLabel() throws Exception {
    List<String> compileOptions = testLLVMCachePrefetchOption("--fdo_optimize=/profiles.profdata");
    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch(
            "-fprofile-use=" + TestConstants.PRODUCT_NAME + "-out/.*/fdo/.*/profiles.profdata");
  }

  private void writeMemProfRule(String extension) throws IOException {
    scratch.file(
        "fdo/BUILD",
        "load('@rules_cc//cc/toolchains:memprof_profile.bzl',"
            + " 'memprof_profile')",
        "memprof_profile(name='test_profile', profile=':test." + extension + "')");
  }

  private void assertBinaryBuiltWithMemProfProfile(boolean usesMemProf) throws Exception {
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    var assertCompilerOptions = assertThat(Joiner.on(" ").join(compileOptions));
    String memprofProfileOption = "-memory-profile-file=.*/memprof.profdata";
    if (usesMemProf) {
      assertCompilerOptions.containsMatch(memprofProfileOption);
    } else {
      assertCompilerOptions.doesNotContainMatch(memprofProfileOption);
    }
  }

  @Test
  public void testMemProfProfileZipOptionsFromFdoOptimize() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.FDO_OPTIMIZE, CppRuleClasses.MEMPROF_OPTIMIZE));
    // Use the fdo_optimize flag which points to a fdo_profile rule.
    useConfiguration(
        "--compilation_mode=opt",
        "--fdo_optimize=//fdo:test_profile",
        "--features=memprof_optimize");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    // Also specify a fake profile in addition to the memprof_profile attribute since we only
    // intend to use this rule when other profiles are present.
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name="test_profile", profile=":test.zip", memprof_profile=":pgho.zip")
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch("-memory-profile-file=.*/memprof.profdata");
  }

  @Test
  public void testMemProfProfileZipOptionsFromXBinaryFDO() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.XBINARYFDO, CppRuleClasses.MEMPROF_OPTIMIZE));
    // Use the xbinary_fdo flag which points to a fdo_profile rule.
    useConfiguration(
        "--compilation_mode=opt", "--xbinary_fdo=//fdo:out.xfdo", "--features=memprof_optimize");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    // Also specify a fake profile in addition to the memprof_profile attribute since we only
    // intend to use this rule when other profiles are present.
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name="out.xfdo", profile="profiles.xfdo", memprof_profile=":pgho.zip")
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch("-memory-profile-file=.*/memprof.profdata");
  }

  @Test
  public void testMemProfProfileZipOptionsFromFdoProfile() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.FDO_OPTIMIZE, CppRuleClasses.MEMPROF_OPTIMIZE));
    useConfiguration(
        "--compilation_mode=opt",
        "--fdo_profile=//fdo:test_profile",
        "--features=memprof_optimize");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    // Also specify a fake profile in addition to the memprof_profile attribute since we only
    // intend to use this rule when other profiles are present.
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name="test_profile", profile=":test.zip", memprof_profile=":pgho.zip")
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch("-memory-profile-file=.*/memprof.profdata");
  }

  @Test
  public void testMemProfProfileOptionsFromFdoProfile() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.FDO_OPTIMIZE, CppRuleClasses.MEMPROF_OPTIMIZE));
    useConfiguration(
        "--compilation_mode=opt",
        "--fdo_profile=//fdo:test_profile",
        "--features=memprof_optimize");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    // Also specify a fake profile in addition to the memprof_profile attribute since we only
    // intend to use this rule when other profiles are present.
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name="test_profile", profile=":test.zip", memprof_profile=":pgho.profdata")
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch("-memory-profile-file=.*/memprof.profdata");
  }

  @Test
  public void testNoMemProfProfileFromFdoProfileWithoutFeature() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.FDO_OPTIMIZE, CppRuleClasses.MEMPROF_OPTIMIZE));
    useConfiguration("--compilation_mode=opt", "--fdo_profile=//fdo:test_profile");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name='test_profile', profile=':test.zip')
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions)).doesNotContainMatch("-memory-profile-file=.*");
  }

  @Test
  public void testNoMemProfProfileFromFdoOptimizeWithoutFeature() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.FDO_OPTIMIZE, CppRuleClasses.MEMPROF_OPTIMIZE));
    useConfiguration("--compilation_mode=opt", "--fdo_optimize=//fdo:test_profile");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name='test_profile', profile=':test.zip')
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions)).doesNotContainMatch("-memory-profile-file=.*");
  }

  @Test
  public void testNoMemProfProfileFromLabelWithoutFeature() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.MEMPROF_OPTIMIZE));
    useConfiguration("--compilation_mode=opt", "--memprof_profile=//fdo:test_profile");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:memprof_profile.bzl", "memprof_profile")

        memprof_profile(name='test_profile', profile=':test.zip')
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions)).doesNotContainMatch("-memory-profile-file=.*");
  }

  @Test
  public void testMemProfProfileOptionsFromLabel() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.MEMPROF_OPTIMIZE));
    useConfiguration(
        "--compilation_mode=opt",
        "--features=memprof_optimize",
        "--memprof_profile=//fdo:test_profile");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:memprof_profile.bzl", "memprof_profile")

        memprof_profile(name='test_profile', profile=':test.profdata')
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch("-memory-profile-file=.*/memprof.profdata");
  }

  @Test
  public void testMemProfProfilerAndProfDataLLVMOptionsFromLabel() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.FDO_OPTIMIZE, CppRuleClasses.MEMPROF_OPTIMIZE));
    useConfiguration(
        "--compilation_mode=opt",
        "--features=memprof_optimize",
        "--memprof_profile=//fdo:test_profile",
        "--fdo_optimize=/profiles.profdata");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:memprof_profile.bzl", "memprof_profile")

        memprof_profile(name='test_profile', profile=':test.profdata')
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch(
            "-fprofile-use=" + TestConstants.PRODUCT_NAME + "-out/.*/fdo/.*/profiles.profdata");
    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch("-memory-profile-file=.*/memprof.profdata");
  }

  @Test
  public void testMemProfProfileOptionsFromZipPath() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.MEMPROF_OPTIMIZE));
    useConfiguration(
        "--compilation_mode=opt",
        "--features=memprof_optimize",
        "--memprof_profile=//fdo:test_profile");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    scratch.file(
        "fdo/BUILD",
        "load('@rules_cc//cc/toolchains:memprof_profile.bzl',"
            + " 'memprof_profile')",
        "memprof_profile(name='test_profile', profile=':test.zip')");

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch(
            "-memory-profile-file="
                + TestConstants.PRODUCT_NAME
                + "-out/.*/memprof/.*/memprof.profdata");
  }

  @Test
  public void testMemProfProfileOptionsFromZipLabel() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.MEMPROF_OPTIMIZE));
    useConfiguration(
        "--compilation_mode=opt",
        "--features=memprof_optimize",
        "--memprof_profile=//fdo:test_profile");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:memprof_profile.bzl", "memprof_profile")

        memprof_profile(name='test_profile', profile=':test.zip')
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch("-memory-profile-file=.*/memprof.profdata");
  }

  @Test
  public void testMemProfImplicitForFDO() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.FDO_OPTIMIZE,
                    CppRuleClasses.MEMPROF_OPTIMIZE,
                    CppRuleClasses.ENABLE_FDO_MEMPROF_OPTIMIZE,
                    CppRuleClasses.FDO_IMPLICIT_MEMPROF_OPTIMIZE));

    useConfiguration(
        "--compilation_mode=opt",
        "--fdo_optimize=/profiles.zip",
        "--memprof_profile=//fdo:test_profile",
        "--features=fdo_implicit_memprof_optimize");
    writeMemProfRule("zip");
    assertBinaryBuiltWithMemProfProfile(true);
  }

  @Test
  public void testMemProfNoImplicitForFDOWithoutFeature() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.FDO_OPTIMIZE,
                    CppRuleClasses.MEMPROF_OPTIMIZE,
                    CppRuleClasses.ENABLE_FDO_MEMPROF_OPTIMIZE,
                    CppRuleClasses.FDO_IMPLICIT_MEMPROF_OPTIMIZE));

    useConfiguration(
        "--compilation_mode=opt",
        "--fdo_optimize=/profiles.zip",
        "--memprof_profile=//fdo:test_profile");
    writeMemProfRule("zip");
    assertBinaryBuiltWithMemProfProfile(false);
  }

  @Test
  public void testMemProfNoImplicitForFDOIfDisabled() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.FDO_OPTIMIZE,
                    CppRuleClasses.MEMPROF_OPTIMIZE,
                    CppRuleClasses.ENABLE_FDO_MEMPROF_OPTIMIZE,
                    CppRuleClasses.FDO_IMPLICIT_MEMPROF_OPTIMIZE));

    useConfiguration(
        "--compilation_mode=opt",
        "--fdo_optimize=/profiles.zip",
        "--memprof_profile=//fdo:test_profile",
        "--features=fdo_implicit_memprof_optimize",
        "--features=-memprof_optimize");
    writeMemProfRule("zip");
    assertBinaryBuiltWithMemProfProfile(false);
  }

  @Test
  public void testMemProfImplicitForAutoFDO() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.AUTOFDO,
                    CppRuleClasses.MEMPROF_OPTIMIZE,
                    CppRuleClasses.ENABLE_AUTOFDO_MEMPROF_OPTIMIZE,
                    CppRuleClasses.AUTOFDO_IMPLICIT_MEMPROF_OPTIMIZE));

    useConfiguration(
        "--compilation_mode=opt",
        "--fdo_optimize=//fdo:test_profile",
        "--features=autofdo_implicit_memprof_optimize");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name="test_profile", memprof_profile=":pgho.zip", profile=":test.afdo")
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch("-memory-profile-file=.*/memprof.profdata");
  }

  @Test
  public void testMemProfNoImplicitForAutoFDOWithoutFeature() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.AUTOFDO,
                    CppRuleClasses.MEMPROF_OPTIMIZE,
                    CppRuleClasses.ENABLE_AUTOFDO_MEMPROF_OPTIMIZE,
                    CppRuleClasses.AUTOFDO_IMPLICIT_MEMPROF_OPTIMIZE));

    useConfiguration("--compilation_mode=opt", "--fdo_optimize=//fdo:test_profile");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name="test_profile", memprof_profile=":pgho.zip", profile=":test.afdo")
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions))
        .doesNotContainMatch("-memory-profile-file=.*/memprof.profdata");
  }

  @Test
  public void testMemProfNoImplicitForAutoFDOIfDisabled() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.AUTOFDO,
                    CppRuleClasses.MEMPROF_OPTIMIZE,
                    CppRuleClasses.ENABLE_AUTOFDO_MEMPROF_OPTIMIZE,
                    CppRuleClasses.AUTOFDO_IMPLICIT_MEMPROF_OPTIMIZE));

    useConfiguration(
        "--compilation_mode=opt",
        "--fdo_optimize=//fdo:test_profile",
        "--features=autofdo_implicit_memprof_optimize",
        "--features=-memprof_optimize");
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name="test_profile", memprof_profile=":pgho.zip", profile=":test.afdo")
        """);

    ImmutableList<String> compileOptions =
        ImmutableList.copyOf(getCompileOptions("//main", "_objs/main/main.o"));

    assertThat(Joiner.on(" ").join(compileOptions))
        .doesNotContainMatch("-memory-profile-file=.*/memprof.profdata");
  }

  @Test
  public void testFdoInstrumentFeatureDisabledOptions() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.FDO_INSTRUMENT, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    useConfiguration("--fdo_instrument=profiles");

    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
            features = ["-fdo_instrument"],
        )
        """);

    assertThat(getCompileOptions("//main", "_objs/main/main.pic.o"))
        .doesNotContain("fdo_instrument_option");
  }

  @Test
  public void testFdoOptimizeFeatureDisabledOptions() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.FDO_OPTIMIZE, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    useConfiguration("--fdo_optimize=/profiles.zip", "--compilation_mode=opt");

    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
            features = ["-fdo_optimize"],
        )
        """);

    assertThat(getCompileOptions("//main", "_objs/main/main.pic.o"))
        .doesNotContain("-fprofile-correction");
  }

  @Test
  public void testAutoFdoOptimizeGccOptions() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(mockToolsConfig, CcToolchainConfig.builder().withCompiler("gcc"));
    useConfiguration("--fdo_optimize=/profiles.afdo", "--compilation_mode=opt");
    writeHelloLibraryFiles();
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isFalse();

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, "main.o");
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);

    assertThat(Joiner.on(" ").join(compile.getCompilerOptions()))
        .containsMatch("-fauto-profile=[^ ]*/profiles.afdo -fprofile-correction");
  }

  @Test
  public void testFdoProfileAutoFdo() throws Exception {
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name='test_profile', profile='profiles.afdo')
        """);
    useConfiguration("--fdo_profile=//fdo:test_profile", "--compilation_mode=opt");
    writeHelloLibraryFiles();
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    CppCompileAction compile =
        (CppCompileAction)
            actionsTestUtil()
                .getActionForArtifactEndingWith(
                    actionsTestUtil().artifactClosureOf(executable), "main.o");

    assertThat(Joiner.on(" ").join(compile.getCompilerOptions()))
        .containsMatch("-fauto-profile=[^ ]*/profiles.afdo");
  }

  @Test
  public void testXBinaryFdoOptimizeOptions() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.XBINARYFDO));
    useConfiguration();

    writeHelloLibraryFiles();
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name='out.xfdo', profile='profiles.xfdo')
        """);
    useConfiguration("--xbinary_fdo=//fdo:out.xfdo", "--compilation_mode=opt");
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isFalse();

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, "main.o");
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);

    assertThat(Joiner.on(" ").join(compile.getCompilerOptions()))
        .containsMatch("-fauto-profile=[^ ]*/profiles.xfdo -fprofile-correction");
  }

  @Test
  public void testFdoOptionsPriorityAfdoWinsWhenLast() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.XBINARYFDO));
    useConfiguration();

    writeHelloLibraryFiles();
    scratch.file(
        "fdo/BUILD",
        "load('@rules_cc//cc/toolchains:fdo_profile.bzl', 'fdo_profile')",
        "fdo_profile(name='out.xfdo', profile='profiles.xfdo')");
    useConfiguration(
        "--xbinary_fdo=//fdo:out.xfdo", "--compilation_mode=opt", "--fdo_optimize=/profiles.afdo");
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isFalse();

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, "main.o");
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);

    assertThat(Joiner.on(" ").join(compile.getCompilerOptions()))
        .containsMatch("-fauto-profile=[^ ]*/profiles.afdo");
  }

  @Test
  public void testFdoOptionsPriorityAfdoWinsWhenFirst() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.XBINARYFDO));
    useConfiguration();

    writeHelloLibraryFiles();
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name='out.xfdo', profile='profiles.xfdo')
        """);
    useConfiguration(
        "--fdo_optimize=/profiles.afdo", "--compilation_mode=opt", "--xbinary_fdo=//fdo:out.xfdo");
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isFalse();

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, "main.o");
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);

    assertThat(Joiner.on(" ").join(compile.getCompilerOptions()))
        .containsMatch("-fauto-profile=[^ ]*/profiles.afdo");
  }

  @Test
  public void testOverrideXBinaryFdo() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.XBINARYFDO));
    useConfiguration();

    writeHelloLibraryFiles();
    scratch.file(
        "fdo/BUILD",
        "load('@rules_cc//cc/toolchains:fdo_profile.bzl', 'fdo_profile')",
        "fdo_profile(name='out.xfdo', profile='profiles.xfdo')");
    useConfiguration("--xbinary_fdo=//fdo:out.xfdo", "--compilation_mode=opt", "--xbinary_fdo=");
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isFalse();

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, "main.o");
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);

    assertThat(Joiner.on(" ").join(compile.getCompilerOptions())).doesNotContain("-fauto-profile=");
  }

  @Test
  public void testWontOverrideXBinaryFdo() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.XBINARYFDO));
    useConfiguration();

    writeHelloLibraryFiles();
    scratch.file(
        "fdo/BUILD",
        "load('@rules_cc//cc/toolchains:fdo_profile.bzl', 'fdo_profile')",
        "fdo_profile(name='out.xfdo', profile='profiles.xfdo')");
    useConfiguration("--xbinary_fdo=", "--compilation_mode=opt", "--xbinary_fdo=//fdo:out.xfdo");
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isFalse();

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, "main.o");
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);

    assertThat(Joiner.on(" ").join(compile.getCompilerOptions()))
        .containsMatch("-fauto-profile=[^ ]*/profiles.xfdo -fprofile-correction");
  }

  @Test
  public void testOverrideXBinaryFdoWontAffectAutoFdo() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.XBINARYFDO));
    useConfiguration();

    writeHelloLibraryFiles();
    useConfiguration("--fdo_optimize=/profiles.afdo", "--compilation_mode=opt", "--xbinary_fdo=");
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isFalse();

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, "main.o");
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);

    assertThat(Joiner.on(" ").join(compile.getCompilerOptions()))
        .containsMatch("-fauto-profile=[^ ]*/profiles.afdo");
  }

  @Test
  public void testFdoInstrumentOverrideXBinaryFdo() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.XBINARYFDO));
    useConfiguration();

    writeHelloLibraryFiles();
    scratch.file("fdo/BUILD", "fdo_profile(name='out.xfdo', profile='profiles.xfdo')");
    useConfiguration(
        "--fdo_instrument=profiles", "--compilation_mode=opt", "--xbinary_fdo=//fdo:out.xfdo");
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isFalse();

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, "main.o");
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);

    assertThat(Joiner.on(" ").join(compile.getCompilerOptions()))
        .containsMatch("-fprofile-generate=");
    assertThat(Joiner.on(" ").join(compile.getCompilerOptions()))
        .doesNotContainMatch("-fauto-profile=[^ ]*/profiles.xfdo -fprofile-correction");
  }

  @Test
  public void testFdoProfileOverrideXBinaryFdo() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.XBINARYFDO));
    useConfiguration();

    writeHelloLibraryFiles();
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(
            name = "out.afdo",
            profile = "profiles.afdo",
        )

        fdo_profile(
            name = "out.xfdo",
            profile = "profiles.xfdo",
        )
        """);
    useConfiguration(
        "--fdo_profile=//fdo:out.afdo", "--compilation_mode=opt", "--xbinary_fdo=//fdo:out.xfdo");
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isFalse();

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, "main.o");
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);

    assertThat(Joiner.on(" ").join(compile.getCompilerOptions()))
        .containsMatch("-fauto-profile=[^ ]*/profiles.afdo");
  }

  @Test
  public void testCoverageOverrideXBinaryFdo() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.XBINARYFDO));
    useConfiguration();

    writeHelloLibraryFiles();
    scratch.file(
        "fdo/BUILD",
        "load('@rules_cc//cc/toolchains:fdo_profile.bzl', 'fdo_profile')",
        "fdo_profile(name='out.xfdo', profile='profiles.xfdo')");
    useConfiguration(
        "--compilation_mode=opt", "--xbinary_fdo=//fdo:out.xfdo", "--collect_code_coverage");
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isFalse();

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, "main.o");
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);

    assertThat(Joiner.on(" ").join(compile.getCompilerOptions()))
        .doesNotContainMatch("-fauto-profile=");
  }

  @Test
  public void testFastBuildOverrideXBinaryFdo() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.XBINARYFDO, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    writeHelloLibraryFiles();
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name='out.xfdo', profile='profiles.xfdo')
        """);
    useConfiguration("--compilation_mode=fastbuild", "--xbinary_fdo=//fdo:out.xfdo");
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isTrue();

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, "main.pic.o");
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);

    assertThat(Joiner.on(" ").join(compile.getCompilerOptions()))
        .doesNotContainMatch("-fauto-profile=");
  }

  @Test
  public void testFdoProfile() throws Exception {
    scratch.file(
        "main/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "main",
            srcs = ["main.cc"],
        )
        """);
    scratch.file(
        "fdo/BUILD",
        """
        load("@rules_cc//cc/toolchains:fdo_profile.bzl", "fdo_profile")

        fdo_profile(name='test_profile', profile=':profiles.profdata')
        """);
    useConfiguration("--fdo_profile=//fdo:test_profile", "--compilation_mode=opt");
    getConfiguredTarget("//main:main");
    List<String> compileOptions = getCompileOptions("//main", "_objs/main/main.o");
    assertThat(Joiner.on(" ").join(compileOptions))
        .containsMatch(
            "-fprofile-use=" + TestConstants.PRODUCT_NAME + "-out/.*/fdo/.*/profiles.profdata");
  }

  // Regression test for bug 1115621.
  @Test
  public void testTempsHaveDotdFiles() throws Exception {
    writeHelloLibraryFiles();
    ConfiguredTarget ccLib = getConfiguredTarget("//hello_library");
    for (Artifact temp :
        OutputGroupInfo.get(ccLib).getOutputGroup(OutputGroupInfo.TEMP_FILES).toList()) {
      CppCompileAction cppAction = (CppCompileAction) getGeneratingAction(temp);
      assertThat(cppAction.getDotdFile()).isNotNull();
    }
  }

  @Test
  public void testHeaderDiscoveryForCc() throws Exception {
    writeHelloLibraryFiles();
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    boolean usePic = usePicForBinaries(mainBinary);
    String maybePicObjectName = usePic ? "main.pic.o" : "main.o";
    String maybePicDotdName = usePic ? "main.pic.d" : "main.d";

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, maybePicObjectName);
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);
    Artifact sourceFile = ActionsTestUtil.getInput(compile, "main.cc");

    Artifact header =
        mainBinary
            .get(CcInfo.PROVIDER)
            .getCcCompilationContext()
            .getDeclaredIncludeSrcs()
            .getSingleton();

    // compile.inputs = { main.cc }
    assertThat(
            // incomplete!
            Iterables.filter(compile.getInputs().toList(), MockCcSupport.CC_ARTIFACT_FILTER))
        .containsExactly(sourceFile);

    // scheduling dependencies: hello_world.h
    assertThat(compile.getSchedulingDependencies().toList()).containsExactly(header);

    // compile.outputs = { main.o, main.d }
    Artifact dotdFile = ActionsTestUtil.getOutput(compile, maybePicDotdName);
    assertThat(new HashSet<>(compile.getOutputs()))
        .isEqualTo(Sets.newHashSet(objectFile, dotdFile));

    assertThat(compile.inputsKnown()).isFalse();

    // Now mock-execute the action and generate .d file:
    scratch.file(
        dotdFile.getPath().toString(),
        maybePicObjectName + ": \\",
        "  main/main.cc \\",
        "  hello_library/hello_library.h");

    NestedSet<Artifact> discoveredInputs =
        compile.discoverInputsFromDotdFiles(
            new ActionExecutionContextBuilder().build(),
            getExecRoot(),
            view.getArtifactFactory(),
            null,
            PathMapper.NOOP);
    compile.updateActionInputs(discoveredInputs);

    // compile.inputs = { main.cc, hello_library.h }
    Artifact headerFile = ActionsTestUtil.getInput(compile, "hello_library.h");
    assertThat(Iterables.filter(compile.getInputs().toList(), MockCcSupport.CC_ARTIFACT_FILTER))
        .containsExactly(sourceFile, headerFile);

    assertThat(compile.inputsKnown()).isTrue();
  }

  @Test
  public void testIncludeDirsMatch() throws Exception {
    // TODO(bazel-team): The current setup requires the system include paths to be passed in via
    // unfiltered_cxx_flags instead of the include_paths feature.
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures("include_directories"));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test', srcs = ['test.cc'])");
    ConfiguredTarget test = getConfiguredTarget("//test:test");
    boolean usePic = usePicForBinaries(test);

    CppCompileAction compile = findAction("//test:test", usePic ? "test.pic.o" : "test.o");
    List<String> commandLine = compile.getArguments();
    List<PathFragment> includes = new ArrayList<>();
    List<PathFragment> quoteIncludes = new ArrayList<>();
    List<PathFragment> systemIncludes = new ArrayList<>();
    ImmutableMap<String, List<PathFragment>> includeMapping =
        ImmutableMap.of("-I", includes, "-iquote", quoteIncludes, "-isystem", systemIncludes);
    for (int i = 0; i < commandLine.size(); i++) {
      String opt = commandLine.get(i);
      for (Map.Entry<String, List<PathFragment>> include : includeMapping.entrySet()) {
        String prefix = include.getKey();
        if (opt.startsWith(prefix)) {
          String dir;
          if (opt.length() > prefix.length()) {
            dir = opt.substring(prefix.length()).trim();
          } else {
            i++;
            dir = commandLine.get(i);
          }
          if (dir.equals(".")) {
            dir = "";
          }
          include.getValue().add(PathFragment.create(dir));
        }
      }
    }
    // TODO(bazel-team): The include and quote include dirs do not reflect the specifications in the
    // CROSSTOOL file, but we also don't expect the CROSSTOOL file to contain such specifications.
    assertThat(compile.getSystemIncludeDirs()).containsExactlyElementsIn(systemIncludes).inOrder();
  }

  @Test
  public void testInvalidDotDFile() throws Exception {
    writeHelloLibraryFiles();
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    boolean usePic = usePicForBinaries(mainBinary);

    String maybePicObjectName = usePic ? "main.pic.o" : "main.o";
    String maybePicDotdName = usePic ? "main.pic.d" : "main.d";

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, maybePicObjectName);
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);
    Artifact sourceFile = ActionsTestUtil.getInput(compile, "main.cc");

    Artifact header =
        mainBinary
            .get(CcInfo.PROVIDER)
            .getCcCompilationContext()
            .getDeclaredIncludeSrcs()
            .getSingleton();

    // compile.inputs = { main.cc }
    assertThat(
            // incomplete!
            Iterables.filter(compile.getInputs().toList(), MockCcSupport.CC_ARTIFACT_FILTER))
        .containsExactly(sourceFile);

    // scheduling dependencies: hello_world.h
    assertThat(compile.getSchedulingDependencies().toList()).containsExactly(header);

    // compile.outputs = { main.o, main.d }
    Artifact dotdFile = ActionsTestUtil.getOutput(compile, maybePicDotdName);
    assertThat(new HashSet<>(compile.getOutputs()))
        .isEqualTo(Sets.newHashSet(objectFile, dotdFile));

    assertThat(compile.inputsKnown()).isFalse();

    // Mock invalid .d file
    String invalidHeaderPath = OS.getCurrent() == OS.WINDOWS ? "C:/invalid.h" : "/invalid.h";
    scratch.file(
        dotdFile.getPath().toString(), "main.o: \\", "  main/main.cc \\", "  " + invalidHeaderPath);
    assertThat(dotdFile.getPath().exists()).isTrue();
    assertThrows(
        ActionExecutionException.class,
        () ->
            compile.discoverInputsFromDotdFiles(
                new ActionExecutionContextBuilder().build(),
                getExecRoot(),
                view.getArtifactFactory(),
                null,
                PathMapper.NOOP));
    assertThat(compile.inputsKnown()).isFalse();
  }

  @Test
  public void testDotdFileIsInOutputsWhenInmemoryEnabled() throws Exception {
    useConfiguration("--experimental_inmemory_dotd_files");
    writeHelloLibraryFiles();
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    boolean usePic = usePicForBinaries(mainBinary);
    String maybePicObjectName = usePic ? "main.pic.o" : "main.o";

    Artifact executable = getFilesToBuild(mainBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, maybePicObjectName);
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);
    Artifact sourceFile = ActionsTestUtil.getInput(compile, "main.cc");
    Artifact dotdFile = compile.getDotdFile();

    Artifact header =
        mainBinary
            .get(CcInfo.PROVIDER)
            .getCcCompilationContext()
            .getDeclaredIncludeSrcs()
            .getSingleton();

    // compile.inputs = { main.cc }
    assertThat(
            // incomplete!
            Iterables.filter(compile.getInputs().toList(), MockCcSupport.CC_ARTIFACT_FILTER))
        .containsExactly(sourceFile);

    // scheduling dependencies: hello_world.h
    assertThat(compile.getSchedulingDependencies().toList()).containsExactly(header);

    // compile.outputs = { main.o, main.d }
    assertThat(compile.getOutputs()).containsExactly(objectFile, dotdFile);

    assertThat(compile.inputsKnown()).isFalse();
  }

  private CppCompileAction createBogusLibraryAction(
      String srcLines, String dotdLines, String extraCcBinaryLines) throws Exception {
    scratch.file(
        "bogus/BUILD",
        "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
        "cc_binary(name = 'bogus',",
        "          srcs = ['bogus.cc', 'bogus.h'",
        srcLines,
        "          ],",
        extraCcBinaryLines,
        "          deps = ['//hello_library'],",
        "          malloc = '//base:system_malloc')",
        "",
        "genrule(name = 'gen', ",
        "        cmd = 'touch $(location generated.h)', ",
        "        outs = ['generated.h'])");

    getConfiguredTarget("//bogus:gen"); // create gen action
    ConfiguredTarget bogusBinary = getConfiguredTarget("//bogus:bogus");
    boolean usePic = usePicForBinaries(bogusBinary);
    String objectName = usePic ? "bogus.pic.o" : "bogus.o";
    String dotdName = usePic ? "bogus.pic.d" : "bogus.d";

    Artifact executable = getFilesToBuild(bogusBinary).getSingleton();
    Action link = getGeneratingAction(executable);
    Artifact objectFile = ActionsTestUtil.getInput(link, objectName);
    CppCompileAction compile = (CppCompileAction) getGeneratingAction(objectFile);
    ActionsTestUtil.getInput(compile, "bogus.cc");

    Artifact dotdFile = ActionsTestUtil.getOutput(compile, dotdName);

    // Now mock-execute the action and generate .d file:
    scratch.file(
        dotdFile.getPath().toString(),
        objectName + ": \\",
        "  bogus/bogus.cc \\",
        "  hello_library/hello_library.h \\",
        dotdLines);

    NestedSet<Artifact> discoveredInputs =
        compile.discoverInputsFromDotdFiles(
            new ActionExecutionContextBuilder().build(),
            getExecRoot(),
            view.getArtifactFactory(),
            null,
            PathMapper.NOOP);
    compile.updateActionInputs(discoveredInputs);
    return compile;
  }

  @Test
  public void testShareCollections() throws Exception {
    PathFragment dir = PathFragment.create("foo/x");
    PathFragment dir2 = PathFragment.create("foo/y");
    RuleContext ruleContext = createDummyRuleContext();
    CcCompilationContext ccCompilationContext =
        createTestCcCompilationContext(
            /* includeDirs= */ ImmutableList.of(dir, dir2),
            /* quoteIncludeDirs= */ ImmutableList.of(dir, dir2),
            /* defines= */ ImmutableList.of(),
            /* declaredIncludeSrcs= */ NestedSetBuilder.<Artifact>stableOrder()
                .add(getSourceArtifact("x/x.h"))
                .build());

    FeatureConfiguration featureConfiguration = getFeatureConfiguration(ruleContext);
    CppCompileActionBuilder builder =
        new CppCompileActionBuilder(
                ruleContext,
                CppHelper.getToolchain(ruleContext),
                ruleContext.getConfiguration(),
                TestConstants.CPP_TOOLCHAIN_TYPE)
            .setSourceFile(getSourceArtifact("x/x.cc"))
            .setOutputs(
                getBinArtifactWithNoOwner("x/x.o"),
                getBinArtifactWithNoOwner("x/x.d"),
                /* diagnosticsFile= */ null)
            .setCcCompilationContext(ccCompilationContext)
            .setVariables(
                getBuildVariables()
                    .addVariable(
                        CompileBuildVariables.SOURCE_FILE.getVariableName(), "foo/bar/x/x.h")
                    .build())
            .setFeatureConfiguration(featureConfiguration);
    CppCompileAction action = builder.buildOrThrowIllegalStateException();

    assertThat(action.getDeclaredIncludeSrcs())
        .isSameInstanceAs(ccCompilationContext.getDeclaredIncludeSrcs());
  }

  private static Depset toPathStrings(ImmutableList<PathFragment> pathFragments) {
    return Depset.of(
        String.class,
        NestedSetBuilder.wrap(
            Order.STABLE_ORDER,
            pathFragments.stream().map(PathFragment::getPathString).collect(toImmutableList())));
  }

  private static CcCompilationContext createTestCcCompilationContext(
      ImmutableList<PathFragment> includeDirs,
      ImmutableList<PathFragment> quoteIncludeDirs,
      ImmutableList<String> defines,
      NestedSet<Artifact> declaredIncludeSrcs) {
    return CcCompilationContext.of(
        StructProvider.STRUCT.create(
            ImmutableMap.<String, Object>builder()
                .put(
                    "defines",
                    Depset.of(String.class, NestedSetBuilder.wrap(Order.STABLE_ORDER, defines)))
                .put("headers", Depset.of(Artifact.class, declaredIncludeSrcs))
                .put("system_includes", EMPTY_DEPSET)
                .put("includes", toPathStrings(includeDirs))
                .put("quote_includes", toPathStrings(quoteIncludeDirs))
                .put("framework_includes", EMPTY_DEPSET)
                .put("external_includes", EMPTY_DEPSET)
                .put("local_defines", EMPTY_DEPSET)
                .put("direct_headers", StarlarkList.empty())
                .put("direct_public_headers", StarlarkList.empty())
                .put("direct_private_headers", StarlarkList.empty())
                .put("direct_textual_headers", StarlarkList.empty())
                .put("validation_artifacts", EMPTY_DEPSET)
                .put("_direct_module_maps", EMPTY_DEPSET)
                .put("_exporting_module_maps", StarlarkList.empty())
                .put("_non_code_inputs", EMPTY_DEPSET)
                .put("_transitive_modules", EMPTY_DEPSET)
                .put("_transitive_pic_modules", EMPTY_DEPSET)
                .put("_module_files", EMPTY_DEPSET)
                .put("_pic_module_files", EMPTY_DEPSET)
                .put("_modules_info_files", EMPTY_DEPSET)
                .put("_pic_modules_info_files", EMPTY_DEPSET)
                .put("_module_map", Starlark.NONE)
                .put("_virtual_to_original_headers", EMPTY_DEPSET)
                .put("_header_info", HeaderInfo.EMPTY)
                .buildOrThrow(),
            "No such attribute '%s'"));
  }

  private CppCompileAction findAction(String label, String name) throws Exception {
    return (CppCompileAction)
        getGeneratingAction(
            ActionsTestUtil.getInput(
                getGeneratingAction(getFilesToBuild(getConfiguredTarget(label)).toList().get(0)),
                name));
  }

  private CppCompileAction findTempAction(String label, String name) throws Exception {
    ConfiguredTarget target = getConfiguredTarget(label);
    for (Artifact artifact : getOutputGroup(target, OutputGroupInfo.TEMP_FILES).toList()) {
      if (artifact.getExecPathString().endsWith(name)) {
        return (CppCompileAction) getGeneratingAction(artifact);
      }
    }
    fail("No output for target " + label + " with name " + name);
    return null;
  }

  private DerivedArtifact findOutputArtifact(String label, String name)
      throws LabelSyntaxException {
    RuleConfiguredTarget target = (RuleConfiguredTarget) getConfiguredTarget(label);
    return (DerivedArtifact)
        target.getActions().stream()
            .flatMap(action -> action.getOutputs().stream())
            .filter(output -> output.getExecPath().getBaseName().equals(name))
            .collect(onlyElement());
  }

  @Test
  public void testFissionMode() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.SUPPORTS_PIC, CppRuleClasses.PER_OBJECT_DEBUG_INFO));
    useConfiguration();

    writeHelloLibraryFiles();

    // Default: no Fission, don't produce .dwo files.
    useConfiguration();
    CppCompileAction compileAction = findAction("//main:main", "main.pic.o");
    assertThat(compileAction.getArguments()).doesNotContain("per_object_debug_info_option");
    assertThat(ActionsTestUtil.baseArtifactNames(compileAction.getOutputs()))
        .doesNotContain("main.pic.dwo");

    // With Fission:
    useConfiguration("--fission=yes");
    compileAction = findAction("//main:main", "main.pic.o");
    assertThat(compileAction.getArguments()).contains("per_object_debug_info_option");
    assertThat(ActionsTestUtil.baseArtifactNames(compileAction.getOutputs()))
        .contains("main.pic.dwo");
  }

  /**
   * Tests that --fission with --save_temps creates .dwo files only for .o compilation outputs (not
   * intermediate outputs like .S or .ii).
   */
  @Test
  public void testFissionModeWithSaveTemps() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.SUPPORTS_PIC, CppRuleClasses.PER_OBJECT_DEBUG_INFO));
    useConfiguration();

    writeHelloLibraryFiles();
    useConfiguration("--fission=yes", "--save_temps");

    CppCompileAction compileAction = findAction("//main:main", "main.pic.o");
    assertThat(ActionsTestUtil.baseArtifactNames(compileAction.getOutputs()))
        .contains("main.pic.dwo");
    compileAction = findTempAction("//main:main", "main.pic.ii");
    assertThat(ActionsTestUtil.baseArtifactNames(compileAction.getOutputs()))
        .doesNotContain("main.pic.dwo");
    compileAction = findTempAction("//main:main", "main.pic.s");
    assertThat(ActionsTestUtil.baseArtifactNames(compileAction.getOutputs()))
        .doesNotContain("main.pic.dwo");
  }

  @Test
  public void testPerObjectDebugInfoOnlyWithFission() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.SUPPORTS_PIC, CppRuleClasses.PER_OBJECT_DEBUG_INFO));
    useConfiguration();

    scratch.file(
        "a/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'a', srcs = ['a.cc'])");
    useConfiguration();
    CppCompileAction compileAction = findAction("//a:a", "a.pic.o");
    assertThat(compileAction.getArguments()).doesNotContain("per_object_debug_info_option");

    useConfiguration("--fission=yes");
    compileAction = findAction("//a:a", "a.pic.o");
    assertThat(compileAction.getArguments()).contains("per_object_debug_info_option");
  }

  @Test
  public void testModulesWithSaveTemps() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.SUPPORTS_PIC, MockCcSupport.HEADER_MODULES_FEATURES));
    useConfiguration();

    useConfiguration("--save_temps");
    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = ["header_modules"])

        cc_library(
            name = "base",
            hdrs = ["base.h"],
        )

        cc_library(
            name = "test",
            srcs = ["test.cc"],
            deps = ["base"],
        )
        """);
    getConfiguredTarget("//test");
    CppCompileAction compileAction = getCompileAction("//test", "_objs/test/test.pic.ii");
    assertThat(compileAction.getCcCompilationContext().getTransitiveModules(true).toList())
        .contains(getBinArtifact("_objs/base/base.pic.pcm", getConfiguredTarget("//test:base")));
  }

  @Test
  public void testModulesWithFDO() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.SUPPORTS_PIC, MockCcSupport.HEADER_MODULES_FEATURES));
    useConfiguration("--fdo_optimize=/profiles.profdata", "--compilation_mode=opt");
    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = ["header_modules"])

        cc_library(
            name = "base",
            hdrs = ["base.h"],
        )

        cc_library(
            name = "test",
            srcs = ["test.cc"],
            hdrs = ["test.h"],
            deps = ["base"],
        )
        """);
    CppCompileAction moduleAction = getCompileAction("//test", "_objs/test/test.pic.pcm");
    assertThat(Joiner.on(" ").join(artifactsToStrings(moduleAction.getInputs())))
        .doesNotContain("/profiles.profdata");
  }

  @Test
  public void testModulesWithFission() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.SUPPORTS_PIC,
                    MockCcSupport.HEADER_MODULES_FEATURES,
                    CppRuleClasses.PER_OBJECT_DEBUG_INFO));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = ["header_modules"])

        cc_library(
            name = "base",
            hdrs = ["base.h"],
        )

        cc_library(
            name = "test",
            srcs = ["test.cc"],
            hdrs = ["test.h"],
            deps = ["base"],
        )
        """);
    useConfiguration("--fission=yes");
    assertThat(getCompileOptions("//test", "_objs/test/test.pic.o"))
        .contains("per_object_debug_info_option");
    assertThat(getCompileOptions("//test", "_objs/test/test.pic.pcm"))
        .doesNotContain("per_object_debug_info_option");
  }

  private RuleContext createDummyRuleContext() throws Exception {
    return getRuleContext(
        scratchConfiguredTarget(
            "dummyRuleContext",
            "dummyRuleContext",
            "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
            "cc_library(name = 'dummyRuleContext')"));
  }

  private enum KeyAttributes {
    COMMAND_LINE,
    DECLARED_INCLUDE_SRC,
    CROSSTOOL_FEATURE,
    CROSSTOOL_REQUIREMENT,
    FIXED_ENVIRONMENT,
    VARIABLE_ENVIRONMENT,
    ADDITIONAL_PRUNABLE_HEADERS,
    BUILTIN_INCLUDE_DIRECTORIES
  }

  @Test
  public void testComputeKey() throws Exception {
    scratch.file(
        "foo/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'lib')");
    Artifact sourceFile = getSourceArtifact("cc/a.cc");
    Artifact headerFile = getSourceArtifact("cc/a.h");
    Artifact headerFile2 = getSourceArtifact("cc/a2.h");
    Artifact outputFile = getBinArtifactWithNoOwner("cc/a.o");
    Artifact dotdFile = getBinArtifactWithNoOwner("cc/a.o.d");
    AtomicReference<String> lastIncludeDir = new AtomicReference<>();
    ActionTester.runTest(
        KeyAttributes.class,
        attributesToFlip -> {
          String includeDir =
              attributesToFlip.contains(KeyAttributes.BUILTIN_INCLUDE_DIRECTORIES)
                  ? "/usr/lib/gcc1"
                  : "/usr/lib/gcc2";
          if (!includeDir.equals(lastIncludeDir.get())) {
            lastIncludeDir.set(includeDir);
            AnalysisMock.get()
                .ccSupport()
                .setupCcToolchainConfig(
                    mockToolsConfig,
                    CcToolchainConfig.builder().withCxxBuiltinIncludeDirectories(includeDir));
            invalidatePackages(); // So the toolchain config is reloaded.
          }
          List<String> options = new ArrayList<>();
          if (attributesToFlip.contains(KeyAttributes.FIXED_ENVIRONMENT)) {
            options.add("--action_env=a=b");
          }
          if (attributesToFlip.contains(KeyAttributes.VARIABLE_ENVIRONMENT)) {
            options.add("--action_env=c");
          }
          useConfiguration(options.toArray(String[]::new));
          RuleContext ruleContext = getRuleContext(getConfiguredTarget("//foo:lib"));
          CcCompilationContext ccCompilationContext =
              createTestCcCompilationContext(
                  /* includeDirs= */ ImmutableList.of(),
                  /* quoteIncludeDirs= */ ImmutableList.of(),
                  /* defines= */ ImmutableList.of(),
                  /* declaredIncludeSrcs= */ NestedSetBuilder.<Artifact>stableOrder()
                      .add(
                          attributesToFlip.contains(KeyAttributes.DECLARED_INCLUDE_SRC)
                              ? headerFile
                              : headerFile2)
                      .build());

          CppCompileActionBuilder builder =
              new CppCompileActionBuilder(
                      ruleContext,
                      CppHelper.getToolchain(ruleContext),
                      ruleContext.getConfiguration(),
                      TestConstants.CPP_TOOLCHAIN_TYPE)
                  .setShareable(true)
                  .setSourceFile(sourceFile)
                  .setOutputs(outputFile, dotdFile, /* diagnosticsFile= */ null)
                  .setCcCompilationContext(ccCompilationContext)
                  .setVariables(CcToolchainVariables.empty())
                  .setAdditionalPrunableHeaders(
                      attributesToFlip.contains(KeyAttributes.ADDITIONAL_PRUNABLE_HEADERS)
                          ? NestedSetBuilder.<Artifact>stableOrder().add(headerFile).build()
                          : NestedSetBuilder.<Artifact>stableOrder().add(headerFile2).build())
                  .setFeatureConfiguration(
                      new MockFeatureConfiguration(
                          attributesToFlip.contains(KeyAttributes.CROSSTOOL_FEATURE),
                          attributesToFlip.contains(KeyAttributes.CROSSTOOL_REQUIREMENT),
                          ImmutableList.of(
                              attributesToFlip.contains(KeyAttributes.COMMAND_LINE)
                                  ? "--copt1"
                                  : "--copt2")));
          FeatureConfiguration featureConfiguration;
          try {
            featureConfiguration = getFeatureConfiguration(ruleContext);
          } catch (Exception e) {
            throw new IllegalStateException(e);
          }
          return builder.buildOrThrowIllegalStateException();
        },
        actionKeyContext);
  }

  /** Tests that a "--force_pic" configuration applies "-fPIC" to compilations. */
  @Test
  public void testPicMode() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.SUPPORTS_PIC, CppRuleClasses.PIC));
    writeHelloLibraryFiles();

    // Disabled:
    useConfiguration("--features=-supports_pic");
    ConfiguredTarget mainBinary = getConfiguredTarget("//main:main");
    assertThat(usePicForBinaries(mainBinary)).isFalse();
    CppCompileAction compileAction = findAction("//main:main", "main.o");
    assertThat(compileAction.getArguments()).doesNotContain("-fPIC");

    // Enabled:
    useConfiguration("--force_pic");
    assertThat(usePicForBinaries(mainBinary)).isFalse();
    compileAction = findAction("//main:main", "main.pic.o");
    assertThat(compileAction.getArguments()).contains("-fPIC");
  }

  /**
   * Tests that "-I" and "-isystem" are extracted from copts into the relevant include directory
   * lists.
   */
  @Test
  public void testIncludeFlagParsing() throws Exception {
    writeHelloLibraryFiles();
    CppCompileAction compile =
        createBogusLibraryAction(
            "",
            "",
            "copts = ['-Ifoo', '-isystembar', '-isystem', 'sbar', '-iquotebaz', '-iquote',"
                + " 'sbaz'],");
    assertThat(compile.getIncludeDirs()).contains(PathFragment.create("foo"));
    assertThat(compile.getSystemIncludeDirs()).contains(PathFragment.create("bar"));
    assertThat(compile.getSystemIncludeDirs()).contains(PathFragment.create("sbar"));
    assertThat(compile.getQuoteIncludeDirs()).contains(PathFragment.create("baz"));
    assertThat(compile.getQuoteIncludeDirs()).contains(PathFragment.create("sbaz"));
  }

  @Test
  public void testCcLibraryHeaderParsing() throws Exception {
    assertHeaderCompilationHasOption("<c++-header-parsing>", "parse_headers", "cc_library", "hdrs");
  }

  @Test
  public void testCcLibraryHeaderParsingInSrcs() throws Exception {
    assertHeaderCompilationHasOption("<c++-header-parsing>", "parse_headers", "cc_library", "srcs");
  }

  @Test
  public void testCcBinaryHeaderParsing() throws Exception {
    assertHeaderCompilationHasOption("<c++-header-parsing>", "parse_headers", "cc_binary", "srcs");
  }

  @Test
  public void testCcTestHeaderParsing() throws Exception {
    assertHeaderCompilationHasOption("<c++-header-parsing>", "parse_headers", "cc_test", "srcs");
  }

  @Test
  public void testDefaultHeaderParsing() throws Exception {
    assertHeaderCompilationHasOption(
        "<c++-header-parsing>", "unrelated", "cc_library", "hdrs", "--features=parse_headers");
  }

  private void assertHeaderCompilationHasOption(
      String expectedOption,
      String feature,
      String rule,
      String attribute,
      String... commandLineOptions)
      throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.PARSE_HEADERS));
    useConfiguration(commandLineOptions);
    scratch.file(
        "test/BUILD",
        "load('@rules_cc//cc:" + rule + ".bzl', '" + rule + "')",
        "package(features=['" + feature + "'])",
        rule + "(name = 'test',",
        "        " + attribute + " = ['test.h'],",
        ")");

    CppCompileAction action = getCompileAction("//test:test", "_objs/test/test.h.processed");
    assertThat(action.getCompilerOptions()).contains(expectedOption);

    Artifact headerTokenFile = ActionsTestUtil.getOutput(action, "test.h.processed");
    Artifact dotdFile = ActionsTestUtil.getOutput(action, "test.h.d");
    assertThat(new HashSet<>(action.getOutputs()))
        .isEqualTo(Sets.newHashSet(headerTokenFile, dotdFile));
  }

  private CppCompileAction getCompileAction(String target, String output) throws Exception {
    ConfiguredTarget configuredTarget = getConfiguredTarget(target);
    return (CppCompileAction) getGeneratingAction(getBinArtifact(output, configuredTarget));
  }

  private List<String> getCompileOptions(String target, String output) throws Exception {
    return getCompileAction(target, output).getCompilerOptions();
  }

  private ImmutableMap<String, String> getCompileEnvironment(String target, String output)
      throws Exception {
    return getCompileAction(target, output).getIncompleteEnvironmentForTesting();
  }

  @Test
  public void testCanOverwriteDebugOptions() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.SUPPORTS_PIC, CppRuleClasses.PER_OBJECT_DEBUG_INFO));
    useConfiguration("--fission=yes");
    scratch.file(
        "test/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test', srcs = ['test.c'], copts=['<flag>'])");
    List<String> options = getCompileOptions("//test", "_objs/test/test.pic.o");
    for (String option : options.subList(options.indexOf("<flag>"), options.size())) {
      // Make sure there is no hard-coded flag starting with -g after user provided flags.
      assertThat(option).doesNotMatch("-g.*");
    }
  }

  @Test
  public void testUnconditionalFlagDisabled() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test', srcs = ['test.c'])");
    assertThat(getCompileOptions("//test", "_objs/test/test.pic.o")).doesNotContain("<flag>");
  }

  @Test
  public void testUnconditionalFlagForCCompile() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.MODULE_MAP_HOME_CWD, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test', srcs = ['test.c'])");
    assertThat(getCompileOptions("//test", "_objs/test/test.pic.o")).contains("<flag>");
  }

  @Test
  public void testUnconditionalFlagForCppCompile() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.MODULE_MAP_HOME_CWD, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test', srcs = ['test.cc'])");
    assertThat(getCompileOptions("//test", "_objs/test/test.pic.o")).contains("<flag>");
  }

  @Test
  public void testUnconditionalFlagForCppHeaderParsing() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.PARSE_HEADERS,
                    CppRuleClasses.SUPPORTS_PIC,
                    CppRuleClasses.MODULE_MAP_HOME_CWD));
    useConfiguration();

    useConfiguration("--features=parse_headers");
    scratch.file(
        "test/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test', srcs = ['test.h'])");
    assertThat(getCompileOptions("//test", "_objs/test/test.h.processed")).contains("<flag>");
  }

  @Test
  public void testUnconditionalFlagForCppModuleCompile() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    MockCcSupport.HEADER_MODULES_FEATURES,
                    CppRuleClasses.SUPPORTS_PIC,
                    CppRuleClasses.MODULE_MAP_HOME_CWD));
    useConfiguration();

    useConfiguration("--features=header_modules");
    scratch.file(
        "test/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test', srcs = ['test.h'])");
    assertThat(getCompileOptions("//test", "_objs/test/test.pic.pcm")).contains("<flag>");
  }

  @Test
  public void testUnconditionalFlagForPreprocessAssemble() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.SUPPORTS_PIC, CppRuleClasses.MODULE_MAP_HOME_CWD));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test', srcs = ['test.S'])");
    assertThat(getCompileOptions("//test", "_objs/test/test.pic.o")).contains("<flag>");
  }

  @Test
  public void testFeatureEnvVariables() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(MockCcSupport.ENV_VAR_FEATURES, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = ["static_env_feature"])

        cc_library(
            name = "test",
            srcs = ["test.c"],
        )
        """);
    ImmutableMap<String, String> env = getCompileEnvironment("//test", "_objs/test/test.pic.o");
    assertThat(env).containsEntry("cat", "meow");
    assertThat(env).containsEntry("module", "module_name://test:test");
  }

  @Test
  public void testModuleConfiguration() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(MockCcSupport.HEADER_MODULES_FEATURES, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = ["header_modules"])

        cc_library(
            name = "a",
            hdrs = ["a.h"],
        )

        cc_library(
            name = "b",
            hdrs = ["b.h"],
        )

        # No headers -> no module.
        cc_library(
            name = "c",
            srcs = ["c.cc"],
        )

        cc_library(
            name = "base",
            hdrs = ["base.h"],
        )

        cc_library(
            name = "test",
            srcs = ["test.c"],
            deps = [
                "a",
                "b",
                "base",
                "c",
            ],
        )
        """);
    ConfiguredTarget test = getConfiguredTarget("//test");
    CppCompileAction compileAction = getCompileAction("//test", "_objs/test/test.pic.o");
    List<String> compileOptions = compileAction.getCompilerOptions();
    assertThat(compileOptions)
        .containsAtLeast(
            "module_name://test:test",
            "module_map_file:" + getGenfilesArtifact("test.cppmap", test).getExecPathString());
    assertThat(compileOptions)
        .contains(getBinArtifact("_objs/test/test.pic.d", test).getExecPathString());
    assertThat(compileAction.getCcCompilationContext().getTransitiveModules(true).toList())
        .containsAtLeast(
            getBinArtifact("_objs/base/base.pic.pcm", getConfiguredTarget("//test:base")),
            getBinArtifact("_objs/a/a.pic.pcm", getConfiguredTarget("//test:a")),
            getBinArtifact("_objs/b/b.pic.pcm", getConfiguredTarget("//test:b")));
  }

  @Test
  public void testModulesCodegenFission() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.NO_LEGACY_FEATURES,
                    CppRuleClasses.PIC,
                    CppRuleClasses.SUPPORTS_PIC,
                    CppRuleClasses.PER_OBJECT_DEBUG_INFO,
                    MockCcSupport.HEADER_MODULES_FEATURES)
                .withActionConfigs(
                    CppActionNames.CPP_LINK_STATIC_LIBRARY,
                    CppActionNames.CPP_LINK_NODEPS_DYNAMIC_LIBRARY,
                    CppActionNames.CPP_MODULE_CODEGEN,
                    CppActionNames.CPP_MODULE_COMPILE));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = [
            "c++-module-codegen",
            "header_modules",
            "header_module_codegen",
        ])

        cc_library(
            name = "base",
            hdrs = ["base.h"],
        )

        cc_library(
            name = "test",
            srcs = ["test.cc"],
            deps = [":base"],
        )
        """);
    useConfiguration("--fission=yes");
    CppCompileAction compileAction = findAction("//test:base", "base.pic.pcm.o");
    assertThat(compileAction.getArguments()).contains("--this_is_modules_codegen");
    assertThat(compileAction.getArguments()).contains("per_object_debug_info_option");
    assertThat(ActionsTestUtil.baseArtifactNames(compileAction.getOutputs()))
        .contains("base.pic.pcm.dwo");
  }

  @Test
  public void testModulesCodegen() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.NO_LEGACY_FEATURES,
                    CppRuleClasses.PIC,
                    CppRuleClasses.SUPPORTS_PIC,
                    MockCcSupport.HEADER_MODULES_FEATURES)
                .withActionConfigs(
                    CppActionNames.CPP_LINK_STATIC_LIBRARY,
                    CppActionNames.CPP_LINK_NODEPS_DYNAMIC_LIBRARY,
                    CppActionNames.CPP_MODULE_CODEGEN,
                    CppActionNames.CPP_MODULE_COMPILE));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = [
            "c++-module-codegen",
            "header_modules",
            "header_module_codegen",
        ])

        cc_library(
            name = "base",
            hdrs = ["base.h"],
        )

        cc_library(
            name = "test",
            srcs = ["test.cc"],
            deps = [":base"],
        )
        """);
    useConfiguration();
    CppCompileAction compileAction = findAction("//test:base", "base.pic.pcm.o");
    assertThat(compileAction.getArguments()).contains("--this_is_modules_codegen");
  }

  private static Set<Artifact.DerivedArtifact> getUsedModules(
      CcCompilationContext ccCompilationContext, Set<Artifact> includes) {
    return ccCompilationContext.computeUsedModules(
        /* usePic= */ true, includes, /* separate= */ false);
  }

  @Test
  public void testModulePruningBasedOnIncludeScanning() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(MockCcSupport.HEADER_MODULES_FEATURES, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration("--features=cc_include_scanning", "--cc_include_scanning");

    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = ["header_modules"])

        cc_library(
            name = "a",
            srcs = ["a.cc"],
            hdrs = ["a.h"],
            deps = [":b"],
        )

        cc_library(
            name = "b",
            hdrs = ["b.h"],
            deps = [":c"],
        )

        cc_library(
            name = "c",
            hdrs = ["c.h"],
        )

        cc_library(
            name = "a_textual",
            srcs = ["private.h"],
            textual_hdrs = ["a.h"],
        )

        cc_library(
            name = "test",
            srcs = ["test.cc"],
            deps = [
                ":a",
                ":a_textual",
            ],
        )
        """);

    CcCompilationContext ccCompilationContext =
        findAction("//test", "test.pic.o").getCcCompilationContext();
    assertThat(getUsedModules(ccCompilationContext, ImmutableSet.of(getSourceArtifact("test/c.h"))))
        .containsExactly(getBinArtifact("_objs/c/c.pic.pcm", getConfiguredTarget("//test:c")));
    assertThat(getUsedModules(ccCompilationContext, ImmutableSet.of(getSourceArtifact("test/b.h"))))
        .containsExactly(getBinArtifact("_objs/b/b.pic.pcm", getConfiguredTarget("//test:b")));
    assertThat(getUsedModules(ccCompilationContext, ImmutableSet.of(getSourceArtifact("test/a.h"))))
        .containsExactly(getBinArtifact("_objs/a/a.pic.pcm", getConfiguredTarget("//test:a")));
    assertThat(ccCompilationContext.getTransitiveModules(/* usePic= */ true).toList())
        .containsAtLeast(
            getBinArtifact("_objs/c/c.pic.pcm", getConfiguredTarget("//test:c")),
            getBinArtifact("_objs/b/b.pic.pcm", getConfiguredTarget("//test:b")),
            getBinArtifact("_objs/a/a.pic.pcm", getConfiguredTarget("//test:a")));
    assertThat(
            getCompileAction("//test:a_textual", "_objs/a_textual/a_textual.pic.pcm")
                .getIncludeScannerSources())
        .containsExactly(getSourceArtifact("test/a.h"), getSourceArtifact("test/private.h"));

    // Compiling the implementation of a module should not depend the module itself.
    ccCompilationContext = findAction("//test:a", "a.pic.o").getCcCompilationContext();
    assertThat(getUsedModules(ccCompilationContext, ImmutableSet.of(getSourceArtifact("test/a.h"))))
        .isEmpty();

    // Also prune modules when building modules.
    assertThat(getCompileAction("//test:a", "_objs/a/a.pic.pcm").getMandatoryInputs().toList())
        .containsNoneOf(
            getBinArtifact("_objs/b/b.pic.pcm", getConfiguredTarget("//test:b")),
            getBinArtifact("_objs/c/c.pic.pcm", getConfiguredTarget("//test:c")));
  }

  @Test
  public void testNoHeaderParsingWithHeaderModules() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(MockCcSupport.HEADER_MODULES_FEATURES, CppRuleClasses.PARSE_HEADERS));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = [
            "header_modules",
            "parse_headers",
        ])

        cc_library(
            name = "test",
            srcs = [
                "test.cc",
                "test.h",
            ],
        )
        """);
    assertThat(getCompileAction("//test", "_objs/test/test.h.processed")).isNull();
  }

  @Test
  public void testHeaderParsingWithoutHeaderModules() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.PARSE_HEADERS));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = [
            "header_modules",
            "parse_headers",
        ])

        cc_library(
            name = "base",
            hdrs = ["base.h"],
        )

        cc_library(
            name = "test",
            srcs = [
                "test.cc",
                "test.h",
            ],
            deps = ["base"],
        )
        """);
    Correspondence<Artifact, String> hasExecPath =
        Correspondence.from(
            (artifact, name) -> artifact.getExecPath().getPathString().equals(name),
            "has execPath");
    assertThat(
            getCompileAction("//test", "_objs/test/test.h.processed")
                .getAllowedDerivedInputs()
                .toList())
        .comparingElementsUsing(hasExecPath)
        .contains("test/base.h");
  }

  @Test
  public void testPackageFeaturesArePassedThrough() throws Exception {
    String moduleMapConfiguration = "from_package";
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(moduleMapConfiguration, CppRuleClasses.SUPPORTS_PIC));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = ["from_package"])

        cc_library(
            name = "test",
            srcs = ["test.c"],
        )
        """);
    assertThat(getCompileOptions("//test", "_objs/test/test.pic.o")).contains("<flag>");
  }

  @Test
  public void testTextualInclusion() throws Exception {
    useConfiguration();
    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = [
            "parse_headers",
            "layering_check",
        ])

        cc_library(
            name = "test",
            srcs = ["test.cc"],
            hdrs = ["test.inc"],
        )
        """);
    Action link =
        getGeneratingAction(getFilesToBuild(getConfiguredTarget("//test:test")).getSingleton());
    assertThat(ActionsTestUtil.hasInput(link, "test.h.processed")).isFalse();
  }

  @Test
  public void testCrosstoolWithoutHeaderParsingSupport() throws Exception {
    // Make sure we do not enable header parsing for a crosstool that does not support it.
    BazelMockAndroidSupport.setupNdk(mockToolsConfig);
    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = ["layering_check"])

        cc_library(
            name = "test",
            srcs = [
                "test.cc",
                "test.h",
            ],
        )
        """);
    useConfiguration(
        "--platforms=" + TestConstants.PLATFORM_LABEL,
        "--host_platform=" + TestConstants.PLATFORM_LABEL,
        "--features=parse_headers");

    Action link =
        getGeneratingAction(getFilesToBuild(getConfiguredTarget("//test:test")).getSingleton());
    assertThat(ActionsTestUtil.hasInput(link, "test.h.processed")).isFalse();
  }

  @Test
  public void testCrosstoolWithoutModuleMapSupport() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));
    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = ["layering_check"])

        cc_library(
            name = "test",
            srcs = ["test.cc"],
        )
        """);
    useConfiguration("--features=module_maps");
    invalidatePackages(false);

    List<String> compileOptions = getCompileOptions("//test", "_objs/test/test.pic.o");
    for (String option : compileOptions) {
      assertThat(option).doesNotContain("fmodule");
    }
  }

  private static final String DEPENDENT_MAP_INTRODUCER = "dependent_module_map_file:";

  @Test
  public void testExplicitlyPassedModuleMapDependencies() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.SUPPORTS_PIC,
                    MockCcSupport.HEADER_MODULES_FEATURES,
                    CppRuleClasses.LAYERING_CHECK));
    useConfiguration();
    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = [
            "layering_check",
            "module_map_without_extern_module",
        ])

        cc_library(
            name = "test",
            srcs = ["test.cc"],
            deps = ["a"],
        )

        cc_library(
            name = "a",
            hdrs = ["a.h"],
            deps = ["b"],
        )

        cc_library(
            name = "b",
            hdrs = ["b.h"],
        )
        """);
    List<String> compileOptions = getCompileOptions("//test", "_objs/test/test.pic.o");
    String libAModuleMap =
        getGenfilesArtifact("a.cppmap", getConfiguredTarget("//test:a")).getExecPathString();
    String libBModuleMap =
        getGenfilesArtifact("b.cppmap", getConfiguredTarget("//test:b")).getExecPathString();
    assertThat(compileOptions).contains(DEPENDENT_MAP_INTRODUCER + libAModuleMap);
    assertThat(compileOptions).doesNotContain(DEPENDENT_MAP_INTRODUCER + libBModuleMap);
  }

  @Test
  public void testOverrideHeaderParsing() throws Exception {
    useConfiguration("--features=parse_headers");
    scratch.file(
        "test/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = [
            "layering_check",
            "-parse_headers",
        ])

        cc_library(
            name = "test",
            srcs = [
                "test.cc",
                "test.h",
            ],
        )
        """);

    Action link =
        getGeneratingAction(getFilesToBuild(getConfiguredTarget("//test:test")).getSingleton());
    assertThat(ActionsTestUtil.hasInput(link, "test.h.processed")).isFalse();
  }

  @Test
  public void testInmemoryDotdFilesAddsExecutionRequirement() throws Exception {
    useConfiguration("--experimental_inmemory_dotd_files");
    RuleContext ruleContext = createDummyRuleContext();

    CppCompileActionBuilder builder =
        new CppCompileActionBuilder(
                ruleContext,
                CppHelper.getToolchain(ruleContext),
                ruleContext.getConfiguration(),
                TestConstants.CPP_TOOLCHAIN_TYPE)
            .setCcCompilationContext(EMPTY_CC_COMPILATION_CONTEXT)
            .setSourceFile(getSourceArtifact("foo/bar.cc"))
            .setFeatureConfiguration(getFeatureConfiguration(ruleContext))
            .setVariables(
                getBuildVariables()
                    .addVariable(CompileBuildVariables.SOURCE_FILE.getVariableName(), "foo/bar.cc")
                    .build())
            .setOutputs(
                getBinArtifactWithNoOwner("foo/bar.o"),
                getBinArtifactWithNoOwner("foo/bar.d"),
                null);

    CppCompileAction action = builder.buildAndVerify();

    ActionExecutionContext actionExecutionContext =
        createExecutionContextDiscoveringHeaders("foo/bar.h");
    action.prepareInputDiscovery();
    var _ = action.discoverInputs(actionExecutionContext);

    assertThat(action.useInMemoryDotdFiles()).isTrue();
    Spawn spawn =
        action.createSpawn(
            getExecRoot(),
            action.getArguments(),
            ImmutableMap.of(),
            PathMapper.NOOP,
            /* paramFileActionInput= */ null);
    assertThat(spawn.getExecutionInfo().get(ExecutionRequirements.REMOTE_EXECUTION_INLINE_OUTPUTS))
        .isEqualTo(action.getDotdFile().getExecPathString());
  }

  @Test
  public void testAssemblyIncludeScanning() throws Exception {
    useConfiguration("--features=cc_include_scanning", "--cc_include_scanning");
    RuleContext ruleContext = createDummyRuleContext();
    CppCompileActionBuilder builder1 =
        new CppCompileActionBuilder(
                ruleContext,
                CppHelper.getToolchain(ruleContext),
                ruleContext.getConfiguration(),
                TestConstants.CPP_TOOLCHAIN_TYPE)
            .setCcCompilationContext(EMPTY_CC_COMPILATION_CONTEXT)
            .setSourceFile(getSourceArtifact("x/y.S"))
            .setActionName(CppActionNames.PREPROCESS_ASSEMBLE)
            .setFeatureConfiguration(getFeatureConfiguration(ruleContext))
            .setVariables(
                getBuildVariables()
                    .addVariable(
                        CompileBuildVariables.SOURCE_FILE.getVariableName(), "foo/bar/x/y.S")
                    .build())
            .setOutputs(
                getBinArtifactWithNoOwner("x/y.o"),
                getBinArtifactWithNoOwner("x/y.d"),
                /* diagnosticsFile= */ null);
    CppCompileAction action1 = builder1.buildOrThrowIllegalStateException();
    assertThat(action1.shouldScanIncludes()).isTrue();

    CppCompileActionBuilder builder2 =
        new CppCompileActionBuilder(
                ruleContext,
                CppHelper.getToolchain(ruleContext),
                ruleContext.getConfiguration(),
                TestConstants.CPP_TOOLCHAIN_TYPE)
            .setCcCompilationContext(EMPTY_CC_COMPILATION_CONTEXT)
            .setSourceFile(getSourceArtifact("x/z.s"))
            .setActionName(CppActionNames.ASSEMBLE)
            .setFeatureConfiguration(getFeatureConfiguration(ruleContext))
            .setOutputs(getBinArtifactWithNoOwner("x/z.o"), null, /* diagnosticsFile= */ null);
    CppCompileAction action2 = builder2.buildOrThrowIllegalStateException();
    assertThat(action2.shouldScanIncludes()).isFalse();
  }

  @Test
  public void testNoIncludeScanningFeature() throws Exception {
    RuleContext ruleContext =
        getRuleContext(
            scratchConfiguredTarget(
                "dummyRuleContext",
                "dummyRuleContext",
                "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
                "cc_library(name = 'dummyRuleContext',features=['-cc_include_scanning'])"));
    CppCompileActionBuilder builder =
        new CppCompileActionBuilder(
                ruleContext,
                CppHelper.getToolchain(ruleContext),
                ruleContext.getConfiguration(),
                TestConstants.CPP_TOOLCHAIN_TYPE)
            .setCcCompilationContext(EMPTY_CC_COMPILATION_CONTEXT)
            .setSourceFile(getSourceArtifact("x/y.cc"))
            .setFeatureConfiguration(getFeatureConfiguration(ruleContext))
            .setVariables(
                getBuildVariables()
                    .addVariable(
                        CompileBuildVariables.SOURCE_FILE.getVariableName(), "foo/bar/x/y.cc")
                    .build())
            .setOutputs(
                getBinArtifactWithNoOwner("x/y.o"),
                getBinArtifactWithNoOwner("x/y.d"),
                /* diagnosticsFile= */ null);
    CppCompileAction action = builder.buildOrThrowIllegalStateException();
    assertThat(action.shouldScanIncludes()).isFalse();
  }

  @Test
  public void testPermittedSystemIncludePrefixesUseExecOsPathSemantics() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.SUPPORTS_PIC)
                .withCxxBuiltinIncludeDirectories(
                    "/opt/sysroot/include",
                    "C:/VS/include",
                    "C:\\\\Windows Kits\\\\ucrt",
                    "%workspace%/relative/dir"));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test', srcs = ['test.cc'])");
    CppCompileAction compileAction = findAction("//test:test", "test.pic.o");

    ImmutableList<PathFragment> windowsPrefixes =
        compileAction.getPermittedSystemIncludePrefixes(OS.WINDOWS);
    assertThat(windowsPrefixes)
        .containsAtLeast(
            PathFragment.createForOs("C:/VS/include", OS.WINDOWS),
            PathFragment.createForOs("C:/Windows Kits/ucrt", OS.WINDOWS));
    assertThat(windowsPrefixes)
        .doesNotContain(PathFragment.createForOs("relative/dir", OS.WINDOWS));

    ImmutableList<PathFragment> linuxPrefixes =
        compileAction.getPermittedSystemIncludePrefixes(OS.LINUX);
    assertThat(linuxPrefixes).contains(PathFragment.createForOs("/opt/sysroot/include", OS.LINUX));
    assertThat(linuxPrefixes)
        .containsNoneOf(
            PathFragment.createForOs("C:/VS/include", OS.LINUX),
            PathFragment.createForOs("C:\\Windows Kits\\ucrt", OS.LINUX),
            PathFragment.createForOs("relative/dir", OS.LINUX));
  }

  @Test
  public void testVerificationDoesNotIncludeBuiltinDirs() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.SUPPORTS_PIC, "absolute_path_directories")
                .withCxxBuiltinIncludeDirectories("/some/absolute/path/"));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test', srcs = ['test.cc'])");
    CppCompileAction compileAction = findAction("//test:test", "test.pic.o");
    assertThat(compileAction).isNotNull();
  }

  @Test
  public void testVerificationCatchesAbsolutePaths() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.SUPPORTS_PIC, "absolute_path_directories"));

    useConfiguration();

    scratchRule(
        "test",
        "test",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test', srcs = ['test.cc'])");

    CppCompileAction compileAction = getCompileAction("//test", "_objs/test/test.pic.o");
    ActionExecutionException exception =
        assertThrows(
            ActionExecutionException.class,
            () -> compileAction.verifyActionIncludePaths(compileAction.getSystemIncludeDirs()));
    assertThat(exception)
        .hasMessageThat()
        .isEqualTo(
            "The include path '/some/absolute/path/subdir' references "
                + "a path outside of the execution root.");
  }

  @Test
  public void testVerificationCatchesIncludeAbsolutePaths() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));

    useConfiguration();

    scratchRule(
        "test",
        "test",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test',",
        "           copts = ['-I/some/absolute/path/subdir'],",
        "           srcs = ['test.cc'])");

    CppCompileAction compileAction = getCompileAction("//test", "_objs/test/test.pic.o");
    ActionExecutionException exception =
        assertThrows(
            ActionExecutionException.class,
            () -> compileAction.verifyActionIncludePaths(compileAction.getSystemIncludeDirs()));
    assertThat(exception)
        .hasMessageThat()
        .isEqualTo(
            "The include path '/some/absolute/path/subdir' references "
                + "a path outside of the execution root.");
  }

  @Test
  public void testVerificationCatchesIquoteAbsolutePaths() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));

    useConfiguration();

    scratchRule(
        "test",
        "test",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test',",
        "           copts = ['-iquote', '/some/absolute/path/subdir'],",
        "           srcs = ['test.cc'])");

    CppCompileAction compileAction = getCompileAction("//test", "_objs/test/test.pic.o");
    ActionExecutionException exception =
        assertThrows(
            ActionExecutionException.class,
            () -> compileAction.verifyActionIncludePaths(compileAction.getSystemIncludeDirs()));
    assertThat(exception)
        .hasMessageThat()
        .isEqualTo(
            "The include path '/some/absolute/path/subdir' references "
                + "a path outside of the execution root.");
  }

  @Test
  public void testBuiltinCxxIncludeDirMetasyntax() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withCxxBuiltinIncludeDirectories(
                    "%workspace%/other_stuff/anotherdir",
                    "%crosstool_top%/toolchain/lib/gcc/what_u_want",
                    "%package(//a/b)%",
                    "%package(//c/d)%/e",
                    "%package(@@repo//f/g)%/h",
                    "%sysroot%/a/b"));
    writeHelloLibraryFiles(); // used just to obtain cc toolchain via toolchains (not legacy attr)

    RuleContext ruleContext = getRuleContext(getConfiguredTarget("//main:main"));
    CcToolchainProvider ccProvider = CppHelper.getToolchain(ruleContext);
    ImmutableList<PathFragment> cxxSystemIncludeDirs = ccProvider.getBuiltInIncludeDirectories();
    String crosstoolPath =
        AnalysisMock.get().isThisBazel()
            ? "external/bazel_tools/tools/cpp"
            : AnalysisMock.get().ccSupport().getMockCrosstoolPath();
    String packagePrefix = AnalysisMock.get().isThisBazel() ? "external/bazel_tools/" : "";
    assertThat(cxxSystemIncludeDirs)
        .containsAtLeast(
            PathFragment.create("other_stuff/anotherdir"),
            PathFragment.create(crosstoolPath + "/toolchain/lib/gcc/what_u_want"),
            PathFragment.create(packagePrefix + "a/b"),
            PathFragment.create(packagePrefix + "c/d/e"),
            PathFragment.create("external/repo/f/g/h"),
            PathFragment.create("/usr/grte/v1/a/b"));
  }

  /** Get the safe path strings for a list of paths to use in the build variables. */
  private static ImmutableSet<String> getSafePathStrings(Collection<PathFragment> paths) {
    ImmutableSet.Builder<String> result = ImmutableSet.builder();
    for (PathFragment path : paths) {
      result.add(path.getSafePathString());
    }
    return result.build();
  }

  private static CcToolchainVariables.Builder getBuildVariables() {
    CcToolchainVariables.Builder buildVariables = CcToolchainVariables.builder();
    buildVariables.addStringSequenceVariable(
        CompileBuildVariables.INCLUDE_PATHS.getVariableName(), ImmutableList.of());
    buildVariables.addStringSequenceVariable(
        CompileBuildVariables.QUOTE_INCLUDE_PATHS.getVariableName(), ImmutableList.of());
    buildVariables.addStringSequenceVariable(
        CompileBuildVariables.SYSTEM_INCLUDE_PATHS.getVariableName(), ImmutableList.of());
    buildVariables.addStringSequenceVariable(
        CompileBuildVariables.PREPROCESSOR_DEFINES.getVariableName(), ImmutableList.of());
    return buildVariables;
  }

  private static CcToolchainVariables.Builder getBuildVariables(
      CcCompilationContext ccCompilationContext) {
    CcToolchainVariables.Builder buildVariables = CcToolchainVariables.builder();
    buildVariables.addStringSequenceVariable(
        CompileBuildVariables.INCLUDE_PATHS.getVariableName(),
        getSafePathStrings(ccCompilationContext.getIncludeDirs()));
    buildVariables.addStringSequenceVariable(
        CompileBuildVariables.QUOTE_INCLUDE_PATHS.getVariableName(),
        getSafePathStrings(ccCompilationContext.getQuoteIncludeDirs()));
    buildVariables.addStringSequenceVariable(
        CompileBuildVariables.SYSTEM_INCLUDE_PATHS.getVariableName(),
        getSafePathStrings(ccCompilationContext.getSystemIncludeDirs()));
    buildVariables.addStringSequenceVariable(
        CompileBuildVariables.PREPROCESSOR_DEFINES.getVariableName(),
        Iterables.concat(
            ccCompilationContext.getDefines(), ccCompilationContext.getNonTransitiveDefines()));
    return buildVariables;
  }

  private void loadCcToolchainConfigLib() throws IOException {
    scratch.appendFile("tools/cpp/BUILD", "");
    scratch.overwriteFile(
        "tools/cpp/cc_toolchain_config_lib.bzl",
        ResourceLoader.readFromResources(
            TestConstants.RULES_CC_REPOSITORY_EXECROOT + "cc/cc_toolchain_config_lib.bzl"));
  }

  private CcToolchainFeatures getDefaultCcToolchainFeatures() throws Exception {
    loadCcToolchainConfigLib();
    scratch.overwriteFile(
        "default_crosstool_config/crosstool.bzl",
        """
        load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
        load("@rules_cc//cc/toolchains:cc_toolchain_config_info.bzl", "CcToolchainConfigInfo")
        load(
            "//tools/cpp:cc_toolchain_config_lib.bzl",
            "action_config",
            "feature",
            "flag_group",
            "flag_set",
            "tool",
            "tool_path",
        )
        def _impl(ctx):
            return cc_common.create_cc_toolchain_config_info(
                ctx = ctx,
                action_configs = [
                    action_config(
                        action_name = "preprocess-assemble",
                        tools = [tool(path = "/usr/bin/gcc")],
                    ),
                    action_config(
                        action_name = "assemble",
                        tools = [tool(path = "/usr/bin/as")],
                    ),
                    action_config(
                        action_name = "c++-compile",
                        tools = [tool(path = "/usr/bin/gcc")],
                        flag_sets = [
                            flag_set(flag_groups = [flag_group(flags = ["-c", "%{source_file}"])]),
                            flag_set(
                                flag_groups = [flag_group(
                                    expand_if_available = "legacy_compile_flags",
                                    iterate_over = "legacy_compile_flags",
                                    flags = ["-c", "%{source_file}"],
                                )],
                            ),
                            flag_set(
                                flag_groups = [flag_group(
                                    expand_if_available = "output_assembly_file",
                                    flags = ["-S"],
                                )],
                            ),
                            flag_set(
                                flag_groups = [flag_group(
                                    expand_if_available = "output_preprocess_file",
                                    flags = ["-E"],
                                )],
                            ),
                            flag_set(
                                flag_groups = [flag_group(
                                    expand_if_available = "output_file",
                                    flags = ["-o", "%{output_file}"]
                                )],
                            ),
                        ],
                    ),
                ],
                features = [
                    feature(name = "no_legacy_features"),
                    feature(
                        name = "include_paths",
                        flag_sets = [
                            flag_set(
                                actions = ["preprocess-assemble", "c-compile", "c++-compile", "c++-header-parsing", "c++-module-compile"],
                                flag_groups = [
                                    flag_group(
                                        iterate_over = "include_paths",
                                        flags = ["-I%{include_paths}"]
                                    ),
                                    flag_group(
                                        iterate_over = "quote_include_paths",
                                        flags = ["-iquote", "%{quote_include_paths}"],
                                    ),
                                    flag_group(
                                        iterate_over = "system_include_paths",
                                        flags = ["-isystem", "%{system_include_paths}"],
                                    ),
                                ],
                            ),
                        ],
                    ),
                    feature(
                        name = "preprocessor_defines",
                        flag_sets = [
                            flag_set(
                                actions = ["preprocess-assemble", "c-compile", "c++-compile", "c++-header-parsing", "c++-module-compile"],
                                flag_groups = [
                                    flag_group(
                                        iterate_over = "preprocessor_defines",
                                        flags = ["-D%{preprocessor_defines}"],
                                    ),
                                ],
                            )
                        ],
                    ),
                ],
                toolchain_identifier = "toolchain",
                host_system_name = "host",
                target_system_name = "target",
                target_cpu = "cpu",
                target_libc = "libc",
                compiler = "compiler",
            )

        cc_toolchain_config_rule = rule(implementation = _impl, provides = [CcToolchainConfigInfo])
        """);

    scratch.overwriteFile(
        "default_crosstool_config/BUILD",
        """
        load(":crosstool.bzl", "cc_toolchain_config_rule")
        load("//bazel_internal/test_rules/cc:ctf_rule.bzl", "cc_toolchain_features")
        cc_toolchain_features(name = "f", config = ":r")
        cc_toolchain_config_rule(name = "r")
        """);
    scratch.overwriteFile("bazel_internal/test_rules/cc/BUILD");
    scratch.overwriteFile(
        "bazel_internal/test_rules/cc/ctf_rule.bzl",
        """
        load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
        load("@rules_cc//cc/toolchains:cc_toolchain_config_info.bzl", "CcToolchainConfigInfo")
        MyInfo = provider()
        def _impl(ctx):
          return [MyInfo(f = cc_common.cc_toolchain_features(
                    toolchain_config_info = ctx.attr.config[CcToolchainConfigInfo],
                    tools_directory = "",
                  ))]
        cc_toolchain_features = rule(_impl, attrs = {"config":attr.label()})
        """);

    ConfiguredTarget target = getConfiguredTarget("//default_crosstool_config:f");
    assertThat(target).isNotNull();
    return (CcToolchainFeatures) getStarlarkProvider(target, "MyInfo").getValue("f");
  }

  private FeatureConfiguration getFeatureConfiguration(RuleContext ruleContext) throws Exception {
    CcToolchainFeatures toolchainFeatures = getDefaultCcToolchainFeatures();
    return toolchainFeatures.getFeatureConfiguration(
        ImmutableSet.<String>builder()
            .addAll(
                ImmutableSet.of(
                    "c++-compile",
                    "assemble",
                    "preprocess-assemble",
                    "include_paths",
                    "pic",
                    "preprocessor_defines"))
            .addAll(ruleContext.getFeatures())
            .build());
  }

  @Test
  public void testToolFromActionConfig() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.NO_LEGACY_FEATURES,
                    CppRuleClasses.PIC,
                    CppRuleClasses.SUPPORTS_PIC)
                .withActionConfigs(
                    CppActionNames.CPP_COMPILE,
                    CppActionNames.CPP_LINK_STATIC_LIBRARY,
                    CppActionNames.CPP_LINK_NODEPS_DYNAMIC_LIBRARY));
    useConfiguration();

    scratch.file(
        "test/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'test', srcs = ['test.cc'])");
    CppCompileAction compile = findAction("//test:test", "test.pic.o");
    assertThat(Joiner.on(" ").join(compile.getArguments())).contains("DUMMY_TOOL");
  }

  @Test
  public void testCppGetCompilerOptions() throws Exception {
    CcCompilationContext ccCompilationContext =
        createTestCcCompilationContext(
            /* includeDirs= */ ImmutableList.of(PathFragment.create("incdir")),
            /* quoteIncludeDirs= */ ImmutableList.of(PathFragment.create("quote")),
            /* defines= */ ImmutableList.of("HEAL_THE_WORLD"),
            /* declaredIncludeSrcs= */ NestedSetBuilder.emptySet(Order.STABLE_ORDER));

    Artifact source = getSourceArtifact("prank/prank.cc");
    Artifact output = getOutputArtifact("unused.o");
    RuleContext ruleContext = createDummyRuleContext();
    CppCompileActionBuilder action =
        getCompileActionBuilder(ruleContext, source)
            .setCcCompilationContext(ccCompilationContext)
            .setOutputs(output, getOutputArtifact("unused.d"), /* diagnosticsFile= */ null)
            .setFeatureConfiguration(getFeatureConfiguration(ruleContext))
            .setVariables(
                getBuildVariables(ccCompilationContext)
                    .addVariable(
                        CompileBuildVariables.SOURCE_FILE.getVariableName(),
                        source.getExecPathString())
                    .addVariable(
                        CompileBuildVariables.OUTPUT_FILE.getVariableName(),
                        output.getExecPathString())
                    .build());

    assertCompilerArgs(action.buildOrThrowIllegalStateException(), "quote", "incdir");
  }

  @Test
  public void testCppCompilerOptionsForAssembly() throws Exception {
    CcCompilationContext ccCompilationContext =
        createTestCcCompilationContext(
            /* includeDirs= */ ImmutableList.of(PathFragment.create("incdir")),
            /* quoteIncludeDirs= */ ImmutableList.of(PathFragment.create("quote")),
            /* defines= */ ImmutableList.of("HEAL_THE_WORLD"),
            /* declaredIncludeSrcs= */ NestedSetBuilder.emptySet(Order.STABLE_ORDER));

    Artifact source = getSourceArtifact("prank/prank.cc");
    Artifact output = getOutputArtifact("unused.s");
    RuleContext ruleContext = createDummyRuleContext();
    CppCompileActionBuilder action =
        getCompileActionBuilder(ruleContext, source)
            .setCcCompilationContext(ccCompilationContext)
            .setOutputs(getOutputArtifact("unused.s"), output, /* diagnosticsFile= */ null)
            .setVariables(
                getBuildVariables(ccCompilationContext)
                    .addVariable(
                        CompileBuildVariables.SOURCE_FILE.getVariableName(),
                        source.getExecPathString())
                    .addVariable("output_assembly_file", output.getExecPathString())
                    .addVariable(
                        CompileBuildVariables.OUTPUT_FILE.getVariableName(),
                        output.getExecPathString())
                    .build())
            .setFeatureConfiguration(getFeatureConfiguration(ruleContext));

    assertCompilerArgs(action.buildOrThrowIllegalStateException(), "quote", "incdir", "-S");
  }

  @Test
  public void testCppCompilerOptionsForPreprocessor() throws Exception {
    CcCompilationContext ccCompilationContext =
        createTestCcCompilationContext(
            /* includeDirs= */ ImmutableList.of(PathFragment.create("incdir")),
            /* quoteIncludeDirs= */ ImmutableList.of(PathFragment.create("quote")),
            /* defines= */ ImmutableList.of("HEAL_THE_WORLD"),
            /* declaredIncludeSrcs= */ NestedSetBuilder.emptySet(Order.STABLE_ORDER));
    Artifact source = getSourceArtifact("prank/prank.cc");
    Artifact output = getOutputArtifact("unused.ii");
    RuleContext ruleContext = createDummyRuleContext();
    CppCompileActionBuilder action =
        getCompileActionBuilder(ruleContext, source)
            .setCcCompilationContext(ccCompilationContext)
            .setOutputs(output, getOutputArtifact("unused.d"), /* diagnosticsFile= */ null)
            .setVariables(
                getBuildVariables(ccCompilationContext)
                    .addVariable(
                        CompileBuildVariables.SOURCE_FILE.getVariableName(),
                        source.getExecPathString())
                    .addVariable(
                        CompileBuildVariables.OUTPUT_PREPROCESS_FILE.getVariableName(),
                        output.getExecPathString())
                    .build())
            .setFeatureConfiguration(getFeatureConfiguration(ruleContext));

    assertCompilerArgs(action.buildOrThrowIllegalStateException(), "quote", "incdir", "-E");
  }

  @Test
  public void testCCompilerOptionsForPreprocessor() throws Exception {
    CcCompilationContext ccCompilationContext =
        createTestCcCompilationContext(
            /* includeDirs= */ ImmutableList.of(PathFragment.create("incdir")),
            /* quoteIncludeDirs= */ ImmutableList.of(PathFragment.create("quote")),
            /* defines= */ ImmutableList.of("HEAL_THE_WORLD"),
            /* declaredIncludeSrcs= */ NestedSetBuilder.emptySet(Order.STABLE_ORDER));

    Artifact source = getSourceArtifact("prank/prank.cc");
    Artifact output = getOutputArtifact("unused.i");
    RuleContext ruleContext = createDummyRuleContext();
    CppCompileActionBuilder action =
        getCompileActionBuilder(ruleContext, source)
            .setCcCompilationContext(ccCompilationContext)
            .setOutputs(output, getOutputArtifact("unused.d"), /* diagnosticsFile= */ null)
            .setVariables(
                getBuildVariables(ccCompilationContext)
                    .addVariable(
                        CompileBuildVariables.SOURCE_FILE.getVariableName(),
                        source.getExecPathString())
                    .addVariable(
                        CompileBuildVariables.OUTPUT_PREPROCESS_FILE.getVariableName(),
                        output.getExecPathString())
                    .build())
            .setFeatureConfiguration(getFeatureConfiguration(ruleContext));

    assertCompilerArgs(action.buildOrThrowIllegalStateException(), "quote", "incdir", "-E");
  }

  /** Tests that execution requirements are correctly propagated from the crosstool to actions. */
  @Test
  public void testExecutionRequirements() throws Exception {
    MockObjcSupport.setup(mockToolsConfig);
    MockObjcSupport.setupCcToolchainConfig(mockToolsConfig);
    invalidatePackages();
    useConfiguration(
        "--platforms=" + MockObjcSupport.DARWIN_X86_64,
        "--cpu=darwin_x86_64",
        "--dynamic_mode=off");
    scratch.file(
        "a/BUILD",
        "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
        "cc_binary(name='a', srcs=['a.cc'])");

    CppCompileAction compileAction = findAction("//a:a", "a.o");

    assertThat(compileAction.getExecutionInfo()).containsEntry("requires-darwin", "");
  }

  @Test
  public void testDotdPruningImpliesUnknownInputs() throws Exception {
    Artifact sourceArtifact = getSourceArtifact("foo/unknown-inputs.cc");
    Artifact outputArtifact = getOutputArtifact("unused.o");
    RuleContext ruleContext = createDummyRuleContext();
    CppCompileActionBuilder builder =
        getCompileActionBuilder(ruleContext, sourceArtifact)
            .setCcCompilationContext(EMPTY_CC_COMPILATION_CONTEXT)
            .setOutputs(outputArtifact, getOutputArtifact("unused.d"), /* diagnosticsFile= */ null)
            .setFeatureConfiguration(getFeatureConfiguration(ruleContext))
            .setShouldScanIncludes(false);
    assertThat(builder.buildOrThrowIllegalStateException().inputsKnown()).isFalse();
  }

  @Test
  public void testEstimateResourceConsumptionLocal() {
    assertThat(
            CppCompileAction.estimateResourceConsumptionLocal(
                true, CppCompileAction.CPP_COMPILE_MNEMONIC, OS.LINUX, 100))
        .isEqualTo(ResourceSet.createWithRamCpu(150, 1));
    assertThat(
            CppCompileAction.estimateResourceConsumptionLocal(
                true, CppCompileAction.CPP_COMPILE_MNEMONIC, OS.DARWIN, 100))
        .isEqualTo(ResourceSet.createWithRamCpu(150, 1));
    assertThat(
            CppCompileAction.estimateResourceConsumptionLocal(
                true, CppCompileAction.CPP_COMPILE_MNEMONIC, OS.DARWIN, 1000))
        .isEqualTo(ResourceSet.createWithRamCpu(780, 1));

    assertThat(
            CppCompileAction.estimateResourceConsumptionLocal(
                true, CppCompileAction.OBJC_COMPILE_MNEMONIC, OS.DARWIN, 100))
        .isEqualTo(ResourceSet.createWithRamCpu(100, 1));
    assertThat(
            CppCompileAction.estimateResourceConsumptionLocal(
                true, CppCompileAction.OBJC_COMPILE_MNEMONIC, OS.DARWIN, 1000))
        .isEqualTo(ResourceSet.createWithRamCpu(280, 1));

    // Default resourse sets
    assertThat(
            CppCompileAction.estimateResourceConsumptionLocal(
                true, CppCompileAction.CPP_COMPILE_MNEMONIC, OS.FREEBSD, 100))
        .isEqualTo(ResourceSet.createWithRamCpu(250, 1));
    assertThat(
            CppCompileAction.estimateResourceConsumptionLocal(
                true, CppCompileAction.CPP_COMPILE_MNEMONIC, OS.OPENBSD, 100))
        .isEqualTo(ResourceSet.createWithRamCpu(250, 1));
    assertThat(
            CppCompileAction.estimateResourceConsumptionLocal(
                true, CppCompileAction.CPP_COMPILE_MNEMONIC, OS.WINDOWS, 100))
        .isEqualTo(ResourceSet.createWithRamCpu(250, 1));
    assertThat(
            CppCompileAction.estimateResourceConsumptionLocal(
                true, CppCompileAction.CPP_COMPILE_MNEMONIC, OS.UNKNOWN, 100))
        .isEqualTo(ResourceSet.createWithRamCpu(250, 1));

    assertThat(
            CppCompileAction.estimateResourceConsumptionLocal(
                true, CppCompileAction.OBJC_COMPILE_MNEMONIC, OS.LINUX, 100))
        .isEqualTo(ResourceSet.createWithRamCpu(250, 1));
    assertThat(
            CppCompileAction.estimateResourceConsumptionLocal(
                true, CppCompileAction.OBJC_COMPILE_MNEMONIC, OS.UNKNOWN, 100))
        .isEqualTo(ResourceSet.createWithRamCpu(250, 1));

    assertThat(
            CppCompileAction.estimateResourceConsumptionLocal(
                false, CppCompileAction.OBJC_COMPILE_MNEMONIC, OS.DARWIN, 100))
        .isEqualTo(ResourceSet.createWithRamCpu(250, 1));
  }

  @Test
  public void allSpawnOutputsMandatoryExceptGcnoFile(@TestParameter boolean coverageEnabled)
      throws Exception {
    scratch.file(
        "foo/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'lib', srcs = ['lib.cc'])");
    useConfiguration("--collect_code_coverage=" + coverageEnabled);

    CppCompileAction compileAction = findAction("//foo:lib", "lib.o");
    ImmutableList<Artifact> discoveredInputs =
        compileAction.discoverInputs(createExecutionContextDiscoveringHeaders()).toList();
    assertThat(discoveredInputs).isEmpty();

    Spawn spawn =
        compileAction.createSpawn(
            getExecRoot(),
            compileAction.getArguments(),
            /* clientEnv= */ ImmutableMap.of(),
            PathMapper.NOOP,
            /* paramFileActionInput= */ null);
    assertThat(spawn.getOutputFiles()).containsExactlyElementsIn(compileAction.getOutputs());

    Optional<Artifact> gcnoFile =
        compileAction.getOutputs().stream()
            .filter(output -> output.getExtension().equals("gcno"))
            .findAny();

    if (coverageEnabled) {
      assertThat(gcnoFile).isPresent();
      assertThat(spawn.isMandatoryOutput(gcnoFile.get())).isFalse();
    } else {
      assertThat(gcnoFile).isEmpty();
    }

    for (Artifact output : compileAction.getOutputs()) {
      if (gcnoFile.isEmpty() || !output.equals(gcnoFile.get())) {
        assertWithMessage(output.prettyPrint()).that(spawn.isMandatoryOutput(output)).isTrue();
      }
    }
  }

  @Test
  public void discoverInputs_rediscoverAfterIncompleteExecution_discoversCorrectInputs()
      throws Exception {
    useConfiguration("--cc_include_scanning");
    scratch.file(
        "foo/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = ["cc_include_scanning"])

        cc_library(
            name = "dep",
            hdrs = ["dep.h"],
        )

        cc_library(
            name = "lib",
            hdrs = ["lib.h"],
            deps = [":dep"],
        )

        cc_library(
            name = "foo",
            srcs = ["foo.c"],
            deps = [":lib"],
        )
        """);
    scratch.file("foo/dep.h");
    scratch.file("foo/lib.h");
    scratch.file("foo/foo.cc");
    CppCompileAction compileAction = findAction("//foo", "foo.o");
    Artifact libHeader = getSourceArtifact("foo/lib.h");
    Artifact depHeader = getSourceArtifact("foo/dep.h");
    // Emulates the case when `lib.h` does not include `dep.h`.
    ActionExecutionContext discoveringLibOnly =
        createExecutionContextDiscoveringHeaders("foo/lib.h");
    compileAction.prepareInputDiscovery();
    // We only call discoverInputs, not beginExecution.
    assertThat(compileAction.discoverInputs(discoveringLibOnly).toList())
        .containsExactly(libHeader);
    assertThat(compileAction.getDiscoveredModules().toList()).isEmpty();
    // Emulates edit of `lib.h` to include `dep.h`.
    ActionExecutionContext discoveringLibAndDep =
        createExecutionContextDiscoveringHeaders("foo/lib.h", "foo/dep.h");

    compileAction.prepareInputDiscovery();
    ImmutableList<Artifact> discoveredInputs =
        compileAction.discoverInputs(discoveringLibAndDep).toList();

    assertThat(discoveredInputs).containsExactly(libHeader, depHeader);
    assertThat(compileAction.getDiscoveredModules().toList()).isEmpty();
  }

  @Test
  public void discoverInputs_generatedPrunableHeader_isDeclaredAndDiscovered() throws Exception {
    useConfiguration("--features=cc_include_scanning", "--cc_include_scanning");
    RuleContext ruleContext = createDummyRuleContext();
    // A generated (output-directory) header, e.g. a header from a generated/symlinked sysroot
    // provided by the toolchain via its prunable headers.
    Artifact generatedHeader = getBinArtifactWithNoOwner("sysroot/usr/include/features.h");
    CppCompileActionBuilder builder =
        new CppCompileActionBuilder(
                ruleContext,
                CppHelper.getToolchain(ruleContext),
                ruleContext.getConfiguration(),
                TestConstants.CPP_TOOLCHAIN_TYPE)
            .setCcCompilationContext(EMPTY_CC_COMPILATION_CONTEXT)
            .setSourceFile(getSourceArtifact("foo/bar.cc"))
            .setFeatureConfiguration(getFeatureConfiguration(ruleContext))
            .setAdditionalPrunableHeaders(
                NestedSetBuilder.<Artifact>stableOrder().add(generatedHeader).build())
            .setVariables(
                getBuildVariables()
                    .addVariable(CompileBuildVariables.SOURCE_FILE.getVariableName(), "foo/bar.cc")
                    .build())
            .setOutputs(
                getBinArtifactWithNoOwner("foo/bar.o"),
                getBinArtifactWithNoOwner("foo/bar.d"),
                /* diagnosticsFile= */ null);
    CppCompileAction action = builder.buildAndVerify();
    assertThat(action.shouldScanIncludes()).isTrue();

    // The include scanner only resolves a discovered header that lives under the output directory
    // if it is a "declared" header in the IncludeScanningHeaderData;
    // createExecutionContextDiscoveringHeaders looks the header up via getHeaderArtifact() and
    // fails if it is missing. This therefore only succeeds because the generated prunable header
    // was registered as a declared header.
    ActionExecutionContext actionExecutionContext =
        createExecutionContextDiscoveringHeaders(generatedHeader.getExecPathString());
    action.prepareInputDiscovery();
    assertThat(action.discoverInputs(actionExecutionContext).toList())
        .containsExactly(generatedHeader);
  }

  @Test
  public void build_withoutGeneratedPrunableHeaders_prunableHeadersRemainEmpty() throws Exception {
    useConfiguration("--features=cc_include_scanning", "--cc_include_scanning");
    RuleContext ruleContext = createDummyRuleContext();
    CcToolchainProvider toolchain = CppHelper.getToolchain(ruleContext);
    // Standard mock toolchain has only source artifacts in compiler_files.
    assertThat(toolchain.getGeneratedCompilerFiles().toList()).isEmpty();

    CppCompileActionBuilder builder =
        new CppCompileActionBuilder(
                ruleContext,
                toolchain,
                ruleContext.getConfiguration(),
                TestConstants.CPP_TOOLCHAIN_TYPE)
            .setCcCompilationContext(EMPTY_CC_COMPILATION_CONTEXT)
            .setSourceFile(getSourceArtifact("foo/bar.cc"))
            .setFeatureConfiguration(getFeatureConfiguration(ruleContext))
            .setVariables(
                getBuildVariables()
                    .addVariable(CompileBuildVariables.SOURCE_FILE.getVariableName(), "foo/bar.cc")
                    .build())
            .setOutputs(
                getBinArtifactWithNoOwner("foo/bar.o"),
                getBinArtifactWithNoOwner("foo/bar.d"),
                /* diagnosticsFile= */ null);
    CppCompileAction action = builder.buildAndVerify();
    assertThat(action.shouldScanIncludes()).isTrue();
    // Verify that prunable headers remain empty rather than folding in all source compiler_files.
    assertThat(action.getAdditionalPrunableHeadersForTesting().toList()).isEmpty();
  }

  @Test
  public void discoverInputs_rediscoverAfterIncompleteExecution_updatesDiscoveredModules()
      throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(MockCcSupport.HEADER_MODULES_FEATURES));
    useConfiguration("--cc_include_scanning");
    scratch.file(
        "foo/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = [
            "cc_include_scanning",
            "use_header_modules",
            "header_modules",
        ])

        cc_library(
            name = "dep",
            hdrs = ["dep.h"],
        )

        cc_library(
            name = "lib",
            hdrs = [
                "lib.h",
                "lib2.h",
            ],
            deps = [":dep"],
        )

        cc_library(
            name = "foo",
            hdrs = ["foo.h"],
            deps = [":lib"],
        )
        """);
    CppCompileAction compileAction =
        (CppCompileAction) getGeneratingAction(findOutputArtifact("//foo", "foo.pcm"));
    DerivedArtifact libModule = findOutputArtifact("//foo:lib", "lib.pcm");
    DerivedArtifact depModule = findOutputArtifact("//foo:dep", "dep.pcm");
    Artifact libHeader = getSourceArtifact("foo/lib.h");
    // Emulates the case when `lib{,2}.h` does not include `dep.h`.
    injectActionExecutionValuesWithDiscoveredModules(
        ImmutableMap.of(libModule, ImmutableList.of(), depModule, ImmutableList.of()));
    ActionExecutionContext actionExecutionContext =
        createExecutionContextDiscoveringHeaders("foo/lib.h");
    compileAction.prepareInputDiscovery();
    // We only call discoverInputs, not beginExecution.
    assertThat(compileAction.discoverInputs(actionExecutionContext).toList())
        .containsExactly(libHeader, libModule);
    assertThat(compileAction.getDiscoveredModules().toList()).containsExactly(libModule);
    // Emulates a change to `lib2.h` to include `dep.h`.
    injectActionExecutionValuesWithDiscoveredModules(
        ImmutableMap.of(libModule, ImmutableList.of(depModule), depModule, ImmutableList.of()));

    compileAction.prepareInputDiscovery();
    ImmutableList<Artifact> discoveredInputs =
        compileAction.discoverInputs(actionExecutionContext).toList();

    assertThat(discoveredInputs).containsExactly(libHeader, libModule, depModule);
    assertThat(compileAction.getDiscoveredModules().toList()).containsExactly(libModule, depModule);
  }

  @Test
  public void getInputFilesForExtraAction_filtersUndeclaredHeadersWhenNoDotdFile()
      throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(MockCcSupport.HEADER_MODULES_FEATURES));
    useConfiguration("--nocc_dotd_files", "--cc_include_scanning");
    scratch.file(
        "foo/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = [
            "cc_include_scanning",
            "use_header_modules",
            "header_modules",
        ])

        cc_library(
            name = "dep",
            hdrs = ["dep.h"],
        )

        cc_library(
            name = "undeclared",
            hdrs = ["undeclared.h"],
            deps = [":dep"],
        )

        cc_library(
            name = "lib",
            hdrs = [
                "lib.h",
                "lib2.h",
            ],
            deps = [":dep"],
        )

        cc_library(
            name = "foo",
            srcs = ["foo.cc"],
            deps = [":lib"],
        )
        """);
    scratch.file("foo/dep.h");
    scratch.file("foo/undeclared.h");
    scratch.file("foo/lib.h");
    scratch.file("foo/lib2.h");
    scratch.file("foo/foo.cc");
    CppCompileAction compileAction = findAction("//foo", "foo.o");
    assertThat(compileAction.getDotdFile()).isNull();
    DerivedArtifact libModule = findOutputArtifact("//foo:lib", "lib.pcm");
    DerivedArtifact depModule = findOutputArtifact("//foo:dep", "dep.pcm");
    Artifact libHeader = getSourceArtifact("foo/lib.h");
    Artifact depHeader = getSourceArtifact("foo/dep.h");
    Artifact undeclaredHeader = getSourceArtifact("foo/undeclared.h");
    injectActionExecutionValuesWithDiscoveredModules(
        ImmutableMap.of(libModule, ImmutableList.of(), depModule, ImmutableList.of()));

    Executor executor =
        new BlazeExecutor(
            fileSystem,
            getExecRoot(),
            reporter,
            new ManualClock(),
            BugReporter.defaultInstance(),
            FakeOptions.ofDefaults(BuildLanguageOptions.class, ExecutionOptions.class),
            ModuleActionContextRegistry.builder()
                .register(
                    CppIncludeScanningContext.class,
                    (action, context, includeScanningHeaderData) -> {
                      List<Artifact> result = new ArrayList<>();
                      result.add(
                          checkNotNull(
                              includeScanningHeaderData.getHeaderArtifact(
                                  PathFragment.create("foo/lib.h"))));
                      if (includeScanningHeaderData.isLegalHeader(undeclaredHeader)) {
                        result.add(undeclaredHeader);
                        result.add(
                            checkNotNull(
                                includeScanningHeaderData.getHeaderArtifact(
                                    PathFragment.create("foo/dep.h"))));
                      }
                      return result;
                    })
                .build(),
            SpawnStrategyRegistry.builder().build());
    ActionExecutionContext actionExecutionContext =
        ActionsTestUtil.createContextForInputDiscovery(
            executor,
            NullEventHandler.INSTANCE,
            actionKeyContext,
            new FileOutErr(),
            getExecRoot(),
            new SkyFunctionEnvironmentForTesting(NullEventHandler.INSTANCE, skyframeExecutor),
            DiscoveredModulesPruner.DEFAULT);

    compileAction.prepareInputDiscovery();
    assertThat(compileAction.discoverInputs(actionExecutionContext).toList())
        .containsExactly(libHeader, libModule);

    ImmutableList<Artifact> extraActionInputs =
        compileAction.getInputFilesForExtraAction(actionExecutionContext).toList();
    assertThat(extraActionInputs).containsAtLeast(libHeader, libModule);
    assertThat(extraActionInputs).doesNotContain(undeclaredHeader);
    assertThat(extraActionInputs).doesNotContain(depHeader);
    assertThat(extraActionInputs).doesNotContain(depModule);
    assertThat(compileAction.getArguments())
        .contains("module_file:" + libModule.getExecPathString());
    assertThat(compileAction.getArguments())
        .doesNotContain("module_file:" + depModule.getExecPathString());
  }

  @Test
  public void getInputFilesForExtraAction_preservesTopLevelModulesFromDiscoverInputs()
      throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(MockCcSupport.HEADER_MODULES_FEATURES));
    useConfiguration("--cc_include_scanning");
    scratch.file(
        "foo/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = [
            "cc_include_scanning",
            "use_header_modules",
            "header_modules",
        ])

        cc_library(
            name = "dep",
            hdrs = ["dep.h"],
        )

        cc_library(
            name = "lib",
            hdrs = ["lib.h"],
            deps = [":dep"],
        )

        cc_library(
            name = "foo",
            srcs = ["foo.cc"],
            deps = [":lib"],
        )
        """);
    scratch.file("foo/dep.h");
    scratch.file("foo/lib.h");
    scratch.file("foo/foo.cc");
    CppCompileAction compileAction = findAction("//foo", "foo.o");
    DerivedArtifact libModule = findOutputArtifact("//foo:lib", "lib.pcm");
    DerivedArtifact depModule = findOutputArtifact("//foo:dep", "dep.pcm");
    Artifact libHeader = getSourceArtifact("foo/lib.h");
    Artifact depHeader = getSourceArtifact("foo/dep.h");
    injectActionExecutionValuesWithDiscoveredModules(
        ImmutableMap.of(libModule, ImmutableList.of(), depModule, ImmutableList.of()));

    compileAction.prepareInputDiscovery();
    assertThat(
            compileAction
                .discoverInputs(createExecutionContextDiscoveringHeaders("foo/lib.h"))
                .toList())
        .containsExactly(libHeader, libModule);

    ImmutableList<Artifact> extraActionInputs =
        compileAction
            .getInputFilesForExtraAction(
                createExecutionContextDiscoveringHeaders("foo/lib.h", "foo/dep.h"))
            .toList();

    assertThat(extraActionInputs).containsExactly(libHeader, depHeader, libModule, depModule);
    assertThat(compileAction.getArguments())
        .contains("module_file:" + libModule.getExecPathString());
    assertThat(compileAction.getArguments())
        .doesNotContain("module_file:" + depModule.getExecPathString());
  }

  @Test
  public void getInputFilesForExtraAction_setsTopLevelModulesWhenUnset() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(MockCcSupport.HEADER_MODULES_FEATURES));
    useConfiguration("--cc_include_scanning");
    scratch.file(
        "foo/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        package(features = [
            "cc_include_scanning",
            "use_header_modules",
            "header_modules",
        ])

        cc_library(
            name = "dep",
            hdrs = ["dep.h"],
        )

        cc_library(
            name = "lib",
            hdrs = ["lib.h"],
            deps = [":dep"],
        )

        cc_library(
            name = "foo",
            srcs = ["foo.cc"],
            deps = [":lib"],
        )
        """);
    scratch.file("foo/dep.h");
    scratch.file("foo/lib.h");
    scratch.file("foo/foo.cc");
    CppCompileAction compileAction = findAction("//foo", "foo.o");
    DerivedArtifact libModule = findOutputArtifact("//foo:lib", "lib.pcm");
    DerivedArtifact depModule = findOutputArtifact("//foo:dep", "dep.pcm");
    Artifact libHeader = getSourceArtifact("foo/lib.h");
    injectActionExecutionValuesWithDiscoveredModules(
        ImmutableMap.of(libModule, ImmutableList.of(), depModule, ImmutableList.of()));

    ImmutableList<Artifact> extraActionInputs =
        compileAction
            .getInputFilesForExtraAction(createExecutionContextDiscoveringHeaders("foo/lib.h"))
            .toList();

    assertThat(extraActionInputs).containsExactly(libHeader, libModule);
    assertThat(compileAction.getArguments())
        .contains("module_file:" + libModule.getExecPathString());
    assertThat(compileAction.getArguments())
        .doesNotContain("module_file:" + depModule.getExecPathString());
  }

  @Test
  public void commentedActionIsDistinguishable() throws Exception {
    CcCompilationContext ccCompilationContext =
        createTestCcCompilationContext(
            /* includeDirs= */ ImmutableList.of(PathFragment.create("incdir")),
            /* quoteIncludeDirs= */ ImmutableList.of(PathFragment.create("quote")),
            /* defines= */ ImmutableList.of("HEAL_THE_WORLD"),
            /* declaredIncludeSrcs= */ NestedSetBuilder.emptySet(Order.STABLE_ORDER));
    Artifact source = getSourceArtifact("unused.cc");
    Artifact output = getOutputArtifact("unused.ii");
    RuleContext ruleContext = createDummyRuleContext();
    CppCompileActionBuilder basic =
        getCompileActionBuilder(ruleContext, source)
            .setCcCompilationContext(ccCompilationContext)
            .setOutputs(output, getOutputArtifact("unused.d"), /* diagnosticsFile= */ null)
            .setFeatureConfiguration(getFeatureConfiguration(ruleContext));

    CppCompileActionBuilder commented =
        new CppCompileActionBuilder(basic).setProgressMessagePrefix("This is a different action");

    String basicProgressMessage = basic.buildAndVerify().getProgressMessage();
    String commentedProgressMessage = commented.buildAndVerify().getProgressMessage();
    assertThat(basicProgressMessage).isNotEqualTo(commentedProgressMessage);
    assertThat(basicProgressMessage).contains("unused.cc");

    // Will look like "This is a different action: Compiling unused.cc"
    // As this is only used in logs and as cache keys, asserting on the exact message is brittle.
    assertThat(commentedProgressMessage).contains("This is a different action:");
    assertThat(commentedProgressMessage).contains(basicProgressMessage);
  }

  private void injectActionExecutionValuesWithDiscoveredModules(
      ImmutableMap<DerivedArtifact, ImmutableList<DerivedArtifact>> discoveredModules) {
    discoveredModules.forEach(
        (output, moduleDeps) -> {
          // In order for injection to overwrite existing values and not be pruned away, the old and
          // new values need to compare unequal. Since ActionExecutionValue equality is not affected
          // by discovered modules, derive an output digest from them.
          Fingerprint fp = new Fingerprint();
          moduleDeps.stream().map(Artifact::getPath).forEach(fp::addPath);
          byte[] digest = fp.digestAndReset();
          skyframeExecutor
              .getDifferencerForTesting()
              .inject(
                  output.getGeneratingActionKey(),
                  Delta.justNew(
                      ActionExecutionValue.create(
                          ImmutableMap.of(
                              output, FileArtifactValue.createForRemoteFile(digest, 123, 456)),
                          /* treeArtifactData= */ ImmutableMap.of(),
                          /* richArtifactData= */ null,
                          NestedSetBuilder.wrap(Order.STABLE_ORDER, moduleDeps))));
        });
  }

  private ActionExecutionContext createExecutionContextDiscoveringHeaders(String... headers)
      throws AbruptExitException {
    Executor executor =
        new BlazeExecutor(
            fileSystem,
            getExecRoot(),
            reporter,
            new ManualClock(),
            BugReporter.defaultInstance(),
            FakeOptions.ofDefaults(BuildLanguageOptions.class, ExecutionOptions.class),
            ModuleActionContextRegistry.builder()
                .register(
                    CppIncludeScanningContext.class,
                    (action, actionExecutionContext, includeScanningHeaderData) -> {
                      List<Artifact> result = new ArrayList<>();
                      for (String header : headers) {
                        result.add(
                            checkNotNull(
                                includeScanningHeaderData.getHeaderArtifact(
                                    PathFragment.create(header)),
                                "Missing header data for: %s",
                                header));
                      }
                      return result;
                    })
                .build(),
            SpawnStrategyRegistry.builder().build());

    return ActionsTestUtil.createContextForInputDiscovery(
        executor,
        NullEventHandler.INSTANCE,
        actionKeyContext,
        new FileOutErr(),
        getExecRoot(),
        new SkyFunctionEnvironmentForTesting(NullEventHandler.INSTANCE, skyframeExecutor),
        DiscoveredModulesPruner.DEFAULT);
  }

  private static CppCompileActionBuilder getCompileActionBuilder(
      RuleContext ruleContext, Artifact source) throws RuleErrorException {
    return new CppCompileActionBuilder(
            ruleContext,
            CppHelper.getToolchain(ruleContext),
            ruleContext.getConfiguration(),
            TestConstants.CPP_TOOLCHAIN_TYPE)
        .setSourceFile(source);
  }

  private static void assertCompilerArgs(
      Action action, String quoteInclude, String include, String... additionalArgs)
      throws ActionExecutionException, CommandLineExpansionException {
    CppCompileAction compileAction = (CppCompileAction) action;
    List<String> argv = compileAction.getCompilerOptions();
    assertThat(argv).contains("-DHEAL_THE_WORLD");
    int index = argv.indexOf(quoteInclude);
    assertThat(argv).contains(quoteInclude);
    assertThat(index != -1).isTrue();
    assertThat(argv.get(index - 1)).isEqualTo("-iquote");
    assertThat(argv).contains("-I" + include);

    for (String arg : additionalArgs) {
      assertThat(argv).contains(arg);
    }

    /*
     * LANG and LC_CTYPE could affect the way that GCC interprets characters in string
     * literals.  So they'd better be nailed down.
     */
    if (AnalysisMock.get().isThisBazel()) {
      assertThat(compileAction.getIncompleteEnvironmentForTesting())
          .containsEntry("LC_CTYPE", "C.UTF-8");
      assertThat(compileAction.getIncompleteEnvironmentForTesting()).doesNotContainKey("LANG");
    } else {
      assertThat(compileAction.getIncompleteEnvironmentForTesting()).containsEntry("LANG", "en_US");
      assertThat(compileAction.getIncompleteEnvironmentForTesting()).doesNotContainKey("LC_CTYPE");
    }
  }

  private Artifact getOutputArtifact(String relpath) {
    return ActionsTestUtil.createArtifactWithRootRelativePath(
        getTargetConfiguration().getBinDirectory(),
        getTargetConfiguration().getBinFragment().getRelative(relpath));
  }

  private boolean usePicForBinaries(ConfiguredTarget configuredTarget) throws Exception {
    SpawnAction cppLinkAction =
        (SpawnAction)
            ((RuleConfiguredTarget) configuredTarget)
                .getActions().stream()
                    .filter(
                        a ->
                            a.getMnemonic().equals("CppLink")
                                || a.getMnemonic().equals("CppArchive"))
                    .findFirst()
                    .get();
    return ActionsTestUtil.baseArtifactNames(cppLinkAction.getInputs()).contains("main.pic.o");
  }

  /**
   * A mock crosstool feature configuration. This allows for easier writing of unit tests isolated
   * from the inner workings of crosstool feature sets.
   *
   * <p>For example, instead of setting up a fully defined feature in crosstool configuration which
   * conditionally sets environment variables for specific actions, one can use this class to mock
   * an "always on" feature (which always adds a certain environment variable).
   */
  private static class MockFeatureConfiguration extends FeatureConfiguration {
    private final boolean includeFakeFeature;
    private final boolean includeFakeRequirements;
    private final ImmutableList<String> fakeCommandLine;

    /**
     * @param includeFakeFeature if true, adds a "foo=bar" environment variable to every action
     * @param includeFakeRequirements requirements added to every tool
     * @param fakeCommandLine to be returned by {@link FeatureConfiguration#getCommandLine(String,
     *     CcToolchainVariables)}
     */
    MockFeatureConfiguration(
        boolean includeFakeFeature,
        boolean includeFakeRequirements,
        ImmutableList<String> fakeCommandLine) {
      this.includeFakeFeature = includeFakeFeature;
      this.includeFakeRequirements = includeFakeRequirements;
      this.fakeCommandLine = fakeCommandLine;
    }

    @Override
    public ImmutableMap<String, String> getEnvironmentVariables(
        String action, CcToolchainVariables variables, PathMapper pathMapper) {
      if (includeFakeFeature) {
        return ImmutableMap.of("foo", "bar");
      } else {
        return ImmutableMap.of();
      }
    }

    @Override
    public String getToolPathForAction(String actionName) {
      return "tool_path";
    }

    @Override
    public ImmutableSet<String> getToolRequirementsForAction(String actionName) {
      return includeFakeRequirements
          ? ImmutableSet.of("requirement-a", "requirement-b")
          : ImmutableSet.of();
    }

    @Override
    public List<String> getCommandLine(String action, CcToolchainVariables variables) {
      return fakeCommandLine;
    }

    @Override
    public ImmutableList<Pair<String, List<String>>> getPerFeatureExpansions(
        String action, CcToolchainVariables variables, PathMapper pathMapper) {
      return ImmutableList.of(Pair.of("mock_feature", getCommandLine(action, variables)));
    }

    @Override
    public boolean actionIsConfigured(String actionName) {
      return true;
    }
  }
}
