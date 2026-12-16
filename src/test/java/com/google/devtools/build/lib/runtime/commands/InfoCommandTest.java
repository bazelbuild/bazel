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

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static java.nio.charset.StandardCharsets.UTF_8;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Lists;
import com.google.common.truth.Correspondence;
import com.google.devtools.build.lib.analysis.config.AutoCpuConverter;
import com.google.devtools.build.lib.analysis.util.AnalysisMock;
import com.google.devtools.build.lib.authandtls.credentialhelper.CredentialModule;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.packages.Attribute;
import com.google.devtools.build.lib.packages.BuildType;
import com.google.devtools.build.lib.packages.ProtoUtils;
import com.google.devtools.build.lib.packages.RuleClass;
import com.google.devtools.build.lib.packages.util.MockToolsConfig;
import com.google.devtools.build.lib.query2.proto.proto2api.Build;
import com.google.devtools.build.lib.query2.proto.proto2api.Build.AllowedRuleClassInfo;
import com.google.devtools.build.lib.query2.proto.proto2api.Build.AttributeDefinition;
import com.google.devtools.build.lib.query2.proto.proto2api.Build.BuildLanguage;
import com.google.devtools.build.lib.query2.proto.proto2api.Build.RuleDefinition;
import com.google.devtools.build.lib.runtime.BlazeCommandDispatcher;
import com.google.devtools.build.lib.runtime.BlazeCommandResult;
import com.google.devtools.build.lib.runtime.commands.info.InfoItemHandler;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.util.ExitCode;
import com.google.devtools.build.lib.util.SimpleLogHandler;
import com.google.devtools.build.lib.util.io.RecordingOutErr;
import com.google.protobuf.ExtensionRegistry;
import java.io.IOException;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** A test for {@link InfoCommand}. */
@RunWith(JUnit4.class)
public class InfoCommandTest {
  private InfoCommand info;
  private Scratch scratch = new Scratch();
  private BlazeCommandDispatcher dispatcher;
  private RecordingOutErr outErr = new RecordingOutErr();

  // The defaults established in BuildIntegrationTestCase are not applicable
  // here because we're going through the dispatcher (i.e. command-line
  // interface), not directly to the BuildTool.
  private static List<String> command(String cmd, String... args) {
    List<String> result = Lists.newArrayList(cmd);
    // Set host platform to avoid using the default value which only works for Bazel.
    result.add("--host_platform=" + TestConstants.PLATFORM_LABEL);
    if (AnalysisMock.get().isThisBazel()) {
      result.add("--override_repository=bazel_tools=embedded_tools");
      // InfoCommandTest uses an in-memory Scratch filesystem, which does not support OS file locks
      // used by BazelRepositoryModule's repo contents cache.
      result.add("--repo_contents_cache=");
    }
    Collections.addAll(result, args);
    return result;
  }

  private static class FakeInfoItemHandler implements InfoItemHandler {
    final Map<String, byte[]> infoItemsMap = new HashMap<>();

    @Override
    public void addInfoItem(String key, byte[] value) {
      infoItemsMap.put(key, value);
    }

    @Override
    public void close() throws IOException {}

    ImmutableMap<String, String> getInfoItemsValueInStringMap() {
      ImmutableMap.Builder<String, String> infoItemsValueInStringMapBuilder =
          ImmutableMap.builder();
      for (var entry : infoItemsMap.entrySet()) {
        infoItemsValueInStringMapBuilder.put(entry.getKey(), new String(entry.getValue(), UTF_8));
      }
      return infoItemsValueInStringMapBuilder.buildOrThrow();
    }

    ImmutableMap<String, byte[]> getInfoItemsValueInByteArrayMap() {
      return ImmutableMap.copyOf(infoItemsMap);
    }
  }

  private final Correspondence<String, String> regexCorrespondence =
      Correspondence.from(String::matches, "matches regex");

  private FakeInfoItemHandler fakeInfoItemHandler;

  @Before
  public final void setupInfoCommandAndDispatcher() {
    fakeInfoItemHandler = new FakeInfoItemHandler();
    this.info = new InfoCommand((env, ininfoItemOutputType, printKeys) -> fakeInfoItemHandler);
    this.dispatcher =
        BlazeDispatchTester.newDispatcher(
            scratch,
            directories ->
                AnalysisMock.get().isThisBazel()
                    ? ImmutableList.of(
                        new CredentialModule(),
                        AnalysisMock.get().getBazelRepositoryModule(directories))
                    : ImmutableList.of(),
            info);
  }

  @Before
  public final void setUpToolsPackagesMock() throws Exception {
    MockToolsConfig mockToolsConfig =
        new MockToolsConfig(scratch.dir(LabelConstants.MAIN_REPO_DIR_NAME));
    AnalysisMock.get().setupMockClient(mockToolsConfig);
    if (AnalysisMock.get().isThisBazel()) {
      AnalysisMock.get().setupMockToolsRepository(mockToolsConfig);
    }
  }

  @Before
  public void setUpLogHandler() {
    System.setProperty(
        "com.google.devtools.build.lib.util.LogHandlerQuerier.class",
        SimpleLogHandler.HandlerQuerier.class.getName());
  }

  private static String outputPathPrefix() {
    return "/output_base/execroot/"
        + LabelConstants.MAIN_REPO_DIR_NAME
        + "/"
        + TestConstants.PRODUCT_NAME
        + "-out";
  }

  private static String defaultCpu() throws Exception {
    return new AutoCpuConverter().convert("");
  }

  @Test
  public void testDisplaysPathInformation() throws Exception {
    BlazeCommandResult result = dispatcher.exec(command("info"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    ImmutableMap<String, String> actualInfoItems =
        fakeInfoItemHandler.getInfoItemsValueInStringMap();

    assertThat(actualInfoItems).containsEntry("release", "development version\n");
    assertThat(actualInfoItems)
        .containsEntry("workspace", "/" + LabelConstants.MAIN_REPO_DIR_NAME + "\n");

    assertThat(actualInfoItems).containsEntry("install_base", "/install_base\n");
    assertThat(actualInfoItems).containsEntry("output_base", "/output_base\n");
    assertThat(actualInfoItems)
        .containsEntry(
            "execution_root", "/output_base/execroot/" + LabelConstants.MAIN_REPO_DIR_NAME + "\n");
    assertThat(actualInfoItems).containsEntry("output_path", outputPathPrefix() + "\n");

    assertThat(actualInfoItems).containsEntry("server_pid", ProcessHandle.current().pid() + "\n");

    String cpu = defaultCpu();
    assertThat(actualInfoItems)
        .containsEntry(
            TestConstants.PRODUCT_NAME + "-bin",
            outputPathPrefix() + "/" + cpu + "-fastbuild/bin\n");
    // The OR clause is there to support --incompatible_merge_genfiles_directory
    assertThat(actualInfoItems)
        .comparingValuesUsing(regexCorrespondence)
        .containsEntry(
            TestConstants.PRODUCT_NAME + "-genfiles",
            outputPathPrefix() + "/" + cpu + "-fastbuild/(bin|genfiles)\n");
    assertThat(actualInfoItems)
        .containsEntry(
            TestConstants.PRODUCT_NAME + "-testlogs",
            outputPathPrefix() + "/" + cpu + "-fastbuild/testlogs\n");
  }

  @Test
  public void testDisplayPathInformationRespectConfig() throws Exception {
    BlazeCommandResult result =
        dispatcher.exec(
            command("info", "-c", "opt", "--compiler", "gcc-4.4.0", "--cpu", "k8"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    ImmutableMap<String, String> actualInfoItems =
        fakeInfoItemHandler.getInfoItemsValueInStringMap();

    assertThat(actualInfoItems)
        .containsEntry(TestConstants.PRODUCT_NAME + "-bin", outputPathPrefix() + "/k8-opt/bin\n");

    // The OR clause is there to support --incompatible_merge_genfiles_directory
    assertThat(actualInfoItems)
        .comparingValuesUsing(regexCorrespondence)
        .containsEntry(
            TestConstants.PRODUCT_NAME + "-genfiles",
            outputPathPrefix() + "/k8-opt/(bin|genfiles)\n");

    assertThat(actualInfoItems)
        .comparingValuesUsing(regexCorrespondence)
        .containsEntry("max-heap-size", "\\d+[KMG]?B\n");
    assertThat(actualInfoItems)
        .comparingValuesUsing(regexCorrespondence)
        .containsEntry("used-heap-size", "\\d+[KMG]?B\n");
    assertThat(actualInfoItems)
        .comparingValuesUsing(regexCorrespondence)
        .containsEntry("committed-heap-size", "\\d+[KMG]?B\n");
    assertThat(actualInfoItems).containsEntry("package_path", "%workspace%\n");
  }

  @Test
  public void testDisplayOneValidValue() throws Exception {
    // info "server_pid"
    BlazeCommandResult result = dispatcher.exec(command("info", "server_pid"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    ImmutableMap<String, String> actualInfoItems =
        fakeInfoItemHandler.getInfoItemsValueInStringMap();
    assertThat(actualInfoItems).containsEntry("server_pid", ProcessHandle.current().pid() + "\n");
  }

  @Test
  public void testDisplayWithOneInvalidValue() throws Exception {
    // info "unknown"
    BlazeCommandResult result = dispatcher.exec(command("info", "unknown"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(outErr.errAsLatin1()).contains("unknown key(s): 'unknown'");
    assertThat(fakeInfoItemHandler.getInfoItemsValueInStringMap()).isEmpty();
  }

  @Test
  public void testDisplayMultipleValidValues() throws Exception {
    // info "server_pid" "package_path"
    BlazeCommandResult result =
        dispatcher.exec(command("info", "server_pid", "package_path"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);

    ImmutableMap<String, String> actualInfoItems =
        fakeInfoItemHandler.getInfoItemsValueInStringMap();
    assertThat(actualInfoItems).containsEntry("server_pid", ProcessHandle.current().pid() + "\n");
    assertThat(actualInfoItems).containsEntry("package_path", "%workspace%\n");
  }

  @Test
  public void testDisplayOneValidValuesAndTwoInvalidValues() throws Exception {
    // info "server_pid" "unknown" "foo"
    BlazeCommandResult result =
        dispatcher.exec(command("info", "server_pid", "unknown", "foo"), "test", outErr);
    ImmutableMap<String, String> actualInfoItems =
        fakeInfoItemHandler.getInfoItemsValueInStringMap();
    assertThat(result.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);

    assertThat(actualInfoItems).containsEntry("server_pid", ProcessHandle.current().pid() + "\n");
    assertThat(outErr.errAsLatin1()).contains("unknown key(s): 'unknown', 'foo'");
  }

  @Test
  public void ignoresUnusedStarlarkOption() throws Exception {
    BlazeCommandResult result =
        dispatcher.exec(
            command("info", "--//some/starlark:option=foo", "--no//foo:bar", "server_pid"),
            "test",
            outErr);
    ImmutableMap<String, String> actualInfoItems =
        fakeInfoItemHandler.getInfoItemsValueInStringMap();
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);

    assertThat(actualInfoItems).containsEntry("server_pid", ProcessHandle.current().pid() + "\n");
    assertThat(outErr.errAsLatin1()).doesNotContain("--//some/starlark:option=foo");
    assertThat(outErr.errAsLatin1()).doesNotContain("--no//foo:bar");
    assertThat(outErr.errAsLatin1()).doesNotContain("--no//bar:baz");
  }

  // Prior to CL 23547161, Info inherited from both build and test.
  @Test
  public void testInfoInheritsConfigurationDefaultsFromBuildOnly() throws Exception {
    List<String> cmdLine =
        command(
            "info",
            "--rc_source=/home/jrluser/.blazerc",
            "--default_override=0:build=--compiler=gcc-4.4.0",
            "--default_override=0:build=--glibc=glibc-2.3.6-grte",
            "--default_override=0:test=--cpu=k8",
            "--default_override=0:test=--compilation_mode=opt");
    BlazeCommandResult result = dispatcher.exec(cmdLine, "test", outErr);
    ImmutableMap<String, String> actualInfoItems =
        fakeInfoItemHandler.getInfoItemsValueInStringMap();
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);

    assertThat(actualInfoItems)
        .comparingValuesUsing(regexCorrespondence)
        .containsEntry(
            TestConstants.PRODUCT_NAME + "-bin", ".*/.*" + defaultCpu() + "-fastbuild/bin\n");
  }

  @Test
  public void testShowMakeEnvironment() throws Exception {
    BlazeCommandResult result = dispatcher.exec(command("info", "CC"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(outErr.errAsLatin1()).contains("unknown key(s): 'CC'");
  }

  @Test
  public void testShowMakeEnvironmentMissingToolchain() throws Exception {
    BlazeCommandResult result =
        dispatcher.exec(
            command("info", "--cpu=quantumpc", "--show_make_env", "CC"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
  }

  @Test
  public void testGcInfo() throws Exception {
    BlazeCommandResult result = dispatcher.exec(command("info"), "test", outErr);
    ImmutableMap<String, String> actualInfoItems =
        fakeInfoItemHandler.getInfoItemsValueInStringMap();
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);

    assertThat(actualInfoItems)
        .comparingValuesUsing(regexCorrespondence)
        .containsEntry("gc-count", "\\d+\n");
    assertThat(actualInfoItems)
        .comparingValuesUsing(regexCorrespondence)
        .containsEntry("gc-time", "\\d+ms\n");
  }

  private BuildLanguage getBuildLanguageProto(String... options) throws Exception {
    ImmutableList<String> command =
        ImmutableList.<String>builder()
            .addAll(command("info", "build-language"))
            .add(options)
            .build();
    BlazeCommandResult result = dispatcher.exec(command, "test", outErr);
    ImmutableMap<String, byte[]> actualInfoItems =
        fakeInfoItemHandler.getInfoItemsValueInByteArrayMap();
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);

    BuildLanguage.Builder proto = BuildLanguage.newBuilder();
    proto.mergeFrom(actualInfoItems.get("build-language"), ExtensionRegistry.getEmptyRegistry());
    return proto.build();
  }

  @Test
  public void testBuildLanguageProtoWithoutBuiltinsContainsAllNativeRules() throws Exception {
    BuildLanguage pb = getBuildLanguageProto("--experimental_builtins_bzl_path=");
    ImmutableMap<String, RuleClass> ruleClasses =
        dispatcher.getRuntime().getRuleClassProvider().getRuleClassMap();
    Set<String> ruleNames = new HashSet<>();

    for (RuleDefinition rulePb : pb.getRuleList()) {
      ruleNames.add(rulePb.getName());
      RuleClass ruleClass = ruleClasses.get(rulePb.getName());
      assertThat(ruleClass).isNotNull();
      Set<String> attrNames = new HashSet<>();
      for (AttributeDefinition attrPb : rulePb.getAttributeList()) {
        attrNames.add(attrPb.getName());
        Attribute attr = ruleClass.getAttributeProvider().getAttributeByName(attrPb.getName());
        assertThat(attrPb.getType()).isEqualTo(ProtoUtils.getDiscriminatorFromType(attr.getType()));
        assertThat(attrPb.getMandatory()).isEqualTo(attr.isMandatory());
        assertThat(BuildType.isLabelType(attr.getType())).isEqualTo(attrPb.hasAllowedRuleClasses());
      }

      for (Attribute attr : ruleClass.getAttributeProvider().getAttributes()) {
        if (!attr.getName().startsWith("$")) {
          assertThat(attrNames).contains(attr.getName());
        }
      }
    }

    for (RuleClass ruleClass : ruleClasses.values()) {
      if (!ruleClass.getName().startsWith("$")) {
        assertThat(ruleNames).contains(ruleClass.getName());
      }
    }
  }

  @Test
  public void testBuildLanguageProtoWithBuiltinsContainsAllNativeRules() throws Exception {
    BuildLanguage pb = getBuildLanguageProto("--experimental_builtins_bzl_path=%bundled%");
    ImmutableList<String> pbRuleNames =
        pb.getRuleList().stream().map(RuleDefinition::getName).collect(toImmutableList());
    ImmutableMap<String, RuleClass> nativeRuleClasses =
        dispatcher.getRuntime().getRuleClassProvider().getRuleClassMap();
    ImmutableList<String> nativeRuleNames = ImmutableList.sortedCopyOf(nativeRuleClasses.keySet());

    // We only compare rule names, not attributes, because in practice the attribute lists of some
    // legacy native rules and their replacement Starlark @_builtins rules do diverge.
    // TODO(arostovtsev): also load rule classes directly from @_builtins in the test, and use those
    // to verify the attributes of rules exported in pb.

    assertThat(nativeRuleNames).containsAtLeastElementsIn(pbRuleNames);
    assertThat(pbRuleNames)
        .containsExactlyElementsIn(
            nativeRuleNames.stream()
                // exclude internal and pseudo-rules whose symbols are  valid in BUILD context and
                // therefore are not exported in the proto when using @_builtins
                .filter(name -> !name.startsWith("$"))
                .collect(toImmutableList()));
  }

  @Test
  public void testBuildLanguageRulesAndAttributesAreSorted() throws Exception {
    BuildLanguage resultProto = getBuildLanguageProto();

    // Just use names when checking for orderedness - using the entire proto creates a uselessly
    // huge error message when the assertion fails.
    ImmutableList<String> actualRuleNames =
        resultProto.getRuleList().stream().map(r -> r.getName()).collect(toImmutableList());
    assertThat(actualRuleNames).isInOrder();

    for (RuleDefinition ruleDefProto : resultProto.getRuleList()) {
      assertWithMessage("attrs for '%s' should have been sorted", ruleDefProto.getName())
          .that(ruleDefProto.getAttributeList())
          .isInOrder(Comparator.comparing(AttributeDefinition::getName));

      for (AttributeDefinition attrDefProto : ruleDefProto.getAttributeList()) {
        assertThat(attrDefProto.getAllowedRuleClasses().getAllowedRuleClassList()).isInOrder();
      }
    }
  }

  private static RuleDefinition getRuleDefinition(BuildLanguage pb, final String name) {
    return pb.getRuleList().stream().filter(r -> r.getName().equals(name)).findFirst().get();
  }

  private static AttributeDefinition getAttributeDefinition(RuleDefinition pb, final String name) {
    return pb.getAttributeList().stream().filter(a -> a.getName().equals(name)).findFirst().get();
  }

  @Test
  public void testBuildLanguageInfoSpotChecks() throws Exception {
    BuildLanguage pb = getBuildLanguageProto();

    // Do some spot checks on the sanity of the output
    ImmutableList<String> ruleNames =
        pb.getRuleList().stream().map(RuleDefinition::getName).collect(toImmutableList());
    assertThat(ruleNames).contains("genrule");
    assertThat(ruleNames).doesNotContain("$genrule_base");

    RuleDefinition genrule = getRuleDefinition(pb, "genrule");

    ImmutableList<String> attributes =
        genrule.getAttributeList().stream()
            .map(AttributeDefinition::getName)
            .collect(toImmutableList());

    assertThat(attributes).containsAtLeast("srcs", "outs", "cmd", "tools");

    AttributeDefinition srcs = getAttributeDefinition(genrule, "srcs");
    assertThat(srcs.getMandatory()).isFalse();
    assertThat(srcs.getType()).isEqualTo(Build.Attribute.Discriminator.LABEL_LIST);

    AttributeDefinition genruleTools = getAttributeDefinition(genrule, "tools");
    assertThat(genruleTools.getAllowedRuleClasses().getPolicy())
        .isEqualTo(AllowedRuleClassInfo.AllowedRuleClasses.ANY);
  }
}
