// Copyright 2020 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.analysis;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.packages.Attribute.attr;
import static com.google.devtools.build.lib.packages.BuildType.LABEL_LIST;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.eventbus.EventBus;
import com.google.devtools.build.lib.actions.ActionConflictException;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions.IncludeConfigFragmentsEnum;
import com.google.devtools.build.lib.analysis.config.Fragment;
import com.google.devtools.build.lib.analysis.config.FragmentOptions;
import com.google.devtools.build.lib.analysis.config.InvalidConfigurationException;
import com.google.devtools.build.lib.analysis.config.RequiresOptions;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.analysis.util.MockRule;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.packages.AspectDefinition;
import com.google.devtools.build.lib.packages.AspectParameters;
import com.google.devtools.build.lib.packages.BuildType;
import com.google.devtools.build.lib.packages.NativeAspectClass;
import com.google.devtools.build.lib.packages.RuleClass;
import com.google.devtools.build.lib.rules.cpp.CppOptions;
import com.google.devtools.build.lib.rules.java.JavaConfiguration;
import com.google.devtools.build.lib.rules.java.JavaOptions;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.testutil.TestRuleClassProvider;
import com.google.devtools.build.lib.util.FileTypeSet;
import com.google.devtools.build.lib.vfs.ModifiedFileSet;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionsClass;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.util.Objects;
import javax.annotation.Nullable;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link RequiredConfigFragmentsProvider}. */
@RunWith(TestParameterInjector.class)
public final class RequiredConfigFragmentsTest extends BuildViewTestCase {

  @OptionsClass
  public abstract static class AOptions extends FragmentOptions {
    @Option(
        name = "a_option",
        defaultValue = "",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.UNKNOWN})
    public abstract String getAOption();
  }

  /**
   * Public for {@link com.google.devtools.build.lib.analysis.config.FragmentFactory}'s
   * reflection-based construction.
   */
  @RequiresOptions(options = {AOptions.class})
  public static final class TestFragmentA extends Fragment {
    public TestFragmentA(BuildOptions options) {}
  }

  /**
   * Public for {@link com.google.devtools.build.lib.analysis.config.FragmentFactory}'s
   * reflection-based construction.
   */
  public static final class TestFragmentB extends Fragment {
    public TestFragmentB(BuildOptions options) {}
  }

  @Override
  protected ConfiguredRuleClassProvider createRuleClassProvider() {
    ConfiguredRuleClassProvider.Builder builder =
        new ConfiguredRuleClassProvider.Builder()
            .addRuleDefinition(new RuleThatAttachesAspect())
            .addRuleDefinition(REQUIRES_FRAGMENT_A)
            .addRuleDefinition(REQUIRES_FRAGMENT_B)
            .addNativeAspectClass(ASPECT_WITH_CONFIG_FRAGMENT_REQUIREMENTS)
            .addConfigurationFragment(TestFragmentA.class)
            .addConfigurationFragment(TestFragmentB.class);
    TestRuleClassProvider.addStandardRules(builder);
    return builder.build();
  }

  private static final MockRule REQUIRES_FRAGMENT_A =
      () ->
          MockRule.define(
              "requires_fragment_a",
              (builder, env) ->
                  builder
                      .add(
                          attr("deps", BuildType.LABEL_LIST).allowedFileTypes(FileTypeSet.ANY_FILE))
                      .requiresConfigurationFragments(TestFragmentA.class));

  private static final MockRule REQUIRES_FRAGMENT_B =
      () ->
          MockRule.define(
              "requires_fragment_b",
              (builder, env) -> builder.requiresConfigurationFragments(TestFragmentB.class));

  @Test
  public void provideTransitiveRequiredFragmentsMode() throws Exception {
    useConfiguration("--include_config_fragments_provider=transitive");
    scratch.file(
        "a/BUILD",
        """
        requires_fragment_b(name = "b")

        requires_fragment_a(
            name = "a",
            deps = [":b"],
        )
        """);

    RequiredConfigFragmentsProvider aTransitiveFragments =
        getConfiguredTarget("//a:a").getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(aTransitiveFragments.fragmentClasses())
        .containsAtLeast(TestFragmentA.class, TestFragmentB.class);
  }

  @Test
  public void configSettingProvideTransitiveRequiresFragment() throws Exception {
    useConfiguration("--include_config_fragments_provider=transitive");
    scratch.file(
        "a/BUILD",
        """
        config_setting(
            name = "config_on_native",
            values = {"compilation_mode": "dbg"},
        )

        config_setting(
            name = "config_on_a",
            values = {"a_option": "foo"},
        )
        """);

    assertThat(
            getConfiguredTarget("//a:config_on_a")
                .getProvider(RequiredConfigFragmentsProvider.class)
                .optionsClasses())
        .contains(AOptions.class);
    assertThat(
            getConfiguredTarget("//a:config_on_native")
                .getProvider(RequiredConfigFragmentsProvider.class)
                .optionsClasses())
        .doesNotContain(AOptions.class);
  }

  @Test
  public void provideDirectRequiredFragmentsMode() throws Exception {
    useConfiguration("--include_config_fragments_provider=direct");
    scratch.file(
        "a/BUILD",
        """
        requires_fragment_b(name = "b")

        requires_fragment_a(
            name = "a",
            deps = [":b"],
        )
        """);

    RequiredConfigFragmentsProvider aDirectFragments =
        getConfiguredTarget("//a:a").getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(aDirectFragments.fragmentClasses()).contains(TestFragmentA.class);
    assertThat(aDirectFragments.fragmentClasses()).doesNotContain(TestFragmentB.class);
  }

  @Test
  public void configSettingProvideDirectRequiresFragment() throws Exception {
    useConfiguration("--include_config_fragments_provider=direct");
    scratch.file(
        "a/BUILD",
        """
        config_setting(
            name = "config_on_native",
            values = {"compilation_mode": "dbg"},
        )

        config_setting(
            name = "config_on_a",
            values = {"a_option": "foo"},
        )
        """);

    assertThat(
            getConfiguredTarget("//a:config_on_a")
                .getProvider(RequiredConfigFragmentsProvider.class)
                .optionsClasses())
        .contains(AOptions.class);
    assertThat(
            getConfiguredTarget("//a:config_on_native")
                .getProvider(RequiredConfigFragmentsProvider.class)
                .optionsClasses())
        .doesNotContain(AOptions.class);
  }

  @Test
  public void requiresMakeVariablesSuppliedByDefine() throws Exception {
    useConfiguration("--include_config_fragments_provider=direct", "--define", "myvar=myval");
    scratch.file(
        "a/BUILD",
        """
        genrule(
            name = "myrule",
            srcs = [],
            outs = ["myrule.out"],
            cmd = "echo $(myvar) $(COMPILATION_MODE) > $@",
        )
        """);
    RequiredConfigFragmentsProvider requiredFragments =
        getConfiguredTarget("//a:myrule").getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(requiredFragments.defines()).containsExactly("myvar");
  }

  @Test
  public void starlarkExpandMakeVariables() throws Exception {
    useConfiguration("--include_config_fragments_provider=direct", "--define=myvar=myval");
    scratch.file(
        "a/defs.bzl",
        """
        def _impl(ctx):
            print(ctx.expand_make_variables("dummy attribute", "string with $(myvar)!", {}))

        simple_rule = rule(
            implementation = _impl,
            attrs = {},
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load("//a:defs.bzl", "simple_rule")

        simple_rule(name = "simple")
        """);
    RequiredConfigFragmentsProvider requiredFragments =
        getConfiguredTarget("//a:simple").getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(requiredFragments.defines()).containsExactly("myvar");
  }

  @Test
  public void starlarkCtxVar() throws Exception {
    useConfiguration(
        "--include_config_fragments_provider=direct", "--define=required_var=1,irrelevant_var=1");
    scratch.file(
        "a/defs.bzl",
        """
        def _impl(ctx):
            # Defined, so reported as required.
            if "required_var" not in ctx.var:
                fail("Missing required_var")

            # Not defined, so not reported as required.
            if "prohibited_var" in ctx.var:
                fail("Not allowed to set prohibited_var")

            # Present but not a define variable, so not reported as required.
            if "COMPILATION_MODE" not in ctx.var:
                fail("Missing COMPILATION_MODE")

        simple_rule = rule(
            implementation = _impl,
            attrs = {},
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load("//a:defs.bzl", "simple_rule")

        simple_rule(name = "simple")
        """);
    RequiredConfigFragmentsProvider requiredFragments =
        getConfiguredTarget("//a:simple").getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(requiredFragments.defines()).containsExactly("required_var");
  }

  /**
   * Aspect that requires fragments both in its definition and through {@link
   * #addAspectImplSpecificRequiredConfigFragments}.
   */
  private static final class AspectWithConfigFragmentRequirements extends NativeAspectClass
      implements ConfiguredAspectFactory {
    private static final Class<JavaConfiguration> REQUIRED_FRAGMENT = JavaConfiguration.class;
    private static final String REQUIRED_DEFINE = "myvar";

    @Override
    public AspectDefinition getDefinition(AspectParameters params) {
      return new AspectDefinition.Builder(this)
          .requiresConfigurationFragments(REQUIRED_FRAGMENT)
          .build();
    }

    @Override
    public ConfiguredAspect create(
        Label targetLabel,
        ConfiguredTarget ct,
        RuleContext ruleContext,
        AspectParameters params,
        RepositoryName toolsRepository)
        throws ActionConflictException, InterruptedException {
      return new ConfiguredAspect.Builder(ruleContext).build();
    }

    @Override
    public void addAspectImplSpecificRequiredConfigFragments(
        RequiredConfigFragmentsProvider.Builder requiredFragments) {
      requiredFragments.addDefine(REQUIRED_DEFINE);
    }
  }

  private static final AspectWithConfigFragmentRequirements
      ASPECT_WITH_CONFIG_FRAGMENT_REQUIREMENTS = new AspectWithConfigFragmentRequirements();

  /** Rule that attaches {@link AspectWithConfigFragmentRequirements} to its deps. */
  public static final class RuleThatAttachesAspect
      implements RuleDefinition, RuleConfiguredTargetFactory {
    @Override
    public RuleClass build(RuleClass.Builder builder, RuleDefinitionEnvironment env) {
      return builder
          .add(
              attr("deps", LABEL_LIST)
                  .allowedFileTypes(FileTypeSet.NO_FILE)
                  .aspect(ASPECT_WITH_CONFIG_FRAGMENT_REQUIREMENTS))
          .build();
    }

    @Override
    public Metadata getMetadata() {
      return RuleDefinition.Metadata.builder()
          .name("rule_that_attaches_aspect")
          .ancestors(BaseRuleClasses.NativeBuildRule.class)
          .factoryClass(RuleThatAttachesAspect.class)
          .build();
    }

    @Override
    @Nullable
    public ConfiguredTarget create(RuleContext ruleContext)
        throws ActionConflictException, InterruptedException {
      return new RuleConfiguredTargetBuilder(ruleContext)
          .addProvider(RunfilesProvider.EMPTY)
          .build();
    }
  }

  @Test
  public void aspectRequiresFragments() throws Exception {
    scratch.file(
        "a/BUILD",
        """
        rule_that_attaches_aspect(
            name = "parent",
            deps = [":dep"],
        )

        rule_that_attaches_aspect(name = "dep")
        """);
    useConfiguration("--include_config_fragments_provider=transitive");
    RequiredConfigFragmentsProvider requiredFragments =
        getConfiguredTarget("//a:parent").getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(requiredFragments.fragmentClasses())
        .contains(AspectWithConfigFragmentRequirements.REQUIRED_FRAGMENT);
    assertThat(requiredFragments.defines())
        .containsExactly(AspectWithConfigFragmentRequirements.REQUIRED_DEFINE);
  }

  private void writeStarlarkTransitionsAndAllowList() throws Exception {
    scratch.overwriteFile(
        "tools/allowlists/function_transition_allowlist/BUILD",
        """
        package_group(
            name = "function_transition_allowlist",
            packages = [
                "//a/...",
            ],
        )
        """);
    scratch.file(
        "transitions/defs.bzl",
        """
        def _java_write_transition_impl(settings, attr):
            return {"//command_line_option:javacopt": ["foo"]}

        java_write_transition = transition(
            implementation = _java_write_transition_impl,
            inputs = [],
            outputs = ["//command_line_option:javacopt"],
        )

        def _cpp_read_transition_impl(settings, attr):
            return {}

        cpp_read_transition = transition(
            implementation = _cpp_read_transition_impl,
            inputs = ["//command_line_option:copt"],
            outputs = [],
        )
        """);
    scratch.file("transitions/BUILD");
  }

  @Test
  public void starlarkRuleTransitionReadsFragment() throws Exception {
    writeStarlarkTransitionsAndAllowList();
    scratch.file(
        "a/defs.bzl",
        """
        load("//transitions:defs.bzl", "cpp_read_transition")

        def _impl(ctx):
            pass

        has_cpp_aware_rule_transition = rule(
            implementation = _impl,
            cfg = cpp_read_transition,
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load("//a:defs.bzl", "has_cpp_aware_rule_transition")

        has_cpp_aware_rule_transition(name = "cctarget")
        """);
    useConfiguration("--include_config_fragments_provider=direct");
    RequiredConfigFragmentsProvider requiredFragments =
        getConfiguredTarget("//a:cctarget").getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(requiredFragments.optionsClasses()).contains(CppOptions.class);
    assertThat(requiredFragments.optionsClasses()).doesNotContain(JavaOptions.class);
  }

  @Test
  public void starlarkRuleTransitionWritesFragment() throws Exception {
    writeStarlarkTransitionsAndAllowList();
    scratch.file(
        "a/defs.bzl",
        """
        load("//transitions:defs.bzl", "java_write_transition")

        def _impl(ctx):
            pass

        has_java_aware_rule_transition = rule(
            implementation = _impl,
            cfg = java_write_transition,
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load("//a:defs.bzl", "has_java_aware_rule_transition")

        has_java_aware_rule_transition(name = "javatarget")
        """);
    useConfiguration("--include_config_fragments_provider=direct");
    RequiredConfigFragmentsProvider requiredFragments =
        getConfiguredTarget("//a:javatarget").getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(requiredFragments.optionsClasses()).contains(JavaOptions.class);
    assertThat(requiredFragments.optionsClasses()).doesNotContain(CppOptions.class);
  }

  @Test
  public void starlarkAttrTransition() throws Exception {
    writeStarlarkTransitionsAndAllowList();
    scratch.file(
        "a/defs.bzl",
        """
        load("//transitions:defs.bzl", "cpp_read_transition", "java_write_transition")

        def _impl(ctx):
            pass

        has_java_aware_attr_transition = rule(
            implementation = _impl,
            attrs = {
                "deps": attr.label_list(cfg = java_write_transition),
            },
        )
        has_cpp_aware_rule_transition = rule(
            implementation = _impl,
            cfg = cpp_read_transition,
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load("//a:defs.bzl", "has_cpp_aware_rule_transition", "has_java_aware_attr_transition")

        has_cpp_aware_rule_transition(name = "ccchild")

        has_java_aware_attr_transition(
            name = "javaparent",
            deps = [":ccchild"],
        )
        """);
    useConfiguration("--include_config_fragments_provider=direct");
    RequiredConfigFragmentsProvider requiredFragments =
        getConfiguredTarget("//a:javaparent").getProvider(RequiredConfigFragmentsProvider.class);
    // We consider the attribute transition over the parent -> child edge a property of the parent.
    assertThat(requiredFragments.optionsClasses()).contains(JavaOptions.class);
    // But not the child's rule transition.
    assertThat(requiredFragments.optionsClasses()).doesNotContain(CppOptions.class);
  }

  @Test
  public void starlarkAttrTransitionOnlyRequiredIfAttributeHasDeps() throws Exception {
    writeStarlarkTransitionsAndAllowList();
    scratch.file(
        "a/defs.bzl",
        """
        string_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
        )

        def _noop_transition_impl(settings, attr):
            return {}

        read_label_dep_flag = transition(
            implementation = _noop_transition_impl,
            inputs = ["//a:label_dep_flag"],
            outputs = [],
        )

        read_list_deps_flag = transition(
            implementation = _noop_transition_impl,
            inputs = ["//a:list_deps_flag"],
            outputs = [],
        )

        read_dict_deps_flag = transition(
            implementation = _noop_transition_impl,
            inputs = ["//a:dict_deps_flag"],
            outputs = [],
        )

        simple_rule = rule(implementation = lambda ctx: [])

        attr_transitions_rule = rule(
            implementation = lambda ctx: [],
            attrs = {
                "label_dep": attr.label(cfg = read_label_dep_flag),
                "list_deps": attr.label_list(cfg = read_list_deps_flag),
                "dict_deps": attr.label_keyed_string_dict(cfg = read_dict_deps_flag),
            },
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "attr_transitions_rule", "simple_rule", "string_flag")

        string_flag(
            name = "label_dep_flag",
            build_setting_default = "",
        )

        string_flag(
            name = "list_deps_flag",
            build_setting_default = "",
        )

        string_flag(
            name = "dict_deps_flag",
            build_setting_default = "",
        )

        string_flag(
            name = "select_flag",
            build_setting_default = "off",
        )

        config_setting(
            name = "select_flag_on",
            flag_values = {":select_flag": "on"},
        )

        simple_rule(name = "dep")

        attr_transitions_rule(name = "unset")

        attr_transitions_rule(
            name = "explicitly_empty",
            dict_deps = {},
            label_dep = None,
            list_deps = [],
        )

        attr_transitions_rule(
            name = "all_set",
            dict_deps = {":dep": "value"},
            label_dep = ":dep",
            list_deps = [":dep"],
        )

        attr_transitions_rule(
            name = "list_set",
            list_deps = [":dep"],
        )

        attr_transitions_rule(
            name = "list_select",
            list_deps = select({
                ":select_flag_on": [":dep"],
                "//conditions:default": [],
            }),
        )
        """);
    Label labelDepFlag = Label.parseCanonicalUnchecked("//a:label_dep_flag");
    Label listDepsFlag = Label.parseCanonicalUnchecked("//a:list_deps_flag");
    Label dictDepsFlag = Label.parseCanonicalUnchecked("//a:dict_deps_flag");
    Label selectFlag = Label.parseCanonicalUnchecked("//a:select_flag");

    useConfiguration("--include_config_fragments_provider=transitive_starlark_only");
    assertThat(getRequiredStarlarkOptions("//a:unset")).isEmpty();
    assertThat(getRequiredStarlarkOptions("//a:explicitly_empty")).isEmpty();
    assertThat(getRequiredStarlarkOptions("//a:all_set"))
        .containsExactly(labelDepFlag, listDepsFlag, dictDepsFlag);
    assertThat(getRequiredStarlarkOptions("//a:list_set")).containsExactly(listDepsFlag);
    // The select() resolves to an empty list, so only the flag read by the select() is required.
    assertThat(getRequiredStarlarkOptions("//a:list_select")).containsExactly(selectFlag);

    useConfiguration(
        "--include_config_fragments_provider=transitive_starlark_only", "--//a:select_flag=on");
    assertThat(getRequiredStarlarkOptions("//a:list_select"))
        .containsExactly(selectFlag, listDepsFlag);
  }

  private ImmutableSet<Label> getRequiredStarlarkOptions(String label) throws Exception {
    return getConfiguredTarget(label)
        .getProvider(RequiredConfigFragmentsProvider.class)
        .starlarkOptions();
  }

  @Test
  public void aspectInheritsTransitiveFragmentsFromBaseCT(
      @TestParameter({"DIRECT", "TRANSITIVE"}) IncludeConfigFragmentsEnum setting)
      throws Exception {
    writeStarlarkTransitionsAndAllowList();
    scratch.file(
        "a/defs.bzl",
        """
        A1Info = provider()

        def _a1_impl(target, ctx):
            return []

        a1 = aspect(implementation = _a1_impl)

        def _java_depender_impl(ctx):
            return []

        java_depender = rule(
            implementation = _java_depender_impl,
            fragments = ["java"],
            attrs = {},
        )

        def _r_impl(ctx):
            return []

        r = rule(
            implementation = _r_impl,
            attrs = {"dep": attr.label(aspects = [a1])},
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "java_depender", "r")

        java_depender(name = "lib")

        r(
            name = "r",
            dep = ":lib",
        )
        """);

    useConfiguration("--include_config_fragments_provider=" + setting);
    getConfiguredTarget("//a:r");
    RequiredConfigFragmentsProvider requiredFragments =
        getAspect("//a:defs.bzl%a1").getProvider(RequiredConfigFragmentsProvider.class);

    if (setting == IncludeConfigFragmentsEnum.TRANSITIVE) {
      assertThat(requiredFragments.fragmentClasses()).contains(JavaConfiguration.class);
    } else {
      assertThat(requiredFragments.fragmentClasses()).doesNotContain(JavaConfiguration.class);
    }
  }

  @Test
  public void aspectInheritsTransitiveFragmentsFromRequiredAspect(
      @TestParameter({"DIRECT", "TRANSITIVE"}) IncludeConfigFragmentsEnum setting)
      throws Exception {
    scratch.file(
        "a/defs.bzl",
        """
        A1Info = provider()

        def _a1_impl(target, ctx):
            return A1Info(var = ctx.var.get("my_var", "0"))

        a1 = aspect(implementation = _a1_impl, provides = [A1Info])

        A2Info = provider()

        def _a2_impl(target, ctx):
            return A2Info()

        a2 = aspect(implementation = _a2_impl, required_aspect_providers = [A1Info])

        def _simple_rule_impl(ctx):
            return []

        simple_rule = rule(
            implementation = _simple_rule_impl,
            attrs = {},
        )

        def _r_impl(ctx):
            return []

        r = rule(
            implementation = _r_impl,
            attrs = {"dep": attr.label(aspects = [a1, a2])},
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "r", "simple_rule")

        simple_rule(name = "lib")

        r(
            name = "r",
            dep = ":lib",
        )
        """);

    useConfiguration("--include_config_fragments_provider=" + setting, "--define", "my_var=1");
    getConfiguredTarget("//a:r");
    RequiredConfigFragmentsProvider requiredFragments =
        getAspect("//a:defs.bzl%a2").getProvider(RequiredConfigFragmentsProvider.class);

    if (setting == IncludeConfigFragmentsEnum.TRANSITIVE) {
      assertThat(requiredFragments.defines()).contains("my_var");
    } else {
      assertThat(requiredFragments.defines()).doesNotContain("my_var");
    }
  }

  @Test
  public void invalidStarlarkFragmentsFiltered() throws Exception {
    scratch.file(
        "a/defs.bzl",
        """
        def _my_rule_impl(ctx):
            pass

        my_rule = rule(implementation = _my_rule_impl, fragments = ["java", "doesnotexist"])
        """);
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "my_rule")

        my_rule(name = "example")
        """);

    useConfiguration("--include_config_fragments_provider=direct");
    RequiredConfigFragmentsProvider requiredFragments =
        getConfiguredTarget("//a:example").getProvider(RequiredConfigFragmentsProvider.class);

    assertThat(requiredFragments.fragmentClasses()).contains(JavaConfiguration.class);
  }

  @Test
  public void aspectInErrorWithAllowAnalysisFailures() throws Exception {
    scratch.file(
        "a/defs.bzl",
        """
        def _error_aspect_impl(target, ctx):
            fail(ctx.var["FAIL_MESSAGE"])

        error_aspect = aspect(implementation = _error_aspect_impl)

        def _my_rule_impl(ctx):
            pass

        my_rule = rule(
            implementation = _my_rule_impl,
            attrs = {"dep": attr.label(aspects = [error_aspect])},
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "error_aspect", "my_rule")

        my_rule(name = "a")

        my_rule(
            name = "b",
            dep = ":a",
        )
        """);

    useConfiguration(
        "--allow_analysis_failures",
        "--define=FAIL_MESSAGE=abc",
        "--include_config_fragments_provider=direct");
    getConfiguredTarget("//a:b");
    RequiredConfigFragmentsProvider requiredFragments =
        getAspect("//a:defs.bzl%error_aspect").getProvider(RequiredConfigFragmentsProvider.class);

    assertThat(requiredFragments.defines()).containsExactly("FAIL_MESSAGE");
  }

  @Test
  public void configuredTargetInErrorWithAllowAnalysisFailures() throws Exception {
    scratch.file(
        "a/defs.bzl",
        """
        def _error_rule_impl(ctx):
            fail(ctx.var["FAIL_MESSAGE"])

        error_rule = rule(implementation = _error_rule_impl)
        """);
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "error_rule")

        error_rule(name = "error")
        """);

    useConfiguration(
        "--allow_analysis_failures",
        "--define=FAIL_MESSAGE=abc",
        "--include_config_fragments_provider=direct");
    RequiredConfigFragmentsProvider requiredFragments =
        getConfiguredTarget("//a:error").getProvider(RequiredConfigFragmentsProvider.class);

    assertThat(requiredFragments.defines()).containsExactly("FAIL_MESSAGE");
  }

  @Test
  public void aliasWithSelectResolvesToConfigSetting() throws Exception {
    scratch.file(
        "a/BUILD",
        String.format(
            """
            config_setting(
                name = "define_x",
                define_values = {"x": "1"},
            )

            config_setting(
                name = "k8",
                constraint_values = ["%s"]
            )

            alias(
                name = "alias_to_setting",
                actual = select({":define_x": ":k8"}),
            )

            genrule(
                name = "gen",
                outs = ["gen.out"],
                cmd = select({":alias_to_setting": "touch $@"}),
            )
            """,
            TestConstants.CONSTRAINTS_PACKAGE_ROOT + "cpu:x86_64"));

    useConfiguration(
        "--define=x=1",
        "--platforms=" + TestConstants.PLATFORM_LABEL,
        "--include_config_fragments_provider=transitive");
    RequiredConfigFragmentsProvider requiredFragments =
        getConfiguredTarget("//a:gen").getProvider(RequiredConfigFragmentsProvider.class);

    assertThat(requiredFragments.defines()).containsExactly("x");
  }
  @Test
  public void provideTransitiveStarlarkOnlyMode() throws Exception {
    useConfiguration(
        "--include_config_fragments_provider=transitive_starlark_only", "--define=my_var=1");
    scratch.file(
        "a/defs.bzl",
        """
        string_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
        )
        def _impl(ctx):
            ctx.var.get("my_var") # forces dep on the --define
        my_rule = rule(
            implementation = _impl,
            fragments = ["java"], # forces dep on the Java fragment
            attrs = {"deps": attr.label_list()},
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load("//a:defs.bzl", "my_rule", "string_flag")

        string_flag(
            name = "my_flag",
            build_setting_default = "default",
        )

        my_rule(
            name = "b",
            deps = [":my_flag"],
        )

        my_rule(
            name = "a",
            deps = [":b"],
        )
        """);

    RequiredConfigFragmentsProvider aFragments =
        getConfiguredTarget("//a:a").getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(aFragments.starlarkOptions())
        .containsExactly(Label.parseCanonicalUnchecked("//a:my_flag"));
    assertThat(aFragments.fragmentClasses()).isEmpty();
    assertThat(aFragments.optionsClasses()).isEmpty();
    assertThat(aFragments.defines()).isEmpty();
  }

  @Test
  public void toolchainTargetSettingsFlagsAreRequired(@TestParameter({"on", "off"}) String flag)
      throws Exception {
    scratch.file(
        "a/defs.bzl",
        """
        def _flag_impl(ctx):
            return []

        string_flag = rule(
            implementation = _flag_impl,
            build_setting = config.string(flag = True),
        )

        def _toolchain_impl(ctx):
            return [platform_common.ToolchainInfo()]

        my_toolchain = rule(implementation = _toolchain_impl)

        def _rule_impl(ctx):
            return []

        my_rule = rule(
            implementation = _rule_impl,
            toolchains = ["//a:toolchain_type"],
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "my_rule", "my_toolchain", "string_flag")

        string_flag(
            name = "flag",
            build_setting_default = "off",
        )

        config_setting(
            name = "flag_on",
            flag_values = {":flag": "on"},
        )

        toolchain_type(name = "toolchain_type")

        my_toolchain(name = "flagged_impl")

        my_toolchain(name = "default_impl")

        toolchain(
            name = "flagged",
            target_settings = [":flag_on"],
            toolchain = ":flagged_impl",
            toolchain_type = ":toolchain_type",
        )

        toolchain(
            name = "default",
            toolchain = ":default_impl",
            toolchain_type = ":toolchain_type",
        )

        my_rule(name = "consumer")
        """);

    useConfiguration(
        "--extra_toolchains=//a:flagged,//a:default",
        "--include_config_fragments_provider=transitive",
        "--//a:flag=" + flag);
    RequiredConfigFragmentsProvider requiredFragments =
        getConfiguredTarget("//a:consumer").getProvider(RequiredConfigFragmentsProvider.class);

    // The flag picks the toolchain, so it's required whether or not the flagged toolchain matched.
    assertThat(requiredFragments.starlarkOptions())
        .contains(Label.parseCanonicalUnchecked("//a:flag"));
  }

  private void writeTrimmingRules() throws Exception {
    scratch.overwriteFile(
        "tools/allowlists/function_transition_allowlist/BUILD",
        """
        package_group(
            name = "function_transition_allowlist",
            packages = ["//a/..."],
        )
        """);
    scratch.file(
        "a/defs.bzl",
        """
        string_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
        )

        simple_rule = rule(
            implementation = lambda ctx: [],
            attrs = {"deps": attr.label_list()},
        )

        exempt_rule = rule(
            implementation = lambda ctx: [],
            attrs = {"deps": attr.label_list()},
        )

        set_flag = transition(
            implementation = lambda settings, attr: {"//a:flag": attr.flag_val},
            inputs = [],
            outputs = ["//a:flag"],
        )

        with_flag = rule(
            implementation = lambda ctx: [],
            cfg = set_flag,
            attrs = {
                "deps": attr.label_list(),
                "flag_val": attr.string(),
            },
        )
        """);
  }

  @Test
  public void trimConfiguredTargets() throws Exception {
    writeTrimmingRules();
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "simple_rule", "string_flag", "with_flag")

        string_flag(
            name = "flag",
            build_setting_default = "default",
        )

        simple_rule(name = "unrequired")

        simple_rule(
            name = "required",
            deps = [":flag"],
        )

        with_flag(
            name = "cfg_one",
            deps = [":unrequired", ":required"],
            flag_val = "one",
        )

        with_flag(
            name = "cfg_two",
            deps = [":unrequired", ":required"],
            flag_val = "two",
        )

        simple_rule(
            name = "top",
            deps = [":cfg_one", ":cfg_two"],
        )
        """);
    useConfiguration(
        "--include_config_fragments_provider=transitive_starlark_only",
        "--trim_configured_targets");

    ConfiguredTarget top = getConfiguredTarget("//a:top");
    ConfiguredTarget cfgOne = getDirectPrerequisite(top, "//a:cfg_one");
    ConfiguredTarget cfgTwo = getDirectPrerequisite(top, "//a:cfg_two");

    assertThat(getDirectPrerequisite(cfgOne, "//a:unrequired"))
        .isSameInstanceAs(getDirectPrerequisite(cfgTwo, "//a:unrequired"));
    assertThat(getDirectPrerequisite(cfgOne, "//a:required"))
        .isNotSameInstanceAs(getDirectPrerequisite(cfgTwo, "//a:required"));
  }

  @Test
  public void trimConfiguredTargets_attrTransitionOnEmptyAttribute() throws Exception {
    writeTrimmingRules();
    scratch.file(
        "a/attr_transition_defs.bzl",
        """
        read_flag = transition(
            implementation = lambda settings, attr: {},
            inputs = ["//a:flag"],
            outputs = [],
        )

        reads_flag_on_attr = rule(
            implementation = lambda ctx: [],
            attrs = {"deps": attr.label_list(cfg = read_flag)},
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load(":attr_transition_defs.bzl", "reads_flag_on_attr")
        load(":defs.bzl", "simple_rule", "string_flag", "with_flag")

        string_flag(
            name = "flag",
            build_setting_default = "default",
        )

        simple_rule(name = "leaf")

        reads_flag_on_attr(name = "empty_attr")

        reads_flag_on_attr(
            name = "nonempty_attr",
            deps = [":leaf"],
        )

        with_flag(
            name = "cfg_one",
            deps = [":empty_attr", ":nonempty_attr"],
            flag_val = "one",
        )

        with_flag(
            name = "cfg_two",
            deps = [":empty_attr", ":nonempty_attr"],
            flag_val = "two",
        )

        simple_rule(
            name = "top",
            deps = [":cfg_one", ":cfg_two"],
        )
        """);
    useConfiguration(
        "--include_config_fragments_provider=transitive_starlark_only",
        "--trim_configured_targets");

    ConfiguredTarget top = getConfiguredTarget("//a:top");
    ConfiguredTarget cfgOne = getDirectPrerequisite(top, "//a:cfg_one");
    ConfiguredTarget cfgTwo = getDirectPrerequisite(top, "//a:cfg_two");

    assertThat(getDirectPrerequisite(cfgOne, "//a:empty_attr"))
        .isSameInstanceAs(getDirectPrerequisite(cfgTwo, "//a:empty_attr"));
    assertThat(getDirectPrerequisite(cfgOne, "//a:nonempty_attr"))
        .isNotSameInstanceAs(getDirectPrerequisite(cfgTwo, "//a:nonempty_attr"));
  }

  @Test
  public void trimConfiguredTargetsExemptRules() throws Exception {
    writeTrimmingRules();
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "exempt_rule", "simple_rule", "string_flag", "with_flag")

        string_flag(
            name = "flag",
            build_setting_default = "default",
        )

        string_flag(
            name = "other_flag",
            build_setting_default = "default",
        )

        exempt_rule(
            name = "exempt",
            deps = [":other_flag"],
        )

        filegroup(
            name = "fg",
            srcs = [":exempt"],
        )

        alias(
            name = "wrapped_exempt",
            actual = ":fg",
        )

        simple_rule(
            name = "parent_of_exempt",
            deps = [":wrapped_exempt"],
        )

        with_flag(
            name = "cfg_one",
            deps = [":exempt", ":wrapped_exempt"],
            flag_val = "one",
        )

        with_flag(
            name = "cfg_two",
            deps = [":exempt", ":wrapped_exempt"],
            flag_val = "two",
        )

        simple_rule(
            name = "top",
            deps = [":cfg_one", ":cfg_two"],
        )
        """);
    useConfiguration(
        "--include_config_fragments_provider=transitive_starlark_only",
        "--trim_configured_targets",
        "--trim_configured_targets_exempt_rules=exempt_rule");

    ConfiguredTarget top = getConfiguredTarget("//a:top");
    ConfiguredTarget cfgOne = getDirectPrerequisite(top, "//a:cfg_one");
    ConfiguredTarget cfgTwo = getDirectPrerequisite(top, "//a:cfg_two");

    assertThat(getDirectPrerequisite(cfgOne, "//a:exempt"))
        .isNotSameInstanceAs(getDirectPrerequisite(cfgTwo, "//a:exempt"));
    assertThat(getDirectPrerequisite(cfgOne, "//a:wrapped_exempt"))
        .isNotSameInstanceAs(getDirectPrerequisite(cfgTwo, "//a:wrapped_exempt"));

    // Exempt rules still populate RequiredConfigFragmentsProvider for non-exempt parents.
    RequiredConfigFragmentsProvider parentFragments =
        getConfiguredTarget("//a:parent_of_exempt")
            .getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(parentFragments.starlarkOptions())
        .containsExactly(Label.parseCanonicalUnchecked("//a:other_flag"));
  }

  @Test
  public void trimConfiguredTargetsRequiresTransitiveFragments() throws Exception {
    reporter.removeHandler(failFastHandler);
    assertThrows(
        InvalidConfigurationException.class,
        () ->
            useConfiguration(
                "--include_config_fragments_provider=off", "--trim_configured_targets"));
    assertContainsEvent(
        "--trim_configured_targets requires --include_config_fragments_provider=transitive");

    eventCollector.clear();
    assertThrows(
        InvalidConfigurationException.class,
        () ->
            useConfiguration(
                "--include_config_fragments_provider=direct", "--trim_configured_targets"));
    assertContainsEvent(
        "--trim_configured_targets requires --include_config_fragments_provider=transitive");
  }

  private void invalidateFiles(String... paths) throws Exception {
    ModifiedFileSet.Builder builder = ModifiedFileSet.builder();
    for (String path : paths) {
      builder.modify(PathFragment.create(path));
    }
    skyframeExecutor.invalidateFilesUnderPathForTesting(
        reporter, builder.build(), Root.fromPath(rootDirectory));
  }

  private void writeTwoFlagTrimmingSetup() throws Exception {
    scratch.overwriteFile(
        "tools/allowlists/function_transition_allowlist/BUILD",
        """
        package_group(
            name = "function_transition_allowlist",
            packages = ["//a/..."],
        )
        """);
    scratch.file(
        "a/defs.bzl",
        """
        string_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
        )

        simple_rule = rule(
            implementation = lambda ctx: [],
            attrs = {"deps": attr.label_list()},
        )

        def _gen_impl(ctx):
            out = ctx.actions.declare_file("shared.out")
            ctx.actions.write(out, ctx.attr.content)
            return [DefaultInfo(files = depset([out]))]

        gen_rule = rule(
            implementation = _gen_impl,
            attrs = {"content": attr.string()},
        )

        set_f1 = transition(
            implementation = lambda settings, attr: {"//flags1:f1": "on"},
            inputs = [],
            outputs = ["//flags1:f1"],
        )

        set_f2 = transition(
            implementation = lambda settings, attr: {"//flags2:f2": "on"},
            inputs = [],
            outputs = ["//flags2:f2"],
        )

        with_f1 = rule(
            implementation = lambda ctx: [],
            cfg = set_f1,
            attrs = {"deps": attr.label_list()},
        )

        with_f2 = rule(
            implementation = lambda ctx: [],
            cfg = set_f2,
            attrs = {"deps": attr.label_list()},
        )
        """);
    scratch.file(
        "flags1/BUILD",
        """
        load("//a:defs.bzl", "string_flag")

        package(default_visibility = ["//visibility:public"])

        string_flag(
            name = "f1",
            build_setting_default = "default",
        )
        """);
    scratch.file(
        "flags2/BUILD",
        """
        load("//a:defs.bzl", "string_flag")

        package(default_visibility = ["//visibility:public"])

        string_flag(
            name = "f2",
            build_setting_default = "default",
        )
        """);
  }

  private static ConfiguredTarget findTargetByLabel(
      Iterable<ConfiguredTarget> targets, String label) {
    Label expected = Label.parseCanonicalUnchecked(label);
    for (ConfiguredTarget target : targets) {
      if (target.getOriginalLabel().equals(expected)) {
        return target;
      }
    }
    throw new AssertionError("Target not found: " + label);
  }

  @Test
  public void trimConfiguredTargets_incrementalWrapperExemptionSurvivesAcrossBuilds()
      throws Exception {
    writeTrimmingRules();
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "exempt_rule", "simple_rule", "string_flag", "with_flag")

        package(default_visibility = ["//visibility:public"])

        string_flag(
            name = "flag",
            build_setting_default = "default",
        )

        exempt_rule(name = "exempt")

        simple_rule(name = "non_exempt")

        filegroup(
            name = "fg1",
            srcs = [":exempt"],
        )

        with_flag(
            name = "build1",
            deps = [":fg1"],
            flag_val = "one",
        )

        with_flag(
            name = "build2",
            deps = [":fg1"],
            flag_val = "two",
        )

        simple_rule(
            name = "build_both",
            deps = [":build1", ":build2"],
        )
        """);
    useConfiguration(
        "--include_config_fragments_provider=transitive_starlark_only",
        "--trim_configured_targets",
        "--trim_configured_targets_exempt_rules=exempt_rule");

    // Build 1 caches //a:exempt and //a:fg1 under both flag=one and flag=two, then clears
    // per-build trimming state.
    getConfiguredTarget("//a:build_both");

    // Build 2 introduces new pass-through wrappers in //b without invalidating //a, so //a:fg1
    // and //a:exempt are reused from Skyframe without re-evaluating ConfiguredTargetFunction.
    scratch.file(
        "b/BUILD",
        """
        load("//a:defs.bzl", "simple_rule", "with_flag")

        filegroup(
            name = "fg2",
            srcs = ["//a:fg1"],
        )

        alias(
            name = "alias_to_fg1",
            actual = "//a:fg1",
        )

        filegroup(
            name = "fg3",
            srcs = [":alias_to_fg1"],
        )

        alias(
            name = "alias_to_exempt",
            actual = "//a:exempt",
        )

        filegroup(
            name = "fg_of_alias_exempt",
            srcs = [":alias_to_exempt"],
        )

        with_flag(
            name = "cfg_one",
            deps = [":fg2", ":alias_to_fg1", ":fg3", ":fg_of_alias_exempt"],
            flag_val = "one",
        )

        with_flag(
            name = "cfg_two",
            deps = [":fg2", ":alias_to_fg1", ":fg3", ":fg_of_alias_exempt"],
            flag_val = "two",
        )

        simple_rule(
            name = "top",
            deps = [":cfg_one", ":cfg_two"],
        )
        """);
    invalidateFiles("b/BUILD");

    ConfiguredTarget top = getConfiguredTarget("//b:top");
    ConfiguredTarget cfgOne = getDirectPrerequisite(top, "//b:cfg_one");
    ConfiguredTarget cfgTwo = getDirectPrerequisite(top, "//b:cfg_two");

    assertThat(getDirectPrerequisite(cfgOne, "//b:fg2"))
        .isNotSameInstanceAs(getDirectPrerequisite(cfgTwo, "//b:fg2"));
    assertThat(getDirectPrerequisite(cfgOne, "//b:alias_to_fg1"))
        .isNotSameInstanceAs(getDirectPrerequisite(cfgTwo, "//b:alias_to_fg1"));
    assertThat(getDirectPrerequisite(cfgOne, "//b:fg3"))
        .isNotSameInstanceAs(getDirectPrerequisite(cfgTwo, "//b:fg3"));
    assertThat(getDirectPrerequisite(cfgOne, "//b:fg_of_alias_exempt"))
        .isNotSameInstanceAs(getDirectPrerequisite(cfgTwo, "//b:fg_of_alias_exempt"));

    // Build 3 re-points //a:fg1 at a non-exempt rule; downstream wrappers become shareable while
    // //b:fg_of_alias_exempt stays exempt.
    scratch.overwriteFile(
        "a/BUILD",
        """
        load(":defs.bzl", "exempt_rule", "simple_rule", "string_flag", "with_flag")

        package(default_visibility = ["//visibility:public"])

        string_flag(
            name = "flag",
            build_setting_default = "default",
        )

        exempt_rule(name = "exempt")

        simple_rule(name = "non_exempt")

        filegroup(
            name = "fg1",
            srcs = [":non_exempt"],
        )
        """);
    invalidateFiles("a/BUILD");

    top = getConfiguredTarget("//b:top");
    cfgOne = getDirectPrerequisite(top, "//b:cfg_one");
    cfgTwo = getDirectPrerequisite(top, "//b:cfg_two");

    assertThat(getDirectPrerequisite(cfgOne, "//b:fg2"))
        .isSameInstanceAs(getDirectPrerequisite(cfgTwo, "//b:fg2"));
    assertThat(getDirectPrerequisite(cfgOne, "//b:alias_to_fg1"))
        .isSameInstanceAs(getDirectPrerequisite(cfgTwo, "//b:alias_to_fg1"));
    assertThat(getDirectPrerequisite(cfgOne, "//b:fg3"))
        .isSameInstanceAs(getDirectPrerequisite(cfgTwo, "//b:fg3"));
    assertThat(getDirectPrerequisite(cfgOne, "//b:fg_of_alias_exempt"))
        .isNotSameInstanceAs(getDirectPrerequisite(cfgTwo, "//b:fg_of_alias_exempt"));
  }

  @Test
  public void trimConfiguredTargets_incrementalBrokenUnrequiredOwnerFlag() throws Exception {
    writeTwoFlagTrimmingSetup();
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "simple_rule", "with_f1", "with_f2")

        simple_rule(name = "lib")

        with_f1(
            name = "consumer_one",
            deps = [":lib"],
        )

        with_f2(
            name = "consumer_two",
            deps = [":lib"],
        )
        """);
    useConfiguration(
        "--include_config_fragments_provider=transitive_starlark_only",
        "--trim_configured_targets");

    AnalysisResult result1 =
        update(
            ImmutableList.of("//a:consumer_one", "//a:consumer_two"),
            /* keepGoing= */ false,
            LOADING_PHASE_THREADS,
            /* doAnalysis= */ true,
            new EventBus());
    ConfiguredTarget consumerOne =
        findTargetByLabel(result1.getTargetsToBuild(), "//a:consumer_one");
    ConfiguredTarget consumerTwo =
        findTargetByLabel(result1.getTargetsToBuild(), "//a:consumer_two");
    ConfiguredTarget lib1 = getDirectPrerequisite(consumerOne, "//a:lib");
    ConfiguredTarget lib2 = getDirectPrerequisite(consumerTwo, "//a:lib");
    assertThat(lib1).isSameInstanceAs(lib2);

    Label f1 = Label.parseCanonicalUnchecked("//flags1:f1");
    Label f2 = Label.parseCanonicalUnchecked("//flags2:f2");
    BuildConfigurationValue ownerConfig = getConfiguration(lib1);
    boolean f1Owns = Objects.equals(ownerConfig.getOptions().getStarlarkOptions().get(f1), "on");
    String ownerFlagBuildFile = f1Owns ? "flags1/BUILD" : "flags2/BUILD";
    String delegatedConsumerLabel = f1Owns ? "//a:consumer_two" : "//a:consumer_one";
    Label survivingFlag = f1Owns ? f2 : f1;
    Label brokenFlag = f1Owns ? f1 : f2;

    // Break the owner's unrequired flag package. Building only the delegated consumer under
    // --nokeep_going must still succeed by rebuilding under its own configuration instead of
    // re-checking the broken owner.
    scratch.overwriteFile(ownerFlagBuildFile, "syntax error {{{");
    invalidateFiles(ownerFlagBuildFile);

    AnalysisResult result2 =
        update(
            ImmutableList.of(delegatedConsumerLabel),
            /* keepGoing= */ false,
            LOADING_PHASE_THREADS,
            /* doAnalysis= */ true,
            new EventBus());
    assertThat(result2.hasError()).isFalse();
    ConfiguredTarget rebuiltConsumer = Iterables.getOnlyElement(result2.getTargetsToBuild());
    ConfiguredTarget rebuiltLib = getDirectPrerequisite(rebuiltConsumer, "//a:lib");
    BuildConfigurationValue rebuiltConfig = getConfiguration(rebuiltLib);
    assertThat(rebuiltConfig.getOptions().getStarlarkOptions()).containsEntry(survivingFlag, "on");
    assertThat(rebuiltConfig.getOptions().getStarlarkOptions()).doesNotContainKey(brokenFlag);
  }

  @Test
  public void trimConfiguredTargets_incrementalSharedTargetEdit() throws Exception {
    writeTwoFlagTrimmingSetup();
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "simple_rule", "with_f1", "with_f2")

        simple_rule(name = "lib")

        with_f1(
            name = "consumer_one",
            deps = [":lib"],
        )

        with_f2(
            name = "consumer_two",
            deps = [":lib"],
        )
        """);
    useConfiguration(
        "--include_config_fragments_provider=transitive_starlark_only",
        "--trim_configured_targets");

    AnalysisResult result1 =
        update(
            ImmutableList.of("//a:consumer_one", "//a:consumer_two"),
            /* keepGoing= */ false,
            LOADING_PHASE_THREADS,
            /* doAnalysis= */ true,
            new EventBus());
    ConfiguredTarget consumerOne =
        findTargetByLabel(result1.getTargetsToBuild(), "//a:consumer_one");
    ConfiguredTarget consumerTwo =
        findTargetByLabel(result1.getTargetsToBuild(), "//a:consumer_two");
    ConfiguredTarget lib1 = getDirectPrerequisite(consumerOne, "//a:lib");
    assertThat(lib1).isSameInstanceAs(getDirectPrerequisite(consumerTwo, "//a:lib"));

    Label f1 = Label.parseCanonicalUnchecked("//flags1:f1");
    Label f2 = Label.parseCanonicalUnchecked("//flags2:f2");
    boolean f1Owns =
        Objects.equals(getConfiguration(lib1).getOptions().getStarlarkOptions().get(f1), "on");
    String delegatedConsumerLabel = f1Owns ? "//a:consumer_two" : "//a:consumer_one";
    Label delegatedFlag = f1Owns ? f2 : f1;

    // Edit //a:lib so it now depends on the delegated consumer's flag.
    scratch.overwriteFile(
        "a/BUILD",
        String.format(
            """
            load(":defs.bzl", "simple_rule", "with_f1", "with_f2")

            simple_rule(
                name = "lib",
                deps = ["%s"],
            )

            with_f1(
                name = "consumer_one",
                deps = [":lib"],
            )

            with_f2(
                name = "consumer_two",
                deps = [":lib"],
            )
            """,
            delegatedFlag));
    invalidateFiles("a/BUILD");

    AnalysisResult result2 =
        update(
            ImmutableList.of(delegatedConsumerLabel),
            /* keepGoing= */ false,
            LOADING_PHASE_THREADS,
            /* doAnalysis= */ true,
            new EventBus());
    ConfiguredTarget rebuiltConsumer = Iterables.getOnlyElement(result2.getTargetsToBuild());
    ConfiguredTarget rebuiltLib = getDirectPrerequisite(rebuiltConsumer, "//a:lib");
    assertThat(rebuiltLib.getProvider(RequiredConfigFragmentsProvider.class).starlarkOptions())
        .containsExactly(delegatedFlag);
    assertThat(getConfiguration(rebuiltLib).getOptions().getStarlarkOptions())
        .containsEntry(delegatedFlag, "on");
  }

  @Test
  public void trimConfiguredTargets_incrementalActionConflictDetection() throws Exception {
    writeTwoFlagTrimmingSetup();
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "gen_rule", "with_f1", "with_f2")

        gen_rule(
            name = "lib",
            content = "from_lib",
        )

        gen_rule(
            name = "conflict_gen",
            content = "from_conflict",
        )

        with_f1(
            name = "consumer_one",
            deps = [":lib"],
        )

        with_f2(
            name = "consumer_two",
            deps = [":lib"],
        )

        with_f1(
            name = "conflict_one",
            deps = [":conflict_gen"],
        )

        with_f2(
            name = "conflict_two",
            deps = [":conflict_gen"],
        )
        """);
    useConfiguration(
        "--include_config_fragments_provider=transitive_starlark_only",
        "--trim_configured_targets");

    // Build 1 shares //a:lib across consumer_one and consumer_two.
    AnalysisResult result1 =
        update(
            ImmutableList.of("//a:consumer_one", "//a:consumer_two"),
            /* keepGoing= */ false,
            LOADING_PHASE_THREADS,
            /* doAnalysis= */ true,
            new EventBus());
    ConfiguredTarget consumerOne =
        findTargetByLabel(result1.getTargetsToBuild(), "//a:consumer_one");
    ConfiguredTarget consumerTwo =
        findTargetByLabel(result1.getTargetsToBuild(), "//a:consumer_two");
    ConfiguredTarget lib1 = getDirectPrerequisite(consumerOne, "//a:lib");
    assertThat(lib1).isSameInstanceAs(getDirectPrerequisite(consumerTwo, "//a:lib"));

    Label f1 = Label.parseCanonicalUnchecked("//flags1:f1");
    boolean f1Owns =
        Objects.equals(getConfiguration(lib1).getOptions().getStarlarkOptions().get(f1), "on");
    String delegatedConsumerLabel = f1Owns ? "//a:consumer_two" : "//a:consumer_one";
    String matchingOwnerConflictLabel = f1Owns ? "//a:conflict_one" : "//a:conflict_two";

    // Build 2 builds only the delegated consumer (cached) alongside a new target that generates
    // a/shared.out under the owner's configuration. Conflict checking must follow the delegation
    // edge and detect the conflict.
    reporter.removeHandler(failFastHandler);
    assertThrows(
        ViewCreationFailedException.class,
        () ->
            update(
                ImmutableList.of(delegatedConsumerLabel, matchingOwnerConflictLabel),
                /* keepGoing= */ false,
                LOADING_PHASE_THREADS,
                /* doAnalysis= */ true,
                new EventBus()));
    assertContainsEvent("file 'a/shared.out' is generated by these conflicting actions");
  }

  @Test
  public void trimConfiguredTargets_sharedTargetAnalysisError(@TestParameter boolean keepGoing)
      throws Exception {
    writeTrimmingRules();
    scratch.file(
        "a/fail_defs.bzl",
        """
        failing_rule = rule(
            implementation = lambda ctx: fail("boom_in_shared_rule"),
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "string_flag", "with_flag")
        load(":fail_defs.bzl", "failing_rule")

        string_flag(
            name = "flag",
            build_setting_default = "default",
        )

        failing_rule(name = "failing")

        with_flag(
            name = "cfg_one",
            deps = [":failing"],
            flag_val = "one",
        )

        with_flag(
            name = "cfg_two",
            deps = [":failing"],
            flag_val = "two",
        )
        """);
    useConfiguration(
        "--include_config_fragments_provider=transitive_starlark_only",
        "--trim_configured_targets");

    reporter.removeHandler(failFastHandler);
    if (keepGoing) {
      AnalysisResult result =
          update(
              ImmutableList.of("//a:cfg_one", "//a:cfg_two"),
              /* keepGoing= */ true,
              LOADING_PHASE_THREADS,
              /* doAnalysis= */ true,
              new EventBus());
      assertThat(result.hasError()).isTrue();
      assertThat(result.getTargetsToBuild()).isEmpty();
    } else {
      assertThrows(
          ViewCreationFailedException.class,
          () ->
              update(
                  ImmutableList.of("//a:cfg_one", "//a:cfg_two"),
                  /* keepGoing= */ false,
                  LOADING_PHASE_THREADS,
                  /* doAnalysis= */ true,
                  new EventBus()));
    }
    assertContainsEvent("boom_in_shared_rule");
  }

  @Test
  public void configFeatureFlagIncludedInRequiredFragments() throws Exception {
    scratch.file(
        "a/BUILD",
        """
        config_feature_flag(
            name = "flag_a",
            allowed_values = ["on", "off"],
            default_value = "off",
        )

        config_setting(
            name = "flag_a_on",
            flag_values = {":flag_a": "on"},
        )

        genrule(
            name = "gen_from_src",
            srcs = [":flag_a"],
            outs = ["gen_from_src.out"],
            cmd = "touch $@",
        )

        genrule(
            name = "gen_from_select",
            srcs = select({
                ":flag_a_on": [],
                "//conditions:default": [],
            }),
            outs = ["gen_from_select.out"],
            cmd = "touch $@",
        )
        """);
    useConfiguration("--include_config_fragments_provider=transitive");

    RequiredConfigFragmentsProvider srcFragments =
        getConfiguredTarget("//a:gen_from_src").getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(srcFragments.starlarkOptions())
        .contains(Label.parseCanonicalUnchecked("//a:flag_a"));

    RequiredConfigFragmentsProvider selectFragments =
        getConfiguredTarget("//a:gen_from_select")
            .getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(selectFragments.starlarkOptions())
        .contains(Label.parseCanonicalUnchecked("//a:flag_a"));
  }

  @Test
  public void customExecScopePartnerFlagIncludedInRequiredFragments() throws Exception {
    scratch.file(
        "a/defs.bzl",
        """
        def _flag_impl(ctx):
            return []

        string_flag = rule(
            implementation = _flag_impl,
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string(default = "universal")},
        )
        """);
    scratch.file(
        "a/BUILD",
        """
        load(":defs.bzl", "string_flag")

        string_flag(
            name = "host_flag",
            build_setting_default = "host_default",
            scope = "universal",
        )

        string_flag(
            name = "target_flag",
            build_setting_default = "target_default",
            scope = "exec:--//a:host_flag",
        )

        genrule(
            name = "gen",
            srcs = [":target_flag"],
            outs = ["gen.out"],
            cmd = "touch $@",
        )
        """);
    useConfiguration("--include_config_fragments_provider=transitive");

    RequiredConfigFragmentsProvider requiredFragments =
        getConfiguredTarget("//a:gen").getProvider(RequiredConfigFragmentsProvider.class);
    assertThat(requiredFragments.starlarkOptions())
        .containsAtLeast(
            Label.parseCanonicalUnchecked("//a:target_flag"),
            Label.parseCanonicalUnchecked("//a:host_flag"));
  }
}
