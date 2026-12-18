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
package com.google.devtools.build.lib.skyframe;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.analysis.config.InvalidConfigurationException;
import com.google.devtools.build.lib.analysis.config.Scope;
import com.google.devtools.build.lib.analysis.starlark.StarlarkBuildSettingsDetailsValue;
import com.google.devtools.build.lib.analysis.starlark.StarlarkTransition.TransitionException;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.packages.NoSuchTargetException;
import com.google.devtools.build.lib.rules.config.FeatureFlagValue;
import com.google.devtools.build.lib.skyframe.util.SkyframeExecutorTestUtils;
import com.google.devtools.build.skyframe.EvaluationResult;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import com.google.testing.junit.testparameterinjector.TestParameters;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for the scope-related parts of {@link StarlarkBuildSettingsDetailsFunction}. */
@RunWith(TestParameterInjector.class)
public final class StarlarkBuildSettingsDetailsFunctionTest extends BuildViewTestCase {

  private static final Scope.ScopeType PROJECT = new Scope.ScopeType(Scope.ScopeType.PROJECT);
  private static final Scope.ScopeType UNIVERSAL = new Scope.ScopeType(Scope.ScopeType.UNIVERSAL);
  private static final Scope.ScopeType DEFAULT = new Scope.ScopeType(Scope.ScopeType.DEFAULT);

  @Before
  public void doBeforeEachTest() throws Exception {
    scratch.file("test/BUILD");
    writeProjectSclDefinition("test/project_proto.scl");
    scratch.file(
        "test_flags/build_setting.bzl",
        """
        bool_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.bool(flag = True),
            attrs = {
                "scope": attr.string(default = "universal"),
                "on_leave_scope": attr.bool(default = False),
            },
        )
        """);
  }

  @Test
  @TestParameters({
    "{scope: 'universal', expectFail: false}",
    "{scope: 'target', expectFail: false}",
    "{scope: 'project', expectFail: false}",
    "{scope: 'platform', expectFail: false}",
    "{scope: 'badvalue', expectFail: true}",
    "{scope: 'default', expectFail: true}", // Valid internal value but can't be set by users.
  })
  public void validScopeAttributeValues(String scope, boolean expectFail) throws Exception {
    scratch.file(
        "test_flags/BUILD",
        """
        load("//test_flags:build_setting.bzl", "bool_flag")
        bool_flag(
            name = "foo",
            build_setting_default = False,
            scope = "%s",
        )
        """
            .formatted(scope));

    if (!expectFail) {
      assertThat(createBuildOptions("--//test_flags:foo=True")).isNotNull();
    } else {
      var exception =
          assertThrows(
              InvalidConfigurationException.class,
              () -> createBuildOptions("--//test_flags:foo=True"));
      assertThat(exception).hasMessageThat().contains("Invalid \"scope\" attribute value");
    }
  }

  @Test
  @TestParameters({
    "{scope: 'target', expectFail: false}",
    "{scope: 'platform', expectFail: true}",
  })
  public void onLeaveScope(String scope, boolean expectFail) throws Exception {
    scratch.file(
        "test_flags/BUILD",
        """
        load("//test_flags:build_setting.bzl", "bool_flag")
        bool_flag(
            name = "foo",
            build_setting_default = False,
            scope = "%s",
            on_leave_scope = False,
        )
        """
            .formatted(scope));

    if (!expectFail) {
      assertThat(createBuildOptions("--//test_flags:foo=True")).isNotNull();
    } else {
      var exception =
          assertThrows(
              InvalidConfigurationException.class,
              () -> createBuildOptions("--//test_flags:foo=True"));
      assertThat(exception)
          .hasMessageThat()
          .contains(
              "Can't load flag --//test_flags:foo: \"on_leave_scope\" can't be set on a flag with"
                  + " scope \"platform\".");
    }
  }

  @Test
  public void resolvesScopesOfAllBuildSettings() throws Exception {
    scratch.file(
        "test_flags/BUILD",
        """
        load("//test_flags:build_setting.bzl", "bool_flag")
        bool_flag(
            name = "foo",
            build_setting_default = False,
            scope = "project",
        )
        bool_flag(
            name = "bar",
            build_setting_default = False,
        )
        bool_flag(
            name = "baz",
            build_setting_default = False,
            scope = "target",
            on_leave_scope = True,
        )
        alias(
            name = "foo_alias",
            actual = ":foo",
        )
        """);
    scratch.file(
        "test_flags/PROJECT.scl",
        """
        load("//test:project_proto.scl", "project_pb2")
        project = project_pb2.Project.create(
            project_directories = ["//my_project"],
        )
        """);
    Label foo = Label.parseCanonical("//test_flags:foo");
    Label bar = Label.parseCanonical("//test_flags:bar");
    Label baz = Label.parseCanonical("//test_flags:baz");
    Label fooAlias = Label.parseCanonical("//test_flags:foo_alias");

    StarlarkBuildSettingsDetailsValue details =
        executeFunction(
            StarlarkBuildSettingsDetailsValue.Key.create(
                ImmutableSet.of(fooAlias, bar, baz), ImmutableSet.of()));

    assertThat(details.buildSettings()).containsExactly(fooAlias, bar, baz);
    assertThat(details.buildSettingToScopeType())
        .containsExactly(foo, PROJECT, bar, UNIVERSAL, baz, new Scope.ScopeType("target"));
    assertThat(details.buildSettingToOnLeaveScopeValue()).containsExactly(baz, true);
    assertThat(details.projectScopes())
        .containsExactly(
            foo, new Scope(PROJECT, new Scope.ScopeDefinition(ImmutableSet.of("//my_project"))));
    assertThat(details.hasProjectScopedBuildSettings()).isTrue();
    // Aliases resolve to the actual build setting's scope.
    assertThat(details.projectScopeOf(fooAlias)).isEqualTo(details.projectScopes().get(foo));
    assertThat(details.projectScopeOf(bar)).isNull();
    assertThat(details.covers(ImmutableSet.of(bar, baz))).isTrue();
    assertThat(details.covers(ImmutableSet.of(foo))).isFalse();
  }

  @Test
  public void projectScopedBuildSettingWithoutProjectFile_hasNoScopeDefinition() throws Exception {
    scratch.file(
        "test_flags/BUILD",
        """
        load("//test_flags:build_setting.bzl", "bool_flag")
        bool_flag(
            name = "foo",
            build_setting_default = False,
            scope = "project",
        )
        """);
    Label foo = Label.parseCanonical("//test_flags:foo");

    StarlarkBuildSettingsDetailsValue details =
        executeFunction(
            StarlarkBuildSettingsDetailsValue.Key.create(ImmutableSet.of(foo), ImmutableSet.of()));

    assertThat(details.projectScopes()).containsExactly(foo, new Scope(PROJECT, null));
  }

  @Test
  public void buildSettingWithoutScopeAttribute_hasDefaultScope() throws Exception {
    scratch.file(
        "test_flags/plain.bzl",
        """
        plain_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.bool(flag = True),
        )
        """);
    scratch.file(
        "test_flags/BUILD",
        """
        load("//test_flags:plain.bzl", "plain_flag")
        plain_flag(
            name = "foo",
            build_setting_default = False,
        )
        """);
    Label foo = Label.parseCanonical("//test_flags:foo");

    StarlarkBuildSettingsDetailsValue details =
        executeFunction(
            StarlarkBuildSettingsDetailsValue.Key.create(ImmutableSet.of(foo), ImmutableSet.of()));

    assertThat(details.buildSettingToScopeType()).containsExactly(foo, DEFAULT);
    assertThat(details.projectScopes()).isEmpty();
    assertThat(details.hasProjectScopedBuildSettings()).isFalse();
  }

  @Test
  public void ruleDefinedDefaultScope_resolvesScopesAndProjectFiles() throws Exception {
    scratch.file(
        "test_flags/rule_defs.bzl",
        """
        universal_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string(default = "universal")},
        )
        target_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string(default = "target")},
        )
        project_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string(default = "project")},
        )
        default_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string()},
        )
        """);
    scratch.file(
        "test_flags/BUILD",
        """
        load(
            "//test_flags:rule_defs.bzl",
            "default_flag",
            "project_flag",
            "target_flag",
            "universal_flag",
        )
        universal_flag(
            name = "foo_universal",
            build_setting_default = "default",
        )
        target_flag(
            name = "foo_target",
            build_setting_default = "default",
        )
        project_flag(
            name = "foo_project",
            build_setting_default = "default",
        )
        default_flag(
            name = "foo_default",
            build_setting_default = "default",
        )
        """);
    scratch.file(
        "test_flags/PROJECT.scl",
        """
        load("//test:project_proto.scl", "project_pb2")
        project = project_pb2.Project.create(
            project_directories = ["//my_project"],
        )
        """);
    Label fooUniversal = Label.parseCanonical("//test_flags:foo_universal");
    Label fooTarget = Label.parseCanonical("//test_flags:foo_target");
    Label fooProject = Label.parseCanonical("//test_flags:foo_project");
    Label fooDefault = Label.parseCanonical("//test_flags:foo_default");

    StarlarkBuildSettingsDetailsValue details =
        executeFunction(
            StarlarkBuildSettingsDetailsValue.Key.create(
                ImmutableSet.of(fooUniversal, fooTarget, fooProject, fooDefault),
                ImmutableSet.of()));

    assertThat(details.buildSettingToScopeType())
        .containsExactly(
            fooUniversal,
            UNIVERSAL,
            fooTarget,
            new Scope.ScopeType(Scope.ScopeType.TARGET),
            fooProject,
            PROJECT,
            fooDefault,
            DEFAULT);
    assertThat(details.projectScopes())
        .containsExactly(
            fooProject,
            new Scope(PROJECT, new Scope.ScopeDefinition(ImmutableSet.of("//my_project"))));
    assertThat(details.hasProjectScopedBuildSettings()).isTrue();
    assertThat(details.projectScopeOf(fooProject))
        .isEqualTo(details.projectScopes().get(fooProject));
    assertThat(details.projectScopeOf(fooUniversal)).isNull();
    assertThat(details.covers(ImmutableSet.of(fooUniversal, fooTarget, fooProject, fooDefault)))
        .isTrue();
  }

  @Test
  public void ruleDefinedDefaultScope_customExecReferencedFlag() throws Exception {
    scratch.file(
        "test_flags/custom_exec.bzl",
        """
        my_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string(default = "exec:--//test_flags:host_foo")},
        )
        my_host_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
        )
        """);
    scratch.file(
        "test_flags/BUILD",
        """
        load("//test_flags:custom_exec.bzl", "my_flag", "my_host_flag")
        my_flag(
            name = "foo",
            build_setting_default = "default",
        )
        my_host_flag(
            name = "host_foo",
            build_setting_default = "host_default",
        )
        """);
    Label foo = Label.parseCanonical("//test_flags:foo");
    Label hostFoo = Label.parseCanonical("//test_flags:host_foo");

    StarlarkBuildSettingsDetailsValue detailsFromHostFlag =
        executeFunction(
            StarlarkBuildSettingsDetailsValue.Key.create(
                ImmutableSet.of(), ImmutableSet.of(hostFoo)));

    assertThat(detailsFromHostFlag.customExecScopeValues())
        .containsExactly(
            foo,
            new StarlarkBuildSettingsDetailsValue.CustomExecScopeValue(
                foo, "default", hostFoo, "host_default"));
    assertThat(detailsFromHostFlag.buildSettingToScopeType())
        .containsExactly(foo, new Scope.ScopeType("exec:--//test_flags:host_foo"));
    assertThat(detailsFromHostFlag.covers(ImmutableSet.of(), ImmutableSet.of(hostFoo))).isTrue();
    assertThat(detailsFromHostFlag.covers(ImmutableSet.of(foo), ImmutableSet.of(hostFoo))).isTrue();
    assertThat(
            detailsFromHostFlag.covers(
                ImmutableSet.of(Label.parseCanonical("//test_flags:other")),
                ImmutableSet.of(hostFoo)))
        .isFalse();

    StarlarkBuildSettingsDetailsValue detailsFromBuildSetting =
        executeFunction(
            StarlarkBuildSettingsDetailsValue.Key.create(ImmutableSet.of(foo), ImmutableSet.of()));

    assertThat(detailsFromBuildSetting.customExecScopeValues())
        .containsExactly(
            foo,
            new StarlarkBuildSettingsDetailsValue.CustomExecScopeValue(
                foo, "default", hostFoo, "host_default"));
    assertThat(detailsFromBuildSetting.buildSettingToScopeType())
        .containsExactly(foo, new Scope.ScopeType("exec:--//test_flags:host_foo"));
    assertThat(detailsFromBuildSetting.covers(ImmutableSet.of(foo), ImmutableSet.of())).isTrue();
    assertThat(detailsFromBuildSetting.covers(ImmutableSet.of(foo), ImmutableSet.of(hostFoo)))
        .isFalse();
  }

  @Test
  public void ruleDefinedDefaultScope_missingHostTarget_throwsNoSuchTargetException()
      throws Exception {
    scratch.file(
        "test_flags/custom_exec.bzl",
        """
        my_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string(default = "exec:--//test_flags:host_foo")},
        )
        """);
    scratch.file(
        "test_flags/BUILD",
        """
        load("//test_flags:custom_exec.bzl", "my_flag")
        my_flag(
            name = "foo",
            build_setting_default = "default",
        )
        """);
    Label hostFoo = Label.parseCanonical("//test_flags:host_foo");

    assertThrows(
        NoSuchTargetException.class,
        () ->
            executeFunction(
                StarlarkBuildSettingsDetailsValue.Key.create(
                    ImmutableSet.of(), ImmutableSet.of(hostFoo))));
  }

  @Test
  public void configFeatureFlags_resolvesScopesAndProjectFiles() throws Exception {
    scratch.file(
        "test_flags/BUILD",
        """
        load("//test_flags:build_setting.bzl", "bool_flag")
        bool_flag(
            name = "starlark_flag",
            build_setting_default = False,
            scope = "universal",
        )
        config_feature_flag(
            name = "project_ff",
            allowed_values = ["a", "b"],
            default_value = "a",
            scope = "project",
        )
        config_feature_flag(
            name = "default_ff",
            allowed_values = ["a", "b"],
            default_value = "a",
        )
        config_feature_flag(
            name = "universal_ff",
            allowed_values = ["a", "b"],
            default_value = "a",
            scope = "universal",
        )
        alias(
            name = "project_ff_alias",
            actual = ":project_ff",
        )
        """);
    scratch.file(
        "test_flags/PROJECT.scl",
        """
        load("//test:project_proto.scl", "project_pb2")
        project = project_pb2.Project.create(
            project_directories = ["//my_project"],
        )
        """);
    Label starlarkFlag = Label.parseCanonical("//test_flags:starlark_flag");
    Label projectFf = Label.parseCanonical("//test_flags:project_ff");
    Label projectFfAlias = Label.parseCanonical("//test_flags:project_ff_alias");
    Label defaultFf = Label.parseCanonical("//test_flags:default_ff");
    Label universalFf = Label.parseCanonical("//test_flags:universal_ff");
    ImmutableMap<Label, Object> options =
        ImmutableMap.of(
            starlarkFlag,
            true,
            projectFfAlias,
            new FeatureFlagValue.SetValue("b"),
            defaultFf,
            new FeatureFlagValue.SetValue("b"),
            universalFf,
            new FeatureFlagValue.SetValue("b"));

    StarlarkBuildSettingsDetailsValue.Key key =
        StarlarkBuildSettingsDetailsValue.keyForStarlarkOptions(options, ImmutableSet.of());
    assertThat(key).isNotNull();
    StarlarkBuildSettingsDetailsValue details = executeFunction(key);

    assertThat(details.buildSettings()).containsExactly(starlarkFlag);
    assertThat(details.featureFlags()).containsExactly(projectFfAlias, defaultFf, universalFf);
    // Feature flags are stripped unconditionally in exec transitions, so only Starlark build
    // settings are recorded in buildSettingToScopeType.
    assertThat(details.buildSettingToScopeType()).containsExactly(starlarkFlag, UNIVERSAL);
    Scope expectedProjectScope =
        new Scope(PROJECT, new Scope.ScopeDefinition(ImmutableSet.of("//my_project")));
    assertThat(details.projectScopes()).containsExactly(projectFf, expectedProjectScope);
    assertThat(details.hasProjectScopedBuildSettings()).isTrue();
    assertThat(details.projectScopeOf(projectFf)).isEqualTo(expectedProjectScope);
    assertThat(details.projectScopeOf(projectFfAlias)).isEqualTo(expectedProjectScope);
    assertThat(details.projectScopeOf(defaultFf)).isNull();
    assertThat(details.projectScopeOf(universalFf)).isNull();
    assertThat(details.covers(options)).isTrue();
    assertThat(
            details.covers(
                ImmutableMap.of(
                    Label.parseCanonical("//test_flags:other_ff"),
                    new FeatureFlagValue.SetValue("a"))))
        .isFalse();
  }

  @Test
  public void configFeatureFlagInBuildSettings_throwsTransitionException() throws Exception {
    scratch.file(
        "test_flags/BUILD",
        """
        config_feature_flag(
            name = "ff",
            allowed_values = ["a", "b"],
            default_value = "a",
            scope = "project",
        )
        """);
    Label ff = Label.parseCanonical("//test_flags:ff");

    TransitionException exception =
        assertThrows(
            TransitionException.class,
            () ->
                executeFunction(
                    StarlarkBuildSettingsDetailsValue.Key.create(
                        ImmutableSet.of(ff), ImmutableSet.of())));
    assertThat(exception).hasMessageThat().contains("not a build setting");
  }

  @Test
  public void configFeatureFlagMissingOrNonFeatureFlagTarget_treatedAsDefaultScope()
      throws Exception {
    scratch.file(
        "test_flags/BUILD",
        """
        filegroup(
            name = "not_a_flag",
            srcs = [],
        )
        """);
    Label notAFlag = Label.parseCanonical("//test_flags:not_a_flag");
    Label missingTarget = Label.parseCanonical("//test_flags:does_not_exist");
    Label missingPackage = Label.parseCanonical("//no_such_pkg:flag");

    StarlarkBuildSettingsDetailsValue details =
        executeFunction(
            StarlarkBuildSettingsDetailsValue.Key.create(
                ImmutableSet.of(),
                ImmutableSet.of(notAFlag, missingTarget, missingPackage),
                ImmutableSet.of()));

    assertThat(details.buildSettingToScopeType()).isEmpty();
    assertThat(details.projectScopes()).isEmpty();
    assertThat(details.scopeTypeOf(notAFlag)).isEqualTo(Scope.ScopeType.DEFAULT);
    assertThat(details.projectScopeOf(missingTarget)).isNull();
    assertThat(details.projectScopeOf(missingPackage)).isNull();
  }

  @Test
  public void configFeatureFlagInvalidOrExecScope_throwsTransitionException(
      @TestParameter({"bogus", "exec:--//test_flags:other", "exec:foo"}) String scope)
      throws Exception {
    scratch.file(
        "test_flags/BUILD",
        """
        config_feature_flag(
            name = "ff",
            allowed_values = ["a", "b"],
            default_value = "a",
            scope = "%s",
        )
        """
            .formatted(scope));
    Label ff = Label.parseCanonical("//test_flags:ff");

    TransitionException exception =
        assertThrows(
            TransitionException.class,
            () ->
                executeFunction(
                    StarlarkBuildSettingsDetailsValue.Key.create(
                        ImmutableSet.of(), ImmutableSet.of(ff), ImmutableSet.of())));
    assertThat(exception).hasMessageThat().contains("Invalid \"scope\" attribute value");
  }

  @Test
  public void configFeatureFlagMultiHopAliasInSamePackage_resolvesProjectScope() throws Exception {
    scratch.file(
        "test_flags/BUILD",
        """
        alias(
            name = "alias1",
            actual = ":alias2",
        )
        alias(
            name = "alias2",
            actual = "//other_flags:project_ff",
        )
        """);
    scratch.file(
        "other_flags/BUILD",
        """
        config_feature_flag(
            name = "project_ff",
            allowed_values = ["a", "b"],
            default_value = "a",
            scope = "project",
        )
        """);
    scratch.file(
        "other_flags/PROJECT.scl",
        """
        load("//test:project_proto.scl", "project_pb2")
        project = project_pb2.Project.create(
            project_directories = ["//my_project"],
        )
        """);
    Label alias1 = Label.parseCanonical("//test_flags:alias1");
    Label projectFf = Label.parseCanonical("//other_flags:project_ff");

    StarlarkBuildSettingsDetailsValue details =
        executeFunction(
            StarlarkBuildSettingsDetailsValue.Key.create(
                ImmutableSet.of(), ImmutableSet.of(alias1), ImmutableSet.of()));

    Scope expectedProjectScope =
        new Scope(PROJECT, new Scope.ScopeDefinition(ImmutableSet.of("//my_project")));
    assertThat(details.projectScopeOf(alias1)).isEqualTo(expectedProjectScope);
    assertThat(details.projectScopeOf(projectFf)).isEqualTo(expectedProjectScope);
  }

  private StarlarkBuildSettingsDetailsValue executeFunction(
      StarlarkBuildSettingsDetailsValue.Key key) throws Exception {
    SkyframeExecutor skyframeExecutor = getSkyframeExecutor();
    EvaluationResult<StarlarkBuildSettingsDetailsValue> result =
        SkyframeExecutorTestUtils.evaluate(skyframeExecutor, key, /* keepGoing= */ false, reporter);
    if (result.hasError()) {
      throw result.getError(key).getException();
    }
    return result.get(key);
  }
}
