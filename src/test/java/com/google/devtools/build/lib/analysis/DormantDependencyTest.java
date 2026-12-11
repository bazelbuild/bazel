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

package com.google.devtools.build.lib.analysis;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.util.AnalysisTestCase;
import com.google.devtools.build.lib.cmdline.TargetParsingException;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.packages.Attribute;
import com.google.devtools.build.lib.packages.Rule;
import com.google.devtools.build.lib.testutil.TestConstants;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for dormant dependencies. */
@RunWith(JUnit4.class)
public class DormantDependencyTest extends AnalysisTestCase {
  @Before
  public void enableDormantDeps() throws Exception {
    useConfiguration("--experimental_dormant_deps");
  }

  @Test
  public void testDormantLabelDisabledWithoutExperimentalFlag() throws Exception {
    useConfiguration("--noexperimental_dormant_deps");

    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          fail("should not be called")

        r = rule(
          implementation = _r_impl,
          attrs = {
            "dormant": attr.dormant_label(),
          })
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name="r")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//dormant:r"));
    assertContainsEvent("no field or method 'dormant_label'");
  }

  @Test
  public void testDormantAttribute() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          print("dormant label is " + str(ctx.attr.dormant.label))
          print("dormant label list is " + str(ctx.attr.dormant_list[0].label))
          return [DefaultInfo()]

        r = rule(
          implementation = _r_impl,
          dependency_resolution_rule = True,
          attrs = {
            "dormant": attr.dormant_label(),
            "dormant_list": attr.dormant_label_list(),
          })
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")

        filegroup(name="a")
        filegroup(name="b")
        r(name="r", dormant=":a", dormant_list=[":b"])
        """);

    update("//dormant:r");
    assertContainsEvent("dormant label is @@//dormant:a");
    assertContainsEvent("dormant label list is @@//dormant:b");
  }

  @Test
  public void testDormantAttributeComputedDefaultsFail() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          fail("should not happen")

        def computed_default():
          fail("should not happen")

        r = rule(
          implementation = _r_impl,
          dependency_resolution_rule = True,
          attrs = {
            "dormant": attr.dormant_label(default=computed_default),
          })
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name="r")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//dormant:r"));
    assertContainsEvent("got value of type 'function'");
  }

  @Test
  public void testDormantAttributeDefaultValues() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          print("dormant label is " + str(ctx.attr.dormant.label))
          print("dormant label list is " + str(ctx.attr.dormant_list[0].label))
          return [DefaultInfo()]

        r = rule(
          implementation = _r_impl,
          dependency_resolution_rule = True,
          attrs = {
            "dormant": attr.dormant_label(default="//dormant:a"),
            "dormant_list": attr.dormant_label_list(default=["//dormant:b"]),
          })
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")

        filegroup(name="a")
        filegroup(name="b")
        r(name="r")
        """);

    update("//dormant:r");
    assertContainsEvent("dormant label is @@//dormant:a");
    assertContainsEvent("dormant label list is @@//dormant:b");
  }

  @Test
  public void testExistenceOfMaterializerParameter() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          return [DefaultInfo()]

        def _label_materializer(*args, **kwargs):
          return None

        def _list_materializer(*args, **kwargs):
          return []

        r = rule(
          implementation = _r_impl,
          attrs = {
            "_materialized": attr.label(materializer=_label_materializer),
            "_materialized_list": attr.label_list(materializer=_list_materializer),
          })
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name="r")
        """);

    update("//dormant:r");
  }

  @Test
  public void testMaterializedOnNonHiddenAttribute() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          return [DefaultInfo()]

        def _label_materializer(*args, **kwargs):
          return None

        r = rule(
          implementation = _r_impl,
          attrs = {
            "materialized": attr.label(materializer=_label_materializer),
          })
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name="r")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//dormant:r"));
    assertContainsEvent("attribute must be private");
  }

  @Test
  public void testMaterializerAndDefaultAreIncompatible() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          return [DefaultInfo()]

        def _label_materializer(*args, **kwargs):
          return None

        def _list_materializer(*args, **kwargs):
          return []

        r = rule(
          implementation = _r_impl,
          attrs = {
            "_materialized": attr.label(
                materializer=_label_materializer,
                default=Label("//dormant:default")),
          })
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name="r")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//dormant:r"));
    assertContainsEvent("parameters are incompatible");
  }

  @Test
  public void testMaterializerAndMandatoryAreIncompatible() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          return [DefaultInfo()]

        def _label_materializer(*args, **kwargs):
          return None

        def _list_materializer(*args, **kwargs):
          return []

        r = rule(
          implementation = _r_impl,
          attrs = {
            "_materialized": attr.label(materializer=_label_materializer, mandatory=True),
          })
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name="r")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//dormant:r"));
    assertContainsEvent("parameters are incompatible");
  }

  @Test
  public void testMaterializerAndConfigurableAreIncompatible() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          return [DefaultInfo()]

        def _label_materializer(*args, **kwargs):
          return None

        def _list_materializer(*args, **kwargs):
          return []

        r = rule(
          implementation = _r_impl,
          attrs = {
            "_materialized": attr.label(materializer=_label_materializer, configurable=True),
          })
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name="r")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//dormant:r"));
    assertContainsEvent("parameters are incompatible");
  }

  @Test
  public void testMaterializerOnAspectNotAllowed() throws Exception {
    scratch.file(
        "a/a.bzl",
        """
        def _r_impl(ctx):
          fail("rule implementation should not be called")

        def _a_impl(target, ctx):
          fail("aspect implementation should not be called")

        def _materializer(ctx):
           fail("materializer should not be called")

        a = aspect(
          implementation = _a_impl,
          attrs = { "_materialized": attr.label_list(materializer=_materializer)})

        r = rule(
          implementation = _r_impl,
          attrs = { "dep": attr.label(aspects=[a])})
        """);

    scratch.file(
        "a/BUILD",
        """
        load(":a.bzl", "r")

        filegroup(name="f")
        r(name="r", dep=":f")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//a:r"));
    assertContainsEvent("has a materializer, which is not allowed on aspects");
  }

  @Test
  public void testAttributesOfDependencyResolutionRulesCannotBeMarkedOtherwise() throws Exception {
    scratch.file(
        "a/a.bzl",
        """
        def _a_impl(ctx):
          fail("rule implementation should not be called")

        a = rule(
          implementation = _a_impl,
          attrs = {"dep": attr.label(for_dependency_resolution = False)},
          dependency_resolution_rule = True)
        """);

    scratch.file(
        "a/BUILD",
        """
        load("//a:a.bzl", "a")
        a(name="x")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//a:x"));
    assertContainsEvent("explicitly marked as not for dependency resolution");
  }

  @Test
  public void testAttributesOfDependencyResolutionRulesAreNonconfigurable() throws Exception {
    scratch.file(
        "a/a.bzl",
        """
        def _a_impl(ctx):
          return [DefaultInfo()]

        a = rule(
          implementation = _a_impl,
          attrs = {"dep": attr.label()},
          dependency_resolution_rule = True)
        """);

    scratch.file("a/BUILD");
    scratch.file(
        "x/BUILD",
        """
        load("//a:a.bzl", "a")
        a(name="x")
        """);

    scratch.file(
        "y/BUILD",
        """
        load("//a:a.bzl", "a")
        config_setting(name = "cs", values = {"define": "cs"})
        a(name="y", dep=select({":cs": ":y1", "//conditions:default": ":y2"}))
        """);

    update("//x");
    Rule xRule = (Rule) getConfiguredTargetAndTarget("//x").getTargetForTesting();
    Attribute depAttribute =
        xRule.getRuleClassObject().getAttributeProvider().getAttributeByName("dep");
    assertThat(depAttribute.isConfigurable()).isFalse();
    assertThat(depAttribute.isForDependencyResolution()).isTrue();

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//y"));
    assertContainsEvent("attribute \"dep\" is not configurable");
  }

  @Test
  public void testRuleMustBeMarkedAsForDependencyResolution() throws Exception {
    scratch.file(
        "a/a.bzl",
        """
        def _a_impl(ctx):
          return []

        a = rule(
          implementation = _a_impl,
          attrs = {"dep": attr.dormant_label()})
        """);

    scratch.file(
        "a/BUILD",
        """
        load(":a.bzl", "a")
        a(name="a")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//a:a"));
    assertContainsEvent("Has dormant attributes ('dep')");
  }

  @Test
  public void testNoDormantDepsOnAspects() throws Exception {
    scratch.file(
        "a/a.bzl",
        """
        def _impl(*args):
          fail("should not be called")

        a = aspect(
          implementation = _impl,
          attrs = { "_dormant": attr.dormant_label(default="//x:x")})

        r = rule(
          implementation = _impl,
          attrs = { "dep": attr.label(aspects=[a]) })
        """);

    scratch.file(
        "a/BUILD",
        """
        load(":a.bzl", "r")
        r(name="a")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//a"));
    assertContainsEvent("'_dormant' has a dormant label type");
  }

  @Test
  public void testNoAspectsOnDependencyResolutionRules() throws Exception {
    scratch.file(
        "a/a.bzl",
        """
        def _impl(*args):
          fail("should not be called")

        a = aspect(implementation = _impl)

        r = rule(
          implementation = _impl,
          dependency_resolution_rule = True,
          attrs = {"dep": attr.label_list(aspects=[a])},
        )
        """);

    scratch.file(
        "a/BUILD",
        """
        load(":a.bzl", "r")
        r(name="r")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//a:r"));
    assertContainsEvent("cannot propagate aspects");
  }

  @Test
  public void testNoToolchainsOnDependencyResolutionRules() throws Exception {
    scratch.file(
        "a/a.bzl",
        """
        def _impl(*args):
          fail("should not be called")

        a = aspect(implementation = _impl)

        r = rule(
          implementation = _impl,
          dependency_resolution_rule = True,
          attrs = {"dep": attr.label_list()},
          toolchains = ["//a:nonexistent_toolchain"],
        )
        """);

    scratch.file(
        "a/BUILD",
        """
        load(":a.bzl", "r")
        r(name="r")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//a:r"));
    assertContainsEvent("cannot depend on toolchains");
  }

  @Test
  public void testErrorOnUnmarkedRuleInAttributeAvailableInMaterializers() throws Exception {
    scratch.file(
        "a/dormant.bzl",
        """
        def _component_impl(ctx):
          fail("should not be called")

        component = rule(
          implementation = _component_impl,
          dependency_resolution_rule = True,
          attrs = {
              "impl": attr.label(),
          })
        """);

    scratch.file(
        "a/BUILD",
        """
        load(":dormant.bzl", "component")
        component(name="c", impl=":bad")
        filegroup(name="bad")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(ViewCreationFailedException.class, () -> update("//a:c"));
    assertContainsEvent(
        "marked as available in materializers but prerequisite filegroup rule '//a:bad' isn't");
  }

  @Test
  public void testSubrulesCannotHaveDormantDeps() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _impl(ctx):
          fail("implementation should not be called")

        sub = subrule(implementation = _impl, attrs = {
          "_dormant": attr.dormant_label(default="//dormant:dormant"),
        })
        real = rule(implementation = _impl, attrs = {}, subrules = [sub])
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "real")
        real(name="real")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//dormant:real"));
    assertContainsEvent("subrule attributes may only be");
  }

  @Test
  public void testMarkedRulesCannotBeParents() throws Exception {
    scratch.file(
        "parent/parent.bzl",
        """
        def _impl(ctx):
          fail("rule implementation should not be called")

        p = rule(
          implementation = _impl,
          dependency_resolution_rule = True,
          attrs = {
              "dormant": attr.dormant_label(),
          })
        """);

    scratch.file("parent/BUILD");

    scratch.file(
        "unmarked/unmarked.bzl",
        """
        load("//parent:parent.bzl", "p")

        def _impl(ctx):
          fail("rule implementation should not be called")

        unmarked = rule(
          implementation = _impl,
          parent = p,
          attrs = {})
        """);

    scratch.file(
        "unmarked/BUILD",
        """
        load(":unmarked.bzl", "unmarked")
        unmarked(name="unmarked")
        """);

    scratch.file(
        "marked/marked.bzl",
        """
        load("//parent:parent.bzl", "p")

        def _impl(ctx):
          fail("rule implementation should not be called")

        marked = rule(
          implementation = _impl,
          dependency_resolution_rule = True,
          parent = p,
          attrs = {})
        """);

    scratch.file(
        "marked/BUILD",
        """
        load(":marked.bzl", "marked")
        marked(name="marked")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//unmarked:unmarked"));
    assertContainsEvent("cannot be parents");

    assertThrows(TargetParsingException.class, () -> update("//marked:marked"));
    assertContainsEvent("cannot be parents");
  }

  @Test
  public void testMarkedRulesCannotHaveParents() throws Exception {
    scratch.file(
        "a/dormant.bzl",
        """
        def _impl(ctx):
          fail("rule implementation should not be called")


        p = rule(
          implementation = _impl,
          attrs = {})

        r = rule(
          implementation = _impl,
          dependency_resolution_rule = True,
          parent = p,
          attrs = {})
        """);

    scratch.file(
        "a/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name="r")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//a:r"));
    assertContainsEvent("cannot have a parent");
  }

  @Test
  public void testMarkedRulesCannotCreateActions() throws Exception {
    scratch.file(
        "a/dormant.bzl",
        """
        def _r_impl(ctx):
          a = ctx.actions.declare_file("f")
          ctx.actions.write(a, "foo")
          return [DefaultInfo(files=depset([a]))]

        r = rule(
          implementation = _r_impl,
          dependency_resolution_rule = True,
          attrs = {})
        """);

    scratch.file(
        "a/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name="r")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(ViewCreationFailedException.class, () -> update("//a:r"));
    assertContainsEvent("shouldn't have actions");
  }

  @Test
  public void testAllowlistForDormantAttributes() throws Exception {
    scratch.overwriteFile(
        TestConstants.TOOLS_REPOSITORY_SCRATCH
            + "tools/allowlists/dormant_dependency_allowlist/BUILD",
        """
        package_group(
        name = 'dormant_dependency_allowlist',
          # This rule is in @bazel_tools but must reference a package in the main repository.
          # (the value of packages= can't cross repositories at the moment)
          includes = ['@@//pkg:pkg'])
        """);

    scratch.file(
        "pkg/BUILD",
        """
        package_group(name='pkg', packages=['//ok/...'])
        """);

    String dormantRule =
        """
        def _impl(ctx):
          return [DefaultInfo()]
        r = rule(
            implementation = _impl,
            dependency_resolution_rule = True,
            attrs={"dormant": attr.dormant_label()})
        """;

    String dormantBuildFile =
        """
        load(":r.bzl", "r")
        filegroup(name="dep")
        r(name="r", dormant=":dep")
        """;
    scratch.file("ok/r.bzl", dormantRule);
    scratch.file("ok/BUILD", dormantBuildFile);
    scratch.file("bad/r.bzl", dormantRule);
    scratch.file("bad/BUILD", dormantBuildFile);

    update("//ok:r");

    reporter.removeHandler(failFastHandler);
    assertThrows(ViewCreationFailedException.class, () -> update("//bad:r"));
    assertContainsEvent("Non-allowlisted use of dormant dependencies");
  }

  private void writeSimpleDormantRules() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
ComponentInfo = provider(fields = ["components"])

def _component_impl(ctx):
  current = struct(label=ctx.label, impl = ctx.attr.impl)
  transitive = [d[ComponentInfo].components for d in ctx.attr.deps]
  return [
    ComponentInfo(components = depset(direct = [current], transitive = transitive)),
  ]

component = rule(
  implementation = _component_impl,
  attrs = {
    "deps": attr.label_list(providers = [ComponentInfo]),
    "impl": attr.dormant_label(),
  },
  provides = [ComponentInfo],
  dependency_resolution_rule = True,
)

def _binary_impl(ctx):
  return [DefaultInfo(files=depset(ctx.files._impls))]

def _materializer(ctx):
  all = depset(transitive = [d[ComponentInfo].components for d in ctx.attr.components])
  selected = [c.impl for c in all.to_list() if "yes" in str(c.label)]
  return selected

binary = rule(
  implementation = _binary_impl,
  attrs = {
      "components": attr.label_list(providers = [ComponentInfo], for_dependency_resolution = True),
      "_impls": attr.label_list(materializer = _materializer),
  })
""");

    scratch.file("dormant/BUILD");
  }

  @Test
  public void testSmoke() throws Exception {
    writeSimpleDormantRules();
    scratch.file(
        "a/BUILD",
        """
        load("//dormant:dormant.bzl", "component", "binary")

        component(name="a_yes", impl=":a_impl")
        component(name="b_no", deps = [":c_yes", ":d_no"], impl=":b_impl")
        component(name="c_yes", impl=":c_impl")
        component(name="d_no", impl=":d_impl")

        binary(name="bin", components=[":a_yes", ":b_no"])
        [filegroup(name=x + "_impl", srcs=[x]) for x in ["a", "b", "c", "d"]]
        """);

    update("//a:bin");
    ConfiguredTarget target = getConfiguredTarget("//a:bin");
    NestedSet<Artifact> filesToBuild = target.getProvider(FileProvider.class).getFilesToBuild();
    assertThat(ActionsTestUtil.baseArtifactNames(filesToBuild)).containsExactly("a", "c");
  }

  @Test
  public void testErrorOnUnmarkedAttribute() throws Exception {
    scratch.file(
        "a/dormant.bzl",
        """
        ComponentInfo = provider(fields = ["components"])

        def _binary_impl(ctx):
          return [DefaultInfo(files=depset([]))]

        def _materializer(ctx):
          return ctx.attr.dep[ComponentInfo].components

        binary = rule(
          implementation = _binary_impl,
          attrs = {
              "dep": attr.label(),
              "_impls": attr.label_list(materializer = _materializer),
          })
        """);

    scratch.file(
        "a/BUILD",
        """
        load(":dormant.bzl", "binary")
        binary(name="bin", dep=":dep")
        filegroup(name="dep")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(ViewCreationFailedException.class, () -> update("//a:bin"));
    assertContainsEvent("not available in materializer");
  }

  @Test
  public void testMaterializersOnDependencyResolutionRulesDisallowed() throws Exception {
    scratch.file(
        "a/dormant.bzl",
        """
        def _impl(ctx):
            return [DefaultInfo()]

        def _materializer(ctx):
            return []

        rr = rule(
            dependency_resolution_rule = True,
            implementation = _impl,
            attrs = {
                "_mat": attr.label_list(materializer = _materializer),
            },
        )
        """);

    scratch.file(
        "a/BUILD",
        """
        load(":dormant.bzl", "rr")
        rr(name="rr")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//a:rr"));
    assertContainsEvent("has a materializer which is not allowed");
  }

  @Test
  public void testSplitConfigurationOnMaterializingAttribute() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        ComponentInfo = provider(fields = ["impls"])

        def _component_impl(ctx):
          return [ComponentInfo(impls = ctx.attr.impls)]

        component = rule(
          implementation = _component_impl,
          attrs = { "impls": attr.dormant_label_list() },
          provides = [ComponentInfo],
          dependency_resolution_rule = True,
        )

        def _binary_impl(ctx):
          return [DefaultInfo(files=depset(ctx.files._impls))]

        def _materializer(ctx):
          return ctx.attr.component[ComponentInfo].impls

        def _transition_impl(settings, attr):
          return [
            {"//command_line_option:compilation_mode": "dbg"},
            {"//command_line_option:compilation_mode": "opt"},
          ]

        _transition = transition(
          implementation = _transition_impl,
          inputs = [],
          outputs = ["//command_line_option:compilation_mode"])

        binary = rule(
          implementation = _binary_impl,
          attrs = {
              "component": attr.label(
                  providers = [ComponentInfo], for_dependency_resolution = True),
              "_impls": attr.label_list(materializer = _materializer, cfg = _transition),
          })\
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "component", "binary")
        genrule(name="g1", srcs=[], outs=["g1o"], cmd="echo GO >$@")
        genrule(name="g2", srcs=[], outs=["g2o"], cmd="echo GO >$@")
        component(name="c", impls=[":g1", ":g2"])
        binary(name="b", component=":c")
        """);

    update("//dormant:b");
    ConfiguredTarget target = getConfiguredTarget("//dormant:b");
    NestedSet<Artifact> filesToBuild = target.getProvider(FileProvider.class).getFilesToBuild();

    // Two deps in two configurations must be four artifacts altogether
    assertThat(filesToBuild.toList()).hasSize(4);
  }

  @Test
  public void testAspectOnDependencyResolutionRule() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _propagator_impl(ctx):
          return [DefaultInfo(files=depset(ctx.files.dep))]

        def _asp_impl(target, ctx):
          o = ctx.actions.declare_file("o")
          ctx.actions.write(o, "CONTENT")
          return [DefaultInfo(files=depset([o]))]

        def _dep_impl(ctx):
          return [DefaultInfo()]

        dep = rule(
          implementation = _dep_impl,
          dependency_resolution_rule=True,
          attrs = {})

        asp = aspect(implementation = _asp_impl)

        propagator = rule(
            implementation = _propagator_impl,
            attrs = {"dep": attr.label(for_dependency_resolution=True, aspects=[asp])})
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "propagator", "dep")
        dep(name="dep")
        propagator(name="propagator", dep=":dep")
        """);

    update("//dormant:propagator");
    ConfiguredTarget propagator = getConfiguredTarget("//dormant:propagator");
    NestedSet<Artifact> filesToBuild = propagator.getProvider(FileProvider.class).getFilesToBuild();
    assertThat(ActionsTestUtil.baseArtifactNames(filesToBuild)).containsExactly("o");
  }

  @Test
  public void testMaterializerReadsTargetsOfEarlierMaterializer() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        LazyInfo = provider(fields = ["lazy"])

        def _component_impl(ctx):
          return [LazyInfo(lazy = depset(ctx.attr.lazy))]

        component = rule(
          implementation = _component_impl,
          attrs = {"lazy": attr.dormant_label_list()},
          dependency_resolution_rule = True,
        )

        def _first_hop(ctx):
          return depset(transitive = [d[LazyInfo].lazy for d in ctx.attr.deps]).to_list()

        def _second_hop(ctx):
          return depset(transitive = [d[LazyInfo].lazy for d in ctx.attr._first]).to_list()

        def _binary_impl(ctx):
          return [DefaultInfo(files = depset(ctx.files._second))]

        binary = rule(
          implementation = _binary_impl,
          attrs = {
              "deps": attr.label_list(for_dependency_resolution = True),
              "_first": attr.label_list(
                  materializer = _first_hop,
                  for_dependency_resolution = True,
              ),
              "_second": attr.label_list(materializer = _second_hop),
          })
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "binary", "component")
        component(name = "a", lazy = [":b"])
        component(name = "b", lazy = [":c"])
        filegroup(name = "c", srcs = ["c.txt"])
        binary(name = "bin", deps = [":a"])
        """);

    update("//dormant:bin");
    ConfiguredTarget target = getConfiguredTarget("//dormant:bin");
    NestedSet<Artifact> filesToBuild = target.getProvider(FileProvider.class).getFilesToBuild();
    assertThat(ActionsTestUtil.baseArtifactNames(filesToBuild)).containsExactly("c.txt");
  }

  @Test
  public void testChainedMaterializersRunInDeclarationOrder() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        LazyInfo = provider(fields = ["lazy"])

        def _component_impl(ctx):
          return [LazyInfo(lazy = depset(ctx.attr.lazy))]

        component = rule(
          implementation = _component_impl,
          attrs = {"lazy": attr.dormant_label_list()},
          dependency_resolution_rule = True,
        )

        def _lazy_of(targets):
          return depset(transitive = [t[LazyInfo].lazy for t in targets]).to_list()

        def _hop_z(ctx):
          return _lazy_of(ctx.attr.deps)

        def _hop_a(ctx):
          return _lazy_of(ctx.attr._hop_z)

        def _last(ctx):
          return _lazy_of(ctx.attr._hop_a)

        def _binary_impl(ctx):
          return [DefaultInfo(files = depset(ctx.files._last))]

        binary = rule(
          implementation = _binary_impl,
          attrs = {
              "deps": attr.label_list(for_dependency_resolution = True),
              "_hop_z": attr.label_list(materializer = _hop_z, for_dependency_resolution = True),
              "_hop_a": attr.label_list(materializer = _hop_a, for_dependency_resolution = True),
              "_last": attr.label_list(materializer = _last),
          })
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "binary", "component")
        component(name = "a", lazy = [":b"])
        component(name = "b", lazy = [":c"])
        component(name = "c", lazy = [":d"])
        filegroup(name = "d", srcs = ["d.txt"])
        binary(name = "bin", deps = [":a"])
        """);

    update("//dormant:bin");
    ConfiguredTarget target = getConfiguredTarget("//dormant:bin");
    NestedSet<Artifact> filesToBuild = target.getProvider(FileProvider.class).getFilesToBuild();
    assertThat(ActionsTestUtil.baseArtifactNames(filesToBuild)).containsExactly("d.txt");
  }

  private void writeChainRules(String hops) throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        LazyInfo = provider(fields = ["lazy"])

        def _component_impl(ctx):
          return [LazyInfo(lazy = depset(ctx.attr.lazy))]

        component = rule(
          implementation = _component_impl,
          attrs = {"lazy": attr.dormant_label_list()},
          dependency_resolution_rule = True,
        )

        def _lazy_of(targets):
          return depset(transitive = [t[LazyInfo].lazy for t in targets]).to_list()

        def _binary_impl(ctx):
          return [DefaultInfo()]
        """
            + hops);
    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "binary", "component")
        component(name = "a", lazy = [":b"])
        component(name = "b")
        binary(name = "bin", deps = [":a"])
        """);
  }

  @Test
  public void testChainedMaterializerCannotReadLaterOne() throws Exception {
    writeChainRules(
        """
        def _early(ctx):
          return _lazy_of(ctx.attr._late)

        binary = rule(
          implementation = _binary_impl,
          attrs = {
              "deps": attr.label_list(for_dependency_resolution = True),
              "_early": attr.label_list(materializer = _early, for_dependency_resolution = True),
              "_late": attr.label_list(materializer = _early, for_dependency_resolution = True),
          })
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(ViewCreationFailedException.class, () -> update("//dormant:bin"));
    assertContainsEvent("attribute '_late' not available in materializer");
  }

  @Test
  public void testChainedMaterializerCannotReadItself() throws Exception {
    writeChainRules(
        """
        def _self(ctx):
          return _lazy_of(ctx.attr._self)

        binary = rule(
          implementation = _binary_impl,
          attrs = {
              "deps": attr.label_list(for_dependency_resolution = True),
              "_self": attr.label_list(materializer = _self, for_dependency_resolution = True),
          })
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(ViewCreationFailedException.class, () -> update("//dormant:bin"));
    assertContainsEvent("attribute '_self' not available in materializer");
  }

  @Test
  public void testChainedMaterializerSeesEarlierEmptyOne() throws Exception {
    writeChainRules(
        """
        def _empty(ctx):
          return []

        def _reads_empty(ctx):
          print("EARLIER HOP " + str(ctx.attr._empty))
          return _lazy_of(ctx.attr._empty)

        binary = rule(
          implementation = _binary_impl,
          attrs = {
              "deps": attr.label_list(for_dependency_resolution = True),
              "_empty": attr.label_list(materializer = _empty, for_dependency_resolution = True),
              "_next": attr.label_list(
                  materializer = _reads_empty,
                  for_dependency_resolution = True,
              ),
          })
        """);

    update("//dormant:bin");
    assertContainsEvent("EARLIER HOP []");
  }

  @Test
  public void testChainedMaterializerErrorStopsLaterMaterializers() throws Exception {
    writeChainRules(
        """
        def _first(ctx):
          fail("FIRST HOP FAILED")

        def _second(ctx):
          fail("SECOND HOP RAN")

        binary = rule(
          implementation = _binary_impl,
          attrs = {
              "deps": attr.label_list(for_dependency_resolution = True),
              "_first": attr.label_list(materializer = _first, for_dependency_resolution = True),
              "_second": attr.label_list(materializer = _second),
          })
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(ViewCreationFailedException.class, () -> update("//dormant:bin"));
    assertContainsEvent("FIRST HOP FAILED");
    assertDoesNotContainEvent("SECOND HOP RAN");
  }

  @Test
  public void testChainedMaterializerOnSingleLabel() throws Exception {
    writeChainRules(
        """
        def _first(ctx):
          lazy = _lazy_of(ctx.attr.deps)
          return lazy[0] if lazy else None

        def _second(ctx):
          print("SINGLE HOP " + str(ctx.attr._first.label))
          return []

        binary = rule(
          implementation = _binary_impl,
          attrs = {
              "deps": attr.label_list(for_dependency_resolution = True),
              "_first": attr.label(materializer = _first, for_dependency_resolution = True),
              "_second": attr.label_list(materializer = _second),
          })
        """);

    update("//dormant:bin");
    assertContainsEvent("SINGLE HOP @@//dormant:b");
  }

  @Test
  public void testChainedMaterializerReturningRegularRuleFailsBeforeLaterOnes() throws Exception {
    writeChainRules(
        """
        def _first(ctx):
          return _lazy_of(ctx.attr.deps)

        def _second(ctx):
          print("SECOND HOP RAN")
          return _lazy_of(ctx.attr._first)

        binary = rule(
          implementation = _binary_impl,
          attrs = {
              "deps": attr.label_list(for_dependency_resolution = True),
              "_first": attr.label_list(materializer = _first, for_dependency_resolution = True),
              "_second": attr.label_list(materializer = _second),
          })
        """);
    scratch.overwriteFile(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "binary", "component")
        component(name = "a", lazy = [":regular"])
        filegroup(name = "regular")
        binary(name = "bin", deps = [":a"])
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(ViewCreationFailedException.class, () -> update("//dormant:bin"));
    assertContainsEvent(
        "marked as available in materializers but prerequisite filegroup rule '//dormant:regular'"
            + " isn't");
    assertDoesNotContainEvent("SECOND HOP RAN");
  }

  @Test
  public void testChainedMaterializerReturningPackageGroupPassesTheEarlyCheck() throws Exception {
    writeChainRules(
        """
        def _first(ctx):
          return _lazy_of(ctx.attr.deps)

        def _second(ctx):
          print("SECOND HOP SAW " + ",".join([str(t.label) for t in ctx.attr._first]))
          return []

        binary = rule(
          implementation = _binary_impl,
          attrs = {
              "deps": attr.label_list(for_dependency_resolution = True),
              "_first": attr.label_list(materializer = _first, for_dependency_resolution = True),
              "_second": attr.label_list(materializer = _second),
          })
        """);
    scratch.overwriteFile(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "binary", "component")
        component(name = "a", lazy = [":group"])
        package_group(name = "group", packages = ["//dormant"])
        binary(name = "bin", deps = [":a"])
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(ViewCreationFailedException.class, () -> update("//dormant:bin"));
    assertContainsEvent("SECOND HOP SAW @@//dormant:group");
    assertDoesNotContainEvent("marked as available in materializers");
    assertContainsEvent("package group '//dormant:group' is misplaced here");
  }

  @Test
  public void testLabelInMaterializer() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _binary_impl(ctx):
          return [DefaultInfo()]

        def _materializer(ctx):
          print("MATERIALIZER LABEL " + str(ctx.label))
          return []

        binary = rule(
          implementation = _binary_impl,
          attrs = { "_materialized": attr.label_list(materializer = _materializer) })
        """);

    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "binary")
        binary(name="binary")
        """);

    update("//dormant:binary");
    assertContainsEvent("MATERIALIZER LABEL @@//dormant:binary");
  }

  @Test
  public void testMaterializerAndMandatoryFlagAreIncompatible() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          return [DefaultInfo()]

        def _label_materializer(*args, **kwargs):
          return None

        r = rule(
          implementation = _r_impl,
          attrs = {
            "_materialized": attr.label(
              materializer = _label_materializer,
              flags = ["MANDATORY"],
            ),
          })
        """);
    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name = "r")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//dormant:r"));
    assertContainsEvent("The 'materializer' and 'mandatory' parameters are incompatible");
  }

  @Test
  public void testMaterializerAndForDependencyResolutionParamAreCompatible() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          return [DefaultInfo()]

        def _label_materializer(*args, **kwargs):
          return None

        r = rule(
          implementation = _r_impl,
          attrs = {
            "_materialized": attr.label(
              materializer = _label_materializer,
              for_dependency_resolution = True,
            ),
          })
        """);
    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name = "r")
        """);

    update("//dormant:r");
    assertNoEvents();
  }

  @Test
  public void testMaterializerAndForDependencyResolutionFlagAreCompatible() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          return [DefaultInfo()]

        def _label_materializer(*args, **kwargs):
          return None

        r = rule(
          implementation = _r_impl,
          attrs = {
            "_materialized": attr.label(
              materializer = _label_materializer,
              flags = ["FOR_DEPENDENCY_RESOLUTION"],
            ),
          })
        """);
    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name = "r")
        """);

    update("//dormant:r");
    assertNoEvents();
  }

  @Test
  public void testMaterializerAndTaggableFlagAreIncompatible() throws Exception {
    scratch.file(
        "dormant/dormant.bzl",
        """
        def _r_impl(ctx):
          return [DefaultInfo()]

        def _list_materializer(*args, **kwargs):
          return []

        r = rule(
          implementation = _r_impl,
          attrs = {
            "_materialized": attr.label_list(
              materializer = _list_materializer,
              flags = ["TAGGABLE", "NONCONFIGURABLE"],
            ),
          })
        """);
    scratch.file(
        "dormant/BUILD",
        """
        load(":dormant.bzl", "r")
        r(name = "r")
        """);

    reporter.removeHandler(failFastHandler);
    assertThrows(TargetParsingException.class, () -> update("//dormant:r"));
    assertContainsEvent(
        "flag 'TAGGABLE' cannot be used with a computed, late-bound, or materializing default");
  }
}
