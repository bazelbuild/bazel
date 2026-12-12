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
package com.google.devtools.build.lib.analysis.starlark;

import static com.google.common.collect.ImmutableList.toImmutableList;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Maps;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.analysis.AliasProvider;
import com.google.devtools.build.lib.analysis.AspectContext;
import com.google.devtools.build.lib.analysis.DormantDependency;
import com.google.devtools.build.lib.analysis.FilesToRunProvider;
import com.google.devtools.build.lib.analysis.PrerequisiteArtifacts;
import com.google.devtools.build.lib.analysis.PrerequisitesCollection;
import com.google.devtools.build.lib.analysis.TransitiveInfoCollection;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.packages.Attribute;
import com.google.devtools.build.lib.packages.AttributeProvider;
import com.google.devtools.build.lib.packages.AttributeProvider.RuleContextAttributes;
import com.google.devtools.build.lib.packages.BuildType;
import com.google.devtools.build.lib.packages.StructImpl;
import com.google.devtools.build.lib.packages.StructProvider;
import com.google.devtools.build.lib.packages.StructProvider.Fields;
import com.google.devtools.build.lib.packages.Type;
import com.google.devtools.build.lib.packages.Type.LabelClass;
import com.google.devtools.build.lib.starlarkbuildapi.StarlarkAttributesCollectionApi;
import com.google.devtools.build.lib.starlarkbuildapi.platform.ExecGroupCollectionApi;
import com.google.devtools.build.lib.starlarkbuildapi.platform.ToolchainContextApi;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import java.util.Collection;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import javax.annotation.Nullable;
import net.starlark.java.eval.Dict;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.Printer;
import net.starlark.java.eval.Starlark;
import net.starlark.java.eval.StarlarkList;
import net.starlark.java.eval.StarlarkSemantics;

/** Information about attributes of a rule an aspect is applied to. */
public class StarlarkAttributesCollection implements StarlarkAttributesCollectionApi {
  private final StarlarkRuleContext starlarkRuleContext;
  private final StructImpl attrObject;
  private final StructImpl executableObject;
  private final StructImpl fileObject;
  private final ImmutableList<Attribute> fileAttributes;
  private final boolean mainAspect;
  @Nullable private StructImpl filesObject;
  private final ImmutableMap<Artifact, FilesToRunProvider> executableRunfilesMap;
  private final String ruleClassName;
  private final Dict<String, String> ruleVariables;

  private StarlarkAttributesCollection(
      StarlarkRuleContext starlarkRuleContext,
      String ruleClassName,
      Fields attrs,
      Fields executables,
      Fields singleFiles,
      ImmutableList<Attribute> fileAttributes,
      boolean mainAspect,
      ImmutableMap<Artifact, FilesToRunProvider> executableRunfilesMap,
      Dict<String, String> ruleVariables) {
    this.starlarkRuleContext = starlarkRuleContext;
    this.ruleClassName = ruleClassName;
    attrObject =
        attrs.build( StarlarkAttributeTransitionProvider.ERROR_MESSAGE_FOR_NO_ATTR);
    executableObject =
        executables.build(
            "No attribute '%s' in executable. Make sure there is a label type attribute marked "
                + "as 'executable' with this name");
    fileObject =
        singleFiles.build(
            "No attribute '%s' in file. Make sure there is a label type attribute marked "
                + "as 'allow_single_file' with this name");
    this.fileAttributes = fileAttributes;
    this.mainAspect = mainAspect;
    this.executableRunfilesMap = executableRunfilesMap;
    this.ruleVariables = ruleVariables;
  }

  private void checkMutable(String attrName) throws EvalException {
    starlarkRuleContext.checkMutable("rule." + attrName);
  }

  @Override
  public StructImpl getAttr() throws EvalException {
    checkMutable("attr");
    return attrObject;
  }

  @Override
  public StructImpl getExecutable() throws EvalException {
    checkMutable("executable");
    return executableObject;
  }

  @Override
  public StructImpl getFile() throws EvalException {
    checkMutable("file");
    return fileObject;
  }

  @Override
  public StructImpl getFiles() throws EvalException {
    checkMutable("files");
    if (filesObject == null) {
      // Only the live rule context owns the prerequisites. In an aspect, ctx.files and
      // ctx.rule.files can have identical field names but different dependencies.
      var context = starlarkRuleContext.getRuleContext();
      var prerequisites =
          mainAspect
              ? ((AspectContext) context).getMainAspectPrerequisitesCollection()
              : context.getRulePrerequisitesCollection();
      Map<String, Object> fields = Maps.newHashMapWithExpectedSize(fileAttributes.size());
      for (Attribute attribute : fileAttributes) {
        NestedSet<Artifact> files =
            PrerequisiteArtifacts.nestedSet(prerequisites.getPrerequisites(attribute.getName()));
        fields.put(
            attribute.getPublicName(),
            files.isEmpty()
                ? StarlarkList.empty()
                : StarlarkList.lazyImmutable(
                    (StarlarkList.SerializableListSupplier<Artifact>) files::toList));
      }
      filesObject =
          StructProvider.STRUCT.create(
              fields,
              "No attribute '%s' in files. Make sure there is a label or label_list type attribute "
                  + "with this name");
    }
    return filesObject;
  }

  @Override
  public String getRuleClassName() throws EvalException {
    checkMutable("kind");
    return ruleClassName;
  }

  @Override
  public ToolchainContextApi toolchains() throws EvalException {
    checkMutable("toolchains");
    if (((AspectContext) starlarkRuleContext.getRuleContext()).getBaseTargetToolchainContexts()
        == null) {
      return StarlarkToolchainContext.TOOLCHAINS_NOT_VALID;
    }
    var aspectContext = ((AspectContext) starlarkRuleContext.getRuleContext());

    return StarlarkToolchainContext.create(
        aspectContext
            .getBaseTargetToolchainContexts()
            .getDefaultToolchainContext()
            .targetDescription(),
        /* resolveToolchainDataFunc= */ aspectContext::getToolchainTarget,
        /* resolvedToolchainTypeLabels= */ aspectContext.getRequestedToolchainTypesLabels());
  }

  @Override
  public ExecGroupCollectionApi execGroups() throws EvalException {
    checkMutable("exec_groups");
    if (((AspectContext) starlarkRuleContext.getRuleContext()).getBaseTargetToolchainContexts()
        == null) {
      return StarlarkExecGroupCollection.EXEC_GROUP_COLLECTION_NOT_VALID;
    }
    // Create a thin wrapper around the toolchain collection, to expose the Starlark API.
    return StarlarkExecGroupCollection.create(
        ((AspectContext) starlarkRuleContext.getRuleContext()).getBaseTargetToolchainContexts());
  }

  public ImmutableMap<Artifact, FilesToRunProvider> getExecutableRunfilesMap() {
    return executableRunfilesMap;
  }

  @Override
  public boolean isImmutable() {
    return starlarkRuleContext.isImmutable();
  }

  @Override
  public void repr(Printer printer, StarlarkSemantics semantics) {
    printer.append("<rule collection for " + starlarkRuleContext.getRuleLabelCanonicalName() + ">");
  }

  public static Builder builder(
      StarlarkRuleContext ruleContext,
      PrerequisitesCollection prerequisitesCollection,
      int expectedAttributeCount) {
    return new Builder(ruleContext, prerequisitesCollection, expectedAttributeCount, null);
  }

  static Builder forRule(
      StarlarkRuleContext ruleContext,
      PrerequisitesCollection prerequisitesCollection,
      RuleContextAttributes layout) {
    return new Builder(ruleContext, prerequisitesCollection, layout.attributes().size(), layout);
  }

  /** A builder for {@link StarlarkAttributesCollection}. */
  public static class Builder {
    private final StarlarkRuleContext context;
    private final PrerequisitesCollection prerequisites;

    @Nullable private final RuleContextAttributes layout;
    private int nextAttribute;
    private final Fields attrBuilder;
    private final Fields executableBuilder;
    private final ImmutableMap.Builder<Artifact, FilesToRunProvider> executableRunfilesbuilder =
        ImmutableMap.builder();
    private final Fields fileBuilder;
    private final ImmutableList.Builder<Attribute> fileAttributes = ImmutableList.builder();
    private final HashSet<Artifact> seenExecutables = new HashSet<>();
    private final Dict.Builder<String, String> ruleVariablesBuilder = new Dict.Builder<>();

    private Builder(
        StarlarkRuleContext ruleContext,
        PrerequisitesCollection prerequisitesCollection,
        int expectedAttributeCount,
        @Nullable RuleContextAttributes layout) {
      this.context = ruleContext;
      this.prerequisites = prerequisitesCollection;
      this.layout = layout;
      this.attrBuilder = layout == null ? new Fields(expectedAttributeCount) : layout.attr().newFields();
      this.fileBuilder = layout == null ? new Fields(0) : layout.file().newFields();
      this.executableBuilder = layout == null ? new Fields(0) : layout.executable().newFields();
    }

    private static Map<Label, TransitiveInfoCollection> buildPrequisiteMap(
        List<? extends TransitiveInfoCollection> prerequisites) {
      Map<Label, TransitiveInfoCollection> prerequisiteMap =
          Maps.newHashMapWithExpectedSize(prerequisites.size());
      for (TransitiveInfoCollection prereq : prerequisites) {
        prerequisiteMap.put(AliasProvider.getDependencyLabel(prereq), prereq);
      }
      return prerequisiteMap;
    }

    static Dict<String, TransitiveInfoCollection> convertStringToLabelMap(
        Map<String, Label> unconfiguredValue,
        List<? extends TransitiveInfoCollection> prerequisites) {
      var prerequisiteMap = buildPrequisiteMap(prerequisites);
      ImmutableMap.Builder<String, TransitiveInfoCollection> builder =
          ImmutableMap.builderWithExpectedSize(unconfiguredValue.size());
      unconfiguredValue.forEach((key, label) -> {
        TransitiveInfoCollection prereq = prerequisiteMap.get(label);
        // May be null if filtered by SILENT_RULECLASS_FILTER
        if (prereq != null) {
          builder.put(key, prereq);
        }
      });
      return Dict.immutableCopyOf(builder.buildOrThrow());
    }

    static Dict<String, StarlarkList<TransitiveInfoCollection>> convertStringToLabelListMap(
        Map<String, List<Label>> unconfiguredValue,
        List<? extends TransitiveInfoCollection> prerequisites) {
      var prerequisiteMap = buildPrequisiteMap(prerequisites);
      ImmutableMap.Builder<String, StarlarkList<TransitiveInfoCollection>> builder =
          ImmutableMap.builderWithExpectedSize(unconfiguredValue.size());
      unconfiguredValue.forEach((key, labels) -> {
        ImmutableList.Builder<TransitiveInfoCollection> listBuilder =
            ImmutableList.builderWithExpectedSize(labels.size());
        for (Label label : labels) {
          TransitiveInfoCollection prereq = prerequisiteMap.get(label);
          // May be null if filtered by SILENT_RULECLASS_FILTER
          if (prereq != null) {
            listBuilder.add(prereq);
          }
        }
        builder.put(key, StarlarkList.immutableCopyOf(listBuilder.build()));
      });
      return Dict.immutableCopyOf(builder.buildOrThrow());
    }

    @Nullable
    private static Object maybeDirectVal(Attribute a, Object val) {
      Type<?> type = a.getType();

      if (type == BuildType.DORMANT_LABEL) {
        return val == null
            ? Starlark.NONE
            : new DormantDependency(BuildType.DORMANT_LABEL.cast(val));
      }

      if (type == BuildType.DORMANT_LABEL_LIST) {
        StarlarkList<DormantDependency> dormantDeps =
            StarlarkList.immutableCopyOf(
                BuildType.DORMANT_LABEL_LIST.cast(val).stream()
                    .map(DormantDependency::new)
                    .collect(toImmutableList()));
        return dormantDeps;
      }

      if (type.getLabelClass() != LabelClass.DEPENDENCY) {
        // Attribute values should be type safe
        return Attribute.valueToStarlark(val);
      }

      return null;
    }

    @Nullable
    public static Object convertAttributeValueForAspectPropagationFunc(
        Supplier<Collection<Label>> depLabelsSupplier, Attribute a, Object val) {

      if (AttributeProvider.ignoreForStarlark(a)) {
        return null;
      }

      Object maybeVal = maybeDirectVal(a, val);
      if (maybeVal != null) {
        return maybeVal;
      }

      Type<?> type = a.getType();

      var prerequisites = depLabelsSupplier.get();

      if (a.isMaterializing() || prerequisites == null || prerequisites.contains(null)) {
        return Starlark.NONE;
      }

      if (type == BuildType.LABEL && !a.getTransitionFactory().isSplit()) {
        return prerequisites.isEmpty() ? Starlark.NONE : prerequisites.iterator().next();
      } else if (type == BuildType.LABEL_LIST
          || (type == BuildType.LABEL && a.getTransitionFactory().isSplit())) {
        return StarlarkList.immutableCopyOf(prerequisites);
      } else if (type == BuildType.LABEL_DICT_UNARY || type == BuildType.LABEL_KEYED_STRING_DICT) {
        return val; // return the same map as the labels are not configured to targets
      } else if (type == BuildType.LABEL_LIST_DICT) {
        // The type of the inner lists has to be converted to Starlark.
        return Dict.immutableCopyOf(
            Maps.transformValues(
                BuildType.LABEL_LIST_DICT.cast(val), StarlarkList::immutableCopyOf));
      } else {
        throw new IllegalArgumentException(
            "Can't transform attribute "
                + a.getName()
                + " of type "
                + type
                + " to a Starlark object");
      }
    }

    @Nullable
    public static Object convertAttributeValue(
        Supplier<List<? extends TransitiveInfoCollection>> prerequisiteSupplier,
        Attribute a,
        Object val) {
      if (AttributeProvider.ignoreForStarlark(a)) {
        return null;
      }

      Object maybeVal = maybeDirectVal(a, val);
      if (maybeVal != null) {
        return maybeVal;
      }

      return convertDependencyAttributeValue(prerequisiteSupplier.get(), a, val);
    }

    private static Object convertDependencyAttributeValue(
        List<? extends TransitiveInfoCollection> prerequisites, Attribute a, Object val) {
      Type<?> type = a.getType();

      if (type == BuildType.LABEL && !a.getTransitionFactory().isSplit()) {
        return prerequisites.isEmpty() ? Starlark.NONE : prerequisites.get(0);
      } else if (type == BuildType.LABEL_LIST
          || (type == BuildType.LABEL && a.getTransitionFactory().isSplit())) {
        return StarlarkList.immutableCopyOf(prerequisites);
      } else if (type == BuildType.LABEL_DICT_UNARY) {
        return convertStringToLabelMap(BuildType.LABEL_DICT_UNARY.cast(val), prerequisites);
      } else if (type == BuildType.LABEL_KEYED_STRING_DICT) {
        Map<Label, String> original = BuildType.LABEL_KEYED_STRING_DICT.cast(val);
        ImmutableMap.Builder<TransitiveInfoCollection, String> builder =
            ImmutableMap.builderWithExpectedSize(original.size());
        for (TransitiveInfoCollection prereq : prerequisites) {
          builder.put(prereq, original.get(AliasProvider.getDependencyLabel(prereq)));
        }
        return Dict.immutableCopyOf(builder.buildOrThrow());
      } else if (type == BuildType.LABEL_LIST_DICT) {
        return convertStringToLabelListMap(BuildType.LABEL_LIST_DICT.cast(val), prerequisites);
      } else {
        throw new IllegalArgumentException(
            "Can't transform attribute "
                + a.getName()
                + " of type "
                + type
                + " to a Starlark object");
      }
    }

    public void addAttribute(Attribute a, Object val) {
      Type<?> type = a.getType();
      String skyname = a.getPublicName();

      if (layout != null) {
        if (!layout.exposed().get(nextAttribute++)) {
          return;
        }
      } else if (attrBuilder.hasDynamicField(skyname) || AttributeProvider.ignoreForStarlark(a)) {
        return;
      }

      Object starlarkVal = maybeDirectVal(a, val);
      if (starlarkVal == null) {
        starlarkVal =
            convertDependencyAttributeValue(prerequisites.getPrerequisites(a.getName()), a, val);
      }

      attrBuilder.put(skyname, starlarkVal);
      if (type.getLabelClass() != LabelClass.DEPENDENCY) {
        return;
      }

      if (layout == null) {
        fileAttributes.add(a);
      }

      if (a.isExecutable()) {
        // In a Starlark-defined rule, only LABEL type attributes (not LABEL_LIST) can have the
        // Executable flag. However, we could be here because we're creating a StarlarkRuleContext
        // for a native rule for builtins injection, in which case we may see an executable
        // LABEL_LIST. In that case omit the attribute as if it weren't executable.
        if (type == BuildType.LABEL) {
          FilesToRunProvider provider = prerequisites.getExecutablePrerequisite(a.getName());
          if (provider != null && provider.getExecutable() != null) {
            Artifact executable = provider.getExecutable();
            executableBuilder.put(skyname, executable);
            if (!seenExecutables.contains(executable)) {
              // todo(dslomov,laurentlb): In general, this is incorrect.
              // We associate the first encountered FilesToRunProvider with
              // the executable (this provider is later used to build the spawn).
              // However ideally we should associate a provider with the attribute name,
              // and pass the correct FilesToRunProvider to the spawn depending on
              // what attribute is used to access the executable.
              executableRunfilesbuilder.put(executable, provider);
              seenExecutables.add(executable);
            }
          } else {
            executableBuilder.put(skyname, Starlark.NONE);
          }
        }
      }
      if (a.isSingleArtifact()) {
        // In Starlark only label (not label list) type attributes can have the SingleArtifact flag.
        Artifact artifact = prerequisites.getPrerequisiteArtifact(a.getName());
        if (artifact != null) {
          fileBuilder.put(skyname, artifact);
        } else {
          fileBuilder.put(skyname, Starlark.NONE);
        }
      }
    }

    @CanIgnoreReturnValue
    public Builder putAllRuleVariables(Dict<String, String> var) {
      this.ruleVariablesBuilder.putAll(var);
      return this;
    }

    public StarlarkAttributesCollection build() {
      return new StarlarkAttributesCollection(
          context,
          context.getRuleContext().getRule().getRuleClass(),
          attrBuilder,
          executableBuilder,
          fileBuilder,
          layout == null ? fileAttributes.build() : layout.files(),
          context.getRuleContext() instanceof AspectContext aspect
              && prerequisites == aspect.getMainAspectPrerequisitesCollection(),
          executableRunfilesbuilder.buildOrThrow(),
          ruleVariablesBuilder.buildImmutable());
    }
  }

  @Override
  public Dict<String, String> var() throws EvalException, InterruptedException {
    return this.ruleVariables;
  }
}
