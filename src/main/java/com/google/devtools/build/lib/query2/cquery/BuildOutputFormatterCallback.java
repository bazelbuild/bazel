// Copyright 2019 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.query2.cquery;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.analysis.configuredtargets.OutputFileConfiguredTarget;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.packages.Attribute;
import com.google.devtools.build.lib.packages.ConfiguredAttributeMapper;
import com.google.devtools.build.lib.packages.ConfiguredAttributeMapper.ValidationException;
import com.google.devtools.build.lib.packages.LabelPrinter;
import com.google.devtools.build.lib.packages.Rule;
import com.google.devtools.build.lib.packages.Target;
import com.google.devtools.build.lib.query2.common.CqueryNode;
import com.google.devtools.build.lib.query2.engine.QueryEnvironment.TargetAccessor;
import com.google.devtools.build.lib.query2.query.output.BuildOutputFormatter;
import com.google.devtools.build.lib.query2.query.output.BuildOutputFormatter.AttributeReader;
import com.google.devtools.build.lib.query2.query.output.BuildOutputFormatter.TargetOutputter;
import com.google.devtools.build.lib.skyframe.SkyframeExecutor;
import java.io.IOException;
import java.io.OutputStream;
import javax.annotation.Nullable;

/** Cquery implementation of BUILD-style output. */
class BuildOutputFormatterCallback extends CqueryThreadsafeCallback {

  private final LabelPrinter labelPrinter;

  /**
   * The attribute map of the target being printed if that target is incompatible, read by the
   * preserveSelect predicate. Null for compatible targets, whose selects analysis validated.
   */
  @Nullable private ConfiguredAttributeMapper incompatibleAttributeMap;

  BuildOutputFormatterCallback(
      ExtendedEventHandler eventHandler,
      CqueryOptions options,
      OutputStream out,
      SkyframeExecutor skyframeExecutor,
      TargetAccessor<CqueryNode> accessor,
      LabelPrinter labelPrinter) {
    super(eventHandler, options, out, skyframeExecutor, accessor, /* uniquifyResults= */ false);
    this.labelPrinter = labelPrinter;
  }

  @Override
  public String getName() {
    return "build";
  }

  /** {@link AttributeReader} implementation that returns the exact value an attribute takes. */
  private static class CqueryAttributeReader implements AttributeReader {
    private final ConfiguredAttributeMapper attributeMap;

    CqueryAttributeReader(ConfiguredAttributeMapper attributeMap) {
      this.attributeMap = attributeMap;
    }

    /**
     * Cquery knows which select path is taken so it knows the exact value the attribute takes. Note
     * that null values are also possible - these are represented as an empty value list.
     */
    @Override
    public Iterable<Object> getPossibleValues(Rule rule, Attribute attr) {
      Object actualValue = attributeMap.get(attr.getName(), attr.getType());
      return actualValue == null ? ImmutableList.of() : ImmutableList.of(actualValue);
    }
  }

  @Nullable
  private ConfiguredAttributeMapper getAttributeMap(CqueryNode kct) throws InterruptedException {
    Rule associatedRule = accessor.getTarget(kct).getAssociatedRule();
    if (associatedRule == null) {
      return null;
    } else if (kct instanceof OutputFileConfiguredTarget) {
      return ConfiguredAttributeMapper.of(
          associatedRule,
          accessor.getGeneratingConfiguredTarget(kct).getConfigConditions(),
          kct.getConfigurationKey().getOptionsChecksum(),
          /* alwaysSucceed= */ false);
    } else {
      return ConfiguredAttributeMapper.of(
          associatedRule,
          kct.getConfigConditions(),
          kct.getConfigurationKey().getOptionsChecksum(),
          /* alwaysSucceed= */ false);
    }
  }

  @Override
  public void processOutput(Iterable<CqueryNode> partialResult)
      throws InterruptedException, IOException {
    BuildOutputFormatter.TargetOutputter outputter =
        new TargetOutputter(
            printStream,
            // This tells TargetOutputter which attributes to print as selects without resolving
            // those selects. Analysis fails on a select without a matching branch, so cquery can
            // resolve every select except those of incompatible targets, which skip analysis.
            // Going forward we could expand this to show both the complete select and which path
            // is chosen, which people may find even more informative.
            (rule, attr) ->
                incompatibleAttributeMap != null && !resolves(incompatibleAttributeMap, attr),
            "\n",
            labelPrinter);
    for (CqueryNode configuredTarget : partialResult) {
      Target target = accessor.getTarget(configuredTarget);
      ConfiguredAttributeMapper attributeMap = getAttributeMap(configuredTarget);
      incompatibleAttributeMap =
          isIncompatible(getRuleConfiguredTarget(configuredTarget)) ? attributeMap : null;
      outputter.output(target, new CqueryAttributeReader(attributeMap));
    }
  }

  /** Returns the target whose rule's attributes are printed for {@code configuredTarget}. */
  private CqueryNode getRuleConfiguredTarget(CqueryNode configuredTarget)
      throws InterruptedException {
    return configuredTarget instanceof OutputFileConfiguredTarget
        ? accessor.getGeneratingConfiguredTarget(configuredTarget)
        : configuredTarget;
  }

  private static boolean resolves(ConfiguredAttributeMapper attributeMap, Attribute attr) {
    try {
      attributeMap.getAndValidate(attr.getName(), attr.getType());
      return true;
    } catch (ValidationException e) {
      return false;
    }
  }
}
