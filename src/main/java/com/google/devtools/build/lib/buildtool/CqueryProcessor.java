// Copyright 2018 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.buildtool;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.analysis.ConfiguredAspect;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.cmdline.TargetParsingException;
import com.google.devtools.build.lib.cmdline.TargetPattern;
import com.google.devtools.build.lib.packages.semantics.BuildLanguageOptions;
import com.google.devtools.build.lib.query2.PostAnalysisQueryEnvironment.TopLevelConfigurations;
import com.google.devtools.build.lib.query2.common.CommonQueryOptions;
import com.google.devtools.build.lib.query2.common.CqueryNode;
import com.google.devtools.build.lib.query2.cquery.ConfiguredTargetQueryEnvironment;
import com.google.devtools.build.lib.query2.cquery.CqueryOptions;
import com.google.devtools.build.lib.query2.engine.QueryEnvironment.QueryFunction;
import com.google.devtools.build.lib.query2.engine.QueryExpression;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.skyframe.AspectKeyCreator;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import com.google.devtools.build.skyframe.WalkableGraph;
import java.util.ArrayList;
import javax.annotation.Nullable;
import net.starlark.java.eval.StarlarkSemantics;

/** Performs {@code cquery} processing. */
public final class CqueryProcessor extends PostAnalysisQueryProcessor<CqueryNode> {

  public CqueryProcessor(
      QueryExpression queryExpression, TargetPattern.Parser mainRepoTargetParser) {
    super(queryExpression, mainRepoTargetParser);
  }

  @Override
  protected CommonQueryOptions getQueryOptions(CommandEnvironment env) {
    return env.getOptions().getOptions(CqueryOptions.class);
  }

  @Override
  protected boolean needsConfiguredTargetKeys(QueryExpression queryExpression) {
    var patterns = new ArrayList<String>();
    queryExpression.collectTargetPatterns(patterns);
    for (String pattern : patterns) {
      try {
        if (ConfiguredTargetQueryEnvironment.usesConfigurationIndex(
            mainRepoTargetParser.parse(pattern))) {
          return true;
        }
      } catch (TargetParsingException e) {
        // The query reports the error when it evaluates the pattern.
      }
    }
    return false;
  }

  @Override
  protected ConfiguredTargetQueryEnvironment getQueryEnvironment(
      BuildRequest request,
      CommandEnvironment env,
      TopLevelConfigurations configurations,
      ImmutableMap<String, BuildConfigurationValue> transitiveConfigurations,
      ImmutableMap<AspectKeyCreator.AspectKey, ConfiguredAspect> topLevelAspects,
      @Nullable ImmutableList<ConfiguredTargetKey> configuredTargetKeys,
      WalkableGraph walkableGraph) {
    ImmutableList<QueryFunction> extraFunctions =
        new ImmutableList.Builder<QueryFunction>()
            .addAll(ConfiguredTargetQueryEnvironment.CQUERY_FUNCTIONS)
            .addAll(env.getRuntime().getQueryFunctions())
            .build();
    CqueryOptions cqueryOptions = request.getOptions(CqueryOptions.class);
    var skyframeExecutor = env.getSkyframeExecutor();
    // With an explicit universe, a query may only look up a few of its top-level targets.
    boolean indexAllPatterns =
        cqueryOptions.getOutputFormat().equals("label")
            && cqueryOptions.getUniverseScope().isEmpty()
            && transitiveConfigurations.size() >= 16
            && (long) configurations.size() * transitiveConfigurations.size()
                >= Math.max(
                    65_536, skyframeExecutor.getEvaluator().getInMemoryGraph().valuesSize());
    if (indexAllPatterns && configuredTargetKeys == null) {
      // Repository-wide wildcards already collected their keys with the configurations.
      // For other patterns, only scan again if it costs less than looking up every pair.
      configuredTargetKeys = skyframeExecutor.getAnalysisGraphKeys(true).configuredTargetKeys();
    }
    StarlarkSemantics starlarkSemantics =
        skyframeExecutor.getEffectiveStarlarkSemantics(
            env.getOptions().getOptions(BuildLanguageOptions.class));
    return new ConfiguredTargetQueryEnvironment(
        request.getKeepGoing(),
        env.getReporter(),
        extraFunctions,
        configurations,
        transitiveConfigurations,
        topLevelAspects,
        mainRepoTargetParser,
        env.getPackageManager().getPackagePath(),
        () -> walkableGraph,
        configuredTargetKeys,
        indexAllPatterns,
        cqueryOptions,
        request.getTopLevelArtifactContext(),
        request
            .getOptions(CqueryOptions.class)
            .getLabelPrinter(starlarkSemantics, mainRepoTargetParser.getRepoMapping()));
  }
}
