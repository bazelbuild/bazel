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

package com.google.devtools.build.lib.analysis;

import com.google.devtools.build.lib.util.CpuResourceConverter;
import com.google.devtools.build.lib.util.RegexFilter;
import com.google.devtools.build.lib.util.ResourceConverter;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionMetadataTag;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsClass;

/**
 * Options that affect the <i>mechanism</i> of analysis. These are distinct from {@link
 * com.google.devtools.build.lib.analysis.config.BuildOptions}, which affect the <i>value</i> of a
 * BuildConfigurationValue.
 */
@OptionsClass
public abstract class AnalysisOptions extends OptionsBase {
  @Option(
      name = "discard_analysis_cache",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "Discard the analysis cache immediately after the analysis phase completes."
              + " Reduces memory usage by ~10%, but makes further incremental builds slower.")
  public abstract boolean getDiscardAnalysisCache();

  @Option(
      name = "allow_analysis_cache_discard",
      defaultValue = "true",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.EAGERNESS_TO_EXIT},
      help =
          """
          If discarding the analysis cache due to a change in the build system, setting this
          option to false will cause bazel to exit, rather than continuing with the build.
          This option has no effect when `--discard_analysis_cache` is also set.
          """)
  public abstract boolean getAllowAnalysisCacheDiscards();

  @Option(
      name = "max_config_changes_to_show",
      defaultValue = "3",
      documentationCategory = OptionDocumentationCategory.LOGGING,
      effectTags = {OptionEffectTag.TERMINAL_OUTPUT},
      help =
          "When discarding the analysis cache due to a change in the build options, "
              + "displays up to the given number of changed option names along with their old "
              + "and new values. "
              + "If the number given is -1, all changed options will be displayed.")
  public abstract int getMaxConfigChangesToShow();

  @Option(
      name = "skip_incompatible_explicit_targets",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.EXECUTION_STRATEGY,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      help =
          """
          Skip incompatible targets that are explicitly listed on the command line.
          By default, building such targets results in an error but they are
          silently skipped when this option is enabled. See: [Skipping incompatible targets]

          [Skipping incompatible targets]: https://bazel.build/extending/platforms#skipping-incompatible-targets
          """)
  public abstract boolean getSkipIncompatibleExplicitTargets();

  @Option(
      name = "experimental_extra_action_filter",
      defaultValue = "",
      converter = RegexFilter.RegexFilterConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "Deprecated in favor of aspects. Filters set of targets to schedule extra_actions for.")
  public abstract RegexFilter getExtraActionFilter();

  @Option(
      name = "experimental_extra_action_top_level_only",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help = "Deprecated in favor of aspects. Only schedules extra_actions for top level targets.")
  public abstract boolean getExtraActionTopLevelOnly();

  @Option(
      name = "version_window_for_dirty_node_gc",
      defaultValue = "0",
      documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "Nodes that have been dirty for more than this many versions will be deleted"
              + " from the graph upon the next update. Values must be non-negative long integers,"
              + " or -1 indicating the maximum possible window.")
  public abstract long getVersionWindowForDirtyNodeGc();

  @Option(
      name = "experimental_keep_change_prunable_nodes_during_gc",
      defaultValue = "true",
      documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
      metadataTags = OptionMetadataTag.EXPERIMENTAL,
      effectTags = {OptionEffectTag.HOST_MACHINE_RESOURCE_OPTIMIZATIONS},
      help =
          "If enabled, the dirty node garbage collection triggered by"
              + " --version_window_for_dirty_node_gc keeps dirty nodes that change pruning would"
              + " mark clean when they are next requested, at the cost of a scan over all dirty"
              + " nodes at the end of the build.")
  public abstract boolean getKeepChangePrunableNodesDuringGc();

  @Option(
      name = "experimental_skyframe_cpu_heavy_skykeys_thread_pool_size",
      defaultValue = ResourceConverter.HOST_CPUS_KEYWORD,
      documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
      metadataTags = OptionMetadataTag.EXPERIMENTAL,
      effectTags = {
        OptionEffectTag.LOADING_AND_ANALYSIS,
        OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION
      },
      help =
          "If set to a positive value (e.g. `"
              + ResourceConverter.HOST_CPUS_KEYWORD
              + "*1.5`),"
              + " Skyframe will run the loading/analysis phase with 2 separate thread pools:"
              + " 1 with `<value>` threads (ideally close to `"
              + ResourceConverter.HOST_CPUS_KEYWORD
              + "`) reserved for CPU-heavy SkyKeys, and 1 \"standard\" thread pool (whose size is"
              + " controlled by `--loading_phase_threads`) for the rest.",
      converter = CpuResourceConverter.class)
  public abstract int getCpuHeavySkyKeysThreadPoolSize();

  @Option(
      name = "experimental_oom_sensitive_skyfunctions_semaphore_size",
      defaultValue = ResourceConverter.HOST_CPUS_KEYWORD,
      documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
      metadataTags = OptionMetadataTag.EXPERIMENTAL,
      effectTags = {
        OptionEffectTag.LOADING_AND_ANALYSIS,
        OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION
      },
      help =
          "Sets the size of the semaphore used to prevent SkyFunctions with large peak memory"
              + " requirement from OOM-ing blaze. A value of 0 indicates that no semaphore should"
              + " be used. Example value: `"
              + ResourceConverter.HOST_CPUS_KEYWORD
              + "*0.5`.",
      converter = CpuResourceConverter.class)
  public abstract int getOomSensitiveSkyFunctionsSemaphoreSize();

  @Option(
      name = "experimental_max_transitive_target_counts_to_log",
      defaultValue = "0",
      documentationCategory = OptionDocumentationCategory.LOGGING,
      effectTags = {OptionEffectTag.BAZEL_MONITORING},
      metadataTags = OptionMetadataTag.EXPERIMENTAL,
      help =
          "Maximum number of top-level targets per metric (transitive analysis nodes and"
              + " transitive actions) whose counts are reported in telemetry; the deduplicated"
              + " union of both top-N sets is reported.")
  public abstract int getMaxTransitiveTargetCountsToLog();

  @Option(
      name = "experimental_max_transitive_analysis_nodes",
      defaultValue = "0",
      documentationCategory = OptionDocumentationCategory.EXECUTION_STRATEGY,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      metadataTags = OptionMetadataTag.EXPERIMENTAL,
      help =
          "Maximum number of transitive analysis nodes allowed for a single top-level target. If"
              + " positive, the build fails if any top-level target exceeds this limit.")
  public abstract long getMaxTransitiveAnalysisNodes();

  @Option(
      name = "experimental_soft_max_transitive_analysis_nodes",
      defaultValue = "0",
      documentationCategory = OptionDocumentationCategory.EXECUTION_STRATEGY,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      metadataTags = OptionMetadataTag.EXPERIMENTAL,
      help =
          "Soft maximum number of transitive analysis nodes allowed for a single top-level rule"
              + " target. If positive, the build fails if any top-level rule target exceeds this"
              + " limit unless it is allowlisted.")
  public abstract long getSoftMaxTransitiveAnalysisNodes();

  @Option(
      name = "experimental_max_transitive_actions",
      defaultValue = "0",
      documentationCategory = OptionDocumentationCategory.EXECUTION_STRATEGY,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      metadataTags = OptionMetadataTag.EXPERIMENTAL,
      help =
          "Maximum number of transitive actions allowed for a single top-level rule target. If"
              + " positive, the build fails if any top-level rule target exceeds this limit.")
  public abstract long getMaxTransitiveActions();

  @Option(
      name = "experimental_soft_max_transitive_actions",
      defaultValue = "0",
      documentationCategory = OptionDocumentationCategory.EXECUTION_STRATEGY,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      metadataTags = OptionMetadataTag.EXPERIMENTAL,
      help =
          "Soft maximum number of transitive actions allowed for a single top-level rule target."
              + " If positive, the build fails if any top-level rule target exceeds this limit"
              + " unless it is allowlisted.")
  public abstract long getSoftMaxTransitiveActions();
}
