// Copyright 2014 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.query2.query.output;

import com.google.devtools.build.lib.query2.common.CommonQueryOptions;
import com.google.devtools.build.lib.query2.engine.QueryEnvironment.Setting;
import com.google.devtools.common.options.EnumConverter;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionMetadataTag;
import com.google.devtools.common.options.OptionsClass;
import com.google.devtools.common.options.TriState;
import java.util.Set;

/** Command-line options for the Blaze query language, revision 2. */
@OptionsClass
public abstract class QueryOptions extends CommonQueryOptions {

  /** An enum converter for {@code OrderOutput} . Should be used internally only. */
  public static class OrderOutputConverter extends EnumConverter<OrderOutput> {
    public OrderOutputConverter() {
      super(OrderOutput.class, "Order output setting");
    }
  }

  @Option(
      name = "output",
      defaultValue = "label",
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.TERMINAL_OUTPUT},
      help =
          "The format in which the query results should be printed. Allowed values for query are:"
              + " build, graph, streamed_jsonproto, label, label_kind, location, maxrank, minrank,"
              + " package, proto, streamed_proto, xml.")
  public abstract String getOutputFormat();

  @Option(
      name = "experimental_generate_hashes",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.TERMINAL_OUTPUT, OptionEffectTag.LOADING_AND_ANALYSIS},
      metadataTags = {OptionMetadataTag.EXPERIMENTAL},
      help =
          "If set, prints each target in the query result followed by a hash of the target and"
              + " its transitive dependencies (attribute values, rule definitions, source file"
              + " contents and the toolchains registered for the toolchain types it uses)."
              + " Each hash includes active rc options for query, build and test."
              + " Each command expands named and platform configs independently. A config"
              + " selected on the command line may be defined for any of the three commands."
              + " Only the expanded options and their order contribute. The rc digest omits"
              + " explicit command-line values, inactive configs and the native options"
              + " --remote_cache, --remote_executor, --remote_downloader and --credential_helper."
              + " Query uses its own repository mapping and module aliases to parse build and"
              + " test sections. Settings specific to those commands do not affect query execution."
              + " With --output=streamed_proto, each length-delimited Target contains its raw"
              + " transitive_hash when available."
              + " With --output=streamed_jsonproto, each JSON record contains the usual target"
              + " metadata in the target field and its digest in the hash field (null when"
              + " unresolved). Other output formats print only label and hash pairs."
              + " Two targets with equal hashes are expected to build"
              + " the same, given the same Bazel version, build options and host. Edits inside"
              + " fetched external repos that don't cause a refetch are excluded."
              + " Query does not evaluate selects, per-target project configs or the toolchains"
              + " specified by --extra_toolchains. Use cquery --experimental_generate_hashes for"
              + " configured target hashes.")
  public abstract boolean getGenerateHashes();

  @Option(
      name = "experimental_query_batch_direct_rule_hashes",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.HOST_MACHINE_RESOURCE_OPTIMIZATIONS},
      metadataTags = {OptionMetadataTag.EXPERIMENTAL},
      help =
          "With --experimental_generate_hashes, group direct rule hashes by main repository package"
              + " for queries returning at least 1024 targets. This may reduce evaluation overhead"
              + " without changing the generated hashes.")
  public abstract boolean getQueryBatchDirectRuleHashes();

  @Option(
      name = "experimental_query_hash_failure_impact",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.TERMINAL_OUTPUT},
      metadataTags = {OptionMetadataTag.EXPERIMENTAL},
      help =
          "With --experimental_generate_hashes, report how many requested targets reach each"
              + " failed repository or main-repository dependency, and how many reach only that"
              + " failure group.")
  public abstract boolean getQueryHashFailureImpact();

  @Option(
      name = "output:display_full_kind",
      defaultValue = "False",
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.TERMINAL_OUTPUT},
      help =
          "When displaying rule kind, whether to display the short rule name, or the full name for"
              + " Starlark rules.")
  public abstract boolean getDisplayFullKind();

  @Option(
      name = "order_results",
      defaultValue = "null",
      deprecationWarning =
          "Please use --order_output=auto or --order_output=no instead of this flag",
      expansion = {"--order_output=auto"},
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.TERMINAL_OUTPUT},
      help =
          "Output the results in dependency-ordered (default) or unordered fashion. The "
              + "unordered output is faster but only supported when --output is not minrank, "
              + "maxrank, or graph.")
  public abstract Void getOrderResults();

  @Option(
      name = "noorder_results",
      defaultValue = "null",
      deprecationWarning =
          "Please use --order_output=no or --order_output=auto instead of this flag",
      expansion = {"--order_output=no"},
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.TERMINAL_OUTPUT},
      help =
          "Output the results in dependency-ordered (default) or unordered fashion. The "
              + "unordered output is faster but only supported when --output is not minrank, "
              + "maxrank, or graph.")
  public abstract Void getNoOrderResults();

  /** Whether and how output should be ordered. */
  public enum OrderOutput {
    /** Make no effort to order output besides that required by output formatter. */
    NO,

    /** Output in dependency order when compatible with output formatter. */
    DEPS,

    /** Same as full unless formatter is proto, minrank, maxrank, or graph, then deps. */
    AUTO,

    /** Output in dependency order, breaking ties with alphabetical order when needed. */
    FULL
  }

  @Option(
      name = "order_output",
      converter = OrderOutputConverter.class,
      defaultValue = "auto",
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.TERMINAL_OUTPUT},
      help =
          "Output the results unordered (no), dependency-ordered (deps), or fully ordered (full)."
              + " The default is 'auto', meaning that results are output either dependency-ordered"
              + " or fully ordered, depending on the output formatter (dependency-ordered for"
              + " proto, minrank, maxrank, and graph, fully ordered for all others). When output"
              + " is fully ordered, nodes are printed in a fully deterministic (total) order."
              + " First, all nodes are sorted alphabetically. Then, each node in the list is used"
              + " as the start of a post-order depth-first search in which outgoing edges to"
              + " unvisited nodes are traversed in alphabetical order of the successor nodes."
              + " Finally, nodes are printed in the reverse of the order in which they were"
              + " visited.")
  public abstract OrderOutput getOrderOutput();

  public abstract void setOrderOutput(OrderOutput value);

  @Deprecated
  @Option(
      name = "incompatible_lexicographical_output",
      defaultValue = "true",
      documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
      effectTags = {OptionEffectTag.NO_OP},
      metadataTags = {OptionMetadataTag.DEPRECATED},
      help = "No-op.")
  public abstract boolean getLexicographicalOutput();

  @Option(
      name = "graph:conditional_edges_limit",
      defaultValue = "4",
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.TERMINAL_OUTPUT},
      help =
          "The maximum number of condition labels to show. -1 means no truncation and 0 means no "
              + "annotation. This option is only applicable to --output=graph.")
  public abstract int getGraphConditionalEdgesLimit();

  @Option(
      name = "xml:line_numbers",
      defaultValue = "true",
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.TERMINAL_OUTPUT},
      help =
          "If true, XML output contains line numbers. Disabling this option may make diffs easier "
              + "to read.  This option is only applicable to --output=xml.")
  public abstract boolean getXmlLineNumbers();

  @Option(
      name = "xml:default_values",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.TERMINAL_OUTPUT},
      help =
          "If true, rule attributes whose value is not explicitly specified in the BUILD file are "
              + "printed; otherwise they are omitted.")
  public abstract boolean getXmlShowDefaultValues();

  @Option(
      name = "strict_test_suite",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.BUILD_FILE_SEMANTICS, OptionEffectTag.EAGERNESS_TO_EXIT},
      help =
          "If true, the tests() expression gives an error if it encounters a test_suite containing "
              + "non-test targets.")
  public abstract boolean getStrictTestSuite();

  @Option(
      name = "experimental_graphless_query",
      defaultValue = "auto",
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.BUILD_FILE_SEMANTICS, OptionEffectTag.EAGERNESS_TO_EXIT},
      help =
          "If true, uses a Query implementation that does not make a copy of the graph. The new"
              + " implementation only supports --order_output=no, as well as only a subset of"
              + " output formatters.")
  public abstract TriState getUseGraphlessQuery();

  public abstract void setUseGraphlessQuery(TriState value);

  @Option(
      name = "experimental_parallel_streamed_proto_output",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.QUERY,
      effectTags = {OptionEffectTag.HOST_MACHINE_RESOURCE_OPTIMIZATIONS},
      metadataTags = {OptionMetadataTag.EXPERIMENTAL},
      help =
          "If true, --output=streamed_proto serializes targets in parallel while preserving output"
              + " order. With --experimental_generate_hashes, serialization uses up to four workers"
              + " regardless of this flag. --proto:rule_classes uses a single thread.")
  public abstract boolean getParallelStreamedProtoOutput();

  /** Return the current options as a set of QueryEnvironment settings. */
  @Override
  public Set<Setting> toSettings() {
    Set<Setting> settings = super.toSettings();
    if (getStrictTestSuite()) {
      settings.add(Setting.TESTS_EXPRESSION_STRICT);
    }
    return settings;
  }
}
