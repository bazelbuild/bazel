// Copyright 2026 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.runtime;

import static java.util.Objects.requireNonNull;

import com.google.common.collect.HashMultiset;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.common.options.OpaqueOptionsData;
import com.google.devtools.common.options.OptionDefinition;
import com.google.devtools.common.options.OptionPriority;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.OptionsParsingException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import javax.annotation.Nullable;

/** Collects one command's contribution to the rc digest used in query hashes. */
final class QueryRcDigest implements OptionsParser.OptionConsumer {
  final ConfigExpander.ConfigNames configNames;
  private final List<Entry> entries = new ArrayList<>();
  private final List<Argument> commandLine = new ArrayList<>();
  // Alias bindings and residue take effect in parse order, even when a higher-priority
  // section was parsed first.
  private final Fingerprint parseOrder = new Fingerprint();

  private record Entry(
      OptionPriority priority, String name, boolean fromRc, @Nullable String value) {}

  QueryRcDigest(ConfigExpander.ConfigNames configNames) {
    this.configNames = configNames;
  }

  @Override
  public void accept(
      OptionPriority priority,
      @Nullable OptionDefinition definition,
      @Nullable String value,
      @Nullable String explicitArg) {
    String name = definition == null ? "" : definition.getOptionName();
    switch (name) {
      // The parser reports the options from each expansion separately.
      case "config", "enable_platform_specific_config" -> {}
      case "remote_cache", "remote_executor", "remote_downloader", "credential_helper" -> {}
      default -> {
        if (name.equals("flag_alias")) {
          parseOrder.addString("alias").addNullableString(value);
        }
        entries.add(new Entry(priority, name, true, value));
      }
    }
  }

  @Override
  public void acceptResidue(String arg, boolean afterDoubleDash) {
    parseOrder.addString("residue").addBoolean(afterDoubleDash).addString(arg);
  }

  void startCommandLine() {
    parseOrder.addString("command line");
  }

  void nonRcOption(
      OptionPriority priority,
      @Nullable OptionDefinition definition,
      @Nullable String value,
      @Nullable String explicitArg) {
    String name = definition == null ? "" : definition.getOptionName();
    entries.add(new Entry(priority, name, false, null));
  }

  private record Argument(
      @Nullable OptionDefinition definition, String original, @Nullable String value) {
    /**
     * Keep each occurrence intact. For example, query consumes "--config=ci" in "--query_file
     * --config=ci" as a filename. It must never activate ci.
     */
    void appendTo(OptionsParser parser, List<String> args) throws OptionsParsingException {
      if (definition == null) {
        // A query-specific alias might be absent or denote a native flag in this command.
        // For Starlark flags only the relative position contributes.
        args.add(canParseAsNative(parser) ? original : requireNonNull(value));
      } else if (!definition.requiresValue() || original.contains("=")) {
        args.add(original);
      } else if (original.startsWith("--")) {
        // A native query option may be a Starlark flag alias in build or test.
        args.add(original + "=" + requireNonNull(value));
      } else {
        args.add(original);
        args.add(requireNonNull(value));
      }
    }

    private boolean canParseAsNative(OptionsParser parser) throws OptionsParsingException {
      if (original.equals(value)) {
        return false;
      }
      int equals = original.indexOf('=');
      String name = equals < 0 ? original.substring(2) : original.substring(2, equals);
      var option = parser.getOptionDescription(name);
      if (option != null) {
        return equals >= 0 || !option.getOptionDefinition().requiresValue();
      }
      if (equals < 0 && name.startsWith("no")) {
        option = parser.getOptionDescription(name.substring(2));
        return option != null && option.getOptionDefinition().usesBooleanValueSyntax();
      }
      return false;
    }
  }

  void commandLineOption(
      OptionPriority priority,
      @Nullable OptionDefinition option,
      @Nullable String value,
      @Nullable String explicitArg) {
    nonRcOption(priority, option, value, explicitArg);
    if (explicitArg != null) {
      commandLine.add(new Argument(option, explicitArg, value));
    }
  }

  void parseCommandLineFor(
      OptionsParser parser, OpaqueOptionsData fallbackData, QueryRcDigest digest)
      throws OptionsParsingException {
    List<String> args = new ArrayList<>();
    for (Argument argument : commandLine) {
      argument.appendTo(parser, args);
    }
    digest.startCommandLine();
    parser.parseWithSourceFunction(
        OptionPriority.PriorityCategory.COMMAND_LINE,
        option -> "command line options",
        args,
        fallbackData,
        digest::nonRcOption);
  }

  byte[] finish() {
    entries.sort(Comparator.comparing(Entry::priority));
    var digest = new Fingerprint().addBytes(parseOrder.digestAndReset());
    var preceding = HashMultiset.<String>create();
    for (Entry entry : entries) {
      if (!entry.fromRc()) {
        preceding.add(entry.name());
        continue;
      }
      // In "--config=A --foo=x --config=B", moving --foo from A to B can change which
      // value wins. Record its position among explicit --foo occurrences. Absolute indices
      // also count excluded flags and depend on nesting depth.
      digest
          .addString(entry.name())
          .addInt(preceding.count(entry.name()))
          .addString(entry.priority().getPriorityCategory().name())
          .addNullableString(entry.value());
    }
    return digest.digestAndReset();
  }
}
