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
package com.google.devtools.build.lib.bazel.bzlmod.modcommand;

import static java.nio.charset.StandardCharsets.ISO_8859_1;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleKey;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModOptions.OutputFormat;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModuleRegistrations.RegisteredTarget;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModuleRegistrations.Registration;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.io.OutputStream;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;

/**
 * Outputs registered toolchains and execution platforms for {@code mod show_toolchains} and {@code
 * mod show_execution_platforms}.
 */
public final class RegistrationOutputFormatter {
  private final PrintWriter printer;
  private final OutputFormat outputFormat;

  public RegistrationOutputFormatter(OutputStream outputStream, OutputFormat outputFormat) {
    this.printer = new PrintWriter(new OutputStreamWriter(outputStream, ISO_8859_1));
    this.outputFormat = outputFormat;
  }

  /** Prints the given registrations, as text or as one JSON object per module. */
  public void print(ImmutableList<ModuleRegistrations> modules) {
    if (outputFormat == OutputFormat.JSON) {
      var gson = new GsonBuilder().disableHtmlEscaping().create();
      for (ModuleRegistrations module : modules) {
        printer.println(gson.toJson(registrationsToJson(module)));
      }
    } else {
      for (ModuleRegistrations module : modules) {
        printer.println(registrationsToText(module));
      }
    }
    printer.flush();
  }

  private static String registrationsToText(ModuleRegistrations module) {
    var text = new StringBuilder();
    text.append("## %s:\n".formatted(module.module()));
    for (var registration : module.registrations()) {
      switch (registration) {
        case Registration.Failed(String pattern, String error) ->
            text.append("%s\n  error: %s\n".formatted(pattern, error));
        case Registration.Expanded(String pattern, ImmutableList<RegisteredTarget> targets) -> {
          text.append(pattern).append('\n');
          for (var target : targets) {
            text.append(
                switch (target) {
                  case RegisteredTarget.Platform(Label label, boolean ignored) ->
                      "  %s%s\n"
                          .formatted(
                              label.getUnambiguousCanonicalForm(), ignored ? " (ignored)" : "");
                  case RegisteredTarget.Toolchain(
                          Label label,
                          Label type,
                          ModuleKey owner,
                          boolean ignored) ->
                      "  %s (type %s%s%s)\n"
                          .formatted(
                              label.getUnambiguousCanonicalForm(),
                              type.getUnambiguousCanonicalForm(),
                              module.module().equals(owner) ? "" : " from " + owner,
                              ignored ? ", ignored" : "");
                  case RegisteredTarget.Unresolved(Label label, String error) ->
                      "  %s (error: %s)\n".formatted(label.getUnambiguousCanonicalForm(), error);
                });
          }
        }
      }
    }
    return text.toString();
  }

  private static JsonObject registrationsToJson(ModuleRegistrations module) {
    var registrations = new JsonArray();
    for (var registration : module.registrations()) {
      var json = new JsonObject();
      switch (registration) {
        case Registration.Failed(String pattern, String error) -> {
          json.addProperty("pattern", pattern);
          json.addProperty("error", error);
        }
        case Registration.Expanded(String pattern, ImmutableList<RegisteredTarget> targets) -> {
          var targetsJson = new JsonArray();
          for (var target : targets) {
            var targetJson = new JsonObject();
            switch (target) {
              case RegisteredTarget.Platform(Label label, boolean ignored) -> {
                targetJson.addProperty("label", label.getUnambiguousCanonicalForm());
                if (ignored) {
                  targetJson.addProperty("ignored", true);
                }
              }
              case RegisteredTarget.Toolchain(
                      Label label,
                      Label type,
                      ModuleKey owner,
                      boolean ignored) -> {
                targetJson.addProperty("label", label.getUnambiguousCanonicalForm());
                targetJson.addProperty("toolchain_type", type.getUnambiguousCanonicalForm());
                targetJson.addProperty("toolchain_type_owner", owner.toString());
                if (ignored) {
                  targetJson.addProperty("ignored", true);
                }
              }
              case RegisteredTarget.Unresolved(Label label, String error) -> {
                targetJson.addProperty("label", label.getUnambiguousCanonicalForm());
                targetJson.addProperty("error", error);
              }
            }
            targetsJson.add(targetJson);
          }
          json.addProperty("pattern", pattern);
          json.add("targets", targetsJson);
        }
      }
      registrations.add(json);
    }
    var json = new JsonObject();
    json.addProperty("module", module.module().toString());
    json.add("registrations", registrations);
    return json;
  }
}
