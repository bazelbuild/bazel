// Copyright 2007 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.runtime.commands;

import static com.google.devtools.build.lib.bazel.BazelServices.BAZEL_SERVICES;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ServerDirectories;
import com.google.devtools.build.lib.analysis.util.AnalysisMock;
import com.google.devtools.build.lib.bazel.rules.BazelRulesModule;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.exec.BinTools;
import com.google.devtools.build.lib.runtime.BlazeCommand;
import com.google.devtools.build.lib.runtime.BlazeCommandDispatcher;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.runtime.BlazeServerStartupOptions;
import com.google.devtools.build.lib.runtime.BlazeService;
import com.google.devtools.build.lib.runtime.ServerBuilder;
import com.google.devtools.build.lib.skyframe.PrecomputedValue.Injected;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.util.SerializedAbruptExitException;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.OptionsParsingResult;
import java.io.IOException;
import java.util.Collection;
import java.util.function.Function;

/** Creates test instances of {@link BlazeCommandDispatcher}. */
final class BlazeDispatchTester {
  static BlazeCommandDispatcher newDispatcher(Scratch scratch, BlazeCommand... commands) {
    return newDispatcher(scratch, ImmutableList.<BlazeModule>of(), commands);
  }

  static BlazeCommandDispatcher newDispatcher(
      Scratch scratch, Collection<BlazeModule> modules, final BlazeCommand... commands) {
    return newDispatcher(scratch, unusedDirectories -> modules, commands);
  }

  static BlazeCommandDispatcher newDispatcher(
      Scratch scratch,
      Function<BlazeDirectories, Collection<BlazeModule>> modulesFactory,
      final BlazeCommand... commands) {
    try {
      OptionsParsingResult startupOptionsProvider =
          OptionsParser.builder().optionsClasses(BlazeServerStartupOptions.class).build();

      for (BlazeService service : BAZEL_SERVICES) {
        try {
          service.globalInit(startupOptionsProvider, BAZEL_SERVICES);
        } catch (SerializedAbruptExitException e) {
          throw AbruptExitException.fromSerialized(e);
        }
      }

      ServerDirectories serverDirectories =
          new ServerDirectories(
              scratch.dir("install_base"), scratch.dir("output_base"), scratch.dir("user_root"));
      BlazeDirectories directories =
          new BlazeDirectories(
              serverDirectories,
              scratch.dir(LabelConstants.MAIN_REPO_DIR_NAME),
              TestConstants.PRODUCT_NAME);
      BlazeRuntime.Builder builder =
          new BlazeRuntime.Builder()
              .setFileSystem(scratch.getFileSystem())
              .setServerDirectories(serverDirectories)
              .setProductName(TestConstants.PRODUCT_NAME)
              .addBlazeModule(new BazelRulesModule())
              .setStartupOptionsProvider(startupOptionsProvider)
              .addBlazeModule(
                  new BlazeModule() {
                    @Override
                    public ImmutableList<Injected> getPrecomputedValues() {
                      return AnalysisMock.get().getPrecomputedValues();
                    }
                  })
              .addBlazeModule(
                  new BlazeModule() {
                    @Override
                    public void serverInit(
                        OptionsParsingResult startupOptions, ServerBuilder builder) {
                      builder.addCommands(commands);
                    }
                  });

      for (BlazeService service : BAZEL_SERVICES) {
        builder.addBlazeService(service);
      }

      for (BlazeModule module : modulesFactory.apply(directories)) {
        builder.addBlazeModule(module);
      }

      BlazeRuntime runtime = builder.build();
      runtime.initWorkspace(directories, BinTools.empty(directories));
      return new BlazeCommandDispatcher(runtime);
    } catch (IOException | AbruptExitException e) {
      throw new IllegalStateException(e);
    }
  }

  private BlazeDispatchTester() {}
}
