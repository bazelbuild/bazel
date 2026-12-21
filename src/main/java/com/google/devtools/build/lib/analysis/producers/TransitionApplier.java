// Copyright 2023 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.analysis.producers;

import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.config.StarlarkTransitionCache;
import com.google.devtools.build.lib.analysis.config.transitions.ConfigurationTransition;
import com.google.devtools.build.lib.analysis.config.transitions.TransitionUtil;
import com.google.devtools.build.lib.analysis.starlark.StarlarkBuildSettingsDetailsValue;
import com.google.devtools.build.lib.analysis.starlark.StarlarkTransition.StarlarkTransitionVisitor;
import com.google.devtools.build.lib.analysis.starlark.StarlarkTransition.TransitionException;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.skyframe.PrecomputedValue;
import com.google.devtools.build.lib.skyframe.config.BuildConfigurationKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.build.skyframe.state.StateMachine;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import javax.annotation.Nullable;

/**
 * Applies a configuration transition to a build options instance.
 *
 * <p>postwork - replay events/throw errors from transition implementation function and validate the
 * outputs of the transition. This only applies to Starlark transitions.
 */
final class TransitionApplier
    implements StateMachine, StateMachine.ValueOrExceptionSink<TransitionException> {
  interface ResultSink extends BuildConfigurationKeyMapProducer.ResultSink {
    void acceptTransitionError(TransitionException e);
  }

  // -------------------- Input --------------------
  private final Label label;
  private final BuildConfigurationKey fromConfiguration;
  private final StarlarkBuildSettingsDetailsValue fromConfigurationFlagDetails;
  private final ConfigurationTransition transition;
  private final StarlarkTransitionCache transitionCache;

  // -------------------- Output --------------------
  private final ResultSink sink;
  private final ExtendedEventHandler eventHandler;

  // -------------------- Sequencing --------------------
  private final StateMachine runAfter;

  // -------------------- Internal State --------------------
  private boolean appliesExecTransition;
  private StarlarkBuildSettingsDetailsValue buildSettingsDetailsValue;
  private StarlarkBuildSettingsDetailsValue sourceFlagDetails;

  /**
   * @param fromConfigurationFlagDetails the details of {@code fromConfiguration}'s Starlark flags,
   *     or {@link StarlarkBuildSettingsDetailsValue#EMPTY} if they aren't at hand, in which case
   *     they are looked up
   */
  TransitionApplier(
      Label label,
      BuildConfigurationKey fromConfiguration,
      StarlarkBuildSettingsDetailsValue fromConfigurationFlagDetails,
      ConfigurationTransition transition,
      StarlarkTransitionCache transitionCache,
      ResultSink sink,
      ExtendedEventHandler eventHandler,
      StateMachine runAfter) {
    this.fromConfiguration = fromConfiguration;
    this.fromConfigurationFlagDetails = fromConfigurationFlagDetails;
    this.transition = transition;
    this.transitionCache = transitionCache;
    this.sink = sink;
    this.eventHandler = eventHandler;
    this.runAfter = runAfter;
    this.label = label;
  }

  @Override
  public StateMachine step(Tasks tasks) throws InterruptedException {
    AtomicBoolean doesStarlarkTransition = new AtomicBoolean(false);
    AtomicBoolean stampDependent = new AtomicBoolean(false);
    try {
      transition.visit(
          (StarlarkTransitionVisitor)
              t -> {
                doesStarlarkTransition.set(true);
                if (t.isExecTransition()) {
                  appliesExecTransition = true;
                } else if (t.readsStampSetting() || t.setsStampSetting()) {
                  stampDependent.set(true);
                }
              });
    } catch (TransitionException e) {
      sink.acceptTransitionError(e);
      return runAfter;
    }
    if (!doesStarlarkTransition.get()) {
      return new BuildConfigurationKeyMapProducer(
          this.sink,
          this.runAfter,
          transition.apply(
              TransitionUtil.restrict(transition, fromConfiguration.getOptions()), eventHandler),
          /* forBaseline= */ false,
          this.fromConfigurationFlagDetails,
          this.label);
    }
    if (stampDependent.get()
        && fromConfiguration.getOptions().get(CoreOptions.class).getStampBinaries()) {
      // Request the STAMP_SETTING_MARKER dep. It's a precomputed value so should already be done,
      // but return a reference to the next step anyway as a state machine best practice.
      tasks.lookUp(PrecomputedValue.STAMP_SETTING_MARKER.getKey(), val -> {});
      return this::handleStarlarkTransition;
    }
    return handleStarlarkTransition(tasks);
  }

  private StateMachine handleStarlarkTransition(Tasks tasks) throws InterruptedException {
    CoreOptions coreOptions = fromConfiguration.getOptions().get(CoreOptions.class);
    // Resetting flags with scope = "platform" requires the scopes of all flags of
    // fromConfiguration.
    ImmutableMap<Label, Object> fromStarlarkOptions =
        fromConfiguration.getOptions().getStarlarkOptions();
    if (fromConfigurationFlagDetails.covers(
        StarlarkBuildSettingsDetailsValue.scopedBuildSettings(fromStarlarkOptions))) {
      sourceFlagDetails = fromConfigurationFlagDetails;
    } else {
      // Same key as in BuildConfigurationFunction, so the node is shared.
      tasks.lookUp(
          StarlarkBuildSettingsDetailsValue.keyForStarlarkOptions(
              fromStarlarkOptions, coreOptions.getHostFlagAliases()),
          TransitionException.class,
          this::acceptSourceFlagDetails);
    }

    ImmutableSet<Label> starlarkBuildSettings =
        transitionCache.getAllStarlarkBuildSettings(
            transition,
            fromConfiguration.getOptions().get(CoreOptions.class).getCommandLineFlagAliasesMap());
    ImmutableSet<Label> hostFlags;

    // If the transition is or composes the exec transition, we want to look up the host flag
    // declared by users in the blazerc/MODULE.bazel files with alias pointing to the starlark
    // definition. This is useful to determine exec propagation for flags with scope that starts
    // with "exec:--".
    if (appliesExecTransition) {
      hostFlags = fromConfiguration.getOptions().get(CoreOptions.class).getHostFlagAliases();
    } else if (starlarkBuildSettings.isEmpty()) {
      // Quick escape if transition doesn't use any Starlark build settings.
      buildSettingsDetailsValue = StarlarkBuildSettingsDetailsValue.EMPTY;
      return this::applyStarlarkTransition;
    } else {
      hostFlags = ImmutableSet.of();
    }
    tasks.lookUp(
        StarlarkBuildSettingsDetailsValue.key(starlarkBuildSettings, hostFlags),
        TransitionException.class,
        (ValueOrExceptionSink<TransitionException>) this);
    return this::applyStarlarkTransition;
  }

  @Override
  public void acceptValueOrException(@Nullable SkyValue value, @Nullable TransitionException e) {
    if (value != null) {
      buildSettingsDetailsValue = (StarlarkBuildSettingsDetailsValue) value;
      return;
    }
    if (e != null) {
      sink.acceptTransitionError(e);
      return;
    }
    throw new IllegalArgumentException("No result received.");
  }

  private void acceptSourceFlagDetails(@Nullable SkyValue value, @Nullable TransitionException e) {
    if (value != null) {
      sourceFlagDetails = (StarlarkBuildSettingsDetailsValue) value;
      return;
    }
    sink.acceptTransitionError(e);
  }

  private StateMachine applyStarlarkTransition(Tasks tasks) throws InterruptedException {
    if (buildSettingsDetailsValue == null || sourceFlagDetails == null) {
      return runAfter; // There was an error.
    }

    Map<String, BuildOptions> transitionedOptions;
    try {
      transitionedOptions =
          transitionCache.computeIfAbsent(
              fromConfiguration.getOptions(),
              transition,
              buildSettingsDetailsValue,
              sourceFlagDetails,
              eventHandler);
    } catch (TransitionException e) {
      sink.acceptTransitionError(e);
      return runAfter;
    }

    return new BuildConfigurationKeyMapProducer(
        this.sink,
        this.runAfter,
        transitionedOptions,
        /* forBaseline= */ false,
        this.sourceFlagDetails,
        this.label);
  }
}
