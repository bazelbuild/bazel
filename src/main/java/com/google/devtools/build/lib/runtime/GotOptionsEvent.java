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
package com.google.devtools.build.lib.runtime;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.buildeventstream.BuildEventContext;
import com.google.devtools.build.lib.buildeventstream.BuildEventIdUtil;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildEventId;
import com.google.devtools.build.lib.buildeventstream.BuildEventWithOrderConstraint;
import com.google.devtools.build.lib.buildeventstream.GenericBuildEvent;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.AllowValues;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.DisallowValues;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.FlagPolicy;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.SetValue;
import com.google.devtools.build.lib.util.OptionsUtils;
import com.google.devtools.common.options.OptionDefinition;
import com.google.devtools.common.options.OptionsParsingResult;
import java.util.Collection;
import java.util.Collections;
import java.util.Objects;
import javax.annotation.Nullable;

/** An event in which the command line options are discovered. */
public class GotOptionsEvent implements BuildEventWithOrderConstraint {

  private static final String REDACTED = "<REDACTED>";

  private final OptionsParsingResult startupOptions;
  private final OptionsParsingResult options;
  private final InvocationPolicy invocationPolicy;

  /**
   * Construct the options event.
   *
   * @param startupOptions the parsed startup options
   * @param options the parsed options
   */
  public GotOptionsEvent(
      OptionsParsingResult startupOptions,
      OptionsParsingResult options,
      InvocationPolicy invocationPolicy) {
    this.startupOptions = startupOptions;
    this.options = options;
    this.invocationPolicy = redactInvocationPolicy(invocationPolicy, options);
  }

  /**
   * @return the parsed startup options
   */
  public OptionsParsingResult getStartupOptions() {
    return startupOptions;
  }

  /**
   * @return the parsed options.
   */
  public OptionsParsingResult getOptions() {
    return options;
  }

  /** Returns the invocation policy with sensitive flag values redacted. */
  public InvocationPolicy getInvocationPolicy() {
    return invocationPolicy;
  }

  @Override
  public BuildEventId getEventId() {
    return BuildEventIdUtil.optionsParsedId();
  }

  @Override
  public Collection<BuildEventId> getChildrenEvents() {
    return ImmutableList.of();
  }

  @Override
  public BuildEventStreamProtos.BuildEvent asStreamProto(BuildEventContext converters) {
    BuildEventStreamProtos.OptionsParsed.Builder optionsBuilder =
        BuildEventStreamProtos.OptionsParsed.newBuilder();

    OptionsParsingResult options = getStartupOptions();
    optionsBuilder.addAllStartupOptions(OptionsUtils.asArgumentList(options));
    optionsBuilder.addAllExplicitStartupOptions(
        OptionsUtils.asArgumentList(
            Iterables.filter(
                options.asListOfExplicitOptions(),
                input -> !Objects.equals(input.getSource(), "default"))));
    options = getOptions();
    optionsBuilder.addAllCmdLine(OptionsUtils.asArgumentList(options));
    optionsBuilder.addAllExplicitCmdLine(
        OptionsUtils.asArgumentList(
            Iterables.filter(
                options.asListOfExplicitOptions(),
                input -> Objects.equals(input.getSource(), "command line options"))));

    optionsBuilder.setInvocationPolicy(getInvocationPolicy());

    CommonCommandOptions commonOptions = getOptions().getOptions(CommonCommandOptions.class);
    optionsBuilder.setToolTag(commonOptions.getToolTag());

    return GenericBuildEvent.protoChaining(this).setOptionsParsed(optionsBuilder.build()).build();
  }

  @Override
  public Collection<BuildEventId> postedAfter() {
    return ImmutableList.of(
        BuildEventIdUtil.buildStartedId(), BuildEventIdUtil.unstructuredCommandlineId());
  }

  private static InvocationPolicy redactInvocationPolicy(
      InvocationPolicy invocationPolicy, OptionsParsingResult options) {
    InvocationPolicy.Builder builder = null;
    for (int i = 0; i < invocationPolicy.getFlagPoliciesCount(); i++) {
      FlagPolicy policy = invocationPolicy.getFlagPolicies(i);
      if (!isSensitiveFlag(options, policy.getFlagName())) {
        continue;
      }
      FlagPolicy redactedPolicy = redactFlagPolicy(policy);
      if (redactedPolicy != null) {
        if (builder == null) {
          builder = invocationPolicy.toBuilder();
        }
        builder.setFlagPolicies(i, redactedPolicy);
      }
    }
    return builder == null ? invocationPolicy : builder.build();
  }

  private static boolean isSensitiveFlag(OptionsParsingResult options, String flagName) {
    // InvocationPolicyEnforcer ignores unrecognized flag names (including names mistyped with a
    // leading "--"), but GotOptionsEvent still emits the raw InvocationPolicy proto to BEP, so
    // normalize a leading "--" before checking whether the flag should be redacted.
    String normalizedName = flagName.startsWith("--") ? flagName.substring(2) : flagName;
    OptionDefinition optionDefinition = options.getOptionDefinitionFromName(normalizedName);
    return (optionDefinition != null && optionDefinition.isFullyRedactedInLogs())
        || SafeRequestLogging.isCredentialOptionName(normalizedName);
  }

  /**
   * Returns a copy of {@code policy} with its flag values redacted, or {@code null} if the policy
   * contains no flag values to redact and does not need to be modified.
   */
  @Nullable
  private static FlagPolicy redactFlagPolicy(FlagPolicy policy) {
    return switch (policy.getOperationCase()) {
      case SET_VALUE -> {
        SetValue setValue = policy.getSetValue();
        if (setValue.getFlagValueCount() == 0) {
          yield null;
        }
        yield policy.toBuilder()
            .setSetValue(
                setValue.toBuilder()
                    .clearFlagValue()
                    .addAllFlagValue(Collections.nCopies(setValue.getFlagValueCount(), REDACTED)))
            .build();
      }
      case ALLOW_VALUES -> {
        AllowValues allowValues = policy.getAllowValues();
        if (allowValues.getAllowedValuesCount() == 0 && !allowValues.hasNewValue()) {
          yield null;
        }
        AllowValues.Builder allowValuesBuilder =
            allowValues.toBuilder()
                .clearAllowedValues()
                .addAllAllowedValues(
                    Collections.nCopies(allowValues.getAllowedValuesCount(), REDACTED));
        if (allowValues.hasNewValue()) {
          allowValuesBuilder.setNewValue(REDACTED);
        }
        yield policy.toBuilder().setAllowValues(allowValuesBuilder).build();
      }
      case DISALLOW_VALUES -> {
        DisallowValues disallowValues = policy.getDisallowValues();
        if (disallowValues.getDisallowedValuesCount() == 0 && !disallowValues.hasNewValue()) {
          yield null;
        }
        DisallowValues.Builder disallowValuesBuilder =
            disallowValues.toBuilder()
                .clearDisallowedValues()
                .addAllDisallowedValues(
                    Collections.nCopies(disallowValues.getDisallowedValuesCount(), REDACTED));
        if (disallowValues.hasNewValue()) {
          disallowValuesBuilder.setNewValue(REDACTED);
        }
        yield policy.toBuilder().setDisallowValues(disallowValuesBuilder).build();
      }
      case USE_DEFAULT, OPERATION_NOT_SET -> null;
    };
  }
}
