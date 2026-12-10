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

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.extensions.proto.ProtoTruth.assertThat;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.authandtls.AuthAndTLSOptions;
import com.google.devtools.build.lib.buildeventservice.BuildEventServiceOptions;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.OptionsParsed;
import com.google.devtools.build.lib.remote.options.RemoteOptions;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.util.OptionsUtils;
import com.google.devtools.common.options.InvocationPolicyParser;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionMetadataTag;
import com.google.devtools.common.options.OptionPriority.PriorityCategory;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsClass;
import com.google.devtools.common.options.OptionsParser;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link GotOptionsEvent}. */
@RunWith(JUnit4.class)
public final class GotOptionsEventTest {

  /** Custom options class used to verify metadata-driven redaction independent of known names. */
  @OptionsClass
  public abstract static class CustomTestOptions extends OptionsBase {
    @Option(
        name = "custom_redacted_flag",
        oldName = "legacy_redacted_flag",
        defaultValue = "",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.UNKNOWN},
        metadataTags = {OptionMetadataTag.FULLY_REDACTED_IN_LOGS},
        help = "Test flag tagged FULLY_REDACTED_IN_LOGS.")
    public abstract String getCustomRedactedFlag();

    @Option(
        name = "custom_plain_flag",
        defaultValue = "",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.UNKNOWN},
        help = "Test flag without FULLY_REDACTED_IN_LOGS.")
    public abstract String getCustomPlainFlag();
  }

  /** Options class registering an untagged option that shares a name with a credential flag. */
  @OptionsClass
  public abstract static class UntaggedCredentialNameOptions extends OptionsBase {
    @Option(
        name = "invocation_policy",
        defaultValue = "",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.UNKNOWN},
        help = "Untagged option named like a known credential flag.")
    public abstract String getInvocationPolicy();
  }

  private static OptionsParser newStartupOptionsParser() {
    return OptionsParser.builder().optionsClasses(BlazeServerStartupOptions.class).build();
  }

  private static OptionsParser newCommandOptionsParser() {
    return OptionsParser.builder()
        .optionsClasses(
            CommonCommandOptions.class,
            BuildEventServiceOptions.class,
            RemoteOptions.class,
            AuthAndTLSOptions.class)
        .build();
  }

  private static ImmutableList<String> onlySetValues(InvocationPolicy policy) {
    return policy.getFlagPoliciesList().stream()
        .map(p -> Iterables.getOnlyElement(p.getSetValue().getFlagValueList()))
        .collect(toImmutableList());
  }

  // Verifies that getInvocationPolicy() and the BEP OptionsParsed event:
  // - redact flag values across SetValue, AllowValues, and DisallowValues,
  // - leave UseDefault, OPERATION_NOT_SET, and use_default replacement choices intact, and
  // - preserve non-sensitive FlagPolicy, StrategyPolicy, and ConfigPolicy entries.
  @Test
  public void invocationPolicy_redactsAllOperationsAndPreservesMetadata() throws Exception {
    InvocationPolicy policy =
        InvocationPolicyParser.parsePolicy(
            """
            flag_policies {
              flag_name: "remote_header"
              commands: "test"
              custom_error_message: "contact build team"
              set_value {
                behavior: APPEND
                flag_value: "Authorization=Bearer token_value_1"
                flag_value: "x-api-key=header_value_2"
              }
            }
            flag_policies {
              flag_name: "remote_header"
              commands: "build"
              set_value {
                behavior: FINAL_VALUE_IGNORE_OVERRIDES
                flag_value: "Authorization=Bearer token_value_3"
              }
            }
            flag_policies {
              flag_name: "google_credentials"
              allow_values {
                allowed_values: "/path/to/creds_a.json"
                allowed_values: "/path/to/creds_b.json"
                new_value: "/path/to/replacement_creds.json"
              }
            }
            flag_policies {
              flag_name: "bes_header"
              allow_values {
                allowed_values: "Authorization=Bearer allowed_header"
                use_default {}
              }
            }
            flag_policies {
              flag_name: "tls_client_key"
              allow_values { new_value: "/path/to/allow_only_key.pem" }
            }
            flag_policies {
              flag_name: "google_credentials"
              disallow_values {
                disallowed_values: "/path/to/disallowed_creds.json"
                new_value: "/path/to/fallback_creds.json"
              }
            }
            flag_policies {
              flag_name: "remote_cache_header"
              disallow_values {
                disallowed_values: "Authorization=Bearer blocked_cache_token"
                use_default {}
              }
            }
            flag_policies {
              flag_name: "tls_client_key"
              disallow_values { new_value: "/path/to/disallow_only_key.pem" }
            }
            flag_policies { flag_name: "bes_header" use_default {} }
            flag_policies { flag_name: "remote_header" }
            flag_policies {
              flag_name: "tool_tag"
              set_value { behavior: ALLOW_OVERRIDES flag_value: "ci-runner" }
            }
            strategy_policy { mnemonic_policy { default_allowlist: "remote" } }
            config_policies { name: "ci_config" order: APPEND }
            """);

    GotOptionsEvent event =
        new GotOptionsEvent(newStartupOptionsParser(), newCommandOptionsParser(), policy);

    InvocationPolicy expected =
        InvocationPolicyParser.parsePolicy(
            """
            flag_policies {
              flag_name: "remote_header"
              commands: "test"
              custom_error_message: "contact build team"
              set_value { behavior: APPEND flag_value: "<REDACTED>" flag_value: "<REDACTED>" }
            }
            flag_policies {
              flag_name: "remote_header"
              commands: "build"
              set_value { behavior: FINAL_VALUE_IGNORE_OVERRIDES flag_value: "<REDACTED>" }
            }
            flag_policies {
              flag_name: "google_credentials"
              allow_values {
                allowed_values: "<REDACTED>"
                allowed_values: "<REDACTED>"
                new_value: "<REDACTED>"
              }
            }
            flag_policies {
              flag_name: "bes_header"
              allow_values { allowed_values: "<REDACTED>" use_default {} }
            }
            flag_policies {
              flag_name: "tls_client_key"
              allow_values { new_value: "<REDACTED>" }
            }
            flag_policies {
              flag_name: "google_credentials"
              disallow_values { disallowed_values: "<REDACTED>" new_value: "<REDACTED>" }
            }
            flag_policies {
              flag_name: "remote_cache_header"
              disallow_values { disallowed_values: "<REDACTED>" use_default {} }
            }
            flag_policies {
              flag_name: "tls_client_key"
              disallow_values { new_value: "<REDACTED>" }
            }
            flag_policies { flag_name: "bes_header" use_default {} }
            flag_policies { flag_name: "remote_header" }
            flag_policies {
              flag_name: "tool_tag"
              set_value { behavior: ALLOW_OVERRIDES flag_value: "ci-runner" }
            }
            strategy_policy { mnemonic_policy { default_allowlist: "remote" } }
            config_policies { name: "ci_config" order: APPEND }
            """);

    assertThat(event.getInvocationPolicy()).isEqualTo(expected);
    assertThat(event.asStreamProto(/* converters= */ null).getOptionsParsed().getInvocationPolicy())
        .isEqualTo(expected);
  }

  // Verifies dynamic metadata-driven redaction (FULLY_REDACTED_IN_LOGS), oldName alias resolution,
  // and leading "--" stripping while leaving non-sensitive flags intact.
  @Test
  public void invocationPolicy_flagNameResolution_redactsMetadataAliasesAndLeadingDashes()
      throws Exception {
    OptionsParser options =
        OptionsParser.builder()
            .optionsClasses(
                CommonCommandOptions.class,
                RemoteOptions.class,
                AuthAndTLSOptions.class,
                CustomTestOptions.class)
            .build();
    InvocationPolicy policy =
        InvocationPolicyParser.parsePolicy(
            """
            flag_policies { flag_name: "custom_redacted_flag" set_value { flag_value: "tok_1" } }
            flag_policies { flag_name: "legacy_redacted_flag" set_value { flag_value: "tok_2" } }
            flag_policies { flag_name: "--auth_credentials" set_value { flag_value: "/creds" } }
            flag_policies { flag_name: "--remote_header" set_value { flag_value: "Auth=tok" } }
            flag_policies { flag_name: "custom_plain_flag" set_value { flag_value: "plain_value" } }
            flag_policies { flag_name: "--tool_tag" set_value { flag_value: "dashed_plain_value" } }
            """);

    GotOptionsEvent event = new GotOptionsEvent(newStartupOptionsParser(), options, policy);

    InvocationPolicy actual =
        event.asStreamProto(/* converters= */ null).getOptionsParsed().getInvocationPolicy();
    assertThat(onlySetValues(actual))
        .containsExactly(
            "<REDACTED>",
            "<REDACTED>",
            "<REDACTED>",
            "<REDACTED>",
            "plain_value",
            "dashed_plain_value")
        .inOrder();
  }

  // Verifies that known credential flags are still redacted via SafeRequestLogging fallback when
  // their defining options class (e.g., RemoteOptions) is not registered on the command's parser,
  // or when the command registers an untagged option with the same name.
  @Test
  public void invocationPolicy_unregisteredKnownCredentialFlag_redactsValues() throws Exception {
    OptionsParser minimalOptions =
        OptionsParser.builder()
            .optionsClasses(CommonCommandOptions.class, UntaggedCredentialNameOptions.class)
            .build();
    InvocationPolicy policy =
        InvocationPolicyParser.parsePolicy(
            """
            flag_policies {
              flag_name: "remote_header"
              set_value { behavior: APPEND flag_value: "Authorization=Bearer unregistered_token" }
            }
            flag_policies { flag_name: "invocation_policy" set_value { flag_value: "nested_val" } }
            flag_policies { flag_name: "auth_credentials" set_value { flag_value: "/creds.json" } }
            flag_policies {
              flag_name: "unknown_non_sensitive_flag"
              set_value { behavior: ALLOW_OVERRIDES flag_value: "preserved_value" }
            }
            """);

    GotOptionsEvent event = new GotOptionsEvent(newStartupOptionsParser(), minimalOptions, policy);

    InvocationPolicy actual =
        event.asStreamProto(/* converters= */ null).getOptionsParsed().getInvocationPolicy();
    assertThat(onlySetValues(actual))
        .containsExactly("<REDACTED>", "<REDACTED>", "<REDACTED>", "preserved_value")
        .inOrder();
  }

  // Verifies that the --invocation_policy startup option (passed in --batch mode) is redacted in
  // BEP OptionsParsed startup_options/explicit_startup_options and shell-escaped log output while
  // keeping the parsed option value intact for enforcement.
  @Test
  public void startupOptions_invocationPolicy_redactedInOptionsParsed() throws Exception {
    String rawPolicyText =
        "flag_policies:{flag_name:'remote_header' set_value:{flag_value:'Authorization=Bearer"
            + " batch_mode_token_123'}}";
    OptionsParser startupOptions = newStartupOptionsParser();
    startupOptions.parse(
        PriorityCategory.COMMAND_LINE,
        /* source= */ "command line",
        ImmutableList.of("--batch", "--invocation_policy=" + rawPolicyText));

    GotOptionsEvent event =
        new GotOptionsEvent(
            startupOptions, newCommandOptionsParser(), InvocationPolicy.getDefaultInstance());

    OptionsParsed optionsParsed = event.asStreamProto(/* converters= */ null).getOptionsParsed();
    assertThat(optionsParsed.getStartupOptionsList())
        .containsAtLeast("--batch", "--invocation_policy=<REDACTED>");
    assertThat(optionsParsed.getExplicitStartupOptionsList())
        .containsAtLeast("--batch", "--invocation_policy=<REDACTED>");
    assertThat(optionsParsed.toString()).doesNotContain("batch_mode_token_123");
    assertThat(OptionsUtils.asShellEscapedString(startupOptions))
        .contains("--invocation_policy=<REDACTED>");
    assertThat(OptionsUtils.asShellEscapedString(startupOptions))
        .doesNotContain("batch_mode_token_123");
    assertThat(startupOptions.getOptions(BlazeServerStartupOptions.class).getInvocationPolicy())
        .isEqualTo(rawPolicyText);
  }
}
