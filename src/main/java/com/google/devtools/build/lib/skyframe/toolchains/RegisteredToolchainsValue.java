// Copyright 2017 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.skyframe.toolchains;

import static java.util.Objects.requireNonNull;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSetMultimap;
import com.google.common.collect.ImmutableTable;
import com.google.devtools.build.lib.analysis.platform.DeclaredToolchainInfo;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleKey;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.skyframe.SkyFunctions;
import com.google.devtools.build.lib.skyframe.config.BuildConfigurationKey;
import com.google.devtools.build.lib.skyframe.serialization.VisibleForSerialization;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;
import com.google.devtools.build.skyframe.SkyFunctionName;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import java.util.Objects;
import javax.annotation.Nullable;

/**
 * A value which represents the registered toolchains available for resolving one toolchain type.
 *
 * @param rejectedToolchains Any toolchains that were rejected, along with a reason. The row keys
 *     are the toolchain type labels, column keys are toolchain target (not implementation) labels,
 *     and cells are the reason. Only non-null if {@link RegisteredToolchainsValue.Key#debug} is
 *     {@code true}.
 * @param toolchainResolutionFlags Maps each toolchain type label to the Starlark flags read by the
 *     {@code target_settings} of every registered toolchain of that type, including rejected ones.
 *     Toolchain resolution for the type depends on these flags.
 */
@AutoCodec
public record RegisteredToolchainsValue(
    ImmutableList<DeclaredToolchainInfo> registeredToolchains,
    @Nullable ImmutableTable<Label, Label, String> rejectedToolchains,
    ImmutableSetMultimap<Label, Label> toolchainResolutionFlags)
    implements SkyValue {
  public RegisteredToolchainsValue {
    requireNonNull(registeredToolchains, "registeredToolchains");
    requireNonNull(toolchainResolutionFlags, "toolchainResolutionFlags");
  }

  /**
   * Returns the {@link SkyKey} for {@link RegisteredToolchainsValue}s.
   *
   * @param restrictToModule if not null, the value excludes toolchains registered by modules other
   *     than this one, the root module and modules added with {@code --inject_module}
   */
  public static Key key(
      BuildConfigurationKey configurationKey,
      Label toolchainType,
      boolean debug,
      @Nullable ModuleKey restrictToModule) {
    return Key.of(configurationKey, toolchainType, debug, restrictToModule);
  }

  /** A {@link SkyKey} for {@code RegisteredToolchainsValue}. */
  @AutoCodec
  public static class Key implements SkyKey {
    private static final SkyKeyInterner<Key> interner = SkyKey.newInterner();

    private final BuildConfigurationKey configurationKey;
    private final Label toolchainType;
    private final boolean debug;
    @Nullable private final ModuleKey restrictToModule;

    private Key(
        BuildConfigurationKey configurationKey,
        Label toolchainType,
        boolean debug,
        @Nullable ModuleKey restrictToModule) {
      this.configurationKey = configurationKey;
      this.toolchainType = requireNonNull(toolchainType);
      this.debug = debug;
      this.restrictToModule = restrictToModule;
    }

    private static Key of(
        BuildConfigurationKey configurationKey,
        Label toolchainType,
        boolean debug,
        @Nullable ModuleKey restrictToModule) {
      return interner.intern(new Key(configurationKey, toolchainType, debug, restrictToModule));
    }

    @VisibleForSerialization
    @AutoCodec.Interner
    static Key intern(Key key) {
      return interner.intern(key);
    }

    @Override
    public SkyFunctionName functionName() {
      return SkyFunctions.REGISTERED_TOOLCHAINS;
    }

    BuildConfigurationKey getConfigurationKey() {
      return configurationKey;
    }

    Label toolchainType() {
      return toolchainType;
    }

    boolean debug() {
      return debug;
    }

    @Nullable
    ModuleKey restrictToModule() {
      return restrictToModule;
    }

    @Override
    public String toString() {
      return "RegisteredToolchainsValue.Key{"
          + "configurationKey: "
          + configurationKey
          + ", toolchainType: "
          + toolchainType
          + ", debug: "
          + debug
          + ", restrictToModule: "
          + restrictToModule
          + "}";
    }

    @Override
    public boolean equals(Object obj) {
      if (!(obj instanceof Key that)) {
        return false;
      }
      return Objects.equals(this.configurationKey, that.configurationKey)
          && this.toolchainType.equals(that.toolchainType)
          && this.debug == that.debug
          && Objects.equals(this.restrictToModule, that.restrictToModule);
    }

    @Override
    public int hashCode() {
      return Objects.hash(configurationKey, toolchainType, debug, restrictToModule);
    }

    @Override
    public final SkyKeyInterner<Key> getSkyKeyInterner() {
      return interner;
    }
  }

  public static RegisteredToolchainsValue create(
      ImmutableList<DeclaredToolchainInfo> registeredToolchains,
      @Nullable ImmutableTable<Label, Label, String> rejectedToolchains) {
    return create(registeredToolchains, rejectedToolchains, ImmutableSetMultimap.of());
  }

  public static RegisteredToolchainsValue create(
      ImmutableList<DeclaredToolchainInfo> registeredToolchains,
      @Nullable ImmutableTable<Label, Label, String> rejectedToolchains,
      ImmutableSetMultimap<Label, Label> toolchainResolutionFlags) {
    return new RegisteredToolchainsValue(
        registeredToolchains, rejectedToolchains, toolchainResolutionFlags);
  }
}
