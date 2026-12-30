// Copyright 2024 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.analysis.platform;

import static java.util.Objects.requireNonNull;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CommonOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.Label.PackageContext;
import com.google.devtools.build.lib.cmdline.RepositoryMapping;
import com.google.devtools.build.lib.packages.BuildType;
import com.google.devtools.build.lib.packages.NoSuchTargetException;
import com.google.devtools.build.lib.packages.NonconfigurableAttributeMapper;
import com.google.devtools.build.lib.packages.Package;
import com.google.devtools.build.lib.packages.RawAttributeMapper;
import com.google.devtools.build.lib.packages.Target;
import com.google.devtools.build.lib.packages.Types;
import com.google.devtools.build.lib.skyframe.PackageValue;
import com.google.devtools.build.lib.skyframe.SkyFunctions;
import com.google.devtools.build.lib.skyframe.config.ParsedFlagsValue;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;
import com.google.devtools.build.lib.util.HashCodes;
import com.google.devtools.build.skyframe.SkyFunctionName;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import java.util.Optional;

/**
 * A platform's {@link PlatformInfo} along with its parsed flags.
 *
 * @param parsedFlags Only present if the platform specifies flags.
 */
@AutoCodec
public record PlatformValue(PlatformInfo platformInfo, Optional<ParsedFlagsValue> parsedFlags)
    implements SkyValue {
  public PlatformValue {
    requireNonNull(platformInfo, "platformInfo");
    requireNonNull(parsedFlags, "parsedFlags");
  }

  static PlatformValue noFlags(PlatformInfo platformInfo) {
    return new PlatformValue(platformInfo, /* parsedFlags= */ Optional.empty());
  }

  static PlatformValue withFlags(PlatformInfo platformInfo, ParsedFlagsValue parsedFlags) {
    return new PlatformValue(platformInfo, Optional.of(parsedFlags));
  }

  /** Returns the key for the given platform as seen from a configuration with the given options. */
  public static Key key(Label platformLabel, BuildOptions options) {
    return Key.create(
        platformLabel,
        options.get(CoreOptions.class).getCommandLineFlagAliasesMap(),
        CommonOptions.noConfigOptions(options));
  }

  /** Key definition. */
  @AutoCodec
  public static final class Key implements SkyKey {
    private static final SkyKeyInterner<Key> interner = new SkyKeyInterner<>();

    private final Label label;
    private final ImmutableMap<String, Label> flagAliasMappings;
    private final BuildOptions noConfigOptions;
    private final int hashCode;

    private Key(
        Label label, ImmutableMap<String, Label> flagAliasMappings, BuildOptions noConfigOptions) {
      this.label = requireNonNull(label);
      this.flagAliasMappings = requireNonNull(flagAliasMappings);
      this.noConfigOptions = requireNonNull(noConfigOptions);
      // Deliberately uses flagAliasMappings.size() instead of hashing the full map:
      // hashing an ImmutableMap allocates an entry set and an iterator on every call.
      // Using size() provides O(1) non-allocating differentiation between empty and
      // populated alias mappings, while equals() still compares all fields completely.
      this.hashCode =
          HashCodes.MULTIPLIER * HashCodes.hashObjects(label, noConfigOptions)
              + flagAliasMappings.size();
    }

    @AutoCodec.Instantiator
    static Key create(
        Label label, ImmutableMap<String, Label> flagAliasMappings, BuildOptions noConfigOptions) {
      return interner.intern(new Key(label, flagAliasMappings, noConfigOptions));
    }

    public Label label() {
      return label;
    }

    public ImmutableMap<String, Label> flagAliasMappings() {
      return flagAliasMappings;
    }

    /** The options of the no-config configuration in which the platform is analyzed. */
    public BuildOptions noConfigOptions() {
      return noConfigOptions;
    }

    @Override
    public SkyFunctionName functionName() {
      return SkyFunctions.PLATFORM;
    }

    @Override
    public SkyKeyInterner<Key> getSkyKeyInterner() {
      return interner;
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) {
        return true;
      }
      if (!(o instanceof Key key)) {
        return false;
      }
      return label.equals(key.label)
          && flagAliasMappings.equals(key.flagAliasMappings)
          && noConfigOptions.equals(key.noConfigOptions);
    }

    @Override
    public int hashCode() {
      return hashCode;
    }

    @Override
    public String toString() {
      return "Key[label="
          + label
          + ", flagAliasMappings="
          + flagAliasMappings
          + ", noConfigOptions="
          + noConfigOptions
          + "]";
    }
  }

  /** Interface for evaluating SkyKeys. */
  public interface SkyframeEvaluator {
    /**
     * Returns the evaluated SkyValue, or null if an error occurred. The implementation is
     * responsible for reporting evaluation errors.
     */
    SkyValue evaluate(SkyKey key) throws InterruptedException;
  }

  /**
   * Utility method to get the {@link ParsedFlagsValue} for a platform label.
   *
   * <p>This can be used to canonically apply platform-based flags to a {@link BuildOptions}.
   *
   * @return a non-empty Optional if the platform declares flags, an empty {@code Optional} if it
   *     doesn't, and an empty {@code Optional} if the {@code skyframeEvaluator} failed. In that
   *     last case we assume the {@code skyframeEvaluator}'s event handler handles error messaging.
   * @throws NoSuchTargetException if the label is not a valid platform. }
   */
  public static Optional<ParsedFlagsValue> getFlags(
      Label platformLabel, SkyframeEvaluator skyframeEvaluator, RepositoryMapping repositoryMapping)
      throws InterruptedException, NoSuchTargetException {
    Target platformTarget = null;
    while (platformTarget == null || platformTarget.getRuleClass().equals("alias")) {
      PackageValue pkgValue =
          ((PackageValue) skyframeEvaluator.evaluate(platformLabel.getPackageIdentifier()));
      if (pkgValue == null) {
        return Optional.empty();
      }
      Package pkg = pkgValue.getPackage();

      platformTarget = pkg.getTarget(platformLabel.getName());
      if (platformTarget.getRuleClass().equals("alias")) {
        var attributes = RawAttributeMapper.of(platformTarget.getAssociatedRule());
        if (attributes.isConfigurable("actual")) {
          throw new NoSuchTargetException(
              String.format("%s is an alias that uses select()", platformLabel));
        }
        platformLabel = attributes.get("actual", BuildType.LABEL);
      } else if (!platformTarget.getRuleClass().equals("platform")) {
        throw new NoSuchTargetException(String.format("%s is not a platform rule", platformLabel));
      }
    }

    var platformFlags =
        NonconfigurableAttributeMapper.of(platformTarget.getAssociatedRule())
            .get("flags", Types.STRING_LIST);
    if (platformFlags.isEmpty()) {
      return Optional.empty();
    }

    ParsedFlagsValue.Key parsedFlagsKey =
        ParsedFlagsValue.Key.create(
            ImmutableList.copyOf(platformFlags),
            PackageContext.of(platformLabel.getPackageIdentifier(), repositoryMapping),
            /* includeDefaultValues= */ true,
            ImmutableMap.of(),
            /* allowNonFlagBuildSettings= */ true);
    ParsedFlagsValue ans = (ParsedFlagsValue) skyframeEvaluator.evaluate(parsedFlagsKey);
    return Optional.ofNullable(ans);
  }
}
