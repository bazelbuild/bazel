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
package com.google.devtools.build.lib.skyframe.config;

import com.google.devtools.build.lib.analysis.PlatformOptions;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CommonOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.config.OptionsDiff;
import com.google.devtools.build.lib.analysis.test.TestConfiguration.TestOptions;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.skyframe.serialization.AsyncDeserializationContext;
import com.google.devtools.build.lib.skyframe.serialization.DeferredObjectCodec;
import com.google.devtools.build.lib.skyframe.serialization.PlatformConfigurationProvider;
import com.google.devtools.build.lib.skyframe.serialization.SerializationContext;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import java.io.IOException;

/**
 * Codec for {@link BuildConfigurationKey} that serializes an options diff relative to a baseline.
 *
 * <p>Because keys are serialized as diffs relative to the baseline, keys from builds with different
 * baselines will serialize to identical bytes with the same cache key even if the configuration is
 * different. This is not a problem for correctness in Skyframe because Skycache adds the baseline
 * configuration checksum as part of the FrontierNodeVersion. This isolates SkyValues from builds
 * with different configurations while allowing the diff-based serialization optimization to save
 * space.
 *
 * <p>That checksum is computed from the test-trimmed top-level options, so it does not cover test
 * options. For this reason, keys that retain {@link TestOptions} are diffed against a baseline
 * whose test options are at their defaults rather than at this build's values (see {@link
 * PlatformConfigurationProvider#getBaseOptionsForPlatform}). Such keys also record how this build's
 * actual baseline differs from that baseline, i.e. this build's test options and {@code
 * --run_under}: the output directory mnemonic of an untrimmed configuration is computed against
 * them, so two builds may only share such a key if they agree on them (see {@link
 * PlatformConfigurationProvider#getActualBaseOptionsForPlatform}). Otherwise, a configuration
 * reached through a transition that sets a test option could be shared between a build that sets
 * that option on the command line and one that doesn't, even though their output directories for it
 * differ.
 *
 * <p>The wire format is a single {@code byte} of bit flags starting with {@code isNoConfig}:
 *
 * <ul>
 *   <li>if {@code isNoConfig}: nothing follows; the key represents a canonical no-config
 *       configuration (see {@link CommonOptions#noConfigOptions}). Bits 0-2 encode {@code
 *       verboseVisibilityErrors}, {@code enforceTransitiveVisibility}, and {@code
 *       checkTestonlyForOutputFiles} verbatim, while {@code checkVisibility} is elided when it
 *       matches top-level and stored explicitly in bits 4-5 when it differs.
 *   <li>otherwise: bits 0-2 encode {@code isExec}, {@code trimTestOptions}, and {@code
 *       isTopLevelPlatform}, followed by the platform {@link Label} (only when {@code
 *       !isTopLevelPlatform}), the {@link OptionsDiff}, and, only when {@code !trimTestOptions},
 *       the {@link OptionsDiff} from the baseline to the actual baseline, which the reader skips
 * </ul>
 */
public class BuildConfigurationKeyBaselineDiffCodec
    extends DeferredObjectCodec<BuildConfigurationKey> {

  private static final int IS_EXEC_MASK = 1;
  private static final int TRIM_TEST_OPTIONS_MASK = 2;
  private static final int IS_TOP_LEVEL_PLATFORM_MASK = 4;
  private static final int IS_NO_CONFIG_MASK = 8;

  // Bits used when IS_NO_CONFIG_MASK is set (disjoint from the diff-encoding bits above).
  private static final int NO_CONFIG_VERBOSE_VISIBILITY_ERRORS_MASK = 1;
  private static final int NO_CONFIG_ENFORCE_TRANSITIVE_VISIBILITY_MASK = 2;
  private static final int NO_CONFIG_CHECK_TESTONLY_FOR_OUTPUT_FILES_MASK = 4;
  private static final int NO_CONFIG_EXPLICIT_CHECK_VISIBILITY_MASK = 16;
  private static final int NO_CONFIG_CHECK_VISIBILITY_VALUE_MASK = 32;

  @Override
  public boolean autoRegister() {
    return false;
  }

  @Override
  public Class<BuildConfigurationKey> getEncodedClass() {
    return BuildConfigurationKey.class;
  }

  @Override
  public void serialize(
      SerializationContext context, BuildConfigurationKey obj, CodedOutputStream codedOut)
      throws SerializationException, IOException {
    BuildOptions options = obj.getOptions();
    if (CommonOptions.isNoConfigOptions(options)) {
      // The no-config configuration has no PlatformOptions and thus no baseline to diff against.
      // Encode verboseVisibilityErrors, enforceTransitiveVisibility, and
      // checkTestonlyForOutputFiles verbatim in bits 0-2: FrontierNodeVersion already covers them
      // at top level, so encoding them causes no cache misses in the common case while isolating
      // variants introduced by transitions. For --check_visibility (which FrontierNodeVersion
      // excludes so --nocheck_visibility readers hit --check_visibility=true Skycache entries),
      // elide it when it matches top-level and encode it explicitly (using two bits to avoid
      // symmetric collisions) when a transition or platform overrides it relative to top-level.
      CoreOptions coreOptions = options.get(CoreOptions.class);
      BuildOptions topLevelOptions = context.getDependency(BuildOptions.class);
      CoreOptions topLevelCoreOptions = topLevelOptions.get(CoreOptions.class);
      boolean actualCheckVisibility = coreOptions.getCheckVisibility();
      boolean explicitCheckVisibility =
          topLevelCoreOptions == null
              || actualCheckVisibility != topLevelCoreOptions.getCheckVisibility();
      int flags =
          IS_NO_CONFIG_MASK
              | (coreOptions.getVerboseVisibilityErrors()
                  ? NO_CONFIG_VERBOSE_VISIBILITY_ERRORS_MASK
                  : 0)
              | (coreOptions.getEnforceTransitiveVisibility()
                  ? NO_CONFIG_ENFORCE_TRANSITIVE_VISIBILITY_MASK
                  : 0)
              | (coreOptions.getCheckTestonlyForOutputFiles()
                  ? NO_CONFIG_CHECK_TESTONLY_FOR_OUTPUT_FILES_MASK
                  : 0)
              | (explicitCheckVisibility
                  ? NO_CONFIG_EXPLICIT_CHECK_VISIBILITY_MASK
                      | (actualCheckVisibility ? NO_CONFIG_CHECK_VISIBILITY_VALUE_MASK : 0)
                  : 0);
      codedOut.writeRawByte((byte) flags);
      return;
    }

    PlatformOptions platformOptions = options.get(PlatformOptions.class);
    if (platformOptions == null) {
      throw new SerializationException(
          "Cannot serialize non-no-config BuildOptions without PlatformOptions: " + options);
    }
    Label platformLabel = platformOptions.computeTargetPlatform();
    CoreOptions coreOptions = options.get(CoreOptions.class);

    PlatformConfigurationProvider provider =
        context.getDependency(PlatformConfigurationProvider.class);
    boolean isExec = coreOptions.getIsExec();
    boolean trimTestOptions = !options.contains(TestOptions.class);
    BuildOptions baselineOptions =
        provider.getBaseOptionsForPlatform(platformLabel, isExec, trimTestOptions);

    // isExec and trimTestOptions have to travel on the wire: they select which baseline the reader
    // resolves, and the reader cannot recompute them before it has the options it is reconstructing
    // from that baseline.
    //
    // The platform label is elided when it is this build's top-level target platform, and the
    // reader substitutes its own top-level platform in its place. That substitution is the point of
    // the optimization: two builds whose top-level platforms differ produce byte-identical
    // encodings for the corresponding keys, so they share Skycache entries. It is sound because
    // Skycache mixes the top-level configuration checksum into FrontierNodeVersion, so entries from
    // builds with genuinely different baselines are still isolated from each other.
    //
    // Exec configurations always write their label explicitly: their platform is the exec platform,
    // which is unrelated to the top-level target platform and must survive the round trip verbatim.
    boolean isTopLevelPlatform =
        !isExec && platformLabel.equals(provider.getTopLevelPlatformLabel());
    int flags =
        (isExec ? IS_EXEC_MASK : 0)
            | (trimTestOptions ? TRIM_TEST_OPTIONS_MASK : 0)
            | (isTopLevelPlatform ? IS_TOP_LEVEL_PLATFORM_MASK : 0);
    codedOut.writeRawByte((byte) flags);
    if (!isTopLevelPlatform) {
      context.serialize(platformLabel, codedOut);
    }

    context.serialize(OptionsDiff.diff(baselineOptions, options), codedOut);
    if (!trimTestOptions) {
      // Only needed to make the bytes depend on what the output directory mnemonic of this
      // configuration is computed against; the reader doesn't need it to reconstruct the key.
      BuildOptions actualBaselineOptions =
          provider.getActualBaseOptionsForPlatform(platformLabel, isExec, trimTestOptions);
      context.serialize(OptionsDiff.diff(baselineOptions, actualBaselineOptions), codedOut);
    }
  }

  @Override
  public DeferredObjectCodec.DeferredValue<BuildConfigurationKey> deserializeDeferred(
      AsyncDeserializationContext context, CodedInputStream codedIn)
      throws SerializationException, IOException {
    byte flags = codedIn.readRawByte();
    if ((flags & IS_NO_CONFIG_MASK) != 0) {
      boolean verboseVisibilityErrors = (flags & NO_CONFIG_VERBOSE_VISIBILITY_ERRORS_MASK) != 0;
      boolean enforceTransitiveVisibility =
          (flags & NO_CONFIG_ENFORCE_TRANSITIVE_VISIBILITY_MASK) != 0;
      boolean checkTestonlyForOutputFiles =
          (flags & NO_CONFIG_CHECK_TESTONLY_FOR_OUTPUT_FILES_MASK) != 0;
      boolean checkVisibility;
      if ((flags & NO_CONFIG_EXPLICIT_CHECK_VISIBILITY_MASK) != 0) {
        checkVisibility = (flags & NO_CONFIG_CHECK_VISIBILITY_VALUE_MASK) != 0;
      } else {
        BuildOptions topLevelOptions = context.getDependency(BuildOptions.class);
        checkVisibility = topLevelOptions.get(CoreOptions.class).getCheckVisibility();
      }
      return () ->
          BuildConfigurationKey.create(
              CommonOptions.noConfigOptions(
                  checkVisibility,
                  verboseVisibilityErrors,
                  enforceTransitiveVisibility,
                  checkTestonlyForOutputFiles));
    }

    PlatformConfigurationProvider provider =
        context.getDependency(PlatformConfigurationProvider.class);
    boolean isExec = (flags & IS_EXEC_MASK) != 0;
    boolean trimTestOptions = (flags & TRIM_TEST_OPTIONS_MASK) != 0;
    boolean isTopLevelPlatform = (flags & IS_TOP_LEVEL_PLATFORM_MASK) != 0;
    var builder = new PlatformDiffBuilder(provider, isExec, trimTestOptions);
    if (isTopLevelPlatform) {
      // The writer elided the label because it matched its own top-level platform; substitute ours.
      builder.platformLabel = provider.getTopLevelPlatformLabel();
    } else {
      context.deserialize(codedIn, builder, PlatformDiffBuilder::setPlatformLabel);
    }
    context.deserialize(codedIn, builder, PlatformDiffBuilder::setDiff);
    if (!trimTestOptions) {
      context.deserialize(codedIn, builder, PlatformDiffBuilder::skipActualBaselineDiff);
    }
    return builder;
  }

  /** Reconstructs a key by re-applying the serialized diff to the local baseline. */
  private static class PlatformDiffBuilder
      implements DeferredObjectCodec.DeferredValue<BuildConfigurationKey> {
    private final PlatformConfigurationProvider provider;
    private final boolean isExec;
    private final boolean trimTestOptions;

    private Label platformLabel;
    private OptionsDiff diff;

    private PlatformDiffBuilder(
        PlatformConfigurationProvider provider, boolean isExec, boolean trimTestOptions) {
      this.provider = provider;
      this.isExec = isExec;
      this.trimTestOptions = trimTestOptions;
    }

    private static void setPlatformLabel(PlatformDiffBuilder builder, Object value) {
      builder.platformLabel = (Label) value;
    }

    private static void setDiff(PlatformDiffBuilder builder, Object value) {
      builder.diff = (OptionsDiff) value;
    }

    @SuppressWarnings("unused") // Only read to advance past it.
    private static void skipActualBaselineDiff(PlatformDiffBuilder builder, Object value) {}

    @Override
    public BuildConfigurationKey call() throws SerializationException {
      BuildOptions baselineValue =
          provider.getBaseOptionsForPlatform(platformLabel, isExec, trimTestOptions);
      return BuildConfigurationKey.create(OptionsDiff.applyDiff(baselineValue, diff));
    }
  }
}
