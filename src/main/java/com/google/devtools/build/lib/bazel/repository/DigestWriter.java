// Copyright 2025 The Bazel Authors. All rights reserved.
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
//
package com.google.devtools.build.lib.bazel.repository;

import static com.google.common.base.StandardSystemProperty.OS_NAME;
import static java.nio.charset.StandardCharsets.ISO_8859_1;

import com.google.common.base.Preconditions;
import com.google.common.base.Splitter;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.collect.Iterables;
import com.google.common.collect.Maps;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.packages.semantics.BuildLanguageOptions;
import com.google.devtools.build.lib.rules.repository.RepoRecordedInput;
import com.google.devtools.build.lib.skyframe.RepoEnvironmentFunction;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.skyframe.SkyFunction.Environment;
import com.google.devtools.build.skyframe.SkyFunctionException.Transience;
import java.io.IOException;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.Set;
import javax.annotation.Nullable;
import net.starlark.java.eval.Starlark;
import net.starlark.java.eval.StarlarkSemantics;

/** Handles writing and reading of repo marker files. */
public class DigestWriter {

  // The marker file version is inject in the rule key digest so the rule key is always different
  // when we decide to update the format.
  private static final int MARKER_FILE_VERSION = 8;

  /** Returned by {@link #areRepositoryAndMarkerFileConsistent} if there is no marker file. */
  static final String NOT_FETCHED_YET = "repo hasn't been fetched yet";

  private final BlazeDirectories directories;
  final String predeclaredInputHash;

  /**
   * A description of the inputs covered by {@link #predeclaredInputHash}. Names the environment
   * variables declared by the repo rule but doesn't contain their values, which can be secret.
   */
  final String predeclaredInputs;

  final Path markerPath;

  private DigestWriter(
      BlazeDirectories directories,
      RepositoryName repositoryName,
      String predeclaredInputHash,
      String predeclaredInputs) {
    this.directories = directories;
    this.predeclaredInputHash = predeclaredInputHash;
    this.predeclaredInputs = predeclaredInputs;
    this.markerPath = getMarkerPath(directories, repositoryName);
  }

  /** Returns null if and only if a Skyframe restart is needed. */
  @Nullable
  public static DigestWriter create(
      Environment env,
      BlazeDirectories directories,
      RepositoryName repositoryName,
      RepoDefinition repoDefinition,
      StarlarkSemantics starlarkSemantics)
      throws InterruptedException {
    String predeclaredInputHash =
        computePredeclaredInputHash(env, repoDefinition, starlarkSemantics);
    if (predeclaredInputHash == null) {
      return null;
    }
    return new DigestWriter(
        directories,
        repositoryName,
        predeclaredInputHash,
        describePredeclaredInputs(repoDefinition.repoRule().environ()));
  }

  void writeMarkerFile(List<RepoRecordedInput.WithValue> recordedInputValues)
      throws RepositoryFunctionException {
    StringBuilder builder = new StringBuilder();
    builder.append(predeclaredInputHash).append('\n');
    for (var recordedInputValue : recordedInputValues) {
      builder.append(recordedInputValue).append('\n');
    }
    String content = builder.toString();
    // The marker is written to a sibling that is renamed into place so that it is either complete
    // or absent: the parser accepts a prefix of it that ends after the hash or a complete line.
    Path markerTempPath =
        markerPath.getParentDirectory().getChild(markerPath.getBaseName() + ".tmp");
    try {
      FileSystemUtils.writeContent(markerTempPath, ISO_8859_1, content);
      markerTempPath.renameTo(markerPath);
    } catch (IOException e) {
      try {
        markerTempPath.delete();
      } catch (IOException ignored) {
        // The next write of the marker overwrites the sibling.
      }
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    }
  }

  Optional<String> areRepositoryAndMarkerFileConsistent(Environment env)
      throws InterruptedException, RepositoryFunctionException {
    return areRepositoryAndMarkerFileConsistent(env, markerPath);
  }

  /**
   * Checks if the state of the repo in the filesystem is consistent with its current definition.
   * Returns {@link Optional#empty()} if they are consistent; otherwise, returns a description of
   * why they are not, which names changed environment variables but doesn't contain their values.
   *
   * <p>This method treats a missing Skyframe dependency as if the repo is not up to date. The
   * caller is responsible for checking {@code env.valuesMissing()}.
   */
  Optional<String> areRepositoryAndMarkerFileConsistent(Environment env, Path markerPath)
      throws RepositoryFunctionException, InterruptedException {
    try {
      if (!markerPath.exists()) {
        return Optional.of(NOT_FETCHED_YET);
      }
      String content = FileSystemUtils.readContent(markerPath, ISO_8859_1);
      Optional<ImmutableList<RepoRecordedInput.WithValue>> recordedInputValues =
          readMarkerFile(content, Preconditions.checkNotNull(predeclaredInputHash));
      if (recordedInputValues.isEmpty()) {
        return Optional.of(describeUnusableMarkerFile(content));
      }
      // Check inputs in batches to prevent Skyframe cycles caused by outdated dependencies.
      for (ImmutableList<RepoRecordedInput.WithValue> batch :
          RepoRecordedInput.WithValue.splitIntoBatches(recordedInputValues.get())) {
        Optional<String> outdatedReason =
            RepoRecordedInput.isAnyValueOutdated(
                env, directories, batch, /* includeEnvValues= */ false);
        if (outdatedReason.isPresent()) {
          return outdatedReason;
        }
      }
      return Optional.empty();
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    }
  }

  /**
   * Returns a list of recorded inputs with their values parsed from the given marker file if the
   * predeclared input hash matches, or {@code Optional.empty()} if the hash doesn't match or any
   * error occurs during parsing.
   */
  public static Optional<ImmutableList<RepoRecordedInput.WithValue>> readMarkerFile(
      String content, String predeclaredInputHash) {
    Iterable<String> lines = Splitter.on('\n').split(content);

    var recordedInputValues = ImmutableList.<RepoRecordedInput.WithValue>builder();
    boolean firstLineVerified = false;
    for (String line : lines) {
      if (line.isEmpty()) {
        continue;
      }
      if (!firstLineVerified) {
        if (!line.equals(predeclaredInputHash)) {
          // Break early, need to reload anyway. This also detects marker file version changes
          // so that unknown formats are not parsed.
          return Optional.empty();
        }
        firstLineVerified = true;
      } else {
        var inputAndValue = RepoRecordedInput.WithValue.parse(line);
        if (inputAndValue.isEmpty()) {
          // On parse failure, just forget everything else and mark the whole input out of date.
          return Optional.empty();
        }
        recordedInputValues.add(inputAndValue.get());
      }
    }
    if (!firstLineVerified) {
      return Optional.empty();
    }
    return Optional.of(recordedInputValues.build());
  }

  /** Describes why {@link #readMarkerFile} returned nothing for the given content. */
  private String describeUnusableMarkerFile(String content) {
    String hash = Iterables.getFirst(Splitter.on('\n').omitEmptyStrings().split(content), "");
    if (hash.equals(predeclaredInputHash)) {
      return "malformed marker file entry encountered";
    }
    // The hash is the SHA-256 returned by Fingerprint.
    if (hash.matches("[0-9a-f]{64}")) {
      return "one of these changed: " + predeclaredInputs;
    }
    // CRLF line endings are not accepted on purpose: with core.autocrlf, Git converts not only the
    // marker file of a vendored repo but also its text files, which then differ from the fetched
    // ones.
    return "malformed marker file, for example empty or with CRLF line endings";
  }

  private static String describePredeclaredInputs(Set<String> environ) {
    String inputs =
        "Bazel version, flags, host OS and architecture, repo rule definition, repo mapping,"
            + " attributes";
    return environ.isEmpty()
        ? inputs
        : inputs + ", environment variables " + String.join(", ", environ);
  }

  // Keep describePredeclaredInputs in sync with the inputs of this hash.
  @Nullable
  static String computePredeclaredInputHash(
      Environment env, RepoDefinition repoDefinition, StarlarkSemantics starlarkSemantics)
      throws InterruptedException {
    var environ =
        RepoEnvironmentFunction.getEnvironmentView(env, repoDefinition.repoRule().environ());
    if (environ == null) {
      return null;
    }
    var environInputs = RepoRecordedInput.EnvVar.wrap(environ);
    var fp =
        new Fingerprint()
            .addInt(MARKER_FILE_VERSION)
            .addBytes(BuildLanguageOptions.stableFingerprint(starlarkSemantics))
            .addString(repoDefinition.repoRule().id().bzlFileLabel().toString())
            .addString(repoDefinition.repoRule().id().ruleName())
            .addBytes(repoDefinition.repoRule().transitiveBzlDigest())
            .addString(repoDefinition.name())
            .addStringMap(
                ImmutableSortedMap.copyOf(
                    Maps.transformValues(
                        repoDefinition.attrValues().attributes(),
                        v -> Starlark.repr(v, starlarkSemantics))))
            // This info is accessible via rctx.os.{name,arch} and can also influence the
            // result of a repo rule in subtle ways (e.g. behavior of host tools, line breaks,
            // etc).
            .addString(OS_NAME.value().toLowerCase(Locale.ROOT))
            .addString(System.getProperty("os.arch").toLowerCase(Locale.ROOT));
    fp.addInt(environInputs.size());
    environInputs.forEach(
        (key, value) -> fp.addString(key.toString()).addNullableString(value.orElse(null)));
    fp.addInt(repoDefinition.repoRule().recordedRepoMappingEntries().cellSet().size());
    repoDefinition
        .repoRule()
        .recordedRepoMappingEntries()
        .cellSet()
        .forEach(
            entry -> {
              fp.addString(entry.getRowKey().getName());
              fp.addString(entry.getColumnKey());
              fp.addString(entry.getValue().getName());
            });
    return fp.hexDigestAndReset();
  }

  private static Path getMarkerPath(BlazeDirectories directories, RepositoryName repo) {
    return RepositoryUtils.getExternalRepositoryDirectory(directories)
        .getChild(repo.getMarkerFileName());
  }

  static void clearMarkerFile(BlazeDirectories directories, RepositoryName repo)
      throws RepositoryFunctionException {
    try {
      getMarkerPath(directories, repo).delete();
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    }
  }
}
