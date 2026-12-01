// Copyright 2015 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.worker;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.hash.HashCode;
import com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.util.CommandDescriptionForm;
import com.google.devtools.build.lib.util.CommandFailureUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.protobuf.ByteString;
import java.util.Map;
import java.util.NavigableSet;
import java.util.Objects;
import java.util.SortedMap;
import java.util.TreeSet;

/**
 * Data container that uniquely identifies a kind of worker process and is used as the key for the
 * {@link WorkerPoolImpl}.
 *
 * <p>We expect a small number of WorkerKeys per mnemonic. Unbounded creation of WorkerKeys will
 * break various things as well as render the workers less useful.
 */
public final class WorkerKey {
  /** Immutable, detached data; only the trusted tool-capture helper may assert provenance. */
  public static final class ToolBootstrapSnapshot {
    private static final int MAX_ENTRIES = 16384;
    private static final int MAX_PATH_LENGTH = 2048;

    public enum Kind { FILE, LINK, DIR_LINK, EMPTY }

    /** All fields are immutable and contain no absolute host path or action-scoped objects. */
    public record Tool(Kind kind, PathFragment source, PathFragment link, ByteString digest) {
      public Tool {
        Preconditions.checkNotNull(kind);
        if (kind == Kind.FILE) {
          Preconditions.checkArgument(source != null && link == null && digest != null
              && digest.size() == 32 && safePath(source));
        } else if (kind == Kind.LINK) {
          Preconditions.checkArgument(source != null && link != null && digest == null
              && safePath(source) && safeLink(link));
        } else if (kind == Kind.DIR_LINK) {
          Preconditions.checkArgument(source != null && link != null && digest != null
              && digest.size() == 32 && safePath(source) && safeLink(link));
        } else {
          Preconditions.checkArgument(source == null && link == null && digest != null
              && digest.size() == 32);
        }
      }
    }

    private static boolean safePath(PathFragment path) {
      return path != null && !path.isEmpty() && !path.isAbsolute()
          && !path.containsUplevelReferences()
          && path.getPathString().length() <= MAX_PATH_LENGTH;
    }

    private static boolean safeLink(PathFragment path) {
      return path != null && !path.isEmpty() && !path.isAbsolute()
          && path.getPathString().length() <= MAX_PATH_LENGTH
          && path.getPathString().indexOf('\\') < 0;
    }

    private record SourceIdentity(Kind kind, PathFragment source, PathFragment link) {}

    private final ImmutableMap<PathFragment, Tool> tools;
    private final ImmutableMap<PathFragment, SourceIdentity> sources;
    private final ImmutableMap<PathFragment, Integer> fileModes;

    /** Call only after validating complete declared-tool provenance and trusted local digests. */
    public ToolBootstrapSnapshot(Map<PathFragment, Tool> checkedTools) {
      this(checkedTools, Map.of());
    }

    /** File modes are captured with the bytes so a mode-only change invalidates a private clone. */
    public ToolBootstrapSnapshot(
        Map<PathFragment, Tool> checkedTools, Map<PathFragment, Integer> checkedFileModes) {
      Preconditions.checkArgument(!checkedTools.isEmpty() && checkedTools.size() <= MAX_ENTRIES);
      this.tools = ImmutableMap.copyOf(checkedTools);
      this.fileModes = ImmutableMap.copyOf(checkedFileModes);
      NavigableSet<String> paths = new TreeSet<>();
      NavigableSet<String> files = new TreeSet<>();
      NavigableSet<String> nonFiles = new TreeSet<>();
      this.tools.forEach((name, tool) -> {
        String path = name.getPathString();
        paths.add(path);
        (tool.kind() == Kind.FILE ? files : nonFiles).add(path);
      });
      Preconditions.checkArgument(
          this.fileModes.isEmpty()
              || (this.fileModes.size() == files.size()
                  && this.fileModes.keySet().stream()
                      .allMatch(name -> this.tools.get(name) != null
                          && this.tools.get(name).kind() == Kind.FILE
                          && (this.fileModes.get(name) & 0170000) == 0100000)));
      ImmutableMap.Builder<PathFragment, SourceIdentity> sourceBuilder = ImmutableMap.builder();
      this.tools.forEach((name, tool) -> {
        Preconditions.checkArgument(safePath(name));
        if (tool.kind() == Kind.LINK || tool.kind() == Kind.DIR_LINK) {
          PathFragment target = name.getParentDirectory().getRelative(tool.link());
          Preconditions.checkArgument(safePath(target));
          if (tool.kind() == Kind.LINK) {
            Preconditions.checkArgument(this.tools.containsKey(target)
                && this.tools.get(target).kind() == Kind.FILE);
          } else {
            Preconditions.checkArgument(!hasDescendant(paths, name));
            Preconditions.checkArgument(hasDescendant(files, target));
            Preconditions.checkArgument(!paths.contains(target.getPathString())
                && !hasDescendant(nonFiles, target));
          }
        }
        sourceBuilder.put(name, new SourceIdentity(tool.kind(), tool.source(), tool.link()));
      });
      this.sources = sourceBuilder.buildOrThrow();
    }

    private static boolean hasDescendant(NavigableSet<String> paths, PathFragment parent) {
      String prefix = parent.getPathString() + "/";
      String next = paths.ceiling(prefix);
      return next != null && next.startsWith(prefix);
    }

    public ImmutableMap<PathFragment, Tool> tools() {
      return tools;
    }

    public ImmutableMap<PathFragment, Integer> fileModes() {
      return fileModes;
    }

    public int sourceIdentityHashCode() {
      return sources.hashCode();
    }

    public boolean sameSourceLocations(ToolBootstrapSnapshot other) {
      return other != null && sources.equals(other.sources);
    }

    public boolean sameManifest(ToolBootstrapSnapshot other) {
      return other != null && tools.equals(other.tools) && fileModes.equals(other.fileModes);
    }
  }

  /** Build options. */
  private final ImmutableList<String> args;

  /** Environment variables. */
  private final ImmutableMap<String, String> env;

  /** Execution root of Bazel process. */
  private final Path execRoot;

  /** Mnemonic of the worker. */
  private final String mnemonic;

  /**
   * These are used during validation whether a worker is still usable. They are not used to
   * uniquely identify a kind of worker, thus it is not to be used by the .equals() / .hashCode()
   * methods.
   */
  private final HashCode workerFilesCombinedHash;

  /** Worker files with the corresponding digest. */
  private final SortedMap<PathFragment, byte[]> workerFilesWithDigests;

  /** If true, the workers run inside a sandbox. */
  private final boolean sandboxed;

  /** If true, the sandbox contents are tracked in memory to speed up cleanup. */
  private final boolean useInMemoryTracking;

  /** A WorkerProxy will be instantiated if true, instantiate a regular Worker if false. */
  private final boolean multiplex;

  /** If true, the workers for this key are able to cancel work requests. */
  private final boolean cancellable;

  /** Null for ordinary workers; clone-private workers must not be shared across targets. */
  private final Label clonePrivateTarget;

  /** Distinguishes configured cohorts of the same target without leaking inputs between them. */
  private final String clonePrivateCohort;

  /** Detached tool inventory; never retains an action-scoped metadata provider. */
  private final ToolBootstrapSnapshot clonePrivateTools;

  /**
   * Cached value for the hash of this key, because the value is expensive to calculate
   * (ImmutableMap and ImmutableList do not cache their hashcodes.
   */
  private final int hash;

  /** The format of the worker protocol sent to and read from the worker. */
  private final WorkerProtocolFormat protocolFormat;

  public WorkerKey(
      ImmutableList<String> args,
      ImmutableMap<String, String> env,
      Path execRoot,
      String mnemonic,
      HashCode workerFilesCombinedHash,
      SortedMap<PathFragment, byte[]> workerFilesWithDigests,
      boolean sandboxed,
      boolean useInMemoryTracking,
      boolean multiplex,
      boolean cancellable,
      WorkerProtocolFormat protocolFormat) {
    this(
        args,
        env,
        execRoot,
        mnemonic,
        workerFilesCombinedHash,
        workerFilesWithDigests,
        sandboxed,
        useInMemoryTracking,
        multiplex,
        cancellable,
        protocolFormat,
        /* clonePrivateTarget= */ null,
        /* clonePrivateCohort= */ null,
        /* clonePrivateTools= */ null);
  }

  private WorkerKey(
      ImmutableList<String> args,
      ImmutableMap<String, String> env,
      Path execRoot,
      String mnemonic,
      HashCode workerFilesCombinedHash,
      SortedMap<PathFragment, byte[]> workerFilesWithDigests,
      boolean sandboxed,
      boolean useInMemoryTracking,
      boolean multiplex,
      boolean cancellable,
      WorkerProtocolFormat protocolFormat,
      Label clonePrivateTarget,
      String clonePrivateCohort,
      ToolBootstrapSnapshot clonePrivateTools) {
    this.args = Preconditions.checkNotNull(args);
    this.env = Preconditions.checkNotNull(env);
    this.execRoot = Preconditions.checkNotNull(execRoot);
    Preconditions.checkNotNull(mnemonic);
    Preconditions.checkArgument(
        !mnemonic.equals(".")
            && !mnemonic.equals("..")
            && mnemonic.indexOf('/') == -1
            && mnemonic.indexOf('\\') == -1,
        "WorkerKey mnemonic must not contain path separators or traversal segments, was: \"%s\"",
        mnemonic);
    this.mnemonic = mnemonic;
    this.workerFilesCombinedHash = Preconditions.checkNotNull(workerFilesCombinedHash);
    this.workerFilesWithDigests = Preconditions.checkNotNull(workerFilesWithDigests);
    this.sandboxed = sandboxed;
    this.useInMemoryTracking = useInMemoryTracking;
    this.multiplex = multiplex;
    this.cancellable = cancellable;
    this.protocolFormat = protocolFormat;
    this.clonePrivateTarget = clonePrivateTarget;
    this.clonePrivateCohort = clonePrivateCohort;
    this.clonePrivateTools = clonePrivateTools;
    hash = calculateHashCode();
  }

  /** Reserves a singleplex sandboxed key for one configured cohort; it cannot launch yet. */
  WorkerKey forClonePrivateTarget(Label target, String cohort) {
    return forClonePrivateTarget(target, cohort, null);
  }

  /** Reserves a target-bound key with a detached, independently checked tool inventory. */
  WorkerKey forClonePrivateTarget(
      Label target, String cohort, ToolBootstrapSnapshot snapshot) {
    Preconditions.checkArgument(
        sandboxed && !multiplex, "Clone-private workers must be singleplex and sandboxed");
    Preconditions.checkArgument(
        protocolFormat == WorkerProtocolFormat.PROTO, "Clone-private workers require protobuf");
    Preconditions.checkArgument(cohort != null && !cohort.isEmpty(), "Missing clone-private cohort");
    Preconditions.checkState(clonePrivateTarget == null, "Clone-private worker key already bound");
    return new WorkerKey(
        args,
        env,
        execRoot,
        mnemonic,
        workerFilesCombinedHash,
        workerFilesWithDigests,
        sandboxed,
        useInMemoryTracking,
        multiplex,
        cancellable,
        protocolFormat,
        Preconditions.checkNotNull(target),
        cohort,
        snapshot);
  }

  boolean isClonePrivate() {
    return clonePrivateTarget != null;
  }

  Label getClonePrivateTarget() {
    return clonePrivateTarget;
  }

  String getClonePrivateCohort() {
    return clonePrivateCohort;
  }

  ToolBootstrapSnapshot getClonePrivateTools() {
    return clonePrivateTools;
  }

  public ImmutableList<String> getArgs() {
    return args;
  }

  public ImmutableMap<String, String> getEnv() {
    return env;
  }

  public Path getExecRoot() {
    return execRoot;
  }

  public String getMnemonic() {
    return mnemonic;
  }

  public HashCode getWorkerFilesCombinedHash() {
    return workerFilesCombinedHash;
  }

  public SortedMap<PathFragment, byte[]> getWorkerFilesWithDigests() {
    return workerFilesWithDigests;
  }

  /** Returns true if workers are sandboxed. */
  public boolean isSandboxed() {
    return sandboxed;
  }

  public boolean useInMemoryTracking() {
    return useInMemoryTracking;
  }

  public boolean isMultiplex() {
    return multiplex;
  }

  /** Returns the format of the worker protocol. */
  public WorkerProtocolFormat getProtocolFormat() {
    return protocolFormat;
  }

  /** Returns a user-friendly name for this worker type. */
  public static String makeWorkerTypeName(boolean proxied, boolean mustBeSandboxed) {
    if (proxied && !mustBeSandboxed) {
      return "multiplex-worker";
    } else {
      return "worker";
    }
  }

  /** Returns a user-friendly name for this worker type. */
  public String getWorkerTypeName() {
    // Current implementation does not support sandboxing with multiplex workers, so keys
    // will only be proxied if they are not forced to be sandboxed due to dynamic execution.
    return makeWorkerTypeName(multiplex, false);
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) {
      return true;
    }
    if (o == null || getClass() != o.getClass()) {
      return false;
    }

    WorkerKey workerKey = (WorkerKey) o;
    if (this.hash != workerKey.hash) {
      return false;
    }
    if (!args.equals(workerKey.args)) {
      return false;
    }
    if (multiplex != workerKey.multiplex) {
      return false;
    }
    if (cancellable != workerKey.cancellable) {
      return false;
    }
    if (sandboxed != workerKey.sandboxed) {
      return false;
    }
    if (useInMemoryTracking != workerKey.useInMemoryTracking) {
      return false;
    }
    if (!Objects.equals(clonePrivateTarget, workerKey.clonePrivateTarget)) {
      return false;
    }
    if (!Objects.equals(clonePrivateCohort, workerKey.clonePrivateCohort)) {
      return false;
    }
    if (clonePrivateTools == null ? workerKey.clonePrivateTools != null
        : !clonePrivateTools.sameSourceLocations(workerKey.clonePrivateTools)) {
      return false;
    }
    if (!env.equals(workerKey.env)) {
      return false;
    }
    if (!execRoot.equals(workerKey.execRoot)) {
      return false;
    }
    if (!this.protocolFormat.equals(workerKey.protocolFormat)) {
      return false;
    }
    return mnemonic.equals(workerKey.mnemonic);
  }

  /** Since all fields involved in the {@code hashCode} are final, we cache the result. */
  @Override
  public int hashCode() {
    return hash;
  }

  private int calculateHashCode() {
    // Use the string representation of the protocolFormat because the hash of the same enum value
    // can vary across instances.
    return Objects.hash(
        args,
        env,
        execRoot,
        mnemonic,
        multiplex,
        cancellable,
        sandboxed,
        useInMemoryTracking,
        clonePrivateTarget,
        clonePrivateCohort,
        clonePrivateTools == null ? 0 : clonePrivateTools.sourceIdentityHashCode(),
        protocolFormat.toString());
  }

  @Override
  public String toString() {
    // We print this command out in such a way that it can safely be
    // copied+pasted as a Bourne shell command.  This is extremely valuable for
    // debugging.
    return CommandFailureUtils.describeCommand(
        CommandDescriptionForm.COMPLETE,
        /* prettyPrintArgs= */ false,
        args,
        env,
        /* environmentVariablesToClear= */ null,
        execRoot.getPathString(),
        /* configurationChecksum= */ null,
        /* executionPlatformLabel= */ null,
        /* spawnRunner= */ getWorkerTypeName());
  }
}
