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
package com.google.devtools.build.lib.remote;

import static com.google.devtools.build.lib.remote.util.Futures.getFromFuture;

import build.bazel.remote.execution.v2.Digest;
import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.AbstractAction;
import com.google.devtools.build.lib.actions.ActionAnalysisMetadata;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.EnvironmentalExecException;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.RunningActionEvent;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.analysis.actions.FileWriteActionContext;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext.CachePolicy;
import com.google.devtools.build.lib.remote.common.RemoteCacheClient.Blob;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.remote.util.TracingMetadataUtils;
import com.google.devtools.build.lib.remote.util.Utils;
import com.google.devtools.build.lib.server.FailureDetails.Execution.Code;
import com.google.devtools.build.lib.util.DeterministicWriter;
import java.io.IOException;
import java.io.InputStream;
import java.time.Duration;
import java.time.Instant;
import java.util.function.Predicate;
import javax.annotation.Nullable;

/**
 * A {@link FileWriteActionContext} that stores the contents of the file in the disk and/or remote
 * cache and records them as a remote output instead of writing them to disk.
 *
 * <p>The file is written to disk instead if the file write isn't remotable, if the action doesn't
 * run on a {@link RemoteActionFileSystem} or if the output has to be downloaded anyway according to
 * {@code --remote_download_outputs} or {@code --remote_download_regex}.
 *
 * <p>Contents are stored in each writable cache. Remote uploads are deduplicated by digest, unless
 * the action was rewound after eviction. If no cache is writable, a remote output is recorded only
 * when the remote cache already has the contents; otherwise the file is written locally.
 */
public final class RemoteFileWriteStrategy implements FileWriteActionContext {
  private final FileWriteActionContext localStrategy;
  private final CombinedCache combinedCache;
  private final RemoteOutputChecker remoteOutputChecker;
  private final DigestUtil digestUtil;
  private final String buildRequestId;
  private final String commandId;
  private final Clock clock;
  private final Duration remoteCacheTtl;
  private final CachePolicy writePolicy;
  private final boolean verboseFailures;
  private final Predicate<ActionAnalysisMetadata> wasRewound;

  // Insert the Lease before asking the CAS. After invalidation, a late response can only
  // update the Lease that was removed.
  private static final class Lease {
    @Nullable volatile Instant expiresAt;
  }

  // Uploads already deduplicate their own checks via CombinedCache.uploadBlobIfMissing.
  @Nullable private final Cache<Digest, Lease> leases;

  public RemoteFileWriteStrategy(
      FileWriteActionContext localStrategy,
      CombinedCache combinedCache,
      RemoteOutputChecker remoteOutputChecker,
      DigestUtil digestUtil,
      String buildRequestId,
      String commandId,
      Clock clock,
      Duration remoteCacheTtl,
      boolean remoteUploadEnabled,
      boolean verboseFailures,
      Predicate<ActionAnalysisMetadata> wasRewound) {
    this.localStrategy = localStrategy;
    this.combinedCache = combinedCache;
    this.remoteOutputChecker = remoteOutputChecker;
    this.digestUtil = digestUtil;
    this.buildRequestId = buildRequestId;
    this.commandId = commandId;
    this.clock = clock;
    this.remoteCacheTtl = remoteCacheTtl;
    this.writePolicy =
        CachePolicy.create(
            remoteUploadEnabled && combinedCache.hasRemoteCache(), combinedCache.hasDiskCache());
    this.leases =
        !writePolicy.allowAnyCache()
                && combinedCache.hasRemoteCache()
                && remoteCacheTtl.isPositive()
            ? Caffeine.newBuilder()
                .maximumSize(16_384)
                .ticker(clock::nanoTime)
                .expireAfterWrite(remoteCacheTtl)
                .build()
            : null;
    this.verboseFailures = verboseFailures;
    this.wasRewound = wasRewound;
  }

  @Override
  public ImmutableList<SpawnResult> writeOutputToFile(
      AbstractAction action,
      ActionExecutionContext actionExecutionContext,
      DeterministicWriter deterministicWriter,
      boolean makeExecutable,
      boolean isRemotable,
      Artifact output)
      throws InterruptedException, ExecException {
    // Non-remotable file writes are consumed by Bazel itself and thus have to exist locally.
    // Outputs that are requested for download would be materialized right after the action anyway.
    if (!isRemotable
        || !(actionExecutionContext.getActionFileSystem()
            instanceof RemoteActionFileSystem remoteActionFileSystem)
        || remoteOutputChecker.shouldDownloadOutput(
            output.getExecPath(), /* treeRootExecPath= */ null)) {
      return localStrategy.writeOutputToFile(
          action, actionExecutionContext, deterministicWriter, makeExecutable, isRemotable, output);
    }

    actionExecutionContext.getEventHandler().post(new RunningActionEvent(action, "remote"));
    try (var _ = Profiler.instance().profile("RemoteFileWriteStrategy.writeOutputToFile")) {
      Digest digest;
      try {
        digest = digestUtil.compute(deterministicWriter);
      } catch (IOException e) {
        throw new EnvironmentalExecException(e, Code.FILE_WRITE_IO_EXCEPTION);
      }

      Instant expiresAt;
      try {
        expiresAt =
            storeInCaches(action, digest, deterministicWriter, output, wasRewound.test(action));
        if (expiresAt == null) {
          // No cache has the contents and Bazel isn't allowed to store them in any, so the file
          // has to exist locally for consumers to be able to use it.
          return localStrategy.writeOutputToFile(
              action,
              actionExecutionContext,
              deterministicWriter,
              makeExecutable,
              isRemotable,
              output);
        }
      } catch (IOException e) {
        // Cache failures shouldn't fail the build, so write the file to disk instead.
        actionExecutionContext
            .getEventHandler()
            .handle(Event.warn("Remote Cache: " + Utils.grpcAwareErrorMessage(e, verboseFailures)));
        return localStrategy.writeOutputToFile(
            action,
            actionExecutionContext,
            deterministicWriter,
            makeExecutable,
            isRemotable,
            output);
      }

      // TODO: Bazel currently marks all output files as executable after local execution and
      // stages all files as executable for remote execution, so the executable bit isn't tracked
      // in the metadata yet.
      try {
        remoteActionFileSystem.injectRemoteFile(
            actionExecutionContext.getInputPath(output).asFragment(),
            DigestUtil.toBinaryDigest(digest),
            digest.getSizeBytes(),
            expiresAt,
            /* inMemoryOutput= */ false);
      } catch (IOException e) {
        throw new EnvironmentalExecException(e, Code.FILE_WRITE_IO_EXCEPTION);
      }
    }
    return ImmutableList.of();
  }

  /**
   * Stores the contents in every cache that Bazel is allowed to write to.
   *
   * @return the expiration time in the cache, or null if no cache has the contents
   */
  @Nullable
  private Instant storeInCaches(
      AbstractAction action,
      Digest digest,
      DeterministicWriter deterministicWriter,
      Artifact output,
      boolean rewound)
      throws IOException, InterruptedException {
    if (writePolicy.allowAnyCache()) {
      getFromFuture(
          combinedCache.uploadBlobIfMissing(
              contextFor(action, writePolicy),
              digest,
              new DeterministicWriterBlob(deterministicWriter, output),
              /* force= */ rewound));
      return clock.now().plus(remoteCacheTtl);
    }
    if (leases == null) {
      return combinedCache.hasRemoteCache() ? probeRemote(action, digest) : null;
    }

    if (rewound) {
      leases.invalidate(digest);
    }
    var lease = leases.get(digest, unused -> new Lease());
    Instant expiry = lease.expiresAt;
    if (!rewound && expiry != null && clock.now().isBefore(expiry)) {
      return expiry;
    }

    expiry = probeRemote(action, digest);
    if (expiry != null) {
      lease.expiresAt = expiry;
    } else {
      leases.invalidate(digest);
    }
    return expiry;
  }

  @Nullable
  private Instant probeRemote(AbstractAction action, Digest digest)
      throws IOException, InterruptedException {
    var context = contextFor(action, CachePolicy.REMOTE_CACHE_ONLY);
    // Reusing this observation doesn't extend the lease. Measure from before the RPC.
    Instant now = clock.now();
    var missing =
        getFromFuture(combinedCache.findMissingDigests(context, ImmutableList.of(digest)));
    return missing.isEmpty() ? now.plus(remoteCacheTtl) : null;
  }

  private RemoteActionExecutionContext contextFor(AbstractAction action, CachePolicy policy) {
    var metadata =
        TracingMetadataUtils.buildMetadata(
            buildRequestId, commandId, action.getPrimaryOutput().getExecPathString(), action);
    return RemoteActionExecutionContext.create(metadata).withWriteCachePolicy(policy);
  }

  /** Streams the contents of a {@link DeterministicWriter} through a bounded pipe. */
  private record DeterministicWriterBlob(DeterministicWriter writer, Artifact output)
      implements Blob {
    @Override
    public InputStream get() {
      return writer.getInputStream(Chunker.getDefaultChunkSize());
    }

    @Override
    public String description() {
      return output.getExecPathString();
    }
  }
}
