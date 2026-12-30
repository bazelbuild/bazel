// Copyright 2019 The Bazel Authors. All rights reserved.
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

import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;

import build.bazel.remote.execution.v2.Digest;
import build.bazel.remote.execution.v2.RequestMetadata;
import com.google.common.base.Preconditions;
import com.google.common.base.Throwables;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.actions.ActionExecutionMetadata;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionOutputDirectoryHelper;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileStateType;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.remote.Retrier.CircuitBreakerException;
import com.google.devtools.build.lib.remote.Retrier.ResultClassifier.Result;
import com.google.devtools.build.lib.remote.common.CacheNotFoundException;
import com.google.devtools.build.lib.remote.common.CorruptDownloadException;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext;
import com.google.devtools.build.lib.remote.http.HttpCacheClient;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.remote.util.TracingMetadataUtils;
import com.google.devtools.build.lib.remote.util.Utils;
import com.google.devtools.build.lib.util.TempPathGenerator;
import com.google.devtools.build.lib.vfs.OutputPermissions;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import io.grpc.Status;
import java.io.IOException;
import java.net.SocketException;
import java.net.UnknownHostException;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import javax.annotation.Nullable;
import javax.net.ssl.SSLException;

/**
 * Stages output files that are stored remotely to the local filesystem.
 *
 * <p>This is used to ensure that the inputs to a local action are present, even when they are
 * provided by a remote action when building without the bytes, or by an external repository when
 * building with a remote repository cache enabled.
 */
public class RemoteActionInputFetcher extends AbstractActionInputPrefetcher {

  private final String buildRequestId;
  private final String commandId;
  private final CombinedCache combinedCache;
  private final Set<String> reportedCacheErrorKinds = ConcurrentHashMap.newKeySet();

  RemoteActionInputFetcher(
      Reporter reporter,
      String buildRequestId,
      String commandId,
      CombinedCache combinedCache,
      Path execRoot,
      TempPathGenerator tempPathGenerator,
      RemoteOutputChecker remoteOutputChecker,
      @Nullable ActionOutputDirectoryHelper outputDirectoryHelper,
      OutputPermissions outputPermissions) {
    super(
        reporter,
        execRoot,
        tempPathGenerator,
        remoteOutputChecker,
        outputDirectoryHelper,
        outputPermissions);
    this.buildRequestId = Preconditions.checkNotNull(buildRequestId);
    this.commandId = Preconditions.checkNotNull(commandId);
    this.combinedCache = Preconditions.checkNotNull(combinedCache);
  }

  @Override
  protected void prefetchVirtualActionInput(VirtualActionInput input) throws IOException {
    input.atomicallyWriteRelativeTo(execRoot);
  }

  @Override
  protected boolean canDownloadFile(Path path, FileArtifactValue metadata) throws IOException {
    // Only files and directories have remote-only content that can be downloaded.
    if (metadata.getType() != FileStateType.REGULAR_FILE
        && metadata.getType() != FileStateType.DIRECTORY) {
      return false;
    }
    // When action rewinding is enabled, an action that had remote metadata at some point during the
    // build may have been re-executed locally to regenerate lost inputs, but may then be rewound
    // again and thus have its (now local) outputs deleted. In this case, we need to download the
    // outputs again, even if they are now considered local.
    return metadata.isRemote() || (forceRefetch(path) && !path.exists(Symlinks.NOFOLLOW));
  }

  @Override
  protected ListenableFuture<Void> doDownloadFile(
      @Nullable ActionExecutionMetadata action,
      Reporter reporter,
      ActionInput input,
      Path tempPath,
      Path finalPath,
      FileArtifactValue metadata,
      Priority priority,
      Reason reason)
      throws IOException {
    RequestMetadata requestMetadata =
        TracingMetadataUtils.buildMetadata(
            buildRequestId,
            commandId,
            switch (reason) {
              case INPUTS -> "input";
              case OUTPUTS -> "output";
            },
            action);
    RemoteActionExecutionContext context = RemoteActionExecutionContext.create(requestMetadata);

    Digest digest = DigestUtil.buildDigest(metadata.getDigest(), metadata.getSize());

    // If the cache can't provide the blob, treat it as lost so that Bazel recreates it by rewinding
    // the action or the build. All other errors, in particular those from writing the file, would
    // only be hidden by that and are likely to affect the rewound action as well.
    return Futures.catchingAsync(
        combinedCache.downloadFile(
            context,
            input.getExecPathString(),
            input.getExecPath(),
            tempPath.forHostFileSystem(),
            finalPath,
            digest,
            new CombinedCache.DownloadProgressReporter(
                progress -> {
                  if (action != null) {
                    progress.postTo(reporter, action);
                  }
                },
                input.getExecPathString(),
                digest.getSizeBytes())),
        IOException.class,
        e ->
            immediateFailedFuture(
                switch (e) {
                  case CacheNotFoundException cacheNotFoundException -> cacheNotFoundException;
                  default -> {
                    if (!isCacheFailure(e)) {
                      yield e;
                    }
                    // Recovering from a lost input doesn't mention why it was lost.
                    if (reportedCacheErrorKinds.add(cacheErrorKind(e))) {
                      reporter.handle(
                          Event.warn(
                              "Remote Cache: "
                                  + Utils.grpcAwareErrorMessage(e, /* verboseFailures= */ false)
                                  + "\nFiles that can't be downloaded are recreated instead."));
                    }
                    yield new CacheNotFoundException(digest, input.getExecPath(), e);
                  }
                }),
        directExecutor());
  }

  /**
   * Returns whether a download failed because the cache couldn't be reached, even after retries, or
   * returned the wrong contents.
   */
  private static boolean isCacheFailure(IOException e) {
    for (Throwable cause = e; cause != null; cause = cause.getCause()) {
      if (cause instanceof CorruptDownloadException
          || cause instanceof CircuitBreakerException
          // The HTTP cache client doesn't retry these, so its classifier doesn't match them.
          || cause instanceof SocketException
          || cause instanceof UnknownHostException
          || cause instanceof SSLException) {
        return true;
      }
    }
    // The error doesn't tell which protocol the cache uses.
    return RemoteRetrier.EXPERIMENTAL_GRPC_RESULT_CLASSIFIER.test(e) == Result.TRANSIENT_FAILURE
        || HttpCacheClient.HTTP_RESULT_CLASSIFIER.test(e) == Result.TRANSIENT_FAILURE;
  }

  /**
   * Returns the gRPC status or the type of the error. Unlike the message, it's the same for all
   * files, as it contains no file names, digests or elapsed times.
   */
  private static String cacheErrorKind(IOException e) {
    Status.Code code = Status.fromThrowable(e).getCode();
    return code == Status.Code.UNKNOWN
        ? Throwables.getRootCause(e).getClass().getName()
        : code.name();
  }
}
