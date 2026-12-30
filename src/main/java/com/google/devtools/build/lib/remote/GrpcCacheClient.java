// Copyright 2016 The Bazel Authors. All rights reserved.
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

import static com.google.common.base.Strings.isNullOrEmpty;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static com.google.devtools.build.lib.remote.util.DigestUtil.isOldStyleDigestFunction;

import build.bazel.remote.execution.v2.ActionCacheGrpc;
import build.bazel.remote.execution.v2.ActionCacheGrpc.ActionCacheFutureStub;
import build.bazel.remote.execution.v2.ActionResult;
import build.bazel.remote.execution.v2.ChunkingFunction;
import build.bazel.remote.execution.v2.ContentAddressableStorageGrpc;
import build.bazel.remote.execution.v2.ContentAddressableStorageGrpc.ContentAddressableStorageFutureStub;
import build.bazel.remote.execution.v2.Digest;
import build.bazel.remote.execution.v2.DigestFunction;
import build.bazel.remote.execution.v2.FindMissingBlobsRequest;
import build.bazel.remote.execution.v2.FindMissingBlobsResponse;
import build.bazel.remote.execution.v2.GetActionResultRequest;
import build.bazel.remote.execution.v2.RequestMetadata;
import build.bazel.remote.execution.v2.ServerCapabilities;
import build.bazel.remote.execution.v2.SpliceBlobRequest;
import build.bazel.remote.execution.v2.SplitBlobRequest;
import build.bazel.remote.execution.v2.SplitBlobResponse;
import build.bazel.remote.execution.v2.UpdateActionResultRequest;
import com.google.bytestream.ByteStreamGrpc;
import com.google.bytestream.ByteStreamGrpc.ByteStreamStub;
import com.google.bytestream.ByteStreamProto.ReadRequest;
import com.google.bytestream.ByteStreamProto.ReadResponse;
import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Ascii;
import com.google.common.base.Preconditions;
import com.google.common.base.Suppliers;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.flogger.GoogleLogger;
import com.google.common.io.CountingOutputStream;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.MoreExecutors;
import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.authandtls.CallCredentialsProvider;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import com.google.devtools.build.lib.remote.RemoteRetrier.ProgressiveBackoff;
import com.google.devtools.build.lib.remote.common.ActionKey;
import com.google.devtools.build.lib.remote.common.BlobNotSplittableException;
import com.google.devtools.build.lib.remote.common.CacheNotFoundException;
import com.google.devtools.build.lib.remote.common.MissingDigestsFinder;
import com.google.devtools.build.lib.remote.common.OutputDigestMismatchException;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext;
import com.google.devtools.build.lib.remote.common.RemoteCacheClient;
import com.google.devtools.build.lib.remote.grpc.SharedConnectionFactory.SharedConnection;
import com.google.devtools.build.lib.remote.options.RemoteOptions;
import com.google.devtools.build.lib.remote.util.DigestOutputStream;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.remote.util.TracingMetadataUtils;
import com.google.devtools.build.lib.remote.util.Utils;
import com.google.devtools.build.lib.remote.zstd.ZstdDecompressingOutputStream;
import com.google.protobuf.ByteString;
import io.grpc.Channel;
import io.grpc.Status;
import io.grpc.Status.Code;
import io.grpc.StatusRuntimeException;
import io.grpc.stub.ClientCallStreamObserver;
import io.grpc.stub.ClientResponseObserver;
import java.io.IOException;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Supplier;
import javax.annotation.Nullable;

/** A RemoteActionCache implementation that uses gRPC calls to a remote cache server. */
@ThreadSafe
public class GrpcCacheClient extends RemoteCacheClient implements MissingDigestsFinder {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private static final class SizeLimitingOutputStream extends OutputStream {
    private final CountingOutputStream out;
    private final Digest digest;

    private SizeLimitingOutputStream(CountingOutputStream out, Digest digest) {
      this.out = out;
      this.digest = digest;
    }

    @Override
    public void write(int b) throws IOException {
      checkSize(1);
      out.write(b);
    }

    @Override
    public void write(byte[] b, int off, int len) throws IOException {
      checkSize(len);
      out.write(b, off, len);
    }

    @Override
    public void flush() throws IOException {
      out.flush();
    }

    private void checkSize(int bytesToWrite) throws IOException {
      if (bytesToWrite > digest.getSizeBytes() - out.getCount()) {
        throw new IOException(
            String.format(
                "Received more bytes than expected for digest '%s/%d'. "
                    + "Server may have ignored read_offset.",
                digest.getHash(), digest.getSizeBytes()));
      }
    }
  }

  private final CallCredentialsProvider callCredentialsProvider;
  private final ReferenceCountedChannel channel;
  private final RemoteOptions options;
  private final DigestUtil digestUtil;
  private final RemoteRetrier retrier;
  private final ByteStreamUploader uploader;
  private final int maxMissingBlobsDigestsPerMessage;

  private final AtomicBoolean closed = new AtomicBoolean();

  @Override
  public boolean shouldVerifyDownloads() {
    return options.getRemoteVerifyDownloads();
  }

  @VisibleForTesting
  public GrpcCacheClient(
      ReferenceCountedChannel channel,
      CallCredentialsProvider callCredentialsProvider,
      RemoteOptions options,
      RemoteRetrier retrier,
      DigestUtil digestUtil) {
    this(
        channel,
        callCredentialsProvider,
        options,
        retrier,
        digestUtil,
        new ByteStreamUploader(
            options.getRemoteInstanceName(),
            channel,
            callCredentialsProvider,
            retrier,
            digestUtil.getDigestFunction()));
  }

  @VisibleForTesting
  public GrpcCacheClient(
      ReferenceCountedChannel channel,
      CallCredentialsProvider callCredentialsProvider,
      RemoteOptions options,
      RemoteRetrier retrier,
      DigestUtil digestUtil,
      ByteStreamUploader uploader) {
    this.callCredentialsProvider = callCredentialsProvider;
    this.channel = channel;
    this.options = options;
    this.digestUtil = digestUtil;
    this.retrier = retrier;
    this.uploader = uploader;
    maxMissingBlobsDigestsPerMessage = computeMaxMissingBlobsDigestsPerMessage();
    Preconditions.checkState(
        maxMissingBlobsDigestsPerMessage > 0, "Error: gRPC message size too small.");
  }

  private int computeMaxMissingBlobsDigestsPerMessage() {
    final int overhead =
        FindMissingBlobsRequest.newBuilder()
            .setInstanceName(options.getRemoteInstanceName())
            .setDigestFunction(digestUtil.getDigestFunction())
            .build()
            .getSerializedSize();
    final int tagSize =
        FindMissingBlobsRequest.newBuilder()
                .addBlobDigests(Digest.getDefaultInstance())
                .build()
                .getSerializedSize()
            - FindMissingBlobsRequest.getDefaultInstance().getSerializedSize();
    // We assume all non-empty digests have the same size. This is true for fixed-length hashes.
    final int digestSize = digestUtil.compute(new byte[] {1}).getSerializedSize() + tagSize;
    return (options.getMaxOutboundMessageSize() - overhead) / digestSize;
  }

  private ContentAddressableStorageFutureStub casFutureStub(
      RemoteActionExecutionContext context, Channel channel) {
    return ContentAddressableStorageGrpc.newFutureStub(channel)
        .withInterceptors(
            TracingMetadataUtils.attachMetadataInterceptor(context.getRequestMetadata()),
            new NetworkTimeInterceptor(context::getNetworkTime))
        .withCallCredentials(callCredentialsProvider.getCallCredentials());
  }

  private ByteStreamStub bsAsyncStub(RemoteActionExecutionContext context, Channel channel) {
    return ByteStreamGrpc.newStub(channel)
        .withInterceptors(
            TracingMetadataUtils.attachMetadataInterceptor(context.getRequestMetadata()),
            new NetworkTimeInterceptor(context::getNetworkTime))
        .withCallCredentials(callCredentialsProvider.getCallCredentials());
  }

  private ActionCacheFutureStub acFutureStub(
      RemoteActionExecutionContext context, Channel channel) {
    return ActionCacheGrpc.newFutureStub(channel)
        .withInterceptors(
            TracingMetadataUtils.attachMetadataInterceptor(context.getRequestMetadata()),
            new NetworkTimeInterceptor(context::getNetworkTime))
        .withCallCredentials(callCredentialsProvider.getCallCredentials());
  }

  /**
   * Registers a blob as the concatenation of previously uploaded chunks via the SpliceBlob RPC. All
   * chunks must already be present in the CAS.
   *
   * @return a future that completes when the splice is acknowledged, or null if chunking is not
   *     enabled
   */
  @Override
  @Nullable
  public ListenableFuture<Void> spliceBlob(
      RemoteActionExecutionContext context,
      Digest blobDigest,
      List<Digest> chunkDigests,
      ChunkingFunction.Value chunkingFunction) {
    if (!options.getExperimentalRemoteCacheChunking()) {
      return null;
    }
    SpliceBlobRequest request =
        SpliceBlobRequest.newBuilder()
            .setInstanceName(options.getRemoteInstanceName())
            .setBlobDigest(blobDigest)
            .addAllChunkDigests(chunkDigests)
            .setDigestFunction(digestUtil.getDigestFunction())
            .setChunkingFunction(chunkingFunction)
            .build();
    return Futures.catchingAsync(
        Futures.transform(
            Utils.refreshIfUnauthenticatedAsync(
                () ->
                    retrier.executeAsync(
                        () ->
                            channel.withChannelFuture(
                                ch -> casFutureStub(context, ch).spliceBlob(request))),
                callCredentialsProvider),
            unused -> null,
            directExecutor()),
        StatusRuntimeException.class,
        (e) -> Futures.immediateFailedFuture(new IOException(e)),
        directExecutor());
  }

  /**
   * Queries the server for chunk information about a blob using the SplitBlob RPC.
   *
   * <p>The returned future fails with a {@link BlobNotSplittableException} if the server does not
   * implement the RPC or has no chunks for this blob.
   *
   * @return a future with the split blob response, or null if chunking is not enabled
   */
  @Nullable
  public ListenableFuture<SplitBlobResponse> splitBlob(
      RemoteActionExecutionContext context,
      Digest digest,
      ChunkingFunction.Value chunkingFunction) {
    if (!options.getExperimentalRemoteCacheChunking()) {
      return null;
    }
    SplitBlobRequest request =
        SplitBlobRequest.newBuilder()
            .setInstanceName(options.getRemoteInstanceName())
            .setBlobDigest(digest)
            .setDigestFunction(digestUtil.getDigestFunction())
            .setChunkingFunction(chunkingFunction)
            .build();
    return Futures.catchingAsync(
        Utils.refreshIfUnauthenticatedAsync(
            () ->
                retrier.executeAsync(
                    () ->
                        channel.withChannelFuture(
                            ch -> casFutureStub(context, ch).splitBlob(request))),
            callCredentialsProvider),
        StatusRuntimeException.class,
        (e) ->
            switch (e.getStatus().getCode()) {
              // NOT_FOUND: the server knows how to split blobs, but has no chunks for this one.
              // UNIMPLEMENTED: the server advertised the parameters of a chunking function in its
              // capabilities, but does not actually implement SplitBlob.
              case NOT_FOUND, UNIMPLEMENTED ->
                  Futures.immediateFailedFuture(new BlobNotSplittableException(digest));
              default -> Futures.immediateFailedFuture(new IOException(e));
            },
        directExecutor());
  }

  @Override
  public void close() {
    if (closed.getAndSet(true)) {
      return;
    }
    channel.release();
  }

  /** Returns true if 'options.getRemoteCache()' uses 'grpc' or an empty scheme */
  public static boolean isRemoteCacheOptions(RemoteOptions options) {
    if (isNullOrEmpty(options.getRemoteCache())) {
      return false;
    }
    // TODO(ishikhman): add proper URI validation/parsing for remote options
    return !(Ascii.toLowerCase(options.getRemoteCache()).startsWith("http://")
        || Ascii.toLowerCase(options.getRemoteCache()).startsWith("https://"));
  }

  @Override
  public ListenableFuture<ImmutableSet<Digest>> findMissingDigests(
      RemoteActionExecutionContext context, Iterable<Digest> digests) {
    if (Iterables.isEmpty(digests)) {
      return Futures.immediateFuture(ImmutableSet.of());
    }
    // Need to potentially split the digests into multiple requests.
    FindMissingBlobsRequest.Builder requestBuilder =
        FindMissingBlobsRequest.newBuilder()
            .setInstanceName(options.getRemoteInstanceName())
            .setDigestFunction(digestUtil.getDigestFunction());
    List<ListenableFuture<FindMissingBlobsResponse>> getMissingDigestCalls = new ArrayList<>();
    for (Digest digest : digests) {
      requestBuilder.addBlobDigests(digest);
      if (requestBuilder.getBlobDigestsCount() == maxMissingBlobsDigestsPerMessage) {
        getMissingDigestCalls.add(getMissingDigests(context, requestBuilder.build()));
        requestBuilder.clearBlobDigests();
      }
    }

    if (requestBuilder.getBlobDigestsCount() > 0) {
      getMissingDigestCalls.add(getMissingDigests(context, requestBuilder.build()));
    }

    ListenableFuture<ImmutableSet<Digest>> success =
        Futures.whenAllSucceed(getMissingDigestCalls)
            .call(
                () -> {
                  ImmutableSet.Builder<Digest> result = ImmutableSet.builder();
                  for (ListenableFuture<FindMissingBlobsResponse> callFuture :
                      getMissingDigestCalls) {
                    result.addAll(callFuture.get().getMissingBlobDigestsList());
                  }
                  return result.build();
                },
                MoreExecutors.directExecutor());

    RequestMetadata requestMetadata = context.getRequestMetadata();
    return Futures.catchingAsync(
        success,
        RuntimeException.class,
        (e) ->
            Futures.immediateFailedFuture(
                new IOException(
                    String.format(
                        "findMissingBlobs(%d) for %s: %s",
                        requestBuilder.getBlobDigestsCount(),
                        requestMetadata.getActionId(),
                        e.getMessage()),
                    e)),
        MoreExecutors.directExecutor());
  }

  private ListenableFuture<FindMissingBlobsResponse> getMissingDigests(
      RemoteActionExecutionContext context, FindMissingBlobsRequest request) {
    return Utils.refreshIfUnauthenticatedAsync(
        () ->
            retrier.executeAsync(
                () ->
                    channel.withChannelFuture(
                        channel -> casFutureStub(context, channel).findMissingBlobs(request))),
        callCredentialsProvider);
  }

  private ListenableFuture<ActionResult> handleStatus(ListenableFuture<ActionResult> download) {
    return Futures.catchingAsync(
        download,
        StatusRuntimeException.class,
        (sre) ->
            sre.getStatus().getCode() == Code.NOT_FOUND
                // Return null to indicate that it was a cache miss.
                ? Futures.immediateFuture(null)
                : Futures.immediateFailedFuture(new IOException(sre)),
        MoreExecutors.directExecutor());
  }

  @Override
  public ServerCapabilities getServerCapabilities() throws IOException {
    return channel.getServerCapabilities();
  }

  @Override
  public ListenableFuture<ServerCapabilities> serverCapabilities() {
    return channel.serverCapabilities();
  }

  @Override
  public ListenableFuture<String> getAuthority() {
    return channel.withChannelFuture(ch -> Futures.immediateFuture(ch.authority()));
  }

  @Override
  public ListenableFuture<ActionResult> downloadActionResult(
      RemoteActionExecutionContext context,
      ActionKey actionKey,
      boolean inlineOutErr,
      Set<String> inlineOutputFiles) {
    GetActionResultRequest request =
        GetActionResultRequest.newBuilder()
            .setInstanceName(options.getRemoteInstanceName())
            .setDigestFunction(digestUtil.getDigestFunction())
            .setActionDigest(actionKey.digest())
            .setInlineStderr(inlineOutErr)
            .setInlineStdout(inlineOutErr)
            .addAllInlineOutputFiles(inlineOutputFiles)
            .build();
    return Utils.refreshIfUnauthenticatedAsync(
        () ->
            retrier.executeAsync(
                () ->
                    handleStatus(
                        channel.withChannelFuture(
                            channel -> acFutureStub(context, channel).getActionResult(request)))),
        callCredentialsProvider);
  }

  @Override
  public ListenableFuture<Void> uploadActionResult(
      RemoteActionExecutionContext context, ActionKey actionKey, ActionResult actionResult) {
    ListenableFuture<ActionResult> upload =
        Utils.refreshIfUnauthenticatedAsync(
            () ->
                retrier.executeAsync(
                    () ->
                        Futures.catchingAsync(
                            channel.withChannelFuture(
                                channel ->
                                    acFutureStub(context, channel)
                                        .updateActionResult(
                                            UpdateActionResultRequest.newBuilder()
                                                .setInstanceName(options.getRemoteInstanceName())
                                                .setDigestFunction(digestUtil.getDigestFunction())
                                                .setActionDigest(actionKey.digest())
                                                .setActionResult(actionResult)
                                                .build())),
                            StatusRuntimeException.class,
                            (sre) -> Futures.immediateFailedFuture(new IOException(sre)),
                            MoreExecutors.directExecutor())),
            callCredentialsProvider);

    return Futures.transform(upload, ac -> null, MoreExecutors.directExecutor());
  }

  @Override
  public ListenableFuture<Void> downloadBlob(
      RemoteActionExecutionContext context, Digest digest, OutputStream out) {
    if (digest.getSizeBytes() == 0) {
      return Futures.immediateVoidFuture();
    }

    @Nullable Supplier<Digest> digestSupplier = null;
    if (options.getRemoteVerifyDownloads()) {
      DigestOutputStream digestOut = digestUtil.newDigestOutputStream(out);
      // The digest can only be computed once, but may be needed again when the call ends.
      digestSupplier = Suppliers.memoize(digestOut::digest);
      out = digestOut;
    }

    return downloadBlob(context, digest, new CountingOutputStream(out), digestSupplier);
  }

  private ListenableFuture<Void> downloadBlob(
      RemoteActionExecutionContext context,
      Digest digest,
      CountingOutputStream out,
      @Nullable Supplier<Digest> digestSupplier) {
    ProgressiveBackoff progressiveBackoff = new ProgressiveBackoff(retrier::newBackoff);
    ListenableFuture<Long> downloadFuture =
        Utils.refreshIfUnauthenticatedAsync(
            () ->
                retrier.executeAsync(
                    () -> attemptDownload(context, progressiveBackoff, digest, out, digestSupplier),
                    progressiveBackoff),
            callCredentialsProvider);

    return Futures.catchingAsync(
        Futures.transform(downloadFuture, bytesWritten -> null, MoreExecutors.directExecutor()),
        StatusRuntimeException.class,
        (e) -> Futures.immediateFailedFuture(new IOException(e)),
        MoreExecutors.directExecutor());
  }

  /**
   * Downloads the blob with a single call.
   *
   * <p>The returned future completes as soon as the blob is known to be correct, which can be
   * before the call has ended. The call occupies its connection until it ends or a new call needs
   * its permit.
   */
  private ListenableFuture<Long> attemptDownload(
      RemoteActionExecutionContext context,
      ProgressiveBackoff progressiveBackoff,
      Digest digest,
      CountingOutputStream out,
      @Nullable Supplier<Digest> digestSupplier) {
    SettableFuture<Long> download = SettableFuture.create();
    ListenableFuture<Long> call =
        channel.withConnectionFuture(
            (channel, connection) ->
                requestRead(
                    context,
                    progressiveBackoff,
                    digest,
                    out,
                    digestSupplier,
                    download,
                    channel,
                    connection));
    // Has no effect if the download has completed before the call.
    call.addListener(() -> download.setFuture(call), directExecutor());
    download.addListener(
        () -> {
          if (download.isCancelled()) {
            call.cancel(/* mayInterruptIfRunning= */ true);
          }
        },
        directExecutor());
    return download;
  }

  public static String getResourceName(
      String instanceName, Digest digest, boolean compressed, DigestFunction.Value digestFunction) {
    String resourceName = "";
    if (!instanceName.isEmpty()) {
      resourceName += instanceName + "/";
    }
    resourceName += compressed ? "compressed-blobs/zstd/" : "blobs/";
    if (!isOldStyleDigestFunction(digestFunction)) {
      resourceName += Ascii.toLowerCase(digestFunction.getValueDescriptor().getName()) + "/";
    }
    return resourceName + DigestUtil.toString(digest);
  }

  /**
   * Starts the call that reads the blob.
   *
   * @param download completed once the blob has arrived in full and its digest has been verified
   * @return a future that completes when the call has ended
   */
  private ListenableFuture<Long> requestRead(
      RemoteActionExecutionContext context,
      ProgressiveBackoff progressiveBackoff,
      Digest digest,
      CountingOutputStream rawOut,
      @Nullable Supplier<Digest> digestSupplier,
      SettableFuture<Long> download,
      Channel channel,
      SharedConnection connection) {
    boolean compressed = shouldCompress(digest);
    String resourceName =
        getResourceName(
            options.getRemoteInstanceName(), digest, compressed, digestUtil.getDigestFunction());
    SettableFuture<Long> future = SettableFuture.create();
    // Prevent misbehaving servers from sending more bytes than expected.
    SizeLimitingOutputStream sizeLimitedOut = new SizeLimitingOutputStream(rawOut, digest);
    OutputStream out;
    try {
      out = compressed ? new ZstdDecompressingOutputStream(sizeLimitedOut) : sizeLimitedOut;
    } catch (IOException e) {
      return Futures.immediateFailedFuture(e);
    }
    bsAsyncStub(context, channel)
        .read(
            ReadRequest.newBuilder()
                .setResourceName(resourceName)
                .setReadOffset(rawOut.getCount())
                .build(),
            new ClientResponseObserver<ReadRequest, ReadResponse>() {
              private volatile ClientCallStreamObserver<ReadRequest> requestStream;
              // Once this is set, the output stream belongs to the caller again and must not be
              // used.
              private boolean downloaded;

              @Override
              public void beforeStart(ClientCallStreamObserver<ReadRequest> requestStream) {
                this.requestStream = requestStream;
                future.addListener(
                    () -> {
                      if (future.isCancelled()) {
                        requestStream.cancel("canceled by user", null);
                      }
                    },
                    MoreExecutors.directExecutor());
              }

              @Override
              public void onNext(ReadResponse readResponse) {
                ByteString data = readResponse.getData();
                if (downloaded) {
                  if (!data.isEmpty()) {
                    requestStream.cancel("server sent more data than the blob has", null);
                  }
                  return;
                }
                boolean complete;
                try {
                  // If the digest has been computed but didn't match, the output stream doesn't
                  // even accept an empty write.
                  if (!data.isEmpty()) {
                    data.writeTo(out);
                  }
                  complete = isCompleteAndVerified();
                  if (complete) {
                    out.flush();
                  }
                } catch (IOException e) {
                  // The output stream either refused to accept more bytes than expected for the
                  // digest or was closed due to cancellation (e.g. dynamic execution choosing the
                  // local branch).
                  if (requestStream != null) {
                    requestStream.cancel(e.getMessage(), e);
                  }
                  future.setException(e);
                  return;
                }
                // reset the stall backoff because we've made progress or been kept alive
                progressiveBackoff.reset();
                if (complete) {
                  releaseOut();
                  downloaded = true;
                  download.set(rawOut.getCount());
                  // Nobody waits for the end of the call anymore. It usually follows directly, so
                  // only cancel the call if another one can't start otherwise. This
                  // may run a waiting call on this thread, so the download has to complete first.
                  connection.offerPermit(
                      () ->
                          requestStream.cancel(
                              "blob was fully received and another call needs the connection",
                              null));
                }
              }

              /**
               * Whether the blob is known to be correct before the call has ended. Without digest
               * verification, only the end of the call shows that no more data follows.
               */
              private boolean isCompleteAndVerified() {
                return digestSupplier != null
                    && rawOut.getCount() == digest.getSizeBytes()
                    && (!(out instanceof ZstdDecompressingOutputStream zstdOut)
                        || zstdOut.isAtFrameEnd())
                    && digest.equals(digestSupplier.get());
              }

              @Override
              public void onError(Throwable t) {
                if (downloaded) {
                  logger.atInfo().log(
                      "ignoring error because %s was fully received: %s", resourceName, t);
                  future.set(digest.getSizeBytes());
                  return;
                }
                if (rawOut.getCount() == digest.getSizeBytes()) {
                  // If the file was fully downloaded, it doesn't matter if there was an
                  // error at
                  // the end of the stream.
                  logger.atInfo().withCause(t).log(
                      "ignoring error because file was fully received");
                  onCompleted();
                  return;
                }
                releaseOut();
                Status status = Status.fromThrowable(t);
                if (status.getCode() == Status.Code.NOT_FOUND) {
                  future.setException(new CacheNotFoundException(digest));
                } else {
                  future.setException(t);
                }
              }

              @Override
              public void onCompleted() {
                if (downloaded) {
                  future.set(digest.getSizeBytes());
                  return;
                }
                try {
                  try {
                    out.flush();
                  } finally {
                    releaseOut();
                  }
                  if (digestSupplier != null) {
                    Utils.verifyBlobContents(digest, digestSupplier.get());
                  } else if (rawOut.getCount() != digest.getSizeBytes()) {
                    // Verifying the digest would also catch an incomplete download; with
                    // verification disabled, at least verify the size.
                    throw new OutputDigestMismatchException(digest, rawOut.getCount());
                  }
                } catch (IOException e) {
                  future.setException(e);
                } catch (RuntimeException e) {
                  logger.atWarning().withCause(e).log("Unexpected exception");
                  future.setException(e);
                }
                future.set(rawOut.getCount());
              }

              private void releaseOut() {
                if (out instanceof ZstdDecompressingOutputStream) {
                  try {
                    ((ZstdDecompressingOutputStream) out).closeShallow();
                  } catch (IOException e) {
                    logger.atWarning().withCause(e).log("failed to cleanly close output stream");
                  }
                }
              }
            });
    return future;
  }

  @Override
  public ListenableFuture<Void> uploadBlobImpl(
      RemoteActionExecutionContext context, Digest digest, Blob blob) {
    return Futures.catchingAsync(
        uploadChunker(
            context,
            digest,
            Chunker.builder()
                .setInput(digest.getSizeBytes(), blob)
                .setCompressed(shouldCompress(digest))
                .build()),
        IOException.class,
        e -> {
          var cause = e.getCause();
          if (!(cause instanceof StatusRuntimeException sre)) {
            return Futures.immediateFailedFuture(e);
          }
          var code = sre.getStatus().getCode();
          String blobDescription = blob.description();
          // INVALID_ARGUMENT is returned in case of a digest mismatch, which can hint at concurrent
          // modifications to the blob's source. Print it to help the user debug such issues.
          // https://github.com/bazelbuild/bazel/blob/ec36eacc31678ecf4b5c25f9ab7ab166330aff28/third_party/remoteapis/build/bazel/remote/execution/v2/remote_execution.proto#L283-L286
          if (code == Code.INVALID_ARGUMENT && blobDescription != null) {
            return Futures.immediateFailedFuture(
                new IOException(
                    "while uploading %s: %s".formatted(blobDescription, e.getMessage()), e));
          }
          return Futures.immediateFailedFuture(e);
        },
        MoreExecutors.directExecutor());
  }

  ListenableFuture<Void> uploadChunker(
      RemoteActionExecutionContext context, Digest digest, Chunker chunker) {
    ListenableFuture<Void> f = uploader.uploadBlobAsync(context, digest, chunker);
    f.addListener(
        () -> {
          try {
            chunker.close();
          } catch (IOException e) {
            logger.atWarning().withCause(e).log(
                "failed to close chunker uploading %s/%d", digest.getHash(), digest.getSizeBytes());
          }
        },
        MoreExecutors.directExecutor());
    return f;
  }

  Retrier getRetrier() {
    return this.retrier;
  }

  private boolean shouldCompress(Digest digest) {
    return options.getCacheCompression()
        && digest.getSizeBytes() >= options.getCacheCompressionThreshold();
  }

  public ReferenceCountedChannel getChannel() {
    return channel;
  }
}
