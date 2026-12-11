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

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static java.nio.charset.StandardCharsets.ISO_8859_1;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import build.bazel.remote.execution.v2.ActionResult;
import build.bazel.remote.execution.v2.RequestMetadata;
import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link RemoteRepoContentsCacheImpl}. */
@RunWith(JUnit4.class)
public final class RemoteRepoContentsCacheImplTest {
  private static final DigestUtil DIGEST_UTIL =
      new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
  private static final byte[] STDOUT = "ENV:FOO\n".getBytes(ISO_8859_1);
  private static final ActionResult ACTION_RESULT =
      ActionResult.newBuilder().setStdoutDigest(DIGEST_UTIL.compute(STDOUT)).build();
  private static final RemoteActionExecutionContext CONTEXT = context("repo");

  private final CombinedCache cache = mock(CombinedCache.class);
  private RemoteRepoContentsCacheImpl repoCache;

  @Before
  public void setUp() {
    when(cache.digestUtil()).thenReturn(DIGEST_UTIL);
    repoCache = newRepoCache();
  }

  private RemoteRepoContentsCacheImpl newRepoCache() {
    return new RemoteRepoContentsCacheImpl(
        mock(BlazeDirectories.class),
        cache,
        "build-request",
        "command",
        /* acceptCached= */ true,
        /* uploadLocalResults= */ true,
        /* verboseFailures= */ false);
  }

  private static RemoteActionExecutionContext context(String repo) {
    return RemoteActionExecutionContext.create(
        RequestMetadata.newBuilder().setActionId(repo).build());
  }

  @Test
  public void fetchStdout_reusesPendingAndCompletedDownloadsAcrossRepos() throws Exception {
    var download = SettableFuture.<byte[]>create();
    when(cache.downloadBlob(any(), eq(ACTION_RESULT.getStdoutDigest()))).thenReturn(download);

    var first = repoCache.fetchStdout(CONTEXT, ACTION_RESULT);
    var second = repoCache.fetchStdout(context("other"), ACTION_RESULT);
    assertThat(first.isDone()).isFalse();
    assertThat(second.isDone()).isFalse();
    download.set(STDOUT);

    assertThat(first.get()).isEqualTo("ENV:FOO\n");
    assertThat(second.get()).isEqualTo("ENV:FOO\n");
    assertThat(repoCache.fetchStdout(CONTEXT, ACTION_RESULT).get()).isEqualTo("ENV:FOO\n");
    verify(cache).downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest());
  }

  @Test
  public void fetchStdout_inlineStdoutDoesNotDownload() throws Exception {
    var result = ACTION_RESULT.toBuilder().setStdoutRaw(ByteString.copyFrom(STDOUT)).build();

    assertThat(repoCache.fetchStdout(CONTEXT, result).get()).isEqualTo("ENV:FOO\n");
    verify(cache, never()).downloadBlob(any(), any());
  }

  @Test
  public void fetchStdout_distinctDigestsDownloadSeparately() throws Exception {
    byte[] otherStdout = "ENV:BAR\n".getBytes(ISO_8859_1);
    var otherResult =
        ActionResult.newBuilder().setStdoutDigest(DIGEST_UTIL.compute(otherStdout)).build();
    when(cache.downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest()))
        .thenReturn(immediateFuture(STDOUT));
    when(cache.downloadBlob(CONTEXT, otherResult.getStdoutDigest()))
        .thenReturn(immediateFuture(otherStdout));

    assertThat(repoCache.fetchStdout(CONTEXT, ACTION_RESULT).get()).isEqualTo("ENV:FOO\n");
    assertThat(repoCache.fetchStdout(CONTEXT, otherResult).get()).isEqualTo("ENV:BAR\n");
    verify(cache).downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest());
    verify(cache).downloadBlob(CONTEXT, otherResult.getStdoutDigest());
  }

  @Test
  public void fetchStdout_immediateFailureIsRetried() throws Exception {
    var failure = new IOException("download failed");
    when(cache.downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest()))
        .thenReturn(immediateFailedFuture(failure))
        .thenReturn(immediateFuture(STDOUT));

    var first = repoCache.fetchStdout(CONTEXT, ACTION_RESULT);
    assertThat(assertThrows(ExecutionException.class, first::get))
        .hasCauseThat()
        .isSameInstanceAs(failure);
    assertThat(repoCache.fetchStdout(CONTEXT, ACTION_RESULT).get()).isEqualTo("ENV:FOO\n");
    verify(cache, times(2)).downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest());
  }

  @Test
  public void fetchStdout_pendingFailureIsRetried() throws Exception {
    var download = SettableFuture.<byte[]>create();
    var failure = new IOException("download failed");
    when(cache.downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest()))
        .thenReturn(download)
        .thenReturn(immediateFuture(STDOUT));

    var first = repoCache.fetchStdout(CONTEXT, ACTION_RESULT);
    download.setException(failure);
    assertThat(assertThrows(ExecutionException.class, first::get))
        .hasCauseThat()
        .isSameInstanceAs(failure);
    assertThat(repoCache.fetchStdout(CONTEXT, ACTION_RESULT).get()).isEqualTo("ENV:FOO\n");
    verify(cache, times(2)).downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest());
  }

  @Test
  public void fetchStdout_cancellingCallerDoesNotCancelSharedDownload() throws Exception {
    var download = SettableFuture.<byte[]>create();
    when(cache.downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest())).thenReturn(download);

    var first = repoCache.fetchStdout(CONTEXT, ACTION_RESULT);
    var second = repoCache.fetchStdout(CONTEXT, ACTION_RESULT);
    first.cancel(true);
    assertThat(download.isCancelled()).isFalse();
    assertThat(second.isDone()).isFalse();
    download.set(STDOUT);

    assertThat(second.get()).isEqualTo("ENV:FOO\n");
    assertThat(repoCache.fetchStdout(CONTEXT, ACTION_RESULT).get()).isEqualTo("ENV:FOO\n");
    verify(cache).downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest());
  }

  @Test
  public void fetchStdout_cancelledDownloadIsRetried() throws Exception {
    var download = SettableFuture.<byte[]>create();
    when(cache.downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest()))
        .thenReturn(download)
        .thenReturn(immediateFuture(STDOUT));

    var first = repoCache.fetchStdout(CONTEXT, ACTION_RESULT);
    download.cancel(true);
    assertThrows(CancellationException.class, first::get);
    assertThat(repoCache.fetchStdout(CONTEXT, ACTION_RESULT).get()).isEqualTo("ENV:FOO\n");
    verify(cache, times(2)).downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest());
  }

  @Test
  public void fetchStdout_downloadsAreNotSharedBetweenCommands() throws Exception {
    when(cache.downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest()))
        .thenReturn(immediateFuture(STDOUT));

    assertThat(repoCache.fetchStdout(CONTEXT, ACTION_RESULT).get()).isEqualTo("ENV:FOO\n");
    assertThat(newRepoCache().fetchStdout(CONTEXT, ACTION_RESULT).get()).isEqualTo("ENV:FOO\n");
    verify(cache, times(2)).downloadBlob(CONTEXT, ACTION_RESULT.getStdoutDigest());
  }
}
