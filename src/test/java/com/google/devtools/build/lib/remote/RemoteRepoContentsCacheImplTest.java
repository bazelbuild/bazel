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
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static java.nio.charset.StandardCharsets.ISO_8859_1;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ServerDirectories;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.remote.common.BulkTransferException;
import com.google.devtools.build.lib.remote.common.CacheNotFoundException;
import com.google.devtools.build.lib.remote.common.RemoteCacheClient.Blob;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.skyframe.SkyFunction;
import java.io.IOException;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests command-scoped fallback from the remote repository contents cache. */
@RunWith(JUnit4.class)
public final class RemoteRepoContentsCacheImplTest {
  private static final String INPUT_HASH = "predeclared-inputs";
  private final CombinedCache cache = mock(CombinedCache.class);
  private final SkyFunction.Environment env = mock(SkyFunction.Environment.class);
  private final StoredEventHandler events = new StoredEventHandler();
  private final DigestUtil digestUtil =
      new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
  private RemoteExternalOverlayFileSystem fs;
  private BlazeDirectories directories;
  private RemoteRepoContentsCacheImpl repoCache;

  @Before
  public void setUp() throws Exception {
    var nativeFs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    fs = new RemoteExternalOverlayFileSystem(PathFragment.create("/output/external"), nativeFs);
    directories =
        new BlazeDirectories(
            new ServerDirectories(
                nativeFs.getPath("/install"),
                nativeFs.getPath("/output"),
                nativeFs.getPath("/user_root")),
            nativeFs.getPath("/workspace"),
            "bazel");
    when(cache.digestUtil()).thenReturn(digestUtil);
    when(cache.downloadActionResultAsync(any(), any(), anyBoolean(), any()))
        .thenReturn(immediateFuture(null));
    when(cache.uploadBlob(any(), any(), any(Blob.class), anyBoolean()))
        .thenReturn(immediateVoidFuture());
    when(env.getListener()).thenReturn(events);
    repoCache = newCache();
  }

  private RemoteRepoContentsCacheImpl newCache() {
    return new RemoteRepoContentsCacheImpl(
        directories,
        cache,
        "build-request",
        "command",
        /* acceptCached= */ true,
        /* uploadLocalResults= */ true,
        /* verboseFailures= */ false);
  }

  private boolean lookup(String name) throws Exception {
    return repoCache.lookupCache(
        RepositoryName.create(name), fs.getPath("/output/external/" + name), INPUT_HASH, env);
  }

  private void upload(String name) throws Exception {
    Path repo = fs.getPath("/output/external/" + name);
    repo.createDirectoryAndParents();
    Path marker = fs.getPath("/output/external/" + name + ".marker");
    FileSystemUtils.writeContent(marker, ISO_8859_1, INPUT_HASH + "\n");
    repoCache.addToCache(RepositoryName.create(name), repo, marker, INPUT_HASH, events);
  }

  @Test
  public void lookupFailureSkipsSubsequentLookupsAndUploads() throws Exception {
    when(cache.downloadActionResultAsync(any(), any(), anyBoolean(), any()))
        .thenReturn(immediateFailedFuture(new IOException("cache unavailable")));

    assertThat(lookup("first")).isFalse();
    assertThat(lookup("first")).isFalse();
    assertThat(lookup("second")).isFalse();
    upload("third");

    verify(cache).downloadActionResultAsync(any(), any(), anyBoolean(), any());
    verify(cache, never()).uploadBlob(any(), any(), any(Blob.class), anyBoolean());
    assertThat(events.getEvents()).hasSize(1);
    assertThat(events.getEvents().getFirst().getMessage()).contains("cache unavailable");
    assertThat(events.getEvents().getFirst().getMessage()).contains("remaining repos");
  }

  @Test
  public void cacheMissKeepsCacheEnabled() throws Exception {
    assertThat(lookup("first")).isFalse();
    assertThat(lookup("second")).isFalse();

    verify(cache, times(2)).downloadActionResultAsync(any(), any(), anyBoolean(), any());
    assertThat(events.getEvents()).isEmpty();
  }

  @Test
  public void missingBlobKeepsCacheEnabled() throws Exception {
    when(cache.downloadActionResultAsync(any(), any(), anyBoolean(), any()))
        .thenReturn(
            immediateFailedFuture(new CacheNotFoundException(digestUtil.compute(new byte[] {1}))),
            immediateFuture(null));

    assertThrows(IOException.class, () -> lookup("first"));
    assertThat(lookup("second")).isFalse();

    verify(cache, times(2)).downloadActionResultAsync(any(), any(), anyBoolean(), any());
    assertThat(events.getEvents()).isEmpty();
  }

  @Test
  public void aggregatedMissingBlobsKeepCacheEnabled() throws Exception {
    var missing =
        new BulkTransferException(new CacheNotFoundException(digestUtil.compute(new byte[] {1})));
    when(cache.downloadActionResultAsync(any(), any(), anyBoolean(), any()))
        .thenReturn(immediateFailedFuture(missing), immediateFuture(null));

    assertThrows(IOException.class, () -> lookup("first"));
    assertThat(lookup("second")).isFalse();

    verify(cache, times(2)).downloadActionResultAsync(any(), any(), anyBoolean(), any());
    assertThat(events.getEvents()).isEmpty();
  }

  @Test
  public void mixedTransferFailuresDisableCache() throws Exception {
    var failure =
        new BulkTransferException(new CacheNotFoundException(digestUtil.compute(new byte[] {1})));
    failure.add(new IOException("cache unavailable"));
    when(cache.downloadActionResultAsync(any(), any(), anyBoolean(), any()))
        .thenReturn(immediateFailedFuture(failure));

    assertThat(lookup("first")).isFalse();
    assertThat(lookup("second")).isFalse();

    verify(cache).downloadActionResultAsync(any(), any(), anyBoolean(), any());
    assertThat(events.getEvents()).hasSize(1);
  }

  @Test
  public void uploadFailureSkipsSubsequentUploadsAndLookups() throws Exception {
    when(cache.uploadBlob(any(), any(), any(Blob.class), anyBoolean()))
        .thenReturn(immediateFailedFuture(new IOException("cache unavailable")));

    upload("first");
    upload("second");
    assertThat(lookup("third")).isFalse();

    verify(cache).uploadBlob(any(), any(), any(Blob.class), anyBoolean());
    verify(cache, never()).downloadActionResultAsync(any(), any(), anyBoolean(), any());
    assertThat(events.getEvents()).hasSize(1);
  }

  @Test
  public void missingBlobDuringUploadKeepsCacheEnabled() throws Exception {
    when(cache.uploadBlob(any(), any(), any(Blob.class), anyBoolean()))
        .thenReturn(
            immediateFailedFuture(new CacheNotFoundException(digestUtil.compute(new byte[] {1}))));

    upload("first");
    upload("second");
    assertThat(lookup("third")).isFalse();

    verify(cache, times(2)).uploadBlob(any(), any(), any(Blob.class), anyBoolean());
    verify(cache).downloadActionResultAsync(any(), any(), anyBoolean(), any());
  }

  @Test
  public void capabilitiesFailureDisablesCache() throws Exception {
    when(cache.getRemoteCacheCapabilities()).thenThrow(new IOException("capabilities unavailable"));

    upload("first");
    upload("second");
    assertThat(lookup("third")).isFalse();

    verify(cache).getRemoteCacheCapabilities();
    verify(cache, never()).downloadActionResultAsync(any(), any(), anyBoolean(), any());
    assertThat(events.getEvents()).hasSize(1);
  }

  @Test
  public void newCommandRetriesCache() throws Exception {
    when(cache.downloadActionResultAsync(any(), any(), anyBoolean(), any()))
        .thenReturn(
            immediateFailedFuture(new IOException("cache unavailable")), immediateFuture(null));

    assertThat(lookup("first")).isFalse();
    repoCache = newCache();
    assertThat(lookup("second")).isFalse();

    verify(cache, times(2)).downloadActionResultAsync(any(), any(), anyBoolean(), any());
  }
}
