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

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;

import com.google.common.util.concurrent.ListeningScheduledExecutorService;
import com.google.common.util.concurrent.MoreExecutors;
import com.google.devtools.build.lib.authandtls.AuthAndTLSOptions;
import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.remote.Retrier.ResultClassifier.Result;
import com.google.devtools.build.lib.remote.http.HttpCacheClient;
import com.google.devtools.build.lib.remote.options.RemoteOptions;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.common.options.Options;
import java.io.IOException;
import java.util.concurrent.Executors;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link CombinedCacheClientFactory}. */
@RunWith(JUnit4.class)
public class CombinedCacheClientFactoryTest {
  private final DigestUtil digestUtil =
      new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);

  private RemoteOptions remoteOptions;
  private final AuthAndTLSOptions authAndTlsOptions = Options.getDefaults(AuthAndTLSOptions.class);
  private Path workingDirectory;
  private InMemoryFileSystem fs;
  private ListeningScheduledExecutorService retryScheduler =
      MoreExecutors.listeningDecorator(Executors.newScheduledThreadPool(1));
  private RemoteRetrier retrier =
      new RemoteRetrier(
          () -> RemoteRetrier.RETRIES_DISABLED,
          (e) -> Result.SUCCESS,
          retryScheduler,
          Retrier.ALLOW_ALL_CALLS);

  @Before
  public final void setUp() {
    fs = new InMemoryFileSystem(new JavaClock(), DigestHashFunction.SHA256);
    workingDirectory = fs.getPath("/etc/something");
    remoteOptions = Options.getDefaults(RemoteOptions.class);
  }

  @Test
  public void createCombinedCacheWithExistingWorkingDirectory() throws IOException {
    remoteOptions.setRemoteCache("http://doesnotexist.com");
    remoteOptions.setDiskCache(PathFragment.create("/etc/something/cache/here"));
    fs.getPath("/etc/something/cache/here").createDirectoryAndParents();

    var blobStore =
        CombinedCacheClientFactory.create(
            remoteOptions,
            remoteOptions.getDiskCachePath(workingDirectory),
            /* creds= */ null,
            authAndTlsOptions,
            workingDirectory,
            digestUtil,
            retrier,
            /* checkActionResultIntegrity= */ true);

    assertThat(blobStore.remoteCacheClient()).isInstanceOf(HttpCacheClient.class);
    assertThat(blobStore.diskCacheClient()).isNotNull();
  }

  @Test
  public void createCombinedCacheWithNotExistingWorkingDirectory() throws IOException {
    remoteOptions.setRemoteCache("http://doesnotexist.com");
    remoteOptions.setDiskCache(PathFragment.create("/etc/something/cache/here"));
    assertThat(workingDirectory.exists()).isFalse();

    var blobStore =
        CombinedCacheClientFactory.create(
            remoteOptions,
            remoteOptions.getDiskCachePath(workingDirectory),
            /* creds= */ null,
            authAndTlsOptions,
            workingDirectory,
            digestUtil,
            retrier,
            /* checkActionResultIntegrity= */ true);

    assertThat(blobStore.remoteCacheClient()).isInstanceOf(HttpCacheClient.class);
    assertThat(blobStore.diskCacheClient()).isNotNull();
    assertThat(workingDirectory.exists()).isTrue();
  }

  @Test
  public void createCombinedCacheWithMissingWorkingDirectoryShouldThrowException() {
    // interesting case: workingDirectory = null -> NPE.
    remoteOptions.setRemoteCache("http://doesnotexist.com");
    remoteOptions.setDiskCache(PathFragment.create("/etc/something/cache/here"));

    assertThrows(
        NullPointerException.class,
        () ->
            CombinedCacheClientFactory.create(
                remoteOptions,
                remoteOptions.getDiskCache() != null
                    ? remoteOptions.getDiskCachePath(/* outputUserRoot= */ null)
                    : null,
                /* creds= */ null,
                authAndTlsOptions,
                /* workingDirectory= */ null,
                digestUtil,
                retrier,
                /* checkActionResultIntegrity= */ true));
  }

  @Test
  public void createHttpCacheWithProxy() throws IOException {
    // Unix domain sockets are not supported on Windows.
    assumeTrue(OS.getCurrent() != OS.WINDOWS);

    remoteOptions.setRemoteCache("http://doesnotexist.com");
    remoteOptions.setRemoteProxy("unix://some-proxy");

    var blobStore =
        CombinedCacheClientFactory.create(
            remoteOptions,
            remoteOptions.getDiskCachePath(workingDirectory),
            /* creds= */ null,
            authAndTlsOptions,
            workingDirectory,
            digestUtil,
            retrier,
            /* checkActionResultIntegrity= */ true);

    assertThat(blobStore.remoteCacheClient()).isInstanceOf(HttpCacheClient.class);
    assertThat(blobStore.diskCacheClient()).isNull();
  }

  @Test
  public void createHttpCacheFailsWithUnsupportedProxyProtocol() {
    remoteOptions.setRemoteCache("http://doesnotexist.com");
    remoteOptions.setRemoteProxy("bad-proxy");

    assertThat(
            assertThrows(
                RuntimeException.class,
                () ->
                    CombinedCacheClientFactory.create(
                        remoteOptions,
                        remoteOptions.getDiskCachePath(workingDirectory),
                        /* creds= */ null,
                        authAndTlsOptions,
                        workingDirectory,
                        digestUtil,
                        retrier,
                        /* checkActionResultIntegrity= */ true)))
        .hasMessageThat()
        .contains("Remote proxy unsupported: 'bad-proxy'");
  }

  @Test
  public void createHttpCacheWithHttpProxy() throws IOException {
    remoteOptions.setRemoteCache("http://doesnotexist.com");
    remoteOptions.setRemoteProxy("http://127.0.0.1:3128");

    CombinedCacheClientFactory.CombinedCacheClient combinedCacheClient =
        CombinedCacheClientFactory.create(
            remoteOptions,
            remoteOptions.getDiskCachePath(workingDirectory),
            /* creds= */ null,
            authAndTlsOptions,
            workingDirectory,
            digestUtil,
            retrier,
            /* checkActionResultIntegrity= */ true);

    assertThat(combinedCacheClient.remoteCacheClient()).isInstanceOf(HttpCacheClient.class);
  }

  @Test
  public void createHttpCacheWithoutProxy() throws IOException {
    remoteOptions.setRemoteCache("http://doesnotexist.com");

    var blobStore =
        CombinedCacheClientFactory.create(
            remoteOptions,
            remoteOptions.getDiskCachePath(workingDirectory),
            /* creds= */ null,
            authAndTlsOptions,
            workingDirectory,
            digestUtil,
            retrier,
            /* checkActionResultIntegrity= */ true);

    assertThat(blobStore.remoteCacheClient()).isInstanceOf(HttpCacheClient.class);
    assertThat(blobStore.diskCacheClient()).isNull();
  }

  @Test
  public void createDiskCache() throws IOException {
    remoteOptions.setDiskCache(PathFragment.create("/etc/something/cache/here"));

    var blobStore =
        CombinedCacheClientFactory.create(
            remoteOptions,
            remoteOptions.getDiskCachePath(workingDirectory),
            /* creds= */ null,
            authAndTlsOptions,
            workingDirectory,
            digestUtil,
            retrier,
            /* checkActionResultIntegrity= */ true);

    assertThat(blobStore.remoteCacheClient()).isNull();
    assertThat(blobStore.diskCacheClient()).isNotNull();
  }

  @Test
  public void isRemoteCacheOptions_httpCacheEnabled() {
    remoteOptions.setRemoteCache("http://doesnotexist:90");
    assertThat(CombinedCacheClientFactory.isRemoteCacheOptions(remoteOptions)).isTrue();
  }

  @Test
  public void isRemoteCacheOptions_httpCacheEnabledInUpperCase() {
    remoteOptions.setRemoteCache("HTTP://doesnotexist:90");
    assertThat(CombinedCacheClientFactory.isRemoteCacheOptions(remoteOptions)).isTrue();
  }

  @Test
  public void isRemoteCacheOptions_httpsCacheEnabled() {
    remoteOptions.setRemoteCache("https://doesnotexist:90");
    assertThat(CombinedCacheClientFactory.isRemoteCacheOptions(remoteOptions)).isTrue();
  }

  @Test
  public void isRemoteCacheOptions_badProtocolStartsWithHttp() {
    remoteOptions.setRemoteCache("httplolol://doesnotexist:90");
    assertThat(CombinedCacheClientFactory.isRemoteCacheOptions(remoteOptions)).isFalse();
  }

  @Test
  public void isRemoteCacheOptions_diskCacheEnabled() {
    remoteOptions.setDiskCache(PathFragment.create("/etc/something/cache/here"));
    assertThat(CombinedCacheClientFactory.isRemoteCacheOptions(remoteOptions)).isTrue();
  }

  @Test
  public void isRemoteCacheOptions_httpAndDiskCacheEnabled() {
    remoteOptions.setRemoteCache("http://doesnotexist:90");
    remoteOptions.setDiskCache(PathFragment.create("/etc/something/cache/here"));

    assertThat(CombinedCacheClientFactory.isRemoteCacheOptions(remoteOptions)).isTrue();
  }

  @Test
  public void isRemoteCacheOptions_httpsAndDiskCacheEnabled() {
    remoteOptions.setRemoteCache("https://doesnotexist:90");
    remoteOptions.setDiskCache(PathFragment.create("/etc/something/cache/here"));

    assertThat(CombinedCacheClientFactory.isRemoteCacheOptions(remoteOptions)).isTrue();
  }

  @Test
  public void isRemoteCacheOptions_httpCacheDisabledWhenGrpcEnabled() {
    remoteOptions.setRemoteCache("grpc://doesnotexist:90");

    assertThat(CombinedCacheClientFactory.isRemoteCacheOptions(remoteOptions)).isFalse();
  }

  @Test
  public void isRemoteCacheOptions_httpCacheDisabledWhenNoProtocol() {
    remoteOptions.setRemoteCache("doesnotexist:90");

    assertThat(CombinedCacheClientFactory.isRemoteCacheOptions(remoteOptions)).isFalse();
  }

  @Test
  public void isRemoteCacheOptions_diskCacheOptionNull() {
    remoteOptions.setDiskCache(null);
    assertThat(CombinedCacheClientFactory.isRemoteCacheOptions(remoteOptions)).isFalse();
  }

  @Test
  public void isRemoteCacheOptions_remoteHttpCacheOptionEmpty() {
    remoteOptions.setRemoteCache("");
    assertThat(CombinedCacheClientFactory.isRemoteCacheOptions(remoteOptions)).isFalse();
  }

  @Test
  public void isRemoteCacheOptions_defaultOptions() {
    assertThat(CombinedCacheClientFactory.isRemoteCacheOptions(remoteOptions)).isFalse();
  }
}
