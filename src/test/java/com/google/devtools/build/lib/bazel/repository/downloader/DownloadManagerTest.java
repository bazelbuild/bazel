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

package com.google.devtools.build.lib.bazel.repository.downloader;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.bazel.repository.cache.DownloadCache;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.vfs.Path;
import java.io.IOException;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link DownloadManager}. */
@RunWith(JUnit4.class)
public class DownloadManagerTest {
  private final HttpDownloader downloader = new HttpDownloader();
  private final DownloadManager downloadManager =
      new DownloadManager(new DownloadCache(), downloader, downloader, new StoredEventHandler());

  @Test
  public void yieldPermit_isFreeAgainWhenDownloadEnds() {
    for (int i = 0; i < DownloadManager.MAX_YIELDED_FETCHES - 1; i++) {
      assertThat(downloadManager.tryAcquireYieldPermit(SettableFuture.create())).isTrue();
    }
    SettableFuture<Path> succeeding = SettableFuture.create();
    SettableFuture<Path> failing = SettableFuture.create();
    SettableFuture<Path> cancelled = SettableFuture.create();
    SettableFuture<Path> last = SettableFuture.create();

    assertThat(downloadManager.tryAcquireYieldPermit(succeeding)).isTrue();
    assertThat(downloadManager.tryAcquireYieldPermit(failing)).isFalse();

    succeeding.set(null);
    assertThat(downloadManager.tryAcquireYieldPermit(failing)).isTrue();
    assertThat(downloadManager.tryAcquireYieldPermit(cancelled)).isFalse();

    failing.setException(new IOException());
    assertThat(downloadManager.tryAcquireYieldPermit(cancelled)).isTrue();

    cancelled.cancel(/* mayInterruptIfRunning= */ true);
    assertThat(downloadManager.tryAcquireYieldPermit(last)).isTrue();
    assertThat(downloadManager.tryAcquireYieldPermit(last)).isFalse();
  }
}
