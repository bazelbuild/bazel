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

package com.google.devtools.build.lib.bazel.repository.cache;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.bazel.repository.cache.DownloadCache.KeyType;
import com.google.devtools.build.lib.buildtool.util.BazelIntegrationTestCase;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.vfs.Path;
import java.time.Duration;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests the garbage collection of a {@link DownloadCache} after commands that download files. */
@RunWith(JUnit4.class)
public final class DownloadCacheGcIntegrationTest extends BazelIntegrationTestCase {

  @Test
  public void entryStoredByCommandIsCollectedWithoutIdleDelay() throws Exception {
    Path download = write("download.txt", "contents");
    write(
        "download.bzl",
        """
        def _impl(rctx):
            rctx.download(rctx.attr.url, "file.txt")
            rctx.file("BUILD", "exports_files(['file.txt'])")

        download = repository_rule(_impl, attrs = {"url": attr.string()})
        """);
    write(
        "MODULE.bazel",
        """
        download = use_repo_rule("//:download.bzl", "download")

        download(name = "downloaded", url = "%s")
        """
            .formatted(download.getPathFile().toURI()));
    write("BUILD", "filegroup(name = 'foo', srcs = ['@downloaded//:file.txt'])");
    Path cache = TestUtils.createUniqueTmpDir(null);

    var result =
        bazel.build(
            "--repository_cache=" + cache,
            "--experimental_repository_cache_gc_max_size=1",
            "--experimental_repository_cache_gc_idle_delay=1h",
            "//:foo");

    assertWithMessage(result.toString()).that(result.isSuccess()).isTrue();
    Path entry =
        KeyType.SHA256
            .getCachePath(cache.getChild("content_addressable"))
            .getChild(DownloadCache.getChecksum(KeyType.SHA256, download));
    assertThat(entry.exists()).isTrue();
    // A server runs these in the background, those without a delay as soon as the command ends.
    ImmutableList<IdleTask> idleTasks = result.blazeCommandResult().getIdleTasks();
    for (IdleTask idleTask : idleTasks) {
      if (idleTask.delay().equals(Duration.ZERO)) {
        idleTask.run();
      }
    }
    assertThat(entry.exists()).isFalse();
  }
}
