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
package com.google.devtools.build.lib.exec.local;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.exec.BinTools;
import com.google.devtools.build.lib.shell.JavaSubprocessFactory;
import com.google.devtools.build.lib.shell.Subprocess;
import com.google.devtools.build.lib.shell.SubprocessBuilder;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Queue;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link XcodeLocalEnvProvider}. */
@RunWith(JUnit4.class)
public final class XcodeLocalEnvProviderTest {

  private static final String DEVELOPER_DIR = "/Applications/Xcode.app/Contents/Developer";
  private static final String SDK_ROOT =
      DEVELOPER_DIR + "/Platforms/iPhoneSimulator.platform/Developer/SDKs/iPhoneSimulator.sdk";

  private BinTools binTools;

  @Before
  public void setUp() {
    FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    binTools =
        BinTools.forEmbeddedBin(fs.getPath("/embedded_bin"), ImmutableList.of("xcode-locator"));
  }

  @After
  public void tearDown() {
    SubprocessBuilder.setDefaultSubprocessFactory(JavaSubprocessFactory.INSTANCE);
    Thread.interrupted();
  }

  // Each test uses a distinct XCODE_VERSION_OVERRIDE key because XcodeLocalEnvProvider caches
  // developerDirCache and sdkRootCache in static maps that persist across test methods.

  @Test
  public void rewriteLocalEnv_emptyDeveloperDir_throwsAndDoesNotCacheEmptyValue() throws Exception {
    stubSubprocessOutputs("", DEVELOPER_DIR + "\n");
    XcodeLocalEnvProvider provider = new XcodeLocalEnvProvider(ImmutableMap.of());
    ImmutableMap<String, String> spawnEnv = ImmutableMap.of("XCODE_VERSION_OVERRIDE", "99.0.1");

    IOException e =
        assertThrows(IOException.class, () -> provider.rewriteLocalEnv(spawnEnv, binTools, "/tmp"));
    assertThat(e).hasMessageThat().contains("empty developer dir");

    ImmutableMap<String, String> rewritten = provider.rewriteLocalEnv(spawnEnv, binTools, "/tmp");
    assertThat(rewritten).containsEntry("DEVELOPER_DIR", DEVELOPER_DIR);
  }

  @Test
  public void rewriteLocalEnv_interruptedDeveloperDirQuery_throwsAndDoesNotCacheResult()
      throws Exception {
    stubSubprocessOutputs(
        "/Applications/Interrupted.app/Contents/Developer\n", DEVELOPER_DIR + "\n");
    XcodeLocalEnvProvider provider = new XcodeLocalEnvProvider(ImmutableMap.of());
    ImmutableMap<String, String> spawnEnv = ImmutableMap.of("XCODE_VERSION_OVERRIDE", "99.0.2");

    Thread.currentThread().interrupt();
    assertThrows(
        InterruptedException.class, () -> provider.rewriteLocalEnv(spawnEnv, binTools, "/tmp"));
    assertThat(Thread.interrupted()).isFalse();

    ImmutableMap<String, String> rewritten = provider.rewriteLocalEnv(spawnEnv, binTools, "/tmp");
    assertThat(rewritten).containsEntry("DEVELOPER_DIR", DEVELOPER_DIR);
  }

  @Test
  public void rewriteLocalEnv_emptySdkRoot_throwsAndDoesNotCacheEmptyValue() throws Exception {
    stubSubprocessOutputs("", SDK_ROOT + "\n");
    XcodeLocalEnvProvider provider = new XcodeLocalEnvProvider(ImmutableMap.of());
    // Pass a path-valued XCODE_VERSION_OVERRIDE to skip xcode-locator and exercise getSdkRoot().
    ImmutableMap<String, String> spawnEnv =
        ImmutableMap.of(
            "XCODE_VERSION_OVERRIDE",
            "/Applications/Xcode-empty-sdk.app/Contents/Developer",
            "APPLE_SDK_PLATFORM",
            "iPhoneSimulator");

    IOException e =
        assertThrows(IOException.class, () -> provider.rewriteLocalEnv(spawnEnv, binTools, "/tmp"));
    assertThat(e).hasMessageThat().contains("empty SDK path");

    ImmutableMap<String, String> rewritten = provider.rewriteLocalEnv(spawnEnv, binTools, "/tmp");
    assertThat(rewritten).containsEntry("SDKROOT", SDK_ROOT);
  }

  @Test
  public void rewriteLocalEnv_interruptedSdkRootQuery_throwsAndDoesNotCacheResult()
      throws Exception {
    stubSubprocessOutputs(
        "/Applications/Interrupted.app/SDKs/iPhoneSimulator.sdk\n", SDK_ROOT + "\n");
    XcodeLocalEnvProvider provider = new XcodeLocalEnvProvider(ImmutableMap.of());
    ImmutableMap<String, String> spawnEnv =
        ImmutableMap.of(
            "XCODE_VERSION_OVERRIDE",
            "/Applications/Xcode-interrupted-sdk.app/Contents/Developer",
            "APPLE_SDK_PLATFORM",
            "iPhoneSimulator");

    Thread.currentThread().interrupt();
    assertThrows(
        InterruptedException.class, () -> provider.rewriteLocalEnv(spawnEnv, binTools, "/tmp"));
    assertThat(Thread.interrupted()).isFalse();

    ImmutableMap<String, String> rewritten = provider.rewriteLocalEnv(spawnEnv, binTools, "/tmp");
    assertThat(rewritten).containsEntry("SDKROOT", SDK_ROOT);
  }

  @Test
  public void rewriteLocalEnv_nonAsciiPaths_decodedAsInternalStrings() throws Exception {
    String nonAsciiDeveloperDir = "/Applications/Xcode-café.app/Contents/Developer";
    String nonAsciiSdkRoot =
        nonAsciiDeveloperDir
            + "/Platforms/iPhoneSimulator.platform/Developer/SDKs/iPhoneSimulator.sdk";
    stubSubprocessOutputs(nonAsciiDeveloperDir + "\n", nonAsciiSdkRoot + "\n");
    XcodeLocalEnvProvider provider = new XcodeLocalEnvProvider(ImmutableMap.of());
    ImmutableMap<String, String> spawnEnv =
        ImmutableMap.of(
            "XCODE_VERSION_OVERRIDE", "99.0.3", "APPLE_SDK_PLATFORM", "iPhoneSimulator");

    ImmutableMap<String, String> rewritten = provider.rewriteLocalEnv(spawnEnv, binTools, "/tmp");

    assertThat(rewritten)
        .containsEntry("DEVELOPER_DIR", StringEncoding.unicodeToInternal(nonAsciiDeveloperDir));
    assertThat(rewritten)
        .containsEntry("SDKROOT", StringEncoding.unicodeToInternal(nonAsciiSdkRoot));
  }

  private static void stubSubprocessOutputs(String... outputs) {
    Queue<String> remaining = new ArrayDeque<>(Arrays.asList(outputs));
    SubprocessBuilder.setDefaultSubprocessFactory(
        params -> new FinishedSubprocess(remaining.remove()));
  }

  private static final class FinishedSubprocess implements Subprocess {
    private final byte[] stdout;

    FinishedSubprocess(String stdout) {
      this.stdout = stdout.getBytes(UTF_8);
    }

    @Override
    public boolean destroy() {
      return false;
    }

    @Override
    public int exitValue() {
      return 0;
    }

    @Override
    public boolean finished() {
      return true;
    }

    @Override
    public boolean isAlive() {
      return false;
    }

    @Override
    public boolean timedout() {
      return false;
    }

    @Override
    public void waitFor() {
      // Simulate an already-exited process returning without checking interrupt status.
    }

    @Override
    public OutputStream getOutputStream() {
      return OutputStream.nullOutputStream();
    }

    @Override
    public InputStream getInputStream() {
      return new ByteArrayInputStream(stdout);
    }

    @Override
    public InputStream getErrorStream() {
      return InputStream.nullInputStream();
    }

    @Override
    public void close() {}

    @Override
    public long getProcessId() {
      return 0;
    }
  }
}
