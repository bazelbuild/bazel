// Copyright 2018 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.blackbox.bazel;

import com.google.devtools.build.lib.blackbox.framework.BlackBoxTestContext;
import com.google.devtools.build.lib.blackbox.framework.ToolsSetup;
import com.google.devtools.build.lib.util.OS;
import java.io.IOException;
import java.io.InputStream;
import java.net.InetSocketAddress;
import java.net.StandardProtocolFamily;
import java.nio.channels.DatagramChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/** Setup for Bazel default tools */
public class DefaultToolsSetup implements ToolsSetup {

  @Override
  public void setup(BlackBoxTestContext context) throws IOException {
    Path outputRoot = Files.createTempDirectory(context.getTmpDir(), "root").toAbsolutePath();
    ArrayList<String> lines = new ArrayList<>();
    lines.add("startup --output_user_root=" + outputRoot.toString().replace('\\', '/'));

    String sharedInstallBase = System.getenv("TEST_INSTALL_BASE");
    if (sharedInstallBase != null) {
      lines.add("startup --install_base=" + installBaseForBazelBinary(sharedInstallBase));
    }

    String sharedRepoCache = System.getenv("REPOSITORY_CACHE");
    if (sharedRepoCache != null) {
      lines.add("common --repository_cache=" + sharedRepoCache);
      // TODO: Remove this flag once all dependencies are mirrored.
      // See https://github.com/bazelbuild/bazel/pull/19549 for more context.
      lines.add("common --repo_env=BAZEL_HTTP_RULES_URLS_AS_DEFAULT_CANONICAL_ID=0");
      if (OS.getCurrent() == OS.DARWIN) {
        // For reducing SSD usage on our physical Mac machines.
        lines.add("common --experimental_repository_cache_hardlinks");
      }
    }
    // The repo contents cache defaults to a directory under the repository cache, which is shared
    // with other tests and test attempts on CI. Tests that exercise the repo contents cache opt in
    // explicitly.
    lines.add("common --repo_contents_cache=");

    // Use BCR module mirror to avoid flaky network errors.
    lines.add("common --module_mirrors=https://bcr.cloudflaremirrors.com");

    if (OS.getCurrent() == OS.DARWIN && hasIpv6DefaultRoute()) {
      // Prefer IPv6 network on macOS only when an IPv6 default route exists.
      lines.add("startup --host_jvm_args=-Djava.net.preferIPv6Addresses=true");
      lines.add("build --jvmopt=-Djava.net.preferIPv6Addresses");
    }

    context.write(".bazelrc", lines);
  }

  private static String installBaseForBazelBinary(String sharedInstallBase) throws IOException {
    try (ZipFile bazel = new ZipFile(RunfilesUtil.find("io_bazel/src/bazel").toFile())) {
      ZipEntry entry = bazel.getEntry("install_base_key");
      if (entry == null) {
        throw new IOException("Could not find install_base_key in the Bazel binary");
      }
      try (InputStream keyStream = bazel.getInputStream(entry)) {
        String key = new String(keyStream.readAllBytes(), StandardCharsets.US_ASCII);
        return sharedInstallBase + "-" + key.trim();
      }
    }
  }

  /**
   * Returns whether this machine has a route to global IPv6 addresses.
   *
   * <p>{@code netstat -rn} isn't enough to tell: macOS lists a default route for each tunnel
   * interface (utun0, ...), even on a machine without IPv6. The kernel doesn't use those routes for
   * connections that aren't bound to the interface, so connecting fails with "No route to host".
   */
  private static boolean hasIpv6DefaultRoute() {
    try (DatagramChannel channel = DatagramChannel.open(StandardProtocolFamily.INET6)) {
      // Connecting a UDP socket only looks up the route. It sends nothing.
      channel.connect(new InetSocketAddress("2001:4860:4860::8888", 53));
      return true;
    } catch (IOException | UnsupportedOperationException e) {
      // UnsupportedOperationException: the machine has no IPv6 at all.
      return false;
    }
  }
}
