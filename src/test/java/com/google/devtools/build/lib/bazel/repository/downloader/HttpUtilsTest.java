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

package com.google.devtools.build.lib.bazel.repository.downloader;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static com.google.devtools.build.lib.util.StringEncoding.unicodeToInternal;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.util.OS;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.MalformedURLException;
import java.net.URI;
import java.nio.file.Files;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.ExpectedException;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link HttpUtils}. */
@RunWith(JUnit4.class)
public class HttpUtilsTest {

  @Rule
  public final ExpectedException thrown = ExpectedException.none();

  @Rule public final TemporaryFolder testFolder = new TemporaryFolder();

  private final HttpURLConnection connection = mock(HttpURLConnection.class);

  @Test
  public void getExtension_twoExtensions_returnsLast() throws Exception {
    assertThat(HttpUtils.getExtension("doodle.tar.gz")).isEqualTo("gz");
  }

  @Test
  public void getExtension_isUppercase_returnsLowered() throws Exception {
    assertThat(HttpUtils.getExtension("DOODLE.TXT")).isEqualTo("txt");
  }

  @Test
  public void getLocation_missingInRedirect_throwsIOException() throws Exception {
    thrown.expect(IOException.class);
    when(connection.getURL()).thenReturn(URI.create("http://lol.example").toURL());
    HttpUtils.getLocation(connection);
  }

  @Test
  public void getLocation_absoluteInRedirect_returnsNewUrl() throws Exception {
    when(connection.getURL()).thenReturn(URI.create("http://lol.example").toURL());
    when(connection.getHeaderField("Location")).thenReturn("http://new.example/hi");
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create("http://new.example/hi"));
  }

  @Test
  public void getLocation_redirectOnlyHasPath_mergesHostFromOriginalUrl() throws Exception {
    when(connection.getURL()).thenReturn(URI.create("http://lol.example").toURL());
    when(connection.getHeaderField("Location")).thenReturn("/hi");
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create("http://lol.example/hi"));
  }

  @Test
  public void getLocation_onlyHasPathWithoutSlash_failsToMerge() throws Exception {
    thrown.expect(IOException.class);
    thrown.expectMessage("Could not merge");
    when(connection.getURL()).thenReturn(URI.create("http://lol.example").toURL());
    when(connection.getHeaderField("Location")).thenReturn("omg");
    HttpUtils.getLocation(connection);
  }

  @Test
  public void getLocation_hasFragment_prefersNewFragment() throws Exception {
    when(connection.getURL()).thenReturn(URI.create("http://lol.example#a").toURL());
    when(connection.getHeaderField("Location")).thenReturn("http://new.example/hi#b");
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create("http://new.example/hi#b"));
  }

  @Test
  public void getLocation_hasNoFragmentButOriginalDoes_mergesOldFragment() throws Exception {
    when(connection.getURL()).thenReturn(URI.create("http://lol.example#a").toURL());
    when(connection.getHeaderField("Location")).thenReturn("http://new.example/hi");
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create("http://new.example/hi#a"));
  }

  @Test
  public void getLocation_oldUrlHasPassRedirectingToSameDomain_mergesPassword() throws Exception {
    when(connection.getURL()).thenReturn(URI.create("http://a:b@lol.example").toURL());
    when(connection.getHeaderField("Location")).thenReturn("http://lol.example/hi");
    assertThat(HttpUtils.getLocation(connection))
        .isEqualTo(URI.create("http://a:b@lol.example/hi"));
    when(connection.getURL()).thenReturn(URI.create("http://a:b@lol.example").toURL());
    when(connection.getHeaderField("Location")).thenReturn("/hi");
    assertThat(HttpUtils.getLocation(connection))
        .isEqualTo(URI.create("http://a:b@lol.example/hi"));
  }

  @Test
  public void getLocation_oldUrlHasPasswordRedirectingToNewServer_doesntMerge() throws Exception {
    when(connection.getURL()).thenReturn(URI.create("http://a:b@lol.example").toURL());
    when(connection.getHeaderField("Location")).thenReturn("http://new.example/hi");
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create("http://new.example/hi"));
    when(connection.getURL()).thenReturn(URI.create("http://a:b@lol.example").toURL());
    when(connection.getHeaderField("Location")).thenReturn("http://lol.example:81/hi");
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create("http://lol.example:81/hi"));
  }

  @Test
  public void getLocation_redirectToFtp_throwsIOException() throws Exception {
    thrown.expect(IOException.class);
    thrown.expectMessage("Bad Location");
    when(connection.getURL()).thenReturn(URI.create("http://lol.example").toURL());
    when(connection.getHeaderField("Location")).thenReturn("ftp://lol.example");
    HttpUtils.getLocation(connection);
  }

  @Test
  public void getLocation_redirectToHttps_works() throws Exception {
    when(connection.getURL()).thenReturn(URI.create("http://lol.example").toURL());
    when(connection.getHeaderField("Location")).thenReturn("https://lol.example");
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create("https://lol.example"));
  }

  @Test
  public void getLocation_httpsRedirectToHttp_isRefused() throws Exception {
    assertRedirectRefused("https://example.com/a", "http://example.com/b", "http://example.com/b");
    assertRedirectRefused("https://a.example/x", "http://b.example/y", "http://b.example/y");
    assertRedirectRefused("HTTPS://a.example/x", "HTTP://b.example/y", "HTTP://b.example/y");
    assertRedirectRefused("https://a.example/x", "Http://b.example/y", "Http://b.example/y");
    // Without a host, the redirect stays on the original host but still switches to http.
    assertRedirectRefused("https://a.example/x", "http:///y", "http://a.example/y");
    assertRedirectRefused("https://a.example/x", "http:b.example/y", "http://a.example");
  }

  @Test
  public void getLocation_httpsWithUserInfoRedirectToHttp_isRefusedWithoutUserInfoInMessage()
      throws Exception {
    assertRedirectRefused(
        "https://user:pass@a.example/x", "http://a.example/y", "http://a.example/y");
    assertRedirectRefused(
        "https://a.example/x", "http://user:pass@b.example/y", "http://b.example/y");
    assertRedirectRefused(
        "https://a.example/x", "http://user:pass@foo_bar/y", "http://a.example/y");
  }

  @Test
  public void getLocation_httpsRedirectStaysOnHttps_works() throws Exception {
    when(connection.getURL()).thenReturn(URI.create("https://a.example/x").toURL());
    when(connection.getHeaderField("Location")).thenReturn("/y");
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create("https://a.example/y"));
    when(connection.getHeaderField("Location")).thenReturn("//b.example/y");
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create("https://b.example/y"));
    when(connection.getHeaderField("Location")).thenReturn("https://b.example/y");
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create("https://b.example/y"));
    when(connection.getHeaderField("Location")).thenReturn("HTTPS://b.example/y");
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create("HTTPS://b.example/y"));
  }

  @Test
  public void getLocation_preservesQuotingIfNotInheriting() throws Exception {
    String redirect =
        "http://redirected.example.org/foo?"
            + "response-content-disposition=attachment%3Bfilename%3D%22bar.tar.gz%22";
    when(connection.getURL()).thenReturn(URI.create("http://original.example.org").toURL());
    when(connection.getHeaderField("Location")).thenReturn(redirect);
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create(redirect));
  }

  @Test
  public void getLocation_nonAsciiRedirect_percentEncodesAsUtf8() throws Exception {
    when(connection.getURL()).thenReturn(URI.create("http://lol.example").toURL());
    // The JDK decodes response headers as ISO-8859-1.
    when(connection.getHeaderField("Location")).thenReturn(unicodeToInternal("/ä€"));
    assertThat(HttpUtils.getLocation(connection))
        .isEqualTo(URI.create("http://lol.example/%C3%A4%E2%82%AC"));
  }

  @Test
  public void parseUrl_nonAscii_percentEncodesAsUtf8() throws Exception {
    assertThat(
            HttpUtils.parseUrl(unicodeToInternal("https://example.com/€/cafe\u0301%20ä.zip?q=ü#ö")))
        .isEqualTo(
            URI.create("https://example.com/%E2%82%AC/cafe%CC%81%20%C3%A4.zip?q=%C3%BC#%C3%B6"));
  }

  @Test
  public void getLocation_preservesQuotingWithUserIfNotInheriting() throws Exception {
    String redirect =
        "http://redirected.example.org/foo?"
            + "response-content-disposition=attachment%3Bfilename%3D%22bar.tar.gz%22";
    when(connection.getURL()).thenReturn(URI.create("http://a:b@original.example.org").toURL());
    when(connection.getHeaderField("Location")).thenReturn(redirect);
    assertThat(HttpUtils.getLocation(connection)).isEqualTo(URI.create(redirect));
  }

  @Test
  public void openFileConnection_nonLocalFileUrl_throwsIOException() {
    ImmutableList<String> rejectedUrls =
        ImmutableList.of(
            "file://remote.example/share/archive.tar.gz",
            "FILE://remote.example/share/archive.tar.gz",
            "File://remote.example/share/archive.tar.gz",
            "file://remote_host/share/archive.tar.gz",
            "file://remote%2eexample/share/archive.tar.gz",
            "file://~remote/share/archive.tar.gz",
            "file://~/share/archive.tar.gz",
            "file://localhost%00.remote.example/share/archive.tar.gz",
            "file://l%6fcalhost/share/archive.tar.gz",
            "file://user@remote.example/share/archive.tar.gz",
            "file://user@localhost/share/archive.tar.gz",
            "file://@localhost/share/archive.tar.gz",
            "file://localhost:80/share/archive.tar.gz",
            "file://localhost:/share/archive.tar.gz",
            "file://localhost./share/archive.tar.gz",
            "file://127.0.0.1/share/archive.tar.gz",
            "file://[::1]/share/archive.tar.gz",
            "file://192.0.2.1/share/archive.tar.gz",
            "file://[2001:db8::1]/share/archive.tar.gz",
            "file://0.0.0.0/share/archive.tar.gz",
            "file://[::]/share/archive.tar.gz",
            "file://C:/dir/archive.tar.gz");
    for (String url : rejectedUrls) {
      URI uri = URI.create(url);
      IOException e = assertThrows(IOException.class, () -> HttpUtils.openFileConnection(uri));
      assertThat(e).isNotInstanceOf(MalformedURLException.class);
      assertThat(e).hasMessageThat().contains("Non-local file URLs are not supported");
    }
  }

  @Test
  public void isLocalFileUrl_windowsUncAndDevicePaths_rejectedOnWindows() {
    ImmutableList<String> windowsUncUrls =
        ImmutableList.of(
            "file:////remote.example/share/archive.tar.gz",
            "file://///remote.example/share/archive.tar.gz",
            "file://localhost//remote.example/share/archive.tar.gz",
            "file:////?/UNC/remote.example/share/archive.tar.gz",
            "file:////./UNC/remote.example/share/archive.tar.gz",
            "file:///%2fremote.example/share/archive.tar.gz",
            "file:///%2Fremote.example/share/archive.tar.gz",
            "file:///%5cremote.example/share/archive.tar.gz",
            "file:///%5Cremote.example/share/archive.tar.gz",
            "file:///%5c%5cremote.example/share/archive.tar.gz",
            "file:/%2fremote.example/share/archive.tar.gz",
            "file:/%5cremote.example/share/archive.tar.gz",
            "file://localhost/%2fremote.example/share/archive.tar.gz",
            "file://localhost/%5cremote.example/share/archive.tar.gz",
            "file:///%5c?%5cUNC%5cremote.example%5cshare%5carchive.tar.gz",
            "file:///%5c%3f%5cUNC%5cremote.example%5cshare%5carchive.tar.gz",
            "file:%5c%5cremote.example/share/archive.tar.gz",
            "file:%2f%2fremote.example/share/archive.tar.gz",
            "file:%2f%5cremote.example/share/archive.tar.gz",
            "file:%5c%2fremote.example/share/archive.tar.gz",
            "file:%5C%5C?%5CUNC%5Cremote.example%5Cshare%5Carchive.tar.gz");
    for (String url : windowsUncUrls) {
      assertWithMessage("Expected Windows UNC/device URL to be rejected: %s", url)
          .that(HttpUtils.isLocalFileUrl(URI.create(url), /* isWindows= */ true))
          .isFalse();
    }

    // Double leading slash on Unix (e.g. from file:///%workspace%/registry) must remain allowed.
    assertThat(
            HttpUtils.isLocalFileUrl(
                URI.create("file:////tmp/workspace/registry"), /* isWindows= */ false))
        .isTrue();

    // Valid local file URLs must be accepted on both Windows and Unix.
    ImmutableList<String> validLocalUrls =
        ImmutableList.of(
            "file:///tmp/archive.tar.gz",
            "file:/tmp/archive.tar.gz",
            "file:///C:/dir/archive.tar.gz",
            "file:/C:/dir/archive.tar.gz",
            "file://localhost/tmp/archive.tar.gz",
            "file://localhost/C:/dir/archive.tar.gz",
            "file://LOCALHOST/C:/dir/archive.tar.gz",
            "FILE:///tmp/archive.tar.gz",
            "file:../vendored_archive.tgz",
            "file:../foo%3Fbar.tgz");
    for (String url : validLocalUrls) {
      assertWithMessage("Expected local file URL to be accepted on Windows: %s", url)
          .that(HttpUtils.isLocalFileUrl(URI.create(url), /* isWindows= */ true))
          .isTrue();
      assertWithMessage("Expected local file URL to be accepted on Unix: %s", url)
          .that(HttpUtils.isLocalFileUrl(URI.create(url), /* isWindows= */ false))
          .isTrue();
    }
  }

  @Test
  public void openFileConnection_windowsUncPath_throwsOnWindows() throws Exception {
    ImmutableList<String> windowsUncUrls =
        ImmutableList.of(
            "file:////remote.example/share/archive.tar.gz",
            "file:///%5cremote.example/share/archive.tar.gz",
            "file:%5c%5cremote.example/share/archive.tar.gz");
    for (String url : windowsUncUrls) {
      URI uri = URI.create(url);
      IOException e =
          assertThrows(
              IOException.class, () -> HttpUtils.openFileConnection(uri, /* isWindows= */ true));
      assertThat(e).isNotInstanceOf(MalformedURLException.class);
      assertThat(e).hasMessageThat().contains("Non-local file URLs are not supported");
    }

    File tempFile = testFolder.newFile("sample.txt");
    Files.writeString(tempFile.toPath(), "hello", UTF_8);
    URI doubleSlashUri = URI.create("file:///" + tempFile.toURI().getRawPath());
    IOException e =
        assertThrows(
            IOException.class,
            () -> HttpUtils.openFileConnection(doubleSlashUri, /* isWindows= */ true));
    assertThat(e).isNotInstanceOf(MalformedURLException.class);
    assertThat(e).hasMessageThat().contains("Non-local file URLs are not supported");

    // Double leading slash on Unix (e.g. from file:///%workspace%/registry) opens the local file.
    if (OS.getCurrent() != OS.WINDOWS) {
      try (InputStream in =
          HttpUtils.openFileConnection(doubleSlashUri, /* isWindows= */ false).getInputStream()) {
        assertThat(new String(in.readAllBytes(), UTF_8)).isEqualTo("hello");
      }
    }
  }

  private void assertRedirectRefused(String url, String location, String expectedInMessage)
      throws Exception {
    when(connection.getURL()).thenReturn(URI.create(url).toURL());
    when(connection.getHeaderField("Location")).thenReturn(location);
    UnrecoverableHttpException e =
        assertThrows(UnrecoverableHttpException.class, () -> HttpUtils.getLocation(connection));
    assertWithMessage("%s -> %s", url, location)
        .that(e)
        .hasMessageThat()
        .isEqualTo("Refusing to follow redirect from https to http: " + expectedInMessage);
  }
}
