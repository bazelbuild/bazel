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
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import com.google.common.hash.Hashing;
import com.google.devtools.build.lib.bazel.repository.cache.DownloadCache.KeyType;
import com.google.devtools.build.lib.bazel.repository.downloader.Checksum.InvalidChecksumException;
import java.util.Base64;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link Checksum}. */
@RunWith(JUnit4.class)
public final class ChecksumTest {

  private static String encodeSri(String algorithm, byte[] digestBytes) {
    return algorithm + "-" + Base64.getEncoder().encodeToString(digestBytes);
  }

  @Test
  public void fromSubresourceIntegrity_strongAlgorithms_accepted() throws Exception {
    String sha256Sri = encodeSri("sha256", Hashing.sha256().hashString("hello", UTF_8).asBytes());
    Checksum sha256 = Checksum.fromSubresourceIntegrity(sha256Sri);
    assertThat(sha256.getKeyType()).isEqualTo(KeyType.SHA256);
    assertThat(sha256.toSubresourceIntegrity()).isEqualTo(sha256Sri);

    String sha384Sri = encodeSri("sha384", Hashing.sha384().hashString("hello", UTF_8).asBytes());
    Checksum sha384 = Checksum.fromSubresourceIntegrity(sha384Sri);
    assertThat(sha384.getKeyType()).isEqualTo(KeyType.SHA384);
    assertThat(sha384.toSubresourceIntegrity()).isEqualTo(sha384Sri);

    String sha512Sri = encodeSri("sha512", Hashing.sha512().hashString("hello", UTF_8).asBytes());
    Checksum sha512 = Checksum.fromSubresourceIntegrity(sha512Sri);
    assertThat(sha512.getKeyType()).isEqualTo(KeyType.SHA512);
    assertThat(sha512.toSubresourceIntegrity()).isEqualTo(sha512Sri);

    // Any 32-byte digest is structurally valid for blake3- SRI parsing.
    String blake3Sri = encodeSri("blake3", Hashing.sha256().hashString("hello", UTF_8).asBytes());
    Checksum blake3 = Checksum.fromSubresourceIntegrity(blake3Sri);
    assertThat(blake3.getKeyType()).isEqualTo(KeyType.BLAKE3);
    assertThat(blake3.toSubresourceIntegrity()).isEqualTo(blake3Sri);
  }

  @Test
  public void fromSubresourceIntegrity_sha1_rejected() {
    // Valid 20-byte base64 SHA-1 SRI for "hello" (padded and unpadded).
    String sha1Sri = "sha1-qvTGHdzF6KLavt4PO0gs2a6pQ00=";
    String unpaddedSha1Sri = "sha1-qvTGHdzF6KLavt4PO0gs2a6pQ00";

    for (String candidate : new String[] {sha1Sri, unpaddedSha1Sri}) {
      InvalidChecksumException e =
          assertThrows(
              InvalidChecksumException.class, () -> Checksum.fromSubresourceIntegrity(candidate));
      assertThat(e).hasMessageThat().contains("Unsupported checksum algorithm");
      assertThat(e).hasMessageThat().doesNotContain("SHA-1");
    }
  }
}
