// Copyright 2017 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.remote.util;

import static com.google.common.collect.ImmutableSet.toImmutableSet;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.Comparator.comparing;

import build.bazel.remote.execution.v2.Action;
import build.bazel.remote.execution.v2.Digest;
import build.bazel.remote.execution.v2.DigestFunction;
import com.google.common.base.Preconditions;
import com.google.common.base.Splitter;
import com.google.common.collect.ImmutableSet;
import com.google.common.hash.HashCode;
import com.google.common.hash.HashFunction;
import com.google.common.hash.Hasher;
import com.google.common.io.BaseEncoding;
import com.google.devtools.build.lib.remote.common.ActionKey;
import com.google.devtools.build.lib.util.DeterministicWriter;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.DigestUtils;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.XattrProvider;
import com.google.protobuf.ByteString;
import com.google.protobuf.CodedOutputStream;
import com.google.protobuf.Message;
import com.google.protobuf.MessageLite;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.List;

/** Utility methods to work with {@link Digest}. */
public class DigestUtil {
  private static final HexFormat HEX_FORMAT = HexFormat.of();

  public static final Comparator<Digest> DIGEST_COMPARATOR =
      comparing(Digest::getHashBytes, ByteString.unsignedLexicographicalComparator())
          .thenComparingLong(Digest::getSizeBytes);

  private final XattrProvider xattrProvider;
  private final DigestHashFunction hashFn;
  private final DigestFunction.Value digestFunction;

  public DigestUtil(XattrProvider xattrProvider, DigestHashFunction hashFn) {
    this.xattrProvider = xattrProvider;
    this.hashFn = hashFn;
    this.digestFunction = getDigestFunctionFromHashFunction(hashFn);
  }

  private static final ImmutableSet<String> DIGEST_FUNCTION_NAMES =
      Arrays.stream(DigestFunction.Value.values()).map(Enum::name).collect(toImmutableSet());

  private static DigestFunction.Value getDigestFunctionFromHashFunction(DigestHashFunction hashFn) {
    for (String name : hashFn.getNames()) {
      if (DIGEST_FUNCTION_NAMES.contains(name)) {
        return DigestFunction.Value.valueOf(name);
      }
    }
    return DigestFunction.Value.UNKNOWN;
  }

  /** Returns the currently used digest function. */
  public DigestFunction.Value getDigestFunction() {
    return digestFunction;
  }

  /** Computes independent digests of protobuf messages, without a length prefix. */
  @FunctionalInterface
  public interface MessageDigester {
    Digest compute(MessageLite message) throws IOException;
  }

  /**
   * Returns a digester that can reuse its buffer for a sequence of messages. Confine it to one
   * thread and discard it if serialization fails.
   */
  public MessageDigester newMessageDigester() {
    return switch (digestFunction) {
      case SHA1, SHA256, SHA384, SHA512 -> {
        var digest = hashFn.newMessageDigest();
        // 1 KiB fits protobuf's worst-case UTF-8 encoding of a 255-character filename.
        var out =
            CodedOutputStream.newInstance(
                new java.security.DigestOutputStream(OutputStream.nullOutputStream(), digest),
                1024);
        yield message -> {
          message.writeTo(out);
          out.flush();
          return buildDigest(digest.digest(), message.getSerializedSize());
        };
      }
      // BLAKE3 has a native one-shot implementation. GITSHA1 needs the length up front.
      default ->
          new MessageDigester() {
            private byte[] buffer = new byte[0];

            @Override
            public Digest compute(MessageLite message) throws IOException {
              int size = message.getSerializedSize();
              if (buffer.length < size) {
                buffer = new byte[size];
              }
              var out = CodedOutputStream.newInstance(buffer, 0, size);
              message.writeTo(out);
              out.checkNoSpaceLeft();
              return DigestUtil.this.compute(buffer, 0, size);
            }
          };
    };
  }

  public Digest compute(byte[] blob) {
    return buildDigest(hashFn.getHashFunction().hashBytes(blob).asBytes(), blob.length);
  }

  /**
   * Computes a digest for a portion of a byte array. This is useful for uploading an individual
   * chunk from a larger file.
   *
   * @param data the byte array
   * @param offset the start offset in the array
   * @param length the number of bytes to hash
   */
  public Digest compute(byte[] data, int offset, int length) {
    return buildDigest(hashFn.getHashFunction().hashBytes(data, offset, length).asBytes(), length);
  }

  /** Computes a digest of the given {@link ByteString} without copying its contents. */
  public Digest compute(ByteString blob) {
    Hasher hasher = hashFn.getHashFunction().newHasher();
    for (ByteBuffer buffer : blob.asReadOnlyByteBufferList()) {
      hasher.putBytes(buffer);
    }
    return buildDigest(hasher.hash().asBytes(), blob.size());
  }

  /**
   * Computes a digest for a file.
   *
   * <p>Prefer {@link #compute(PathFragment, Path, FileStatus)} for the file of an action input.
   *
   * @param path the file path
   * @param status a recently obtained file status
   */
  public Digest compute(Path path, FileStatus status) throws IOException {
    return compute(path.asFragment(), path, status);
  }

  /**
   * Computes a digest for a file.
   *
   * @param digestCacheKey the key under which {@link DigestUtils} caches the file's digest, which
   *     is the exec path of an action input or the absolute path of any other file
   * @param path the file path
   * @param status a recently obtained file status, if available
   */
  public Digest compute(PathFragment digestCacheKey, Path path, FileStatus status)
      throws IOException {
    return buildDigest(
        DigestUtils.getDigestWithManualFallback(digestCacheKey, path, xattrProvider, status),
        status.getSize());
  }

  public static Digest compute(DeterministicWriter input, HashFunction hashFunction)
      throws IOException {
    // Stream the input as parameter files, which can be very large, are lazily computed from the
    // in-memory CommandLine object. This avoids allocating large byte arrays.
    try (DigestOutputStream digestOutputStream =
        new DigestOutputStream(hashFunction, OutputStream.nullOutputStream())) {
      input.writeTo(digestOutputStream);
      return digestOutputStream.digest();
    }
  }

  public Digest compute(DeterministicWriter input) throws IOException {
    return compute(input, hashFn.getHashFunction());
  }

  /**
   * Computes a digest of the given proto message. Currently, we simply rely on message output as
   * bytes, but this implementation relies on the stability of the proto encoding, in particular
   * between different platforms and languages. TODO(olaola): upgrade to a better implementation!
   */
  public Digest compute(Message message) {
    return compute(message.toByteArray());
  }

  public Digest computeAsUtf8(String str) {
    return compute(str.getBytes(UTF_8));
  }

  public ActionKey computeActionKey(Action action) {
    return new ActionKey(compute(action));
  }

  /**
   * Assumes that the given Digest is a valid digest of an Action, and creates an ActionKey wrapper.
   * This should not be called on the client side!
   */
  public ActionKey asActionKey(Digest digest) {
    return new ActionKey(digest);
  }

  public com.google.devtools.build.lib.exec.Protos.Digest asSpawnLogProto(ActionKey actionKey) {
    return com.google.devtools.build.lib.exec.Protos.Digest.newBuilder()
        .setHash(actionKey.digest().getHash())
        .setSizeBytes(actionKey.digest().getSizeBytes())
        .setHashFunctionName(getDigestFunction().toString())
        .build();
  }

  /** Returns the hash of {@code data} in binary. */
  public byte[] hash(byte[] data) {
    return hashFn.getHashFunction().hashBytes(data).asBytes();
  }

  /** Builds a {@link Digest} from a binary hash. */
  public static Digest buildDigest(byte[] hash, long size) {
    Preconditions.checkArgument(hash.length > 0, "A hash must contain at least 1 byte.");
    return Digest.newBuilder()
        .setHashBytes(DigestUtils.toHexByteString(hash))
        .setSizeBytes(size)
        .build();
  }

  public static Digest buildDigest(String hexHash, long size) {
    return Digest.newBuilder().setHash(hexHash).setSizeBytes(size).build();
  }

  public static String hashCodeToString(HashCode hash) {
    return BaseEncoding.base16().lowerCase().encode(hash.asBytes());
  }

  public DigestOutputStream newDigestOutputStream(OutputStream out) {
    return new DigestOutputStream(hashFn.getHashFunction(), out);
  }

  public static String toString(Digest digest) {
    return digest.getHash() + "/" + digest.getSizeBytes();
  }

  public static Digest fromString(String digest) {
    List<String> parts = Splitter.on('/').splitToList(digest);
    Preconditions.checkArgument(parts.size() == 2, "Invalid digest format: %s", digest);
    return buildDigest(parts.get(0), Long.parseLong(parts.get(1)));
  }

  public static byte[] toBinaryDigest(Digest digest) {
    String hash = digest.getHash();
    Preconditions.checkArgument(!hash.isEmpty(), "Digest hash must not be empty");
    return HEX_FORMAT.parseHex(hash);
  }

  public static boolean isOldStyleDigestFunction(DigestFunction.Value digestFunction) {
    // Old-style digest functions (SHA256, etc) are distinguishable by the length
    // of their hash alone and do not require extra specification, but newer
    // digest functions (which may have the same length hashes as the older
    // functions!) must be explicitly specified in the upload resource name.
    return digestFunction.getNumber() <= 7;
  }
}
