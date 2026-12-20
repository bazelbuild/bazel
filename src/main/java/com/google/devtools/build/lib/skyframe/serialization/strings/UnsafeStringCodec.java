// Copyright 2018 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.skyframe.serialization.strings;

import com.google.devtools.build.lib.runtime.MemoryOptimizations;
import com.google.devtools.build.lib.skyframe.serialization.LeafDeserializationContext;
import com.google.devtools.build.lib.skyframe.serialization.LeafObjectCodec;
import com.google.devtools.build.lib.skyframe.serialization.LeafSerializationContext;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodec;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.unsafe.StringUnsafe;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import java.io.IOException;
import java.util.concurrent.atomic.AtomicReferenceArray;
import javax.annotation.Nullable;

/**
 * A high-performance {@link ObjectCodec} for {@link String} objects specialized for Strings in
 * JDK9+, where a String can be represented as a byte array together with a single byte (0 or 1) for
 * Latin-1 or UTF16 encoding.
 *
 * <p>Short deserialized strings are deduplicated through a fixed-size cache of 2-slot buckets
 * (primary and secondary) so repeated strings across deserialized blobs share a single instance.
 */
public final class UnsafeStringCodec extends LeafObjectCodec<String> {
  /**
   * An instance to use for delegation by other codecs.
   *
   * <p>The default constructor is left intact to allow the usual codec registration mechanisms to
   * work.
   */
  private static final UnsafeStringCodec INSTANCE = new UnsafeStringCodec();

  // 262,144 slots across 2-slot buckets (~1 MiB).
  private static final int BUCKET_COUNT = 1 << 17;
  private static final int CACHE_SIZE = BUCKET_COUNT * 2;
  // Cap cached string length so large strings cannot be pinned in the cache.
  private static final int MAX_DEDUP_LENGTH = 256;

  // Lazily allocated on first deserialization so builds without serialization pay zero overhead.
  @Nullable private static volatile AtomicReferenceArray<String> dedupCache;

  public static UnsafeStringCodec stringCodec() {
    return INSTANCE;
  }

  /** Clears the deserialized-string deduplication cache. */
  public static void clearDeduplicationCache() {
    dedupCache = null;
  }

  private static synchronized AtomicReferenceArray<String> initDedupCache() {
    AtomicReferenceArray<String> cache = dedupCache;
    if (cache == null) {
      cache = new AtomicReferenceArray<>(CACHE_SIZE);
      dedupCache = cache;
    }
    return cache;
  }

  private static String deduplicate(String str) {
    AtomicReferenceArray<String> cache = dedupCache;
    if (cache == null) {
      cache = initDedupCache();
    }
    // Each bucket has two adjacent slots: even index is primary, odd index is secondary.
    int hash = str.hashCode();
    int primaryIdx = ((hash ^ (hash >>> 16)) & (BUCKET_COUNT - 1)) << 1;
    int secondaryIdx = primaryIdx + 1;
    // Concurrent reads and writes are expected. Opaque access avoids a Java Memory Model data race
    // without adding memory barrier overhead, and String's final fields ensure safe publication.
    String primary = cache.getOpaque(primaryIdx);
    if (primary == null) {
      cache.setOpaque(primaryIdx, str);
      return str;
    }
    if (str.equals(primary)) {
      return primary;
    }
    String secondary = cache.getOpaque(secondaryIdx);
    if (str.equals(secondary)) {
      // Promote to primary so hot strings survive colliding misses in this bucket.
      cache.setOpaque(secondaryIdx, primary);
      cache.setOpaque(primaryIdx, secondary);
      return secondary;
    }
    cache.setOpaque(secondaryIdx, str);
    return str;
  }

  @Override
  public Class<String> getEncodedClass() {
    return String.class;
  }

  @Override
  public void serialize(LeafSerializationContext context, String obj, CodedOutputStream codedOut)
      throws SerializationException, IOException {
    byte coder = StringUnsafe.getCoder(obj);
    byte[] value = StringUnsafe.getByteArray(obj);
    // Optimize for the case that coder == 0, in which case we can just write the length here,
    // potentially using just one byte. If coder != 0, we'll use 4 bytes, but that's vanishingly
    // rare.
    if (coder == 0) {
      codedOut.writeInt32NoTag(value.length);
    } else if (coder == 1) {
      codedOut.writeInt32NoTag(-value.length);
    } else {
      throw new SerializationException("Unexpected coder value: " + coder + " for " + obj);
    }
    codedOut.writeRawBytes(value);
  }

  @Override
  public String deserialize(LeafDeserializationContext context, CodedInputStream codedIn)
      throws SerializationException, IOException {
    int length = codedIn.readInt32();
    if (length == 0) {
      return "";
    }
    byte coder;
    if (length > 0) {
      coder = 0;
    } else {
      coder = 1;
      length = -length;
    }
    byte[] value = codedIn.readRawBytes(length);
    String result = StringUnsafe.newInstance(value, coder);
    if (length <= MAX_DEDUP_LENGTH && MemoryOptimizations.allowNonDeterministicEfficacy.get()) {
      return deduplicate(result);
    }
    return result;
  }
}
