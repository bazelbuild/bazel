// Copyright 2026 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.sandbox;

import com.google.devtools.build.lib.jni.JniLoader;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

/** A no-follow, directory-FD-anchored snapshot for a stopped Darwin worker's private inputs. */
final class DarwinCloneWorkerTreeScan {
  // Larger mapped trees are rejected by the topology preflight before their first stage.
  static final int MAX_ENTRIES = 2 * 131_072 + 1;
  static final int MAX_BYTES = 64 * 1024 * 1024;
  static final int MAX_DIRECTORY_DEPTH = 128;
  private static final int STAMP_BYTES = 7 * Long.BYTES + Integer.BYTES;
  static final int MAX_LINK_BYTES = 4096;

  private DarwinCloneWorkerTreeScan() {}

  record Metadata(long dev, long ino, long mode, long mtime, long ctime, long size, long nlink,
                  String linkText) {
    Metadata(long dev, long ino, long mode, long mtime, long ctime, long size, long nlink) {
      this(dev, ino, mode, mtime, ctime, size, nlink, null);
    }
  }

  @FunctionalInterface
  interface RecordVisitor {
    /** Returns false if the path has already been visited. */
    boolean visit(String relative, Metadata metadata) throws IOException;
  }

  static Map<String, Metadata> scan(Path root) throws IOException {
    Map<String, Metadata> result = new HashMap<>();
    visit(root, (relative, metadata) -> result.putIfAbsent(relative, metadata) == null);
    return result;
  }

  static void visit(Path root, RecordVisitor visitor) throws IOException {
    visitBounded(root, MAX_ENTRIES, visitor);
  }

  static void visitBounded(Path root, int maxEntries, RecordVisitor visitor) throws IOException {
    if (maxEntries < 1 || maxEntries > MAX_ENTRIES) {
      throw new IOException("Invalid private input tree snapshot entry limit");
    }
    byte[] bytes;
    try {
      JniLoader.loadJni();
      bytes = scanNative(root.getPathString(), maxEntries);
    } catch (UnsatisfiedLinkError e) {
      throw new IOException("Darwin private input tree scanner is unavailable", e);
    }
    decode(bytes, visitor);
  }

  static void decode(byte[] bytes, RecordVisitor visitor) throws IOException {
    if (bytes == null || bytes.length < Integer.BYTES || bytes.length > MAX_BYTES) {
      throw new IOException("Invalid private input tree snapshot size");
    }
    ByteBuffer data = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
    int count = data.getInt();
    if (count < 1 || count > MAX_ENTRIES || count > data.remaining() / (Integer.BYTES + STAMP_BYTES)) {
      throw new IOException("Invalid private input tree snapshot entry count");
    }
    boolean sawRoot = false;
    for (int i = 0; i < count; i++) {
      if (data.remaining() < Integer.BYTES + STAMP_BYTES) {
        throw new IOException("Truncated private input tree snapshot");
      }
      int length = data.getInt();
      if (length < 0 || length > data.remaining() - STAMP_BYTES) {
        throw new IOException("Invalid private input tree path length");
      }
      byte[] pathBytes = new byte[length];
      data.get(pathBytes);
      // Bazel's Unix paths represent each raw filename byte with one Latin-1 code point.
      String relative = new String(pathBytes, StandardCharsets.ISO_8859_1);
      if (relative.indexOf('\0') >= 0 || relative.startsWith("/")
          || (!relative.isEmpty()
              && !PathFragment.create(relative).getPathString().equals(relative))) {
        throw new IOException("Unsafe private input tree path: " + relative);
      }
      long dev = data.getLong();
      long ino = data.getLong();
      long mode = data.getLong();
      long mtime = data.getLong();
      long ctime = data.getLong();
      long size = data.getLong();
      long nlink = data.getLong();
      int linkLength = data.getInt();
      boolean link = (mode & 0170000) == 0120000;
      if (link ? linkLength < 0 || linkLength > MAX_LINK_BYTES
              || linkLength > data.remaining() || linkLength != size
          : linkLength != -1) {
        throw new IOException("Invalid private input tree link text");
      }
      String linkText = null;
      if (link) {
        byte[] target = new byte[linkLength];
        data.get(target);
        linkText = new String(target, StandardCharsets.ISO_8859_1);
      }
      Metadata metadata = new Metadata(dev, ino, mode, mtime, ctime, size, nlink, linkText);
      if (!visitor.visit(relative, metadata)) {
        throw new IOException("Duplicate private input tree path: " + relative);
      }
      sawRoot |= relative.isEmpty();
    }
    if (data.hasRemaining() || !sawRoot) {
      throw new IOException("Malformed private input tree snapshot");
    }
  }

  static String digest(Path root, PathFragment name, Metadata expectedRoot, Metadata expectedFile)
      throws IOException {
    if (root == null || name == null || expectedRoot == null || expectedFile == null) {
      throw new IOException("Missing clone-private worker digest arguments");
    }
    String relative = name.getPathString();
    if (relative.isEmpty() || relative.startsWith("/")
        || !PathFragment.create(relative).getPathString().equals(relative)) {
      throw new IOException("Unsafe clone-private worker digest path: " + relative);
    }
    try {
      JniLoader.loadJni();
      return digestNative(
          root.getPathString(),
          relative,
          new long[] {expectedRoot.dev(), expectedRoot.ino()},
          new long[] {expectedFile.dev(), expectedFile.ino(), expectedFile.mode(),
              expectedFile.mtime(), expectedFile.ctime(), expectedFile.size(),
              expectedFile.nlink()});
    } catch (UnsatisfiedLinkError e) {
      throw new IOException("Darwin private input tree digester is unavailable", e);
    }
  }

  private static native byte[] scanNative(String root, int maxEntries) throws IOException;

  private static native String digestNative(
      String root, String name, long[] expectedRoot, long[] expectedFile) throws IOException;
}
