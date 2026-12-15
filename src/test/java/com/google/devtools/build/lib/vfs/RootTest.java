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
package com.google.devtools.build.lib.vfs;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Lists;
import com.google.common.testing.EqualsTester;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.skyframe.serialization.AutoRegistry;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecRegistry;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.testutils.SerializationTester;
import com.google.devtools.build.lib.unsafe.StringUnsafe;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.protobuf.ByteString;
import com.google.protobuf.CodedOutputStream;
import com.google.protobuf.InvalidProtocolBufferException;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Comparator;
import java.util.List;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link RootTest}. */
@RunWith(JUnit4.class)
public class RootTest {
  private FileSystem fs;

  @Before
  public final void initializeFileSystem() {
    fs = new InMemoryFileSystem(BlazeClock.instance(), DigestHashFunction.SHA256);
  }

  @Test
  public void testEqualsAndHashCodeContract() {
    FileSystem otherFs = new InMemoryFileSystem(BlazeClock.instance(), DigestHashFunction.SHA256);
    new EqualsTester()
        .addEqualityGroup(Root.absoluteRoot(fs), Root.absoluteRoot(fs))
        .addEqualityGroup(Root.absoluteRoot(otherFs), Root.absoluteRoot(otherFs))
        .addEqualityGroup(Root.fromPath(fs.getPath("/foo")), Root.fromPath(fs.getPath("/foo")))
        .testEquals();
  }

  @Test
  public void testPathRoot() {
    Root root = Root.fromPath(fs.getPath("/foo"));
    assertThat(root.asPath()).isEqualTo(fs.getPath("/foo"));
    assertThat(root.contains(fs.getPath("/foo/bar"))).isTrue();
    assertThat(root.contains(fs.getPath("/boo/bar"))).isFalse();
    assertThat(root.contains(PathFragment.create("/foo/bar"))).isTrue();
    assertThat(root.contains(PathFragment.create("foo/bar"))).isFalse();
    assertThat(root.getRelative(PathFragment.create("bar"))).isEqualTo(fs.getPath("/foo/bar"));
    assertThat(root.getRelative("bar")).isEqualTo(fs.getPath("/foo/bar"));
    assertThat(root.getRelative(PathFragment.create("/bar"))).isEqualTo(fs.getPath("/bar"));
    assertThat(root.relativize(fs.getPath("/foo/bar"))).isEqualTo(PathFragment.create("bar"));
    assertThat(root.relativize(PathFragment.create("/foo/bar")))
        .isEqualTo(PathFragment.create("bar"));
    assertThrows(IllegalArgumentException.class, () -> root.relativize(PathFragment.create("foo")));
  }

  @Test
  public void testFilesystemTransform() {
    FileSystem fs2 = new InMemoryFileSystem(BlazeClock.instance(), DigestHashFunction.SHA256);
    Root root = Root.fromPath(fs.getPath("/foo"));
    Root root2 = Root.toFileSystem(root, fs2);
    assertThat(root2.asPath().getFileSystem()).isSameInstanceAs(fs2);
    assertThat(root2.asPath().asFragment()).isEqualTo(PathFragment.create("/foo"));
    assertThat(root.isAbsolute()).isFalse();
  }

  @Test
  public void testFileSystemAbsoluteRoot() {
    Root root = Root.absoluteRoot(fs);
    assertThat(root.asPath()).isNull();
    assertThat(root.contains(fs.getPath("/foo"))).isTrue();
    assertThat(root.contains(PathFragment.create("/foo/bar"))).isTrue();
    assertThat(root.contains(PathFragment.create("foo/bar"))).isFalse();
    assertThat(root.getRelative("/foo")).isEqualTo(fs.getPath("/foo"));
    assertThat(root.relativize(fs.getPath("/foo"))).isEqualTo(PathFragment.create("/foo"));
    assertThat(root.relativize(PathFragment.create("/foo"))).isEqualTo(PathFragment.create("/foo"));

    assertThrows(
        IllegalArgumentException.class, () -> root.getRelative(PathFragment.create("foo")));
    assertThrows(
        IllegalArgumentException.class, () -> root.getRelative(PathFragment.create("foo")));
    assertThrows(IllegalArgumentException.class, () -> root.relativize(PathFragment.create("foo")));
  }

  @Test
  public void testCompareTo() {
    Root a = Root.fromPath(fs.getPath("/a"));
    Root b = Root.fromPath(fs.getPath("/b"));
    Root root = Root.absoluteRoot(fs);
    List<Root> list = Lists.newArrayList(a, root, b);
    list.sort(Comparator.naturalOrder());
    assertThat(list).containsExactly(root, a, b).inOrder();
  }

  @Test
  public void testSerialization_simple() throws Exception {
    Root fooPathRoot = Root.fromPath(fs.getPath("/foo"));
    Root barPathRoot = Root.fromPath(fs.getPath("/bar"));
    new SerializationTester(Root.absoluteRoot(fs), fooPathRoot, barPathRoot)
        .addDependency(FileSystem.class, fs)
        .addDependency(
            Root.RootCodecDependencies.class,
            new Root.RootCodecDependencies(/*likelyPopularRoot=*/ fooPathRoot))
        .runTests();
  }

  @Test
  public void testSerialization_likelyPopularRootIsCanonicalized() throws Exception {
    Root fooPathRoot = Root.fromPath(fs.getPath("/foo"));
    Root otherFooPathRoot = Root.fromPath(fs.getPath("/foo"));
    Root barPathRoot = Root.fromPath(fs.getPath("/bar"));
    Root bazPathRoot = Root.fromPath(fs.getPath("/baz"));
    Root fsAabsoluteRoot = Root.absoluteRoot(fs);

    assertThat(fooPathRoot).isNotSameInstanceAs(otherFooPathRoot);
    assertThat(fooPathRoot).isEqualTo(otherFooPathRoot);

    ObjectCodecRegistry registry = AutoRegistry.get();
    ImmutableClassToInstanceMap<Object> dependencies =
        ImmutableClassToInstanceMap.builder()
            .put(FileSystem.class, fs)
            .put(
                Root.RootCodecDependencies.class,
                new Root.RootCodecDependencies(
                    /*likelyPopularRoots=*/ ImmutableList.of(fooPathRoot, bazPathRoot)))
            .build();
    ObjectCodecRegistry.Builder registryBuilder = registry.getBuilder();
    for (Object val : dependencies.values()) {
      registryBuilder.addReferenceConstant(val);
    }
    ObjectCodecs objectCodecs = new ObjectCodecs(registryBuilder.build(), dependencies);

    Root fooPathRootDeserialized =
        (Root) objectCodecs.deserialize(objectCodecs.serialize(fooPathRoot));
    Root otherFooPathRootDeserialized =
        (Root) objectCodecs.deserialize(objectCodecs.serialize(otherFooPathRoot));
    assertThat(fooPathRootDeserialized).isSameInstanceAs(fooPathRoot);
    assertThat(otherFooPathRootDeserialized).isSameInstanceAs(fooPathRoot);

    Root barPathRootDeserialized =
        (Root) objectCodecs.deserialize(objectCodecs.serialize(barPathRoot));
    assertThat(barPathRootDeserialized).isNotSameInstanceAs(barPathRoot);
    assertThat(barPathRootDeserialized).isEqualTo(barPathRoot);

    Root bazPathRootDeserialized =
        (Root) objectCodecs.deserialize(objectCodecs.serialize(bazPathRoot));
    assertThat(bazPathRootDeserialized).isSameInstanceAs(bazPathRoot);

    Root fsAabsoluteRootDeserialized =
        (Root) objectCodecs.deserialize(objectCodecs.serialize(fsAabsoluteRoot));
    assertThat(fsAabsoluteRootDeserialized).isNotSameInstanceAs(fsAabsoluteRoot);
    assertThat(fsAabsoluteRootDeserialized).isEqualTo(fsAabsoluteRoot);
  }

  @Test
  public void testSerialization_externalRepoRootRelocatesAcrossOutputBases() throws Exception {
    Path writerExternalBase = fs.getPath("/writer_ob/external");
    Path readerExternalBase = fs.getPath("/reader_ob/external");
    Root writerExternalRepoRoot = Root.fromPath(writerExternalBase.getRelative("rules_cc+"));
    Root siblingPrefixRoot = Root.fromPath(fs.getPath("/writer_ob/external_sibling/repo"));
    Root unrelatedRoot = Root.fromPath(fs.getPath("/other/path"));
    Root absoluteRoot = Root.absoluteRoot(fs);
    Root sentinelPopularRoot = Root.fromPath(fs.getPath("/sentinel_popular"));

    // Non-ASCII raw Latin-1 internal path bytes (not valid UTF-8) must round-trip losslessly.
    String nonUtf8Segment =
        StringUnsafe.newInstance(
            new byte[] {'r', 'e', 'p', 'o', '_', (byte) 0x80, (byte) 0xFF}, StringUnsafe.LATIN1);
    Root writerLatin1ExternalRoot = Root.fromPath(writerExternalBase.getRelative(nonUtf8Segment));

    ObjectCodecRegistry registry = AutoRegistry.get().getBuilder().addReferenceConstant(fs).build();
    ObjectCodecs writerCodecs =
        new ObjectCodecs(
            registry,
            ImmutableClassToInstanceMap.of(
                Root.RootCodecDependencies.class,
                new Root.RootCodecDependencies(
                    ImmutableList.of(sentinelPopularRoot), writerExternalBase)));
    ObjectCodecs readerCodecs =
        new ObjectCodecs(
            registry,
            ImmutableClassToInstanceMap.of(
                Root.RootCodecDependencies.class,
                new Root.RootCodecDependencies(
                    ImmutableList.of(sentinelPopularRoot), readerExternalBase)));

    assertThat(readerCodecs.deserialize(writerCodecs.serialize(writerExternalRepoRoot)))
        .isEqualTo(Root.fromPath(readerExternalBase.getRelative("rules_cc+")));
    assertThat(
            readerCodecs.deserialize(writerCodecs.serialize(Root.fromPath(writerExternalBase))))
        .isEqualTo(Root.fromPath(readerExternalBase));
    Root deserializedLatin1 =
        (Root) readerCodecs.deserialize(writerCodecs.serialize(writerLatin1ExternalRoot));
    assertThat(deserializedLatin1)
        .isEqualTo(Root.fromPath(readerExternalBase.getRelative(nonUtf8Segment)));
    assertThat(StringUnsafe.getCoder(deserializedLatin1.asPath().getPathString()))
        .isEqualTo(StringUnsafe.LATIN1);
    assertThat(readerCodecs.deserialize(writerCodecs.serialize(siblingPrefixRoot)))
        .isEqualTo(siblingPrefixRoot);
    assertThat(readerCodecs.deserialize(writerCodecs.serialize(unrelatedRoot)))
        .isEqualTo(unrelatedRoot);
    assertThat(readerCodecs.deserialize(writerCodecs.serialize(absoluteRoot)))
        .isEqualTo(absoluteRoot);

    // Memoized round-trip verifies registerInitialValue preserves shared object identity.
    ByteString memoized =
        writerCodecs.serializeMemoized(
            ImmutableList.of(writerExternalRepoRoot, writerExternalRepoRoot));
    @SuppressWarnings("unchecked")
    ImmutableList<Root> deserializedList =
        (ImmutableList<Root>) readerCodecs.deserializeMemoized(memoized);
    assertThat(deserializedList).hasSize(2);
    assertThat(deserializedList.get(0))
        .isEqualTo(Root.fromPath(readerExternalBase.getRelative("rules_cc+")));
    assertThat(deserializedList.get(1)).isSameInstanceAs(deserializedList.get(0));

    // Wire compatibility: verify exact legacy fallback tag bytes (0x00=AbsoluteRoot, 0x01=PathRoot).
    ByteString serializedPopular = writerCodecs.serialize(sentinelPopularRoot);
    int prefixLen = serializedPopular.size() - 1;
    ByteString serializedAbsolute = writerCodecs.serialize(absoluteRoot);
    assertThat(serializedAbsolute.byteAt(prefixLen)).isEqualTo((byte) 0);
    assertThat(serializedAbsolute.byteAt(prefixLen + 1)).isEqualTo((byte) 0);
    ByteString serializedPath = writerCodecs.serialize(unrelatedRoot);
    assertThat(serializedPath.byteAt(prefixLen)).isEqualTo((byte) 0);
    assertThat(serializedPath.byteAt(prefixLen + 1)).isEqualTo((byte) 1);
  }

  @Test
  public void testSerialization_externalRepoRootWithoutReaderConfigThrowsSerializationException()
      throws Exception {
    Path writerExternalBase = fs.getPath("/writer_ob/external");
    Root writerExternalRepoRoot = Root.fromPath(writerExternalBase.getRelative("rules_cc+"));

    ObjectCodecRegistry registry = AutoRegistry.get().getBuilder().addReferenceConstant(fs).build();
    ObjectCodecs writerCodecs =
        new ObjectCodecs(
            registry,
            ImmutableClassToInstanceMap.of(
                Root.RootCodecDependencies.class,
                new Root.RootCodecDependencies(ImmutableList.of(), writerExternalBase)));
    ObjectCodecs readerWithoutExternalBase =
        new ObjectCodecs(
            registry,
            ImmutableClassToInstanceMap.of(
                Root.RootCodecDependencies.class, new Root.RootCodecDependencies()));

    ByteString serialized = writerCodecs.serialize(writerExternalRepoRoot);
    SerializationException exception =
        assertThrows(
            SerializationException.class,
            () -> readerWithoutExternalBase.deserialize(serialized));
    assertThat(exception).hasMessageThat().contains("externalReposRoot");
    assertThat(exception).hasMessageThat().contains("rules_cc+");
  }

  @Test
  public void testSerialization_externalRepoRootRejectsInvalidRelativePathUnknownTagAndTruncation()
      throws Exception {
    Path readerExternalBase = fs.getPath("/reader_ob/external");
    Root sentinelPopularRoot = Root.fromPath(fs.getPath("/sentinel_popular"));
    ObjectCodecRegistry registry = AutoRegistry.get().getBuilder().addReferenceConstant(fs).build();
    ObjectCodecs readerCodecs =
        new ObjectCodecs(
            registry,
            ImmutableClassToInstanceMap.of(
                Root.RootCodecDependencies.class,
                new Root.RootCodecDependencies(
                    ImmutableList.of(sentinelPopularRoot), readerExternalBase)));

    // Serialize a known popular root ([codecTagPrefix][0x01]) to obtain the exact RootCodec prefix.
    ByteString serializedPopular = readerCodecs.serialize(sentinelPopularRoot);
    ByteString rootCodecPrefix = serializedPopular.substring(0, serializedPopular.size() - 1);

    for (String badPath :
        new String[] {
          "../escape",
          "/abs/path",
          "foo/..",
          "foo/../bar",
          ".",
          "./foo",
          "foo//bar",
          "foo/",
        }) {
      ByteString forged = encodeRootFallback(rootCodecPrefix, (byte) 2, badPath);
      SerializationException exception =
          assertThrows(SerializationException.class, () -> readerCodecs.deserialize(forged));
      assertThat(exception).hasMessageThat().contains(badPath);
    }

    ByteString unknownTag = encodeRootFallback(rootCodecPrefix, (byte) 3, /* relPath= */ null);
    SerializationException unknownTagException =
        assertThrows(SerializationException.class, () -> readerCodecs.deserialize(unknownTag));
    assertThat(unknownTagException).hasMessageThat().contains("tag 3");

    // Truncated after 0x00 (missing fallback tag) and after 0x00 0x02 (missing/cut path bytes).
    ByteString missingFallbackTag =
        rootCodecPrefix.concat(ByteString.copyFrom(new byte[] {0}));
    SerializationException missingTagEx =
        assertThrows(
            SerializationException.class, () -> readerCodecs.deserialize(missingFallbackTag));
    assertThat(missingTagEx).hasMessageThat().contains("fallback tag");
    assertThat(missingTagEx).hasCauseThat().isInstanceOf(InvalidProtocolBufferException.class);

    ByteString missingRelPath =
        rootCodecPrefix.concat(ByteString.copyFrom(new byte[] {0, 2}));
    SerializationException missingPathEx =
        assertThrows(SerializationException.class, () -> readerCodecs.deserialize(missingRelPath));
    assertThat(missingPathEx).hasMessageThat().contains("external repository root relative path");
    assertThat(missingPathEx).hasCauseThat().isInstanceOf(InvalidProtocolBufferException.class);

    ByteString truncatedRelPath =
        rootCodecPrefix.concat(ByteString.copyFrom(new byte[] {0, 2, 5, 'a', 'b'}));
    SerializationException truncatedPathEx =
        assertThrows(
            SerializationException.class, () -> readerCodecs.deserialize(truncatedRelPath));
    assertThat(truncatedPathEx).hasMessageThat().contains("external repository root relative path");
    assertThat(truncatedPathEx).hasCauseThat().isInstanceOf(InvalidProtocolBufferException.class);
  }

  private static ByteString encodeRootFallback(
      ByteString rootCodecPrefix, byte kind, String relPath) throws Exception {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    out.write(rootCodecPrefix.toByteArray());
    CodedOutputStream codedOut = CodedOutputStream.newInstance(out);
    codedOut.write((byte) 0);
    codedOut.write(kind);
    if (relPath != null) {
      codedOut.writeByteArrayNoTag(relPath.getBytes(StandardCharsets.ISO_8859_1));
    }
    codedOut.flush();
    return ByteString.copyFrom(out.toByteArray());
  }
}
