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
package com.google.devtools.build.lib.collect.nestedset;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.base.Objects;
import com.google.common.collect.HashMultiset;
import com.google.common.collect.Multiset;
import com.google.devtools.build.lib.actions.CommandLineExpansionException;
import com.google.devtools.build.lib.actions.CommandLineItem;
import com.google.devtools.build.lib.actions.CommandLineItem.MapFn;
import com.google.devtools.build.lib.util.Fingerprint;
import java.util.function.Consumer;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link NestedSetFingerprintCache}. */
@RunWith(JUnit4.class)
public class NestedSetFingerprintCacheTest {

  private class TestNestedSetFingerprintCache extends NestedSetFingerprintCache {
    private Multiset<Object> fingerprinted = HashMultiset.create();

    @Override
    <T> void addToFingerprint(MapFn<? super T> mapFn, Fingerprint fingerprint, T object)
        throws CommandLineExpansionException, InterruptedException {
      super.addToFingerprint(mapFn, fingerprint, object);
      fingerprinted.add(object);
    }
  }

  private TestNestedSetFingerprintCache cache;

  @Before
  public void setup() {
    cache = new TestNestedSetFingerprintCache();
  }

  private record Leaf(String name) implements NestedSetsShouldBeInternedByEquality {}

  private static NestedSet<Leaf> child() {
    return NestedSetInterner.internUnowned(
        NestedSetBuilder.<Leaf>stableOrder().add(new Leaf("a")).add(new Leaf("b")).buildUnowned());
  }

  private String fingerprintOfUnion(NestedSet<Leaf> first, NestedSet<Leaf> second) {
    Fingerprint fp = new Fingerprint();
    cache.addNestedSetToFingerprint(
        fp,
        NestedSetBuilder.<Leaf>stableOrder().addTransitive(first).addTransitive(second).build());
    return fp.hexDigestAndReset();
  }

  @Test
  public void fingerprintOfUnownedUnion_survivesInternerEviction() {
    NestedSet<Leaf> first = child();
    String before = fingerprintOfUnion(first, child());

    NestedSetInterner.clear();

    assertThat(fingerprintOfUnion(first, child())).isEqualTo(before);
  }

  @Test
  public void testBasic() throws Exception {
    NestedSet<String> nestedSet = NestedSetBuilder.<String>stableOrder().add("a").add("b").build();

    // This test does reimplement the inner algorithm of the cache, but serves
    // as a simple check that the basic operations do something sensible
    Fingerprint fingerprint = new Fingerprint();
    fingerprint.addInt(nestedSet.getOrder().ordinal());
    Fingerprint subFingerprint = new Fingerprint();
    subFingerprint.addString("a");
    subFingerprint.addString("b");
    fingerprint.addBytes(subFingerprint.digestAndReset());
    String controlDigest = fingerprint.hexDigestAndReset();

    Fingerprint nestedSetFingerprint = new Fingerprint();
    cache.addNestedSetToFingerprint(nestedSetFingerprint, nestedSet);
    String nestedSetDigest = nestedSetFingerprint.hexDigestAndReset();

    assertThat(controlDigest).isEqualTo(nestedSetDigest);
  }

  @Test
  public void testOnlyFingerprintedOncePerString() throws Exception {
    // Leaving leaf nodes with a single item will defeat this check
    // The nested set builder will effectively inline single-item objects into their parent,
    // meaning they will get hashed multiple times.
    NestedSet<String> a = NestedSetBuilder.<String>stableOrder().add("a0").add("a1").build();
    NestedSet<String> b = NestedSetBuilder.<String>stableOrder().add("b0").add("b1").build();
    NestedSet<String> c =
        NestedSetBuilder.<String>stableOrder().add("c").addTransitive(a).addTransitive(b).build();
    NestedSet<String> d =
        NestedSetBuilder.<String>stableOrder().add("d").addTransitive(a).addTransitive(b).build();
    NestedSet<String> e =
        NestedSetBuilder.<String>stableOrder().add("e").addTransitive(c).addTransitive(d).build();
    cache.addNestedSetToFingerprint(new Fingerprint(), e);
    assertThat(cache.fingerprinted.elementSet())
        .containsExactly("a0", "a1", "b0", "b1", "c", "d", "e");
    for (Multiset.Entry<Object> entry : cache.fingerprinted.entrySet()) {
      assertThat(entry.getCount()).isEqualTo(1);
    }
  }

  @Test
  public void testMapFn() throws Exception {
    // Make sure that the map function assigns completely different key spaces
    NestedSet<String> a = NestedSetBuilder.<String>stableOrder().add("a0").add("a1").build();

    Fingerprint defaultMapFnFingerprint = new Fingerprint();
    cache.addNestedSetToFingerprint(defaultMapFnFingerprint, a);
    Fingerprint explicitDefaultMapFnFingerprint = new Fingerprint();
    cache.addNestedSetToFingerprint(
        CommandLineItem.MapFn.DEFAULT, explicitDefaultMapFnFingerprint, a);
    Fingerprint mappedFingerprint = new Fingerprint();
    cache.addNestedSetToFingerprint((s, args) -> args.accept(s + "_mapped"), mappedFingerprint, a);

    String defaultMapFnDigest = defaultMapFnFingerprint.hexDigestAndReset();
    String explicitDefaultMapFnDigest = explicitDefaultMapFnFingerprint.hexDigestAndReset();
    String mappedDigest = mappedFingerprint.hexDigestAndReset();
    assertThat(defaultMapFnDigest).isEqualTo(explicitDefaultMapFnDigest);
    assertThat(mappedDigest).isNotEqualTo(defaultMapFnDigest);

    assertThat(cache.fingerprinted.elementSet()).containsExactly("a0", "a1");
    for (Multiset.Entry<Object> entry : cache.fingerprinted.entrySet()) {
      assertThat(entry.getCount()).isEqualTo(2);
    }
  }

  @Test
  public void testMultipleInstancesOfMapFnThrows() throws Exception {
    NestedSet<String> nestedSet =
        NestedSetBuilder.<String>stableOrder().add("a0").add("a1").build();

    // Make sure a normal method reference doesn't get denied.
    for (int i = 0; i < 2; ++i) {
      cache.addNestedSetToFingerprint(
          NestedSetFingerprintCacheTest::simpleExpand, new Fingerprint(), nestedSet);
    }

    // Try again to make sure Java synthesizes a new class for a second method reference.
    for (int i = 0; i < 2; ++i) {
      cache.addNestedSetToFingerprint(
          NestedSetFingerprintCacheTest::simpleExpand2, new Fingerprint(), nestedSet);
    }

    // Make sure a non-capturing lambda doesn't get denied
    for (int i = 0; i < 2; ++i) {
      cache.addNestedSetToFingerprint(
          (s, args) -> args.accept(s + "_mapped"), new Fingerprint(), nestedSet);
    }

    // Make sure a ParametrizedMapFn doesn't get denied until it exceeds its instance count
    cache.addNestedSetToFingerprint(new IntParametrizedMapFn(1), new Fingerprint(), nestedSet);
    cache.addNestedSetToFingerprint(new IntParametrizedMapFn(2), new Fingerprint(), nestedSet);
    assertThrows(
        IllegalArgumentException.class,
        () ->
            cache.addNestedSetToFingerprint(
                new IntParametrizedMapFn(3), new Fingerprint(), nestedSet));

    // Make sure a capturing method reference gets denied. The for loop causes the variable i
    // to be captured, so that str::expand becomes a capturing lambda, not a plain method reference.
    // This test case ensures that the captured lambda cannot be used twice.
    assertThrows(
        IllegalArgumentException.class,
        () -> {
          for (int i = 0; i < 2; ++i) {
            StringJoiner str = new StringJoiner("hello");
            cache.addNestedSetToFingerprint(str::expand, new Fingerprint(), nestedSet);
          }
        });

    // Do make sure that a capturing lambda gets denied. The loop exists for the same reason as
    // the above case.
    assertThrows(
        IllegalArgumentException.class,
        () -> {
          for (int i = 0; i < 2; ++i) {
            final int capturedVariable = i;
            cache.addNestedSetToFingerprint(
                (s, args) -> args.accept(s + capturedVariable), new Fingerprint(), nestedSet);
          }
        });
  }

  private static class IntParametrizedMapFn extends CommandLineItem.ParametrizedMapFn<String> {
    private final int i;

    private IntParametrizedMapFn(int i) {
      this.i = i;
    }

    @Override
    public void expandToCommandLine(String object, Consumer<String> args) {
      args.accept(object + i);
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) {
        return true;
      }
      if (o == null || getClass() != o.getClass()) {
        return false;
      }
      IntParametrizedMapFn that = (IntParametrizedMapFn) o;
      return i == that.i;
    }

    @Override
    public int maxInstancesAllowed() {
      return 2;
    }

    @Override
    public int hashCode() {
      return Objects.hashCode(i);
    }
  }

  private static class StringJoiner {
    private final String str;

    private StringJoiner(String str) {
      this.str = str;
    }

    private void expand(String other, Consumer<String> args) {
      args.accept(str + other);
    }
  }

  private static void simpleExpand(String o, Consumer<String> args) {
    args.accept(o + "_mapped");
  }

  private static void simpleExpand2(String o, Consumer<String> args) {
    args.accept(o + "_mapped2");
  }

  @Test
  public void testFingerprintDeduplicationOfIdenticalTransitiveSets() throws Exception {
    NestedSet<String> a = NestedSetBuilder.<String>stableOrder().add("a").add("b").build();
    NestedSetInterner.clear();
    NestedSet<String> b = NestedSetBuilder.<String>stableOrder().add("a").add("b").build();

    // Verify assumption that a and b are distinct objects (otherwise this test is trivial)
    assertThat(a).isNotSameInstanceAs(b);
    // Verify assumption that they have the same content
    assertThat(a.toList()).containsExactly("a", "b").inOrder();
    assertThat(b.toList()).containsExactly("a", "b").inOrder();

    // Verify fingerprints of transitive sets are identical
    Fingerprint fA = new Fingerprint();
    cache.addNestedSetToFingerprint(fA, a);
    String hexA = fA.hexDigestAndReset();

    Fingerprint fB = new Fingerprint();
    cache.addNestedSetToFingerprint(fB, b);
    String hexB = fB.hexDigestAndReset();

    assertThat(hexA).isEqualTo(hexB);

    // Add a leaf to ensure that the NestedSet is not optimized to just return the transitive set.
    NestedSet<String> includesBoth =
        NestedSetBuilder.<String>stableOrder()
            .add("leaf")
            .addTransitive(a)
            .addTransitive(b)
            .build();
    NestedSet<String> includesOne =
        NestedSetBuilder.<String>stableOrder().add("leaf").addTransitive(a).build();

    Fingerprint fingerprintOne = new Fingerprint();
    cache.addNestedSetToFingerprint(fingerprintOne, includesOne);
    String digestOne = fingerprintOne.hexDigestAndReset();

    Fingerprint fingerprintBoth = new Fingerprint();
    cache.addNestedSetToFingerprint(fingerprintBoth, includesBoth);
    String digestBoth = fingerprintBoth.hexDigestAndReset();

    assertThat(digestBoth).isEqualTo(digestOne);

    NestedSet<String> c = NestedSetBuilder.<String>stableOrder().add("a").add("c").build();
    NestedSet<String> includesDifferent =
        NestedSetBuilder.<String>stableOrder()
            .add("leaf")
            .addTransitive(a)
            .addTransitive(c)
            .build();

    Fingerprint fingerprintDifferent = new Fingerprint();
    cache.addNestedSetToFingerprint(fingerprintDifferent, includesDifferent);
    String digestDifferent = fingerprintDifferent.hexDigestAndReset();

    assertThat(digestBoth).isNotEqualTo(digestDifferent);
  }

  @Test
  public void testTwoCompoundTransitiveSetsFingerprintDeterministicAcrossInternerClear()
      throws Exception {
    // Depth-2 (flat) two-transitive merge with no direct elements.
    NestedSet<String> flatA = NestedSetBuilder.<String>stableOrder().add("a").add("b").build();
    NestedSet<String> flatB = NestedSetBuilder.<String>stableOrder().add("a").add("b").build();
    assertThat(flatA.getChildren()).isSameInstanceAs(flatB.getChildren());
    NestedSet<String> flatMergedHit =
        NestedSetBuilder.<String>stableOrder().addTransitive(flatA).addTransitive(flatB).build();

    NestedSetInterner.clear();
    NestedSet<String> flatC = NestedSetBuilder.<String>stableOrder().add("a").add("b").build();
    NestedSetInterner.clear();
    NestedSet<String> flatD = NestedSetBuilder.<String>stableOrder().add("a").add("b").build();
    assertThat(flatC.getChildren()).isNotSameInstanceAs(flatD.getChildren());
    NestedSet<String> flatMergedMiss =
        NestedSetBuilder.<String>stableOrder().addTransitive(flatC).addTransitive(flatD).build();

    Fingerprint fFlatHit = new Fingerprint();
    cache.addNestedSetToFingerprint(fFlatHit, flatMergedHit);
    String hexFlatHit = fFlatHit.hexDigestAndReset();

    Fingerprint fFlatMiss = new Fingerprint();
    cache.addNestedSetToFingerprint(fFlatMiss, flatMergedMiss);
    String hexFlatMiss = fFlatMiss.hexDigestAndReset();

    assertThat(hexFlatHit).isEqualTo(hexFlatMiss);

    // Depth-3 (nested compound children) two-transitive merge across inner and outer evictions.
    NestedSet<String> inner1 = NestedSetBuilder.<String>stableOrder().add("x").add("y").build();
    NestedSet<String> inner2 = NestedSetBuilder.<String>stableOrder().add("z").add("w").build();
    NestedSet<String> deepA =
        NestedSetBuilder.<String>stableOrder().addTransitive(inner1).addTransitive(inner2).build();
    NestedSet<String> deepB =
        NestedSetBuilder.<String>stableOrder().addTransitive(inner1).addTransitive(inner2).build();
    assertThat(deepA.getChildren()).isSameInstanceAs(deepB.getChildren());
    NestedSet<String> deepMergedHit =
        NestedSetBuilder.<String>stableOrder().addTransitive(deepA).addTransitive(deepB).build();

    NestedSetInterner.clear();
    NestedSet<String> inner3 = NestedSetBuilder.<String>stableOrder().add("x").add("y").build();
    NestedSet<String> inner4 = NestedSetBuilder.<String>stableOrder().add("z").add("w").build();
    NestedSet<String> deepC =
        NestedSetBuilder.<String>stableOrder().addTransitive(inner3).addTransitive(inner4).build();
    NestedSetInterner.clear();
    NestedSet<String> inner5 = NestedSetBuilder.<String>stableOrder().add("x").add("y").build();
    NestedSet<String> inner6 = NestedSetBuilder.<String>stableOrder().add("z").add("w").build();
    NestedSet<String> deepD =
        NestedSetBuilder.<String>stableOrder().addTransitive(inner5).addTransitive(inner6).build();
    assertThat(deepC.getChildren()).isNotSameInstanceAs(deepD.getChildren());
    NestedSet<String> deepMergedMiss =
        NestedSetBuilder.<String>stableOrder().addTransitive(deepC).addTransitive(deepD).build();

    Fingerprint fDeepHit = new Fingerprint();
    cache.addNestedSetToFingerprint(fDeepHit, deepMergedHit);
    String hexDeepHit = fDeepHit.hexDigestAndReset();

    Fingerprint fDeepMiss = new Fingerprint();
    cache.addNestedSetToFingerprint(fDeepMiss, deepMergedMiss);
    String hexDeepMiss = fDeepMiss.hexDigestAndReset();

    assertThat(hexDeepHit).isEqualTo(hexDeepMiss);
  }
}
