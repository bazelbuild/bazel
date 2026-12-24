// Copyright 2014 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.skyframe;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.skyframe.GraphTester.COPY;
import static com.google.devtools.build.skyframe.GraphTester.nonHermeticKey;
import static com.google.devtools.build.skyframe.GraphTester.skyKey;

import com.google.common.base.Predicates;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.skyframe.GraphTester.StringValue;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link InMemoryMemoizingEvaluator}. */
@RunWith(JUnit4.class)
public final class InMemoryMemoizingEvaluatorTest extends MemoizingEvaluatorTest {

  @Override
  protected InMemoryMemoizingEvaluator getMemoizingEvaluator(
      ImmutableMap<SkyFunctionName, SkyFunction> functions,
      Differencer differencer,
      EvaluationProgressReceiver progressReceiver,
      GraphInconsistencyReceiver graphInconsistencyReceiver,
      EventFilter eventFilter) {
    return new InMemoryMemoizingEvaluator(
        functions,
        differencer,
        progressReceiver,
        graphInconsistencyReceiver,
        eventFilter,
        emittedEventState,
        /* keepEdges= */ true,
        /* usePooledInterning= */ true);
  }

  @Test
  public void deletePredicate_keepsUnrelatedChangePrunableDirtyNodes() throws Exception {
    SkyKey a = nonHermeticKey("a");
    SkyKey b = skyKey("b");
    SkyKey c = skyKey("c");
    SkyKey d = skyKey("d");
    SkyKey completion = skyKey("completion");
    StringValue fixedB = new StringValue("fixed-b");
    AtomicBoolean dEvaluated = new AtomicBoolean(false);

    tester.set(a, new StringValue("a1"));
    tester.getOrCreate(b).setBuilder((skyKey, env) -> env.getValue(a) == null ? null : fixedB);
    tester.getOrCreate(c).addDependency(b).setComputedValue(COPY);
    tester
        .getOrCreate(d)
        .setBuilder(
            (skyKey, env) -> {
              dEvaluated.set(true);
              return env.getValue(b);
            });
    tester.getOrCreate(completion).addDependency(b).setComputedValue(COPY);

    tester.eval(/* keepGoing= */ false, c, d, completion);

    // Modify a and evaluate only c; b change-prunes while d and completion remain dirty.
    tester.set(a, new StringValue("a2"));
    tester.invalidate();
    dEvaluated.set(false);
    tester.eval(/* keepGoing= */ false, c);
    assertThat(dEvaluated.get()).isFalse();
    assertThat(tester.getDirtyKeys()).containsAtLeast(d, completion);

    // Rescued dirty nodes remain in the graph after GC.
    String[] noKeys = {};
    tester.getEvaluator().deleteDirty(0, /* keepChangePrunableNodes= */ true);
    tester.eval(/* keepGoing= */ false, noKeys);
    assertThat(tester.getEvaluator().getValues().keySet()).containsAtLeast(d, completion);

    // Deleting completion by key predicate must delete completion without sweeping dirty node d.
    tester.getEvaluator().delete(Predicates.equalTo(completion));
    tester.eval(/* keepGoing= */ false, noKeys);
    assertThat(tester.getEvaluator().getValues().keySet()).doesNotContain(completion);
    assertThat(tester.getEvaluator().getValues().keySet()).contains(d);

    // Requesting d verifies it clean via change pruning without recomputing it.
    dEvaluated.set(false);
    assertThat(tester.evalAndGet(/* keepGoing= */ false, d)).isEqualTo(fixedB);
    assertThat(dEvaluated.get()).isFalse();
  }

  @Test
  public void deleteBiPredicate_passesLastKnownValueAndKeepsNonMatchingDirtyNodes()
      throws Exception {
    SkyKey a = nonHermeticKey("a");
    SkyKey b = skyKey("b");
    SkyKey c = skyKey("c");
    SkyKey d = skyKey("d");
    StringValue fixedB = new StringValue("fixed-b");
    AtomicBoolean dEvaluated = new AtomicBoolean(false);

    tester.set(a, new StringValue("a1"));
    tester.getOrCreate(b).setBuilder((skyKey, env) -> env.getValue(a) == null ? null : fixedB);
    tester.getOrCreate(c).addDependency(b).setComputedValue(COPY);
    tester
        .getOrCreate(d)
        .setBuilder(
            (skyKey, env) -> {
              dEvaluated.set(true);
              return env.getValue(b);
            });

    tester.eval(/* keepGoing= */ false, c, d);

    tester.set(a, new StringValue("a2"));
    tester.invalidate();
    tester.eval(/* keepGoing= */ false, c);

    String[] noKeys = {};
    tester.getEvaluator().deleteDirty(0, /* keepChangePrunableNodes= */ true);
    tester.eval(/* keepGoing= */ false, noKeys);
    assertThat(tester.getEvaluator().getExistingValue(d)).isNull();

    AtomicReference<SkyValue> seenValueForD = new AtomicReference<>();
    tester
        .getEvaluator()
        .delete(
            (k, v) -> {
              if (k.equals(d)) {
                seenValueForD.set(v);
              }
              return false;
            });
    tester.eval(/* keepGoing= */ false, noKeys);
    assertThat(seenValueForD.get()).isEqualTo(fixedB);
    assertThat(tester.getEvaluator().getValues().keySet()).contains(d);

    // Matching the dirty node by its last known value deletes it.
    tester.getEvaluator().delete((k, v) -> k.equals(d) && fixedB.equals(v));
    tester.eval(/* keepGoing= */ false, noKeys);
    assertThat(tester.getEvaluator().getValues().keySet()).doesNotContain(d);
  }
}
