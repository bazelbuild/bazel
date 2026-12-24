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

package com.google.devtools.build.lib.analysis;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.analysis.OutputGroupInfo.determineOutputGroups;
import static java.util.Arrays.asList;

import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.analysis.OutputGroupInfo.ValidationMode;
import java.util.Set;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link OutputGroupInfo}. */
@RunWith(JUnit4.class)
public final class OutputGroupProviderTest {

  @Test
  public void testDetermineOutputGroupsOverridesDefaults() {
    Set<String> outputGroups =
        determineOutputGroups(
            ImmutableSet.of("x", "y", "z"), asList("a", "b", "c"), ValidationMode.OFF);
    assertThat(outputGroups).containsExactly("a", "b", "c");
  }

  @Test
  public void testDetermineOutputGroupsAddsToDefaults() {
    Set<String> outputGroups =
        determineOutputGroups(ImmutableSet.of("x", "y", "z"), asList("+a"), ValidationMode.OFF);
    assertThat(outputGroups).containsExactly("x", "y", "z", "a");
  }

  @Test
  public void testDetermineOutputGroupsRemovesFromDefaults() {
    Set<String> outputGroups =
        determineOutputGroups(ImmutableSet.of("x", "y", "z"), asList("-y"), ValidationMode.OFF);
    assertThat(outputGroups).containsExactly("x", "z");
  }

  @Test
  public void testDetermineOutputGroupsMixedOverrideAdditionOverrides() {
    Set<String> outputGroups =
        determineOutputGroups(
            ImmutableSet.of("x", "y", "z"), asList("a", "+b"), ValidationMode.OFF);
    // The plain "a" causes the default output groups to be overridden.
    assertThat(outputGroups).containsExactly("a", "b");
  }

  @Test
  public void testDetermineOutputGroupsIgnoresUnknownGroup() {
    Set<String> outputGroups =
        determineOutputGroups(ImmutableSet.of("x", "y", "z"), asList("-foo"), ValidationMode.OFF);
    // "foo" doesn't exist, but that shouldn't be a problem.
    assertThat(outputGroups).containsExactly("x", "y", "z");
  }

  @Test
  public void testDetermineOutputGroupsRemovesPreviouslyAddedGroup() {
    Set<String> outputGroups;
    outputGroups =
        determineOutputGroups(
            ImmutableSet.of("x", "y", "z"), asList("+a", "-a"), ValidationMode.OFF);
    assertThat(outputGroups).containsExactly("x", "y", "z");

    // Order matters here.
    outputGroups =
        determineOutputGroups(
            ImmutableSet.of("x", "y", "z"), asList("-a", "+a"), ValidationMode.OFF);
    assertThat(outputGroups).containsExactly("x", "y", "z", "a");
  }

  @Test
  public void testDetermineOutputGroupsContainsValidationGroup() {
    Set<String> outputGroups =
        determineOutputGroups(
            ImmutableSet.of("x", "y", "z"), asList(), ValidationMode.OUTPUT_GROUP);
    assertThat(outputGroups).containsExactly("x", "y", "z", OutputGroupInfo.VALIDATION);
  }

  @Test
  public void testDetermineOutputGroupsContainsValidationGroupAfterOverride() {
    Set<String> outputGroups =
        determineOutputGroups(
            ImmutableSet.of("x", "y", "z"), asList("foo"), ValidationMode.OUTPUT_GROUP);
    assertThat(outputGroups).containsExactly("foo", OutputGroupInfo.VALIDATION);
  }

  @Test
  public void testDetermineOutputGroupsContainsValidationGroupAfterAdd() {
    Set<String> outputGroups =
        determineOutputGroups(
            ImmutableSet.of("x", "y", "z"), asList("+a"), ValidationMode.OUTPUT_GROUP);
    assertThat(outputGroups).containsExactly("x", "y", "z", "a", OutputGroupInfo.VALIDATION);
  }

  @Test
  public void testDetermineOutputGroupsContainsValidationGroupAfterRemove() {
    Set<String> outputGroups =
        determineOutputGroups(
            ImmutableSet.of("x", "y", "z"), asList("-x"), ValidationMode.OUTPUT_GROUP);
    assertThat(outputGroups).containsExactly("y", "z", OutputGroupInfo.VALIDATION);
  }

  @Test
  public void testDetermineOutputGroupsContainsValidationGroupDespiteRemove() {
    Set<String> outputGroups =
        determineOutputGroups(
            ImmutableSet.of("x", "y", "z"),
            asList("-" + OutputGroupInfo.VALIDATION),
            ValidationMode.OUTPUT_GROUP);
    assertThat(outputGroups).containsExactly("x", "y", "z", OutputGroupInfo.VALIDATION);
  }

  @Test
  public void testDetermineOutputGroupsContainsTopLevelValidationGroup() {
    Set<String> outputGroups =
        determineOutputGroups(
            ImmutableSet.of("x", "y", "z"),
            asList("-" + OutputGroupInfo.VALIDATION_TOP_LEVEL),
            ValidationMode.ASPECT);
    assertThat(outputGroups).containsExactly("x", "y", "z", OutputGroupInfo.VALIDATION_TOP_LEVEL);
  }

  @Test
  public void testExtraDefaultOutputGroupsAreAddedToDefaults() {
    Set<String> outputGroups =
        determineOutputGroups(
            /* outputGroups= */ asList(),
            /* extraDefaultOutputGroups= */ asList("a", "b"),
            ValidationMode.OFF);
    assertThat(outputGroups).containsExactlyElementsIn(withDefaultGroups("a", "b"));
  }

  @Test
  public void testExtraDefaultOutputGroupsSurviveAddition() {
    Set<String> outputGroups =
        determineOutputGroups(
            /* outputGroups= */ asList("+c"),
            /* extraDefaultOutputGroups= */ asList("a"),
            ValidationMode.OFF);
    assertThat(outputGroups).containsExactlyElementsIn(withDefaultGroups("a", "c"));
  }

  @Test
  public void testExtraDefaultOutputGroupsCanBeSubtracted() {
    Set<String> outputGroups =
        determineOutputGroups(
            /* outputGroups= */ asList("-a"),
            /* extraDefaultOutputGroups= */ asList("a", "b"),
            ValidationMode.OFF);
    assertThat(outputGroups).containsExactlyElementsIn(withDefaultGroups("b"));
  }

  @Test
  public void testExtraDefaultOutputGroupsDroppedByOverride() {
    Set<String> outputGroups =
        determineOutputGroups(
            /* outputGroups= */ asList("foo", "+c"),
            /* extraDefaultOutputGroups= */ asList("a", "b"),
            ValidationMode.OUTPUT_GROUP);
    // The plain "foo" overrides the default set, including the extra default output groups, but
    // explicit "+" additions and the validation group are kept.
    assertThat(outputGroups).containsExactly("foo", "c", OutputGroupInfo.VALIDATION);
  }

  private static ImmutableSet<String> withDefaultGroups(String... groups) {
    return ImmutableSet.<String>builder()
        .addAll(OutputGroupInfo.DEFAULT_GROUPS)
        .add(groups)
        .build();
  }
}
