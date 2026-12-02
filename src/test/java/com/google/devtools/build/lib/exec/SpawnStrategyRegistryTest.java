// Copyright 2018 The Bazel Authors. All Rights Reserved.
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
package com.google.devtools.build.lib.exec;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.actions.ActionContext;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.DynamicStrategyRegistry.DynamicMode;
import com.google.devtools.build.lib.actions.ExecutionRequirements;
import com.google.devtools.build.lib.actions.ResourceSet;
import com.google.devtools.build.lib.actions.SandboxedSpawnStrategy;
import com.google.devtools.build.lib.actions.SimpleSpawn;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.actions.SpawnStrategy;
import com.google.devtools.build.lib.analysis.platform.PlatformInfo;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.exec.util.FakeOwner;
import com.google.devtools.build.lib.runtime.proto.MnemonicPolicy;
import com.google.devtools.build.lib.runtime.proto.StrategyPolicy;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.util.RegexFilter;
import java.util.List;
import javax.annotation.Nullable;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for SpawnStrategyRegistry. */
@RunWith(JUnit4.class)
public class SpawnStrategyRegistryTest {

  private static final RegexFilter ELLO_MATCHER =
      new RegexFilter(ImmutableList.of("ello"), ImmutableList.of());
  private static final RegexFilter LLO_MATCHER =
      new RegexFilter(ImmutableList.of("llo"), ImmutableList.of());

  private static void noopEventHandler(Event event) {}

  @Test
  public void testRegistration() throws Exception {
    NoopStrategy strategy = new NoopStrategy("");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy, "foo")
            .setDefaultStrategies(ImmutableList.of("foo"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("", ""),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy);
  }

  @Test
  public void testMnemonicFilter() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .addMnemonicFilter("mnem", ImmutableList.of("bar", "foo"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("mnem", ""),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy2, strategy1);
  }

  @Test
  public void testStrategyPolicyAppliedToPerMnemonicStrategies() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    StrategyPolicy strategyPolicyProto =
        StrategyPolicy.newBuilder()
            .setMnemonicPolicy(MnemonicPolicy.newBuilder().addDefaultAllowlist("foo"))
            .build();

    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder(strategyPolicyProto)
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .addMnemonicFilter("some-mnemonic", ImmutableList.of("bar", "foo"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("some-mnemonic", ""),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy1);
  }

  @Test
  public void strategyPolicyAppliedToPerDefaulttrategies() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    StrategyPolicy strategyPolicyProto =
        StrategyPolicy.newBuilder()
            .setMnemonicPolicy(MnemonicPolicy.newBuilder().addDefaultAllowlist("foo"))
            .build();
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder(strategyPolicyProto)
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .build();

    List<? extends SpawnStrategy> strategies =
        strategyRegistry.getStrategies(
            createSpawnWithMnemonicAndDescription("some-mnemonic", ""),
            SpawnStrategyRegistryTest::noopEventHandler);

    assertThat(strategies).containsExactly(strategy1);
  }

  @Test
  public void strategyPolicyAppliedToRegexpFilter_sanitizeStrategy() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    StrategyPolicy strategyPolicyProto =
        StrategyPolicy.newBuilder()
            .setMnemonicPolicy(MnemonicPolicy.newBuilder().addDefaultAllowlist("foo"))
            .build();
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder(strategyPolicyProto)
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("foo", "bar"))
            .build();

    List<? extends SpawnStrategy> strategies =
        strategyRegistry.getStrategies(
            createSpawnWithMnemonicAndDescription("regex-mnemonic", "hello"),
            SpawnStrategyRegistryTest::noopEventHandler);

    assertThat(strategies).containsExactly(strategy1);
  }

  @Test
  public void strategyPolicyAppliedToRegexpFilter_fallbackToDefaultStrategy() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    NoopStrategy strategy3 = new NoopStrategy("3");
    StrategyPolicy strategyPolicyProto =
        StrategyPolicy.newBuilder()
            .setMnemonicPolicy(
                MnemonicPolicy.newBuilder().addAllDefaultAllowlist(ImmutableList.of("foo", "baz")))
            .build();
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder(strategyPolicyProto)
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .registerStrategy(strategy3, "baz")
            .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("foo"))
            .addDescriptionFilter(LLO_MATCHER, ImmutableList.of("bar"))
            .addMnemonicFilter("regex-mnemonic", ImmutableList.of("baz"))
            .build();

    List<? extends SpawnStrategy> strategies =
        strategyRegistry.getStrategies(
            createSpawnWithMnemonicAndDescription("regex-mnemonic", "hello"),
            SpawnStrategyRegistryTest::noopEventHandler);

    assertThat(strategies).containsExactly(strategy3);
  }

  @Test
  public void testLaterStrategyOverridesEarlier() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "foo")
            .addMnemonicFilter("mnem", ImmutableList.of("foo"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("mnem", ""),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy2);
  }

  @Test
  public void testDescriptionFilter() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("bar", "foo"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("", "hello"),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy2, strategy1);
  }

  @Test
  public void testDescriptionHasPrecedenceOverMnemonic() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .addMnemonicFilter("mnem", ImmutableList.of("foo"))
            .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("bar"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("mnem", "hello"),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy2);
  }

  @Test
  public void testMultipleMnemonicFilter() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .addMnemonicFilter("mnem", ImmutableList.of("foo"))
            .addMnemonicFilter("mnem", ImmutableList.of("bar"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("mnem", ""),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy2);
  }

  /** If an action matches multiple filters, the latter one gets the priority. */
  @Test
  public void testMultipleDescriptionFilter() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("foo"))
            .addDescriptionFilter(LLO_MATCHER, ImmutableList.of("bar"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("", "hello"),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy2);
  }

  /**
   * This demonstrate that the latter description filter overrides preceding one of same regexp.
   * filter=val_1 filter=val_2 is equivalent to filter=val_2
   */
  @Test
  public void testDuplicatedDescriptionFilter() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("foo"))
            .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("bar"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("", "hello"),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy2);
  }

  @Test
  public void testPlatformFilter() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .addExecPlatformFilter(
                PlatformInfo.EMPTY_PLATFORM_INFO.label(), ImmutableList.of("foo"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("", ""),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy1);
  }

  /** Tests that platform filters not affect the strategy ordering. */
  @Test
  public void testPlatformFilterOrder() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .addExecPlatformFilter(
                PlatformInfo.EMPTY_PLATFORM_INFO.label(), ImmutableList.of("bar", "foo"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("", ""),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy1, strategy2);
  }

  @Test
  public void testMultipleDefaultStrategies() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    NoopStrategy strategy3 = new NoopStrategy("3");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .registerStrategy(strategy3, "baz")
            .setDefaultStrategies(ImmutableList.of("foo", "baz"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("", ""),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy1, strategy3);
  }

  @Test
  public void testDefaultStrategiesIndependentOfFilters() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    NoopStrategy strategy3 = new NoopStrategy("3");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .registerStrategy(strategy3, "baz")
            .addMnemonicFilter("mnem", ImmutableList.of("bar"))
            .setDefaultStrategies(ImmutableList.of("foo", "baz"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("", ""),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy1, strategy3);

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("mnem", ""),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy2);
  }

  @Test
  public void testImplicitDefault() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("", ""),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy1, strategy2);
  }

  @Test
  public void testMnemonicStrategyNotPresent() {
    NoopStrategy strategy1 = new NoopStrategy("1");
    AbruptExitException exception =
        assertThrows(
            AbruptExitException.class,
            () ->
                SpawnStrategyRegistry.builder()
                    .registerStrategy(strategy1, "foo")
                    .addMnemonicFilter("mnem", ImmutableList.of("bar", "foo"))
                    .build());

    assertThat(exception).hasMessageThat().containsMatch("bar.*Valid.*foo");
  }

  /** Don't throw an error if any of the replaced strategies was not registered. */
  @Test
  public void testDescriptionStrategyReplacedNotPresent() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("bar", "foo"))
            .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("foo"))
            .build();

    assertThat(
            strategyRegistry.getStrategies(
                createSpawnWithMnemonicAndDescription("", "hello"),
                SpawnStrategyRegistryTest::noopEventHandler))
        .containsExactly(strategy1);
  }

  /** Throw error when some of strategies were not registered. */
  @Test
  public void testDescriptionStrategyNotPresent() {
    NoopStrategy strategy1 = new NoopStrategy("1");
    AbruptExitException exception =
        assertThrows(
            AbruptExitException.class,
            () ->
                SpawnStrategyRegistry.builder()
                    .registerStrategy(strategy1, "foo")
                    .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("bar", "foo"))
                    .build());

    assertThat(exception)
        .hasMessageThat()
        .containsMatch("'bar' was requested.*Valid values are: \\[foo\\]");
  }

  @Test
  public void testDescriptionStrategyAllNotPresent() {
    NoopStrategy strategy1 = new NoopStrategy("1");
    AbruptExitException exception =
        assertThrows(
            AbruptExitException.class,
            () ->
                SpawnStrategyRegistry.builder()
                    .registerStrategy(strategy1, "foo")
                    .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("bar", "food"))
                    .build());

    assertThat(exception).hasMessageThat().containsMatch("bar.*Valid.*foo");
  }

  @Test
  public void testDefaultStrategyNotPresent() {
    NoopStrategy strategy1 = new NoopStrategy("1");
    AbruptExitException exception =
        assertThrows(
            AbruptExitException.class,
            () ->
                SpawnStrategyRegistry.builder()
                    .registerStrategy(strategy1, "foo")
                    .setDefaultStrategies(ImmutableList.of("bar"))
                    .build());

    assertThat(exception).hasMessageThat().containsMatch("bar.*Valid.*foo");
  }

  @Test
  public void testDynamicStrategies() throws Exception {
    NoopStrategy strategy1 = new NoopSandboxedStrategy("1");
    NoopStrategy strategy2 = new NoopSandboxedStrategy("2");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .addDynamicLocalStrategies(ImmutableMap.of("mnem", ImmutableList.of("bar")))
            .addDynamicRemoteStrategies(ImmutableMap.of("mnem", ImmutableList.of("foo")))
            .build();

    assertThat(
            strategyRegistry.getDynamicSpawnActionContexts(
                createSpawnWithMnemonicAndDescription("mnem", ""), DynamicMode.REMOTE))
        .containsExactly(strategy1);
    assertThat(
            strategyRegistry.getDynamicSpawnActionContexts(
                createSpawnWithMnemonicAndDescription("mnem", ""), DynamicMode.LOCAL))
        .containsExactly(strategy2);
  }

  @Test
  public void testDynamicStrategyNotPresent() {
    NoopStrategy strategy1 = new NoopSandboxedStrategy("1");
    AbruptExitException exception =
        assertThrows(
            AbruptExitException.class,
            () ->
                SpawnStrategyRegistry.builder()
                    .registerStrategy(strategy1, "foo")
                    .addDynamicLocalStrategies(ImmutableMap.of("mnem", ImmutableList.of("bar")))
                    .build());

    assertThat(exception).hasMessageThat().containsMatch("bar.*Valid.*foo");
  }

  @Test
  public void testDynamicStrategyNotSandboxed() {
    NoopStrategy strategy1 = new NoopStrategy("1");
    AbruptExitException exception =
        assertThrows(
            AbruptExitException.class,
            () ->
                SpawnStrategyRegistry.builder()
                    .registerStrategy(strategy1, "foo")
                    .addDynamicLocalStrategies(ImmutableMap.of("mnem", ImmutableList.of("foo")))
                    .build());

    assertThat(exception).hasMessageThat().containsMatch("sandboxed strategy");
  }

  @Test
  public void testDynamicStrategiesHonorStrategyPolicy() throws Exception {
    NoopStrategy remoteStrategy = new NoopSandboxedStrategy("remote");
    NoopStrategy localStrategy = new NoopSandboxedStrategy("local");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder(
                StrategyPolicy.newBuilder()
                    .setDynamicRemotePolicy(
                        MnemonicPolicy.newBuilder().addDefaultAllowlist("remote"))
                    .setDynamicLocalPolicy(MnemonicPolicy.newBuilder().addDefaultAllowlist("local"))
                    .build())
            .registerStrategy(remoteStrategy, "remote")
            .registerStrategy(localStrategy, "local")
            // Pointlessly register both strategies in order to test that policy filters them.
            .addDynamicLocalStrategies(ImmutableMap.of("mnem", ImmutableList.of("remote", "local")))
            .addDynamicRemoteStrategies(
                ImmutableMap.of("mnem", ImmutableList.of("remote", "local")))
            .build();

    assertThat(
            strategyRegistry.getDynamicSpawnActionContexts(
                createSpawnWithMnemonicAndDescription("mnem", ""), DynamicMode.REMOTE))
        .containsExactly(remoteStrategy);
    assertThat(
            strategyRegistry.getDynamicSpawnActionContexts(
                createSpawnWithMnemonicAndDescription("mnem", ""), DynamicMode.LOCAL))
        .containsExactly(localStrategy);
  }

  @Test
  public void testRemoteLocalFallback() throws Exception {
    NoopAbstractStrategy strategy1 = new NoopAbstractStrategy("1");
    NoopAbstractStrategy strategy2 = new NoopAbstractStrategy("2");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "foo")
            .registerStrategy(strategy2, "bar")
            .setRemoteLocalFallbackStrategyIdentifier("bar")
            .build();

    assertThat(
            strategyRegistry.getRemoteLocalFallbackStrategy(
                createSpawnWithMnemonicAndDescription("", "")))
        .isEqualTo(strategy2);
  }

  @Test
  public void testRemoteLocalFallbackNotPresent() {
    NoopStrategy strategy1 = new NoopStrategy("1");
    AbruptExitException exception =
        assertThrows(
            AbruptExitException.class,
            () ->
                SpawnStrategyRegistry.builder()
                    .registerStrategy(strategy1, "foo")
                    .setRemoteLocalFallbackStrategyIdentifier("bar")
                    .build());

    assertThat(exception).hasMessageThat().containsMatch("bar.*Valid.*foo");
  }

  @Test
  public void testRemoteLocalFallbackNotRegistered() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder().registerStrategy(strategy1, "foo").build();

    assertThat(
            strategyRegistry.getRemoteLocalFallbackStrategy(
                createSpawnWithMnemonicAndDescription("", "")))
        .isNull();
  }

  @Test
  public void testNotifyUsed() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    NoopStrategy strategy3 = new NoopStrategy("3");
    NoopAbstractStrategy strategy4 = new NoopAbstractStrategy("4");
    NoopStrategy strategy5 = new NoopSandboxedStrategy("5");
    NoopStrategy strategy6 = new NoopSandboxedStrategy("6");
    NoopStrategy strategy7 = new NoopStrategy("7");
    NoopStrategy strategy8 = new NoopStrategy("8");
    NoopStrategy strategy9 = new NoopStrategy("9");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "1")
            .registerStrategy(strategy2, "2")
            .registerStrategy(strategy3, "3")
            .registerStrategy(strategy7, "4") // no notification: identifier is overridden
            .registerStrategy(strategy4, "4")
            .registerStrategy(strategy5, "5") // no notification: dynamic strategies are separate
            .registerStrategy(strategy6, "6") // no notification: dynamic strategies are separate
            .registerStrategy(strategy8, "8") // no notification: never referenced
            .registerStrategy(strategy9, "9") // no notification: reference overridden
            .addMnemonicFilter("mnem", ImmutableList.of("1"))
            .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("2"))
            .setDefaultStrategies(ImmutableList.of("9"))
            .setDefaultStrategies(ImmutableList.of("3"))
            .setRemoteLocalFallbackStrategyIdentifier("4")
            .addDynamicLocalStrategies(ImmutableMap.of("oy", ImmutableList.of("5")))
            .addDynamicRemoteStrategies(ImmutableMap.of("oy", ImmutableList.of("6")))
            .build();

    strategyRegistry.notifyUsed(null);

    assertThat(strategy1.usedCalled).isEqualTo(1);
    assertThat(strategy2.usedCalled).isEqualTo(1);
    assertThat(strategy3.usedCalled).isEqualTo(1);
    assertThat(strategy4.usedCalled).isEqualTo(1);

    assertThat(strategy5.usedCalled).isEqualTo(0);
    assertThat(strategy6.usedCalled).isEqualTo(0);
    assertThat(strategy7.usedCalled).isEqualTo(0);
    assertThat(strategy8.usedCalled).isEqualTo(0);
    assertThat(strategy9.usedCalled).isEqualTo(0);
  }

  @Test
  public void testNotifyUsedDynamic() throws Exception {
    NoopStrategy strategy1 = new NoopStrategy("1");
    NoopStrategy strategy2 = new NoopStrategy("2");
    NoopStrategy strategy3 = new NoopStrategy("3");
    NoopAbstractStrategy strategy4 = new NoopAbstractStrategy("4");
    NoopStrategy strategy5 = new NoopSandboxedStrategy("5");
    NoopStrategy strategy6 = new NoopSandboxedStrategy("6");
    NoopStrategy strategy7 = new NoopStrategy("7");
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(strategy1, "1") // no notification: regular strategies are separate
            .registerStrategy(strategy2, "2") // no notification: regular strategies are separate
            .registerStrategy(strategy3, "3") // no notification: regular strategies are separate
            .registerStrategy(strategy4, "4") // no notification: regular strategies are separate
            .registerStrategy(strategy5, "5")
            .registerStrategy(strategy6, "6")
            .registerStrategy(strategy7, "7") // no notification: reference overridden
            .addMnemonicFilter("mnem", ImmutableList.of("1"))
            .addDescriptionFilter(ELLO_MATCHER, ImmutableList.of("2"))
            .setDefaultStrategies(ImmutableList.of("3"))
            .setRemoteLocalFallbackStrategyIdentifier("4")
            .addDynamicLocalStrategies(ImmutableMap.of("oy", ImmutableList.of("7")))
            .addDynamicLocalStrategies(ImmutableMap.of("oy", ImmutableList.of("5")))
            .addDynamicRemoteStrategies(ImmutableMap.of("oy", ImmutableList.of("6")))
            .build();

    strategyRegistry.notifyUsedDynamic(null);

    assertThat(strategy1.usedCalled).isEqualTo(0);
    assertThat(strategy2.usedCalled).isEqualTo(0);
    assertThat(strategy3.usedCalled).isEqualTo(0);
    assertThat(strategy4.usedCalled).isEqualTo(0);

    assertThat(strategy5.usedCalled).isEqualTo(1);
    assertThat(strategy6.usedCalled).isEqualTo(1);

    assertThat(strategy7.usedCalled).isEqualTo(0);
  }

  @Test
  public void forceExclusiveIfLocalTestsInParallel_localOnlyTestRunnerStrategy_returnsFalse()
      throws Exception {
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(new NoopStrategy("local"), "local")
            .addMnemonicFilter("TestRunner", ImmutableList.of("local"))
            .build();

    assertThat(strategyRegistry.forceExclusiveIfLocalTestsInParallel()).isFalse();
  }

  @Test
  public void forceExclusiveIfLocalTestsInParallel_remoteCapableTestRunnerStrategy_returnsTrue()
      throws Exception {
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(new ForceExclusiveIfLocalInParallelStrategy("remote"), "remote")
            .addMnemonicFilter("TestRunner", ImmutableList.of("remote"))
            .build();

    assertThat(strategyRegistry.forceExclusiveIfLocalTestsInParallel()).isTrue();
  }

  @Test
  public void forceExclusiveIfLocalTestsInParallel_consultsDefaultStrategies() throws Exception {
    // No mnemonic filter for "TestRunner", so the implicit default strategies are consulted.
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(new ForceExclusiveIfLocalInParallelStrategy("remote"), "remote")
            .build();

    assertThat(strategyRegistry.forceExclusiveIfLocalTestsInParallel()).isTrue();
  }

  @Test
  public void forceExclusiveIfLocalTestsInParallel_consultsDynamicRemoteBranch_returnsTrue()
      throws Exception {
    // Under --strategy=TestRunner=dynamic the regular strategy does not opt in, but the remote
    // branch of dynamic execution does. The registry must consult it.
    SpawnStrategyRegistry strategyRegistry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(new NoopSandboxedStrategy("local"), "local")
            .registerStrategy(
                new ForceExclusiveIfLocalInParallelSandboxedStrategy("remote"), "remote")
            .addMnemonicFilter("TestRunner", ImmutableList.of("local"))
            .addDynamicLocalStrategies(ImmutableMap.of("TestRunner", ImmutableList.of("local")))
            .addDynamicRemoteStrategies(ImmutableMap.of("TestRunner", ImmutableList.of("remote")))
            .build();

    assertThat(strategyRegistry.forceExclusiveIfLocalTestsInParallel()).isTrue();
  }

  @Test
  public void markedWorkerWithoutOptInCannotRunLocally() throws Exception {
    NoopStrategy worker = new NoopStrategy("worker");
    NoopStrategy local = new NoopStrategy("local");
    NoopStrategy remote = new NoopStrategy("remote");
    SpawnStrategyRegistry registry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(worker, "worker")
            .registerStrategy(local, "local")
            .registerStrategy(remote, "remote")
            .setDefaultStrategies(ImmutableList.of("worker", "local", "remote"))
            .build();
    Spawn marked =
        createSpawnWithExecutionInfo(
            ImmutableMap.of(
                ExecutionRequirements.SUPPORTS_WORKERS, "1",
                "supports-darwin-clone-private-worker-bootstrap", "1",
                "requires-worker-protocol", "proto"),
            "JsAction",
            "");

    assertThat(registry.getStrategies(marked, null)).containsExactly(remote);
    assertThat(registry.getStrategies(createWorkerSpawn(), null))
        .containsExactly(worker, local, remote)
        .inOrder();
  }

  @Test
  public void markedWorkerOptInFiltersLocalAndRestrictsStaging() throws Exception {
    NoopStrategy worker = new NoopStrategy("worker");
    NoopStrategy local = new NoopStrategy("local");
    NoopStrategy darwin = new NoopStrategy("darwin");
    NoopStrategy remote = new NoopStrategy("remote");
    SpawnStrategyRegistry registry =
        SpawnStrategyRegistry.builder()
            .guardMarkedDarwinCloneWorkers()
            .registerStrategy(worker, "worker")
            .registerStrategy(local, "local")
            .registerStrategy(darwin, "darwin-sandbox")
            .registerStrategy(remote, "remote")
            .setDefaultStrategies(ImmutableList.of("worker", "local", "darwin-sandbox", "remote"))
            .build();
    Spawn marked =
        createSpawnWithExecutionInfo(
            ImmutableMap.of(
                ExecutionRequirements.SUPPORTS_WORKERS, "1",
                "supports-darwin-clone-private-worker-bootstrap", "1",
                "requires-worker-protocol", "proto"),
            "JsAction",
            "");
    Spawn staging =
        createSpawnWithExecutionInfo(
            ImmutableMap.of("requires-darwin-clone-private-staging", "1"),
            "SWCCompile",
            "");

    assertThat(registry.getStrategies(marked, null))
        .containsExactly(worker, darwin, remote)
        .inOrder();
    assertThat(registry.getStrategies(staging, null)).containsExactly(darwin);
    assertThat(registry.getMarkedDarwinCloneStagingStrategy(marked, staging, null))
        .isSameInstanceAs(darwin);
    assertThat(registry.getStrategies(createWorkerSpawn(), null))
        .containsExactly(worker, local, darwin, remote)
        .inOrder();

    SpawnStrategyRegistry workerOnly =
        SpawnStrategyRegistry.builder()
            .guardMarkedDarwinCloneWorkers()
            .registerStrategy(worker, "worker")
            .registerStrategy(darwin, "darwin-sandbox")
            .addMnemonicFilter("SWCCompile", ImmutableList.of("worker"))
            .build();
    assertThat(workerOnly.getMarkedDarwinCloneStagingStrategy(marked, staging, null)).isNull();
  }

  @Test
  public void invalidStagingMarkerAndUnsafeFallbackAreRejected() throws Exception {
    NoopStrategy worker = new NoopStrategy("worker");
    NoopAbstractStrategy local = new NoopAbstractStrategy("local");
    SpawnStrategyRegistry registry =
        SpawnStrategyRegistry.builder()
            .guardDarwinCloneWorkers()
            .registerStrategy(worker, "worker")
            .registerStrategy(local, "local")
            .setRemoteLocalFallbackStrategyIdentifier("local")
            .build();
    Spawn invalid =
        createSpawnWithExecutionInfo(
            ImmutableMap.of("requires-darwin-clone-private-staging", "false"),
            "SWCCompile",
            "");

    assertThat(registry.getStrategies(invalid, null)).isEmpty();
    assertThat(registry.getRemoteLocalFallbackStrategy(invalid)).isNull();
    assertThat(registry.getRemoteLocalFallbackStrategy(createWorkerSpawn())).isNull();
  }

  @Test
  public void validStagingMarkerWithoutCloneGuardCannotFallBackToLocal() throws Exception {
    NoopAbstractStrategy local = new NoopAbstractStrategy("local");
    NoopStrategy darwin = new NoopStrategy("darwin");
    SpawnStrategyRegistry registry =
        SpawnStrategyRegistry.builder()
            .registerStrategy(local, "local")
            .registerStrategy(darwin, "darwin-sandbox")
            .setDefaultStrategies(ImmutableList.of("local", "darwin-sandbox"))
            .setRemoteLocalFallbackStrategyIdentifier("local")
            .build();
    Spawn marked =
        createSpawnWithExecutionInfo(
            ImmutableMap.of("requires-darwin-clone-private-staging", "1"), "SWCCompile", "");

    assertThat(registry.getStrategies(marked, null)).isEmpty();
    assertThat(registry.getRemoteLocalFallbackStrategy(marked)).isNull();
  }

  @Test
  public void malformedBootstrapMarkersAreRejectedEvenWhenOptInIsOff() throws Exception {
    NoopAbstractStrategy local = new NoopAbstractStrategy("local");
    SpawnStrategyRegistry unguarded =
        SpawnStrategyRegistry.builder().registerStrategy(local, "local").build();
    SpawnStrategyRegistry guarded =
        SpawnStrategyRegistry.builder()
            .guardMarkedDarwinCloneWorkers()
            .registerStrategy(local, "local")
            .build();
    for (String value : ImmutableList.of("false", "0", "")) {
      Spawn invalid =
          createSpawnWithExecutionInfo(
              ImmutableMap.of(
                  ExecutionRequirements.SUPPORTS_WORKERS, "1",
                  "supports-darwin-clone-private-worker-bootstrap", value),
              "JsAction",
              "");
      for (SpawnStrategyRegistry selected : ImmutableList.of(unguarded, guarded)) {
        assertThat(selected.getStrategies(invalid, null)).isEmpty();
        assertThat(selected.getDynamicSpawnActionContexts(invalid, DynamicMode.LOCAL)).isEmpty();
        assertThat(selected.getRemoteLocalFallbackStrategy(invalid)).isNull();
      }
    }
  }

  private static Spawn createSpawnWithMnemonicAndDescription(String mnemonic, String description) {
    return createSpawnWithExecutionInfo(ImmutableMap.of(), mnemonic, description);
  }

  private static Spawn createWorkerSpawn() {
    return createSpawnWithExecutionInfo(
        ImmutableMap.of(ExecutionRequirements.SUPPORTS_WORKERS, "1"), "JsAction", "");
  }

  private static Spawn createSpawnWithExecutionInfo(
      ImmutableMap<String, String> executionInfo, String mnemonic, String description) {
    return new SimpleSpawn(
        new FakeOwner(mnemonic, description, "//dummy:label"),
        ImmutableList.of(),
        ImmutableMap.of(),
        executionInfo,
        NestedSetBuilder.emptySet(Order.STABLE_ORDER),
        ImmutableSet.of(),
        ResourceSet.ZERO);
  }

  private static class NoopStrategy implements SpawnStrategy {

    private final String name;
    private int usedCalled = 0;

    private NoopStrategy(String name) {
      this.name = name;
    }

    @Override
    public ImmutableList<SpawnResult> exec(
        Spawn spawn, ActionExecutionContext actionExecutionContext) {
      throw new UnsupportedOperationException();
    }

    @Override
    public boolean canExec(Spawn spawn, ActionContext.ActionContextRegistry actionContextRegistry) {
      return false;
    }

    @Override
    public void usedContext(ActionContext.ActionContextRegistry actionContextRegistry) {
      usedCalled++;
    }

    @Override
    public String toString() {
      return "strategy" + name;
    }
  }

  private static class NoopSandboxedStrategy extends NoopStrategy
      implements SandboxedSpawnStrategy {

    private NoopSandboxedStrategy(String name) {
      super(name);
    }

    @Override
    public ImmutableList<SpawnResult> exec(
        Spawn spawn,
        ActionExecutionContext actionExecutionContext,
        @Nullable SandboxedSpawnStrategy.StopConcurrentSpawns stopConcurrentSpawns) {
      throw new UnsupportedOperationException();
    }
  }

  /** A strategy that opts "exclusive-if-local" tests into parallel execution, like remote. */
  private static class ForceExclusiveIfLocalInParallelStrategy extends NoopStrategy {

    private ForceExclusiveIfLocalInParallelStrategy(String name) {
      super(name);
    }

    @Override
    public boolean forceExclusiveIfLocalTestsInParallel() {
      return true;
    }
  }

  /** Sandboxed variant usable in the remote branch of dynamic execution. */
  private static class ForceExclusiveIfLocalInParallelSandboxedStrategy
      extends NoopSandboxedStrategy {

    private ForceExclusiveIfLocalInParallelSandboxedStrategy(String name) {
      super(name);
    }

    @Override
    public boolean forceExclusiveIfLocalTestsInParallel() {
      return true;
    }
  }

  private static class NoopAbstractStrategy extends AbstractSpawnStrategy {

    private final String name;
    private int usedCalled = 0;

    NoopAbstractStrategy(String name) {
      super(null, null);
      this.name = name;
    }

    @Override
    public void usedContext(ActionContext.ActionContextRegistry actionContextRegistry) {
      usedCalled++;
    }

    @Override
    public String toString() {
      return "strategy" + name;
    }
  }
}
