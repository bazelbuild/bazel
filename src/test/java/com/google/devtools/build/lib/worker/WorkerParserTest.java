// Copyright 2021 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.worker;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.actions.ExecutionRequirements.SUPPORTS_MULTIPLEX_SANDBOXING;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.CALLS_REAL_METHODS;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Maps;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.UserExecException;
import com.google.devtools.build.lib.exec.SpawnRunner.SpawnExecutionContext;
import com.google.devtools.build.lib.exec.local.LocalEnvProvider;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.common.options.Options;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.OptionsParsingException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link WorkerParser}. */
@RunWith(JUnit4.class)
public class WorkerParserTest {

  final FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);

  @Test
  public void workerKeyComputationCheck() {
    WorkerKey keyNomultiNoSandboxedNoDynamic =
        WorkerTestUtils.createWorkerKey(fs, false, false, false);
    assertThat(keyNomultiNoSandboxedNoDynamic.isMultiplex()).isFalse();
    assertThat(keyNomultiNoSandboxedNoDynamic.isSandboxed()).isFalse();
    assertThat(keyNomultiNoSandboxedNoDynamic.getWorkerTypeName()).isEqualTo("worker");

    WorkerKey keyMultiNoSandboxedNoDynamic =
        WorkerTestUtils.createWorkerKey(fs, true, false, false);
    assertThat(keyMultiNoSandboxedNoDynamic.isMultiplex()).isTrue();
    assertThat(keyMultiNoSandboxedNoDynamic.isSandboxed()).isFalse();
    assertThat(keyMultiNoSandboxedNoDynamic.getWorkerTypeName()).isEqualTo("multiplex-worker");

    WorkerKey keyNomultiSandboxedNoDynamic =
        WorkerTestUtils.createWorkerKey(fs, false, true, false);
    assertThat(keyNomultiSandboxedNoDynamic.isMultiplex()).isFalse();
    assertThat(keyNomultiSandboxedNoDynamic.isSandboxed()).isTrue();
    assertThat(keyNomultiSandboxedNoDynamic.getWorkerTypeName()).isEqualTo("worker");

    WorkerKey keyMultiSandboxedNoDynamic = WorkerTestUtils.createWorkerKey(fs, true, true, false);
    assertThat(keyMultiSandboxedNoDynamic.isMultiplex()).isTrue();
    assertThat(keyMultiSandboxedNoDynamic.isSandboxed()).isFalse();
    assertThat(keyMultiSandboxedNoDynamic.getWorkerTypeName()).isEqualTo("multiplex-worker");

    WorkerKey keyNomultiNoSandboxedDynamic =
        WorkerTestUtils.createWorkerKey(fs, false, false, true);
    assertThat(keyNomultiNoSandboxedDynamic.isMultiplex()).isFalse();
    assertThat(keyNomultiNoSandboxedDynamic.isSandboxed()).isTrue();
    assertThat(keyNomultiNoSandboxedDynamic.getWorkerTypeName()).isEqualTo("worker");

    WorkerKey keyMultiNoSandboxedDynamic = WorkerTestUtils.createWorkerKey(fs, true, false, true);
    assertThat(keyMultiNoSandboxedDynamic.isMultiplex()).isFalse();
    assertThat(keyMultiNoSandboxedDynamic.isSandboxed()).isTrue();
    assertThat(keyMultiNoSandboxedDynamic.getWorkerTypeName()).isEqualTo("worker");

    WorkerKey keyNomultiSandboxedDynamic = WorkerTestUtils.createWorkerKey(fs, false, true, true);
    assertThat(keyNomultiSandboxedDynamic.isMultiplex()).isFalse();
    assertThat(keyNomultiSandboxedDynamic.isSandboxed()).isTrue();
    assertThat(keyNomultiSandboxedDynamic.getWorkerTypeName()).isEqualTo("worker");

    WorkerKey keyMultiSandboxedDynamic = WorkerTestUtils.createWorkerKey(fs, true, true, true);
    assertThat(keyMultiSandboxedDynamic.isMultiplex()).isFalse();
    assertThat(keyMultiSandboxedDynamic.isSandboxed()).isTrue();
    assertThat(keyMultiSandboxedDynamic.getWorkerTypeName()).isEqualTo("worker");
  }

  @Test
  public void createWorkerKey_understandsMultiplexSandboxing() {
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    options.setMultiplexSandboxing(false);
    options.setWorkerMultiplex(true);

    WorkerKey keyNoMultiplexSandboxing =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Nom", false);
    assertThat(keyNoMultiplexSandboxing.isMultiplex()).isTrue();
    assertThat(keyNoMultiplexSandboxing.isSandboxed()).isFalse();
    assertThat(keyNoMultiplexSandboxing.getWorkerTypeName()).isEqualTo("multiplex-worker");

    WorkerKey keyForcedSandboxedDynamic =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Nom", true);
    assertThat(keyForcedSandboxedDynamic.isMultiplex()).isFalse();
    assertThat(keyForcedSandboxedDynamic.isSandboxed()).isTrue();
    assertThat(keyForcedSandboxedDynamic.getWorkerTypeName()).isEqualTo("worker");

    WorkerKey keyForcedeMultiplexSandboxing =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Nom", true, SUPPORTS_MULTIPLEX_SANDBOXING);
    assertThat(keyForcedeMultiplexSandboxing.isMultiplex()).isFalse();
    assertThat(keyForcedeMultiplexSandboxing.isSandboxed()).isTrue();
    assertThat(keyForcedeMultiplexSandboxing.getWorkerTypeName()).isEqualTo("worker");

    options.setMultiplexSandboxing(true);

    WorkerKey keyBaseMultiplexNoSandbox =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Nom", false);
    assertThat(keyBaseMultiplexNoSandbox.isMultiplex()).isTrue();
    assertThat(keyBaseMultiplexNoSandbox.isSandboxed()).isFalse();
    assertThat(keyBaseMultiplexNoSandbox.getWorkerTypeName()).isEqualTo("multiplex-worker");

    WorkerKey keyBaseMultiplexSandboxing =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Nom", false, SUPPORTS_MULTIPLEX_SANDBOXING);
    assertThat(keyBaseMultiplexSandboxing.isMultiplex()).isTrue();
    assertThat(keyBaseMultiplexSandboxing.isSandboxed()).isTrue();
    assertThat(keyBaseMultiplexSandboxing.getWorkerTypeName()).isEqualTo("multiplex-worker");

    WorkerKey keyDynamicMultiplexSandboxing =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Nom", true, SUPPORTS_MULTIPLEX_SANDBOXING);
    assertThat(keyDynamicMultiplexSandboxing.isMultiplex()).isTrue();
    assertThat(keyDynamicMultiplexSandboxing.isSandboxed()).isTrue();
    assertThat(keyDynamicMultiplexSandboxing.getWorkerTypeName()).isEqualTo("multiplex-worker");
  }

  private static WorkerOptions parseWorkerOptions(String... args) throws OptionsParsingException {
    OptionsParser parser = OptionsParser.builder().optionsClasses(WorkerOptions.class).build();
    parser.parse(args);
    return parser.getOptions(WorkerOptions.class);
  }

  @Test
  public void workerSandboxing_legacyBooleanFormsStillParse() throws Exception {
    // Bare flag and --no prefix keep working (backwards compatible with the old boolean option).
    assertThat(parseWorkerOptions("--worker_sandboxing").getWorkerSandboxingMap())
        .containsExactly("", true);
    assertThat(parseWorkerOptions("--noworker_sandboxing").getWorkerSandboxingMap())
        .containsExactly("", false);
    assertThat(parseWorkerOptions("--worker_sandboxing=yes").getWorkerSandboxingMap())
        .containsExactly("", true);
    assertThat(parseWorkerOptions("--worker_sandboxing=no").getWorkerSandboxingMap())
        .containsExactly("", false);
  }

  @Test
  public void workerSandboxing_perMnemonicFormsParse() throws Exception {
    assertThat(
            parseWorkerOptions("--worker_sandboxing", "--worker_sandboxing=Javac=no")
                .getWorkerSandboxingMap())
        .containsExactly("", true, "Javac", false);
    assertThat(
            parseWorkerOptions(
                    "--worker_sandboxing", "--worker_sandboxing=Javac=no", "--worker_sandboxing")
                .getWorkerSandboxingMap())
        .containsExactly("", true);
    // Later mnemonic-specific values override earlier ones for that mnemonic.
    assertThat(
            parseWorkerOptions("--worker_sandboxing=Javac=yes", "--worker_sandboxing=Javac=no")
                .getWorkerSandboxingMap())
        .containsExactly("Javac", false);
  }

  @Test
  public void workerSandboxing_invalidAssignmentsThrow() {
    assertThrows(
        OptionsParsingException.class, () -> parseWorkerOptions("--worker_sandboxing=Javac"));
    assertThrows(
        OptionsParsingException.class,
        () -> parseWorkerOptions("--worker_sandboxing=Javac=foo=bar"));
  }

  @Test
  public void workerSandboxing_defaultsToEmptyMap() throws Exception {
    assertThat(parseWorkerOptions().getWorkerSandboxingMap()).isEmpty();
  }

  @Test
  public void workerIdleTimeout_parsesGlobalAndPerMnemonicValues() throws Exception {
    assertThat(
            parseWorkerOptions(
                    "--experimental_worker_idle_timeout_secs=30",
                    "--experimental_worker_idle_timeout_secs=Javac=10")
                .getWorkerIdleTimeoutSecsMap())
        .containsExactly("", 30, "Javac", 10);
  }

  @Test
  public void workerIdleTimeout_laterValuesOverrideEarlierValues() throws Exception {
    assertThat(
            parseWorkerOptions(
                    "--experimental_worker_idle_timeout_secs=Javac=10",
                    "--experimental_worker_idle_timeout_secs=Javac=20")
                .getWorkerIdleTimeoutSecsMap())
        .containsExactly("Javac", 20);
    assertThat(
            parseWorkerOptions(
                    "--experimental_worker_idle_timeout_secs=30",
                    "--experimental_worker_idle_timeout_secs=Javac=10",
                    "--experimental_worker_idle_timeout_secs=60")
                .getWorkerIdleTimeoutSecsMap())
        .containsExactly("", 60);
  }

  @Test
  public void workerIdleTimeout_zeroDisablesTimeout() throws Exception {
    assertThat(
            parseWorkerOptions("--experimental_worker_idle_timeout_secs=0")
                .getWorkerIdleTimeoutSecsMap())
        .containsExactly("", 0);
  }

  @Test
  public void workerIdleTimeout_rejectsInvalidValues() {
    assertThrows(
        OptionsParsingException.class,
        () -> parseWorkerOptions("--experimental_worker_idle_timeout_secs=-1"));
    assertThrows(
        OptionsParsingException.class,
        () -> parseWorkerOptions("--experimental_worker_idle_timeout_secs=Javac=invalid"));
    assertThrows(
        OptionsParsingException.class,
        () -> parseWorkerOptions("--experimental_worker_idle_timeout_secs=auto"));
    assertThrows(
        OptionsParsingException.class,
        () -> parseWorkerOptions("--experimental_worker_idle_timeout_secs=Javac=HOST_CPUS"));
  }

  @Test
  public void workerIdleTimeout_defaultsToEmptyMap() throws Exception {
    assertThat(parseWorkerOptions().getWorkerIdleTimeoutSecsMap()).isEmpty();
  }

  @Test
  public void createWorkerKey_perMnemonicSandboxingOverridesGlobalDefault() {
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    options.setWorkerMultiplex(false);
    // Global default sandboxed, but disabled for the "Foo" mnemonic.
    options.setWorkerSandboxing(
        ImmutableList.of(Maps.immutableEntry("", true), Maps.immutableEntry("Foo", false)));

    WorkerKey fooKey =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Foo", /* dynamic= */ false);
    assertThat(fooKey.isSandboxed()).isFalse();

    WorkerKey barKey =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Bar", /* dynamic= */ false);
    assertThat(barKey.isSandboxed()).isTrue();
  }

  @Test
  public void createWorkerKey_laterGlobalSandboxingOverridesEarlierPerMnemonicValue()
      throws Exception {
    WorkerOptions options =
        parseWorkerOptions(
            "--worker_sandboxing", "--worker_sandboxing=Javac=no", "--worker_sandboxing");
    options.setWorkerMultiplex(false);

    WorkerKey javacKey =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Javac", /* dynamic= */ false);
    assertThat(javacKey.isSandboxed()).isTrue();

    WorkerKey otherKey =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Other", /* dynamic= */ false);
    assertThat(otherKey.isSandboxed()).isTrue();
  }

  @Test
  public void createWorkerKey_perMnemonicSandboxingEnablesForSingleMnemonic() {
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    options.setWorkerMultiplex(false);
    // Global default unsandboxed, but enabled for the "Foo" mnemonic.
    options.setWorkerSandboxing(
        ImmutableList.of(Maps.immutableEntry("", false), Maps.immutableEntry("Foo", true)));

    WorkerKey fooKey =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Foo", /* dynamic= */ false);
    assertThat(fooKey.isSandboxed()).isTrue();

    WorkerKey barKey =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Bar", /* dynamic= */ false);
    assertThat(barKey.isSandboxed()).isFalse();
  }

  @Test
  public void createWorkerKey_perMnemonicSandboxingLastValueWins() {
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    options.setWorkerMultiplex(false);
    options.setWorkerSandboxing(
        ImmutableList.of(Maps.immutableEntry("Foo", true), Maps.immutableEntry("Foo", false)));

    WorkerKey fooKey =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Foo", /* dynamic= */ false);
    assertThat(fooKey.isSandboxed()).isFalse();
  }

  @Test
  public void createWorkerKey_perMnemonicSandboxingDoesNotOverrideDynamic() {
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    options.setWorkerMultiplex(false);
    // Even when sandboxing is disabled for the mnemonic, dynamic execution forces sandboxing.
    options.setWorkerSandboxing(ImmutableList.of(Maps.immutableEntry("Foo", false)));

    WorkerKey fooKey =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Foo", /* dynamic= */ true);
    assertThat(fooKey.isSandboxed()).isTrue();
  }

  @Test
  public void createWorkerKey_perMnemonicSandboxingDoesNotAffectMultiplexWorkers() {
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    options.setWorkerMultiplex(true);
    options.setWorkerSandboxing(ImmutableList.of(Maps.immutableEntry("Foo", true)));

    WorkerKey fooKey =
        WorkerTestUtils.createWorkerKeyWithRequirements(
            fs.getPath("/outputbase"), options, "Foo", /* dynamic= */ false);
    assertThat(fooKey.isMultiplex()).isTrue();
    assertThat(fooKey.isSandboxed()).isFalse();
  }

  @Test
  public void compute_cachesWorkerSandboxingMapAcrossWorkerKeys() throws Exception {
    WorkerOptions options = mock(WorkerOptions.class, CALLS_REAL_METHODS);
    when(options.getWorkerMultiplex()).thenReturn(false);
    when(options.getWorkerExtraFlags()).thenReturn(ImmutableList.of());
    when(options.getWorkerSandboxing())
        .thenReturn(
            ImmutableList.of(Maps.immutableEntry("Foo", true), Maps.immutableEntry("Bar", false)));

    AtomicInteger sandboxingMapCalls = new AtomicInteger();
    doAnswer(
            invocation -> {
              sandboxingMapCalls.incrementAndGet();
              return invocation.callRealMethod();
            })
        .when(options)
        .getWorkerSandboxingMap();

    WorkerParser parser =
        new WorkerParser(
            fs.getPath("/outputbase/execroot"),
            options,
            LocalEnvProvider.NOOP,
            /* binTools= */ null);
    SpawnExecutionContext context = mock(SpawnExecutionContext.class);
    when(context.getInputMetadataProvider()).thenReturn(mock(InputMetadataProvider.class));
    when(context.speculating()).thenReturn(false);

    WorkerKey fooKey = parser.compute(createWorkerSpawn("Foo"), context).getWorkerKey();
    WorkerKey barKey = parser.compute(createWorkerSpawn("Bar"), context).getWorkerKey();

    assertThat(fooKey.isSandboxed()).isTrue();
    assertThat(barKey.isSandboxed()).isFalse();
    assertThat(sandboxingMapCalls.get()).isEqualTo(1);
  }

  private static Spawn createWorkerSpawn(String mnemonic) {
    return WorkerTestUtils.createSpawn(
        ImmutableList.of("--foo", "@bar"),
        WorkerTestUtils.execRequirementsBuilder(mnemonic).buildOrThrow());
  }

  @Test
  public void splitSpawnArgsIntoWorkerArgsAndFlagFiles_splitsArgsBasicCase()
      throws UserExecException {
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    options.setWorkerExtraFlags(ImmutableList.of());
    WorkerParser parser = new WorkerParser(null, options, null, null);

    Spawn spawn = WorkerTestUtils.createSpawn(ImmutableList.of("--foo", "@bar"), ImmutableMap.of());
    List<String> flagFiles = new ArrayList<>();
    ImmutableList<String> args = parser.splitSpawnArgsIntoWorkerArgsAndFlagFiles(spawn, flagFiles);
    assertThat(args).containsExactly("--foo", "--persistent_worker").inOrder();
    assertThat(flagFiles).containsExactly("@bar");
  }

  @Test
  public void splitSpawnArgsIntoWorkerArgsAndFlagFiles_addsExtras() throws UserExecException {
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    options.setWorkerExtraFlags(
        ImmutableList.of(
            Maps.immutableEntry("Null", "--qux"),
            Maps.immutableEntry("Other action", "--should_not_appear"),
            Maps.immutableEntry("Null", "--quxify")));
    WorkerParser parser = new WorkerParser(null, options, null, null);
    Spawn spawn = WorkerTestUtils.createSpawn(ImmutableList.of("--foo", "@bar"), ImmutableMap.of());

    List<String> flagFiles = new ArrayList<>();
    ImmutableList<String> args = parser.splitSpawnArgsIntoWorkerArgsAndFlagFiles(spawn, flagFiles);

    assertThat(args).containsExactly("--foo", "--persistent_worker", "--qux", "--quxify").inOrder();
    assertThat(flagFiles).containsExactly("@bar");
  }

  @Test
  public void splitSpawnArgsIntoWorkerArgsAndFlagFiles_addsFlagFiles() throws UserExecException {
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    options.setWorkerExtraFlags(ImmutableList.of());
    options.setStrictFlagfiles(false);
    WorkerParser parser = new WorkerParser(null, options, null, null);
    Spawn spawn =
        WorkerTestUtils.createSpawn(
            ImmutableList.of("--foo", "--flagfile=bar", "@@escaped", "@bar", "@bartoo", "--final"),
            ImmutableMap.of());

    List<String> flagFiles = new ArrayList<>();
    ImmutableList<String> args = parser.splitSpawnArgsIntoWorkerArgsAndFlagFiles(spawn, flagFiles);

    assertThat(args).containsExactly("--foo", "--final", "--persistent_worker").inOrder();
    // Yes, the legacy implementation allows multiple flagfiles and ignores escape sequences.
    assertThat(flagFiles)
        .containsExactly("--flagfile=bar", "@@escaped", "@bar", "@bartoo")
        .inOrder();
  }

  @Test
  public void splitSpawnArgsIntoWorkerArgsAndFlagFiles_addsFlagFilesStrict()
      throws UserExecException {
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    options.setWorkerExtraFlags(ImmutableList.of());
    options.setStrictFlagfiles(true);
    WorkerParser parser = new WorkerParser(null, options, null, null);
    Spawn spawn =
        WorkerTestUtils.createSpawn(
            ImmutableList.of("--foo", "@@escaped", "--final", "@bar"), ImmutableMap.of());

    List<String> flagFiles = new ArrayList<>();
    ImmutableList<String> args = parser.splitSpawnArgsIntoWorkerArgsAndFlagFiles(spawn, flagFiles);

    assertThat(args)
        .containsExactly("--foo", "@@escaped", "--final", "--persistent_worker")
        .inOrder();
    assertThat(flagFiles).containsExactly("@bar");
  }

  @Test
  public void splitSpawnArgsIntoWorkerArgsAndFlagFiles_strictFlagFiles() throws UserExecException {
    assertIllegalFlags("Must have args");
    assertIllegalFlags("Must have a flagfile", "--foo", "--final");
    assertIllegalFlags("Flagfile must be at the end", "@earlyFile", "--final");
    assertIllegalFlags("Only one flagfile allowed", "@earlyFile", "--final", "@lateFile");
    assertIllegalFlags(
        "Only one flagfile allowed, regardless of syntax",
        "--flagfile=foo",
        "--final",
        "@lateFile");
  }

  private void assertIllegalFlags(String message, String... args) {
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    options.setWorkerExtraFlags(ImmutableList.of());
    options.setStrictFlagfiles(true);
    WorkerParser parser = new WorkerParser(null, options, null, null);
    Spawn spawn = WorkerTestUtils.createSpawn(ImmutableList.copyOf(args), ImmutableMap.of());

    assertThrows(
        message,
        UserExecException.class,
        () -> parser.splitSpawnArgsIntoWorkerArgsAndFlagFiles(spawn, new ArrayList<>()));
  }

  @Test
  public void compute_invalidWorkerKeyMnemonicThrowsUserExecException() {
    WorkerOptions options = Options.getDefaults(WorkerOptions.class);
    WorkerParser parser =
        new WorkerParser(
            fs.getPath("/outputbase/execroot"),
            options,
            LocalEnvProvider.NOOP,
            /* binTools= */ null);
    SpawnExecutionContext context = mock(SpawnExecutionContext.class);
    Spawn spawn = createWorkerSpawn("../InvalidMnemonic");

    UserExecException e =
        assertThrows(UserExecException.class, () -> parser.compute(spawn, context));
    assertThat(e).hasMessageThat().contains("worker-key-mnemonic");
  }
}
