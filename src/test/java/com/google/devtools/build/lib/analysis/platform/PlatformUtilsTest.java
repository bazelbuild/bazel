// Copyright 2019 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.analysis.platform;

import static com.google.common.truth.Truth.assertThat;

import build.bazel.remote.execution.v2.Platform;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.remote.options.RemoteOptions;
import com.google.devtools.common.options.Options;
import java.util.AbstractMap;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link PlatformUtils } */
@RunWith(JUnit4.class)
public final class PlatformUtilsTest {

  private static RemoteOptions remoteOptions() {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setRemoteDefaultExecPropertiesField(
        ImmutableList.of(
            new AbstractMap.SimpleEntry<>("b", "2"), new AbstractMap.SimpleEntry<>("a", "1")));
    return remoteOptions;
  }

  @Test
  public void testParsePlatformSortsProperties() throws Exception {
    Platform expected =
        Platform.newBuilder()
            .addProperties(Platform.Property.newBuilder().setName("a").setValue("1"))
            .addProperties(Platform.Property.newBuilder().setName("b").setValue("2"))
            .build();
    Spawn s = new SpawnBuilder("dummy").build();
    assertThat(PlatformUtils.getPlatformProto(s, remoteOptions())).isEqualTo(expected);
  }

  @Test
  public void testParsePlatformHandlesNull() throws Exception {
    Spawn s = new SpawnBuilder("dummy").build();
    assertThat(PlatformUtils.getPlatformProto(s, null)).isEqualTo(null);
  }

  @Test
  public void testParsePlatformSortsProperties_execProperties() throws Exception {
    // execProperties are chosen even if there are remoteOptions
    ImmutableMap<String, String> map = ImmutableMap.of("aa", "99", "zz", "66", "dd", "11");
    Spawn s = new SpawnBuilder("dummy").withCombinedExecProperties(map).build();

    Platform expected =
        Platform.newBuilder()
            .addProperties(Platform.Property.newBuilder().setName("aa").setValue("99"))
            .addProperties(Platform.Property.newBuilder().setName("dd").setValue("11"))
            .addProperties(Platform.Property.newBuilder().setName("zz").setValue("66"))
            .build();
    // execProperties are sorted by key
    assertThat(PlatformUtils.getPlatformProto(s, null)).isEqualTo(expected);
  }

  @Test
  public void getPlatformProto_mergeTargetExecPropertiesWithPlatform() throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy").withCombinedExecProperties(ImmutableMap.of("c", "3")).build();
    Platform expected =
        Platform.newBuilder()
            .addProperties(Platform.Property.newBuilder().setName("a").setValue("1"))
            .addProperties(Platform.Property.newBuilder().setName("b").setValue("2"))
            .addProperties(Platform.Property.newBuilder().setName("c").setValue("3"))
            .build();
    assertThat(PlatformUtils.getPlatformProto(spawn, remoteOptions())).isEqualTo(expected);
  }

  @Test
  public void getPlatformProto_targetExecPropertiesConflictWithPlatform_override()
      throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy").withCombinedExecProperties(ImmutableMap.of("b", "3")).build();
    Platform expected =
        Platform.newBuilder()
            .addProperties(Platform.Property.newBuilder().setName("a").setValue("1"))
            .addProperties(Platform.Property.newBuilder().setName("b").setValue("3"))
            .build();
    assertThat(PlatformUtils.getPlatformProto(spawn, remoteOptions())).isEqualTo(expected);
  }

  @Test
  public void getPlatformProto_dropsBazelOnlyExecutionRequirements() throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withCombinedExecProperties(
                ImmutableMap.of(
                    "no-remote-exec", "1",
                    "supports-path-mapping", "1",
                    "disable-local-prefetch", "1",
                    "local", "1",
                    "worker-key-mnemonic", "Foo",
                    "requires-network", "1",
                    "block-network", "1",
                    "resources:cpu", "2",
                    "container-image", "docker://foo"))
            .build();
    Platform expected =
        Platform.newBuilder()
            .addProperties(Platform.Property.newBuilder().setName("block-network").setValue("1"))
            .addProperties(
                Platform.Property.newBuilder().setName("container-image").setValue("docker://foo"))
            .addProperties(Platform.Property.newBuilder().setName("requires-network").setValue("1"))
            .addProperties(Platform.Property.newBuilder().setName("resources:cpu").setValue("2"))
            .build();
    assertThat(PlatformUtils.getPlatformProto(spawn, null)).isEqualTo(expected);
  }

  @Test
  public void getPlatformProto_onlyBazelOnlyExecutionRequirements_treatedAsUnset()
      throws Exception {
    ImmutableMap<String, String> execProperties = ImmutableMap.of("no-remote-exec", "1");
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withPlatform(PlatformInfo.builder().setExecProperties(execProperties).build())
            .withCombinedExecProperties(execProperties)
            .build();
    Platform expected =
        Platform.newBuilder()
            .addProperties(Platform.Property.newBuilder().setName("a").setValue("1"))
            .addProperties(Platform.Property.newBuilder().setName("b").setValue("2"))
            .build();
    assertThat(PlatformUtils.getPlatformProto(spawn, remoteOptions())).isEqualTo(expected);
    assertThat(PlatformUtils.getPlatformProto(spawn, null)).isNull();
  }

  @Test
  public void getPlatformProto_propagateExecutionRequirements_disabledByDefault() throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withExecutionInfo("requires-network", "")
            .withExecutionInfo("requires-kvm", "")
            .build();
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);

    assertThat(PlatformUtils.getPlatformProto(spawn, options)).isNull();
  }

  @Test
  public void getPlatformProto_propagateExecutionRequirements_addsListedPropertiesOnly()
      throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withExecutionInfo("requires-network", "")
            .withExecutionInfo("requires-kvm", "")
            .withExecutionInfo("resources:cpu", "4")
            .withExecutionInfo("no-sandbox", "")
            .withExecutionInfo("requires-x11", "")
            .build();
    RemoteOptions options = remoteOptions();
    options.setRemotePropagateExecutionRequirements(
        ImmutableList.of("requires-network", "requires-kvm", "resources:cpu", "requires-gpu"));

    Platform expected =
        Platform.newBuilder()
            .addProperties(Platform.Property.newBuilder().setName("a").setValue("1"))
            .addProperties(Platform.Property.newBuilder().setName("b").setValue("2"))
            .addProperties(Platform.Property.newBuilder().setName("requires-kvm").setValue(""))
            .addProperties(Platform.Property.newBuilder().setName("requires-network").setValue(""))
            .addProperties(Platform.Property.newBuilder().setName("resources:cpu").setValue("4"))
            .build();
    assertThat(PlatformUtils.getPlatformProto(spawn, options)).isEqualTo(expected);
  }

  @Test
  public void getPlatformProto_propagateExecutionRequirements_withoutMatchingRequirement_notAdded()
      throws Exception {
    Spawn spawn = new SpawnBuilder("dummy").build();
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemotePropagateExecutionRequirements(
        ImmutableList.of("requires-network", "requires-kvm"));

    assertThat(PlatformUtils.getPlatformProto(spawn, options)).isNull();
  }

  @Test
  public void getPlatformProto_propagateExecutionRequirements_requiresNetworkOverriddenByBlock()
      throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withExecutionInfo("requires-network", "")
            .withExecutionInfo("block-network", "")
            .build();
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemotePropagateExecutionRequirements(ImmutableList.of("requires-network"));

    assertThat(PlatformUtils.getPlatformProto(spawn, options)).isNull();
  }

  @Test
  public void getPlatformProto_propagateExecutionRequirements_blockNetworkListedStillBlocksNetwork()
      throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withExecutionInfo("requires-network", "")
            .withExecutionInfo("block-network", "")
            .build();
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemotePropagateExecutionRequirements(
        ImmutableList.of("requires-network", "block-network"));

    Platform expected =
        Platform.newBuilder()
            .addProperties(Platform.Property.newBuilder().setName("block-network").setValue(""))
            .build();
    assertThat(PlatformUtils.getPlatformProto(spawn, options)).isEqualTo(expected);
  }

  @Test
  public void getPlatformProto_propagateExecutionRequirements_preservesNonEmptyValues()
      throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withExecutionInfo("requires-network", "1")
            .withExecutionInfo("cpu-architecture", "arm64")
            .build();
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemotePropagateExecutionRequirements(
        ImmutableList.of("requires-network", "cpu-architecture"));

    Platform expected =
        Platform.newBuilder()
            .addProperties(
                Platform.Property.newBuilder().setName("cpu-architecture").setValue("arm64"))
            .addProperties(Platform.Property.newBuilder().setName("requires-network").setValue("1"))
            .build();
    assertThat(PlatformUtils.getPlatformProto(spawn, options)).isEqualTo(expected);
  }

  @Test
  public void getPlatformProto_propagateExecutionRequirements_doesNotClobberExplicitExecProperty()
      throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withExecutionInfo("requires-network", "")
            .withExecutionInfo("resources:cpu", "4")
            .withCombinedExecProperties(
                ImmutableMap.of("requires-network", "1", "resources:cpu", "8"))
            .build();
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemotePropagateExecutionRequirements(
        ImmutableList.of("requires-network", "resources:cpu"));

    Platform expected =
        Platform.newBuilder()
            .addProperties(Platform.Property.newBuilder().setName("requires-network").setValue("1"))
            .addProperties(Platform.Property.newBuilder().setName("resources:cpu").setValue("8"))
            .build();
    assertThat(PlatformUtils.getPlatformProto(spawn, options)).isEqualTo(expected);
  }

  @Test
  public void getPlatformProto_propagateExecutionRequirements_doesNotClobberDefaultExecProperty()
      throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withExecutionInfo("a", "override")
            .withExecutionInfo("requires-kvm", "")
            .build();
    RemoteOptions options = remoteOptions();
    options.setRemotePropagateExecutionRequirements(ImmutableList.of("a", "requires-kvm"));

    Platform expected =
        Platform.newBuilder()
            .addProperties(Platform.Property.newBuilder().setName("a").setValue("1"))
            .addProperties(Platform.Property.newBuilder().setName("b").setValue("2"))
            .addProperties(Platform.Property.newBuilder().setName("requires-kvm").setValue(""))
            .build();
    assertThat(PlatformUtils.getPlatformProto(spawn, options)).isEqualTo(expected);
  }

  @Test
  public void getPlatformProto_propagateExecutionRequirements_preservesAdditionalProperties()
      throws Exception {
    Spawn spawn = new SpawnBuilder("dummy").withExecutionInfo("requires-network", "").build();
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemotePropagateExecutionRequirements(ImmutableList.of("requires-network"));

    Platform expected =
        Platform.newBuilder()
            .addProperties(
                Platform.Property.newBuilder().setName("persistentWorkerKey").setValue("abc"))
            .addProperties(Platform.Property.newBuilder().setName("requires-network").setValue(""))
            .build();
    assertThat(
            PlatformUtils.getPlatformProto(
                spawn, options, ImmutableMap.of("persistentWorkerKey", "abc")))
        .isEqualTo(expected);
  }
}
