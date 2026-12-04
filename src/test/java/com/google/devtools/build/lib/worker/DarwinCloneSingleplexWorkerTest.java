// Copyright 2026 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.worker;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.hash.HashCode;
import com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat;
import com.google.devtools.build.lib.actions.ActionExecutionMetadata;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.WorkerProtocol.ClonePrivateFallbackReason;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Tool;
import com.google.protobuf.ByteString;
import com.google.protobuf.UnknownFieldSet;
import java.io.File;
import java.io.IOException;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Fail-closed checks that do not require macOS process creation or host output publication. */
@RunWith(JUnit4.class)
public final class DarwinCloneSingleplexWorkerTest {
  private static final Set<String> INPUTS = Set.of("src/input.js", "bazel-out/manifest.json");
  private static final SandboxOutputs OUTPUTS =
      SandboxOutputs.create(
          ImmutableMap.of(PathFragment.create("bazel-out/result.js"),
              PathFragment.create("bazel-out/result.js")), ImmutableMap.of());
  private static final String SASS_PREFIX = "bazel-out/darwin_arm64-fastbuild/bin/";
  private static final String SASS_EXEC_PREFIX = "bazel-out/darwin_arm64-opt-exec/bin/";
  private static final String ADDON_TOOL_ROOT = SASS_EXEC_PREFIX + "pkg/addon_worker_tools";
  private static final String SWC_JS = "dist/conversion/convert.js";
  private static final String SWC_SOURCE = "src/conversion/convert.ts";
  private static final String SWC_CONFIG = "bazel-out/arm64/bin/time-utils/generated.swcrc";
  private static final Set<String> SWC_INPUTS = Set.of(SWC_SOURCE, SWC_CONFIG);
  private static final List<String> SWC_PAIR_ARGS = List.of(
      "compile", "--config-file=" + SWC_CONFIG, "--source-maps=true",
      "--source-file-name=../../" + SWC_SOURCE, "--out-file=" + SWC_JS, SWC_SOURCE);

  private static SandboxOutputs swcOutputs(String jsName, String mapName) {
    PathFragment js = PathFragment.create(jsName);
    PathFragment map = PathFragment.create(mapName);
    return SandboxOutputs.create(ImmutableMap.of(js, js, map, map), ImmutableMap.of());
  }

  private static WorkerKey swcPairKey(String executable) {
    PathFragment path = PathFragment.create(executable);
    InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    return new WorkerKey(
        ImmutableList.of(executable, "--clone-private-inline", "--persistent_worker"),
        ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"),
        fs.getPath("/execroot"), "SWCCompile", HashCode.fromInt(1),
        ImmutableSortedMap.of(), true, false, false, false, WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//:worker"), "cfg",
            new ToolBootstrapSnapshot(
                Map.of(path, new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32]))),
                Map.of(path, 0100755)));
  }
  private static final ImmutableMap<String, String> FIXTURE_DIGESTS =
      ImmutableMap.<String, String>builder()
          .put("node", "35d4bc736bbe4161f0c074aa140ddb74586e46969bc2ad63d32c838bec4463ff")
          .put("worker_tool.js", "772f79747119b4be96e3d52ff0cd897204db27332388e1b9f5d3d23caf721443")
          .put("sass_tool/sass.node.js", "eb7a01ba57a04a0a421bdef0bf2f43558af4790b540a45501ec83900b07b0625")
          .put("sass_tool/sass.dart.js", "f558f0ddc8031343d8351e61ca0b364fb6143679b17b85cbd9be04b5ed74965f")
          .put("sass_tool/node_modules/immutable/package.json", "662ad133db0b86e4a4f780f01dcd04d850e6ca54780f96b37b518316fc682abf")
          .put("sass_tool/node_modules/immutable/dist/immutable.js", "357518ba2cab55c9990e60550dadddb8c39108bfe44ace61809af254a34d5d54")
          .buildOrThrow();

  private static SandboxOutputs sassOutputs(String kind) {
    PathFragment css = PathFragment.create(SASS_PREFIX + "worker/" + kind + ".css");
    PathFragment map = PathFragment.create(css.getPathString() + ".map");
    return SandboxOutputs.create(ImmutableMap.of(css, css, map, map), ImmutableMap.of());
  }

  private static WorkerKey sassKey(ImmutableList<String> args, Map<String, Tool> suppliedTools) {
    return sassKey(args, suppliedTools, "/tmp");
  }

  private static WorkerKey sassKey(
      ImmutableList<String> args, Map<String, Tool> suppliedTools, String tmpdir) {
    return sassKey(args, suppliedTools, tmpdir, "//:worker");
  }

  private static WorkerKey sassKey(
      ImmutableList<String> args, Map<String, Tool> suppliedTools, String tmpdir, String target) {
    InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Map<PathFragment, Tool> tools = new HashMap<>();
    Map<PathFragment, Integer> modes = new HashMap<>();
    suppliedTools.forEach((name, tool) -> {
      PathFragment path = PathFragment.create(name);
      tools.put(path, tool);
      if (tool.kind() == Kind.FILE) {
        modes.put(path, name.endsWith("/node") ? 0100755 : 0100644);
      }
    });
    return new WorkerKey(
        args, ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", tmpdir),
        fs.getPath("/execroot"), "SassMapPrivateWorker", HashCode.fromInt(1),
        ImmutableSortedMap.of(), true, false, false, false, WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked(target), "cfg",
            new ToolBootstrapSnapshot(tools, modes));
  }

  private static ImmutableList<String> sass119Args() {
    return ImmutableList.of(
        SASS_EXEC_PREFIX + "node", "--preserve-symlinks-main",
        SASS_PREFIX + "private_worker_adapter.js", "--imports",
        "--cohort=@@//:sass_project_owner", "--manifest=manifest_unregistered.json",
        "--inline-output", "--private-input-root=../../inputs", "--persistent_worker");
  }

  private static final String PROJECT_TOOL_ROOT =
      SASS_EXEC_PREFIX + "pkgs/theme/owner_sass_worker_tools";
  private static final String PROJECT_CSS = SASS_PREFIX + "pkgs/theme/theme.css";

  private static ImmutableList<String> sassProjectArgs() {
    return ImmutableList.of(
        PROJECT_TOOL_ROOT + "/bin/node", "--preserve-symlinks-main",
        PROJECT_TOOL_ROOT + "/worker.js", "--imports", "--cohort=//pkgs/theme:owner",
        "--manifest=" + SASS_PREFIX + "pkgs/theme/owner.manifest", "--inline-output",
        "--private-input-root=../../inputs", "--persistent_worker");
  }

  private static Map<String, Tool> sassProjectTools() {
    Map<String, Tool> result = new HashMap<>();
    for (String name : List.of("bin/node", "worker.js", "sass/sass.dart.js")) {
      PathFragment path = PathFragment.create(PROJECT_TOOL_ROOT + "/" + name);
      result.put(path.getPathString(),
          new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
    }
    return result;
  }

  private static SandboxOutputs sassProjectOutputs() {
    PathFragment css = PathFragment.create(PROJECT_CSS);
    PathFragment map = PathFragment.create(PROJECT_CSS + ".map");
    return SandboxOutputs.create(ImmutableMap.of(css, css, map, map), ImmutableMap.of());
  }

  @Test
  public void sassProjectPairRequiresDeclaredSeparateMarker() throws Exception {
    Spawn spawn = mock(Spawn.class);
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    WorkerKey key = sassKey(sassProjectArgs(), sassProjectTools(), "/tmp", "//pkgs/theme:owner");
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-sass-project-pair", "1");
    when(spawn.getExecutionInfo()).thenReturn(markers);
    when(owner.getExecutionInfo()).thenReturn(markers);
    assertThat(WorkerSpawnRunner.checkedSassProjectPairAction(
        spawn, key, sassProjectOutputs(), true)).isTrue();
    assertThat(WorkerSpawnRunner.checkedSassPairAction(
        spawn, key, sassProjectOutputs(), true)).isFalse();
    assertThrows(IOException.class, () -> WorkerSpawnRunner.checkedSassProjectPairAction(
        spawn, key, sassProjectOutputs(), false));
    when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class, () -> WorkerSpawnRunner.checkedSassProjectPairAction(
        spawn, key, sassProjectOutputs(), true));
    when(owner.getExecutionInfo()).thenReturn(markers);
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-sass-project-pair", "1",
        "supports-darwin-clone-private-sass-pair", "1"));
    assertThrows(IOException.class, () -> WorkerSpawnRunner.checkedSassProjectPairAction(
        spawn, key, sassProjectOutputs(), true));
  }

  @Test
  public void sassProjectPairStartupChecksOwnerToolTreeAndAdjacentOutputs() {
    Map<String, Tool> tools = sassProjectTools();
    ImmutableList<String> args = sassProjectArgs();
    SandboxOutputs outputs = sassProjectOutputs();
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, tools, "/tmp", "//pkgs/theme:owner"), outputs)).isTrue();
    Map<String, Tool> modernTools = new HashMap<>(tools);
    for (String name : List.of("sass/sass.node.js", "node_modules/immutable/package.json",
        "node_modules/immutable/dist/immutable.js")) {
      PathFragment path = PathFragment.create(PROJECT_TOOL_ROOT + "/" + name);
      modernTools.put(path.getPathString(),
          new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
    }
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, modernTools, "/tmp", "//pkgs/theme:owner"), outputs)).isTrue();
    modernTools.remove(PROJECT_TOOL_ROOT + "/node_modules/immutable/package.json");
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, modernTools, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    Map<String, Tool> changedCompiler = new HashMap<>(tools);
    PathFragment compiler = PathFragment.create(PROJECT_TOOL_ROOT + "/sass/sass.dart.js");
    byte[] changedDigest = new byte[32];
    changedDigest[0] = 1;
    changedCompiler.put(compiler.getPathString(), new Tool(Kind.FILE, compiler, null,
        ByteString.copyFrom(changedDigest)));
    WorkerKey first = sassKey(args, tools, "/tmp", "//pkgs/theme:owner");
    WorkerKey changed = sassKey(args, changedCompiler, "/tmp", "//pkgs/theme:owner");
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        changed, outputs)).isTrue();
    assertThat(first.getClonePrivateTools().sameManifest(changed.getClonePrivateTools()))
        .isFalse();
    Map<String, Tool> aliasedAdapter = new HashMap<>(tools);
    PathFragment script = PathFragment.create(PROJECT_TOOL_ROOT + "/worker.js");
    aliasedAdapter.put(script.getPathString(),
        new Tool(Kind.LINK, script, PathFragment.create("sass/sass.dart.js"), null));
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, aliasedAdapter, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, tools, "/tmp", "//other:owner"), outputs)).isFalse();
    String foreignRoot = SASS_EXEC_PREFIX + "other/evil_sass_worker_tools";
    ImmutableList<String> foreignArgs = args.stream()
        .map(arg -> arg.replace(PROJECT_TOOL_ROOT, foreignRoot))
        .collect(ImmutableList.toImmutableList());
    Map<String, Tool> foreignTools = new HashMap<>();
    tools.keySet().forEach(name -> {
      PathFragment path = PathFragment.create(name.replace(PROJECT_TOOL_ROOT, foreignRoot));
      foreignTools.put(path.getPathString(),
          new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
    });
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(foreignArgs, foreignTools, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    Map<String, Tool> externalTool = new HashMap<>(tools);
    PathFragment outside = PathFragment.create(SASS_EXEC_PREFIX + "other/extra.js");
    externalTool.put(outside.getPathString(),
        new Tool(Kind.FILE, outside, null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, externalTool, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    Map<String, Tool> unexpectedTool = new HashMap<>(tools);
    PathFragment extra = PathFragment.create(PROJECT_TOOL_ROOT + "/other.js");
    unexpectedTool.put(extra.getPathString(),
        new Tool(Kind.FILE, extra, null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, unexpectedTool, "/tmp", "//pkgs/theme:owner"), outputs)).isFalse();
    PathFragment foreignMap = PathFragment.create(SASS_PREFIX + "other/theme.css.map");
    PathFragment css = PathFragment.create(PROJECT_CSS);
    assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(
        sassKey(args, tools, "/tmp", "//pkgs/theme:owner"),
        SandboxOutputs.create(ImmutableMap.of(css, css, foreignMap, foreignMap),
            ImmutableMap.of()))).isFalse();
  }

  @Test
  public void sassProjectPairRequestRequiresDeclaredSourceImportsAndExactOutput() {
    List<String> args = List.of("--input=pkgs/theme/theme.scss", "--output=" + PROJECT_CSS,
        "--style=compressed", "--source-map=true", "--embed-sources=false",
        "--import=pkgs/theme/includes/_palette.scss");
    Set<String> inputs = Set.of("pkgs/theme/theme.scss", "pkgs/theme/includes/_palette.scss");
    SandboxOutputs outputs = sassProjectOutputs();
    assertThat(DarwinCloneSingleplexWorker.safeSassProjectPairRequest(args, inputs, outputs))
        .isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeSassProjectPairRequest(
        args, Set.of("pkgs/theme/theme.scss"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassProjectPairRequest(
        ImmutableList.<String>builder().addAll(args).add(args.get(5)).build(), inputs, outputs))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassProjectPairRequest(
        List.of("--input=../outside.scss", "--output=" + PROJECT_CSS,
            "--style=compressed", "--source-map=true", "--embed-sources=false"),
        Set.of("../outside.scss"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassProjectPairRequest(
        List.of(args.get(0), "--output=" + SASS_PREFIX + "other/theme.css",
            args.get(2), args.get(3), args.get(4)), inputs, outputs)).isFalse();
  }

  private static Map<String, Tool> sass119Tools() {
    Map<String, Tool> result = new HashMap<>();
    Map<String, String> digests = Map.of(
        SASS_EXEC_PREFIX + "node", FIXTURE_DIGESTS.get("node"),
        SASS_PREFIX + "private_worker_adapter.js",
            "8c47c4ce698f847576cdee5ec92afa4b63f7ccdfb5e4d873823b56c28a8722fb",
        SASS_PREFIX + "sass_tool/sass.dart.js",
            "43723c8e15d2f7b0fa3df4b83cf08a7ae4aa3107d5e8b1062909ff1d6508bda5");
    digests.forEach((name, digest) -> {
      PathFragment path = PathFragment.create(name);
      result.put(name, new Tool(
          Kind.FILE, path, null, ByteString.copyFrom(HashCode.fromString(digest).asBytes())));
    });
    return result;
  }

  private static Map<String, Tool> sassTools() {
    Map<String, Tool> tools = new HashMap<>();
    for (String name : FIXTURE_DIGESTS.keySet()) {
      PathFragment path = PathFragment.create(
          (name.equals("node") ? SASS_EXEC_PREFIX : SASS_PREFIX) + name);
      tools.put(path.getPathString(), new Tool(
          Kind.FILE, path, null,
          ByteString.copyFrom(HashCode.fromString(FIXTURE_DIGESTS.get(name)).asBytes())));
    }
    return tools;
  }

  private static ImmutableList<String> sassArgs() {
    return ImmutableList.of(
        SASS_EXEC_PREFIX + "node", "--preserve-symlinks-main", SASS_PREFIX + "worker_tool.js",
        "--imports", "--cohort=//:worker", "--manifest=fixture.json", "--inline-output",
        "--private-input-root=../../inputs", "--persistent_worker");
  }

  @Test
  public void sassPairRequiresBothActionAndDeclaredMarkersWithVerifiedStartup() throws Exception {
    Spawn spawn = mock(Spawn.class);
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    WorkerKey key = sassKey(sassArgs(), sassTools());
    SandboxOutputs pair = sassOutputs("selector");
    ImmutableMap<String, String> both = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-sass-pair", "1");
    when(spawn.getExecutionInfo()).thenReturn(both);
    when(owner.getExecutionInfo()).thenReturn(both);
    assertThat(WorkerSpawnRunner.checkedSassPairAction(spawn, key, pair, true)).isTrue();
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassPairAction(spawn, key, pair, false));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassPairAction(spawn, key, OUTPUTS, true));
    when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassPairAction(spawn, key, pair, true));
    when(owner.getExecutionInfo()).thenReturn(both);
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassPairAction(spawn, key, pair, true));
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-sass-pair", "0"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassPairAction(spawn, key, pair, true));
    when(spawn.getExecutionInfo()).thenReturn(both);
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSassPairAction(spawn,
            WorkerTestUtils.createWorkerKey(new InMemoryFileSystem(DigestHashFunction.SHA256),
                false, true, false), pair, true));
  }

  @Test
  public void sassPairStartupRequiresExactGeneratedToolClosureAndKeyArguments() {
    Map<String, Tool> tools = sassTools();
    SandboxOutputs outputs = sassOutputs("selector");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(sassKey(sassArgs(), tools), outputs))
        .isTrue();
    for (String name : tools.keySet()) {
      Map<String, Tool> changedBytes = new HashMap<>(tools);
      PathFragment path = PathFragment.create(name);
      changedBytes.put(name, new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
      assertWithMessage("substituted fixture tool %s", name)
          .that(DarwinCloneSingleplexWorker.sassPairStartup(
              sassKey(sassArgs(), changedBytes), outputs))
          .isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(sassArgs(), tools, "/var/folders/user/T/"), outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(sassArgs(), tools), sassOutputs("import"))).isTrue();
    ImmutableList<String> targetConfiguredNode = ImmutableList.<String>builder()
        .add(SASS_PREFIX + "node").addAll(sassArgs().subList(1, sassArgs().size())).build();
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(targetConfiguredNode, tools), outputs)).isFalse();
    ImmutableList<String> execConfiguredAdapter = ImmutableList.of(
        SASS_EXEC_PREFIX + "node", "--preserve-symlinks-main",
        SASS_EXEC_PREFIX + "worker_tool.js", "--imports", "--cohort=//:worker",
        "--manifest=fixture.json", "--inline-output", "--private-input-root=../../inputs",
        "--persistent_worker");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(execConfiguredAdapter, tools), outputs)).isFalse();
    for (int index : List.of(0, 1, 2, 3, 4, 5, 6, 7, 8)) {
      ImmutableList.Builder<String> changed = ImmutableList.builder();
      for (int i = 0; i < sassArgs().size(); i++) {
        changed.add(i == index ? "--untrusted" : sassArgs().get(i));
      }
      assertThat(DarwinCloneSingleplexWorker.sassPairStartup(sassKey(changed.build(), tools), outputs))
          .isFalse();
    }
    for (String name : tools.keySet()) {
      Map<String, Tool> incomplete = new HashMap<>(tools);
      incomplete.remove(name);
      assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
          sassKey(sassArgs(), incomplete), outputs)).isFalse();
    }
    Map<String, Tool> extra = new HashMap<>(tools);
    PathFragment other = PathFragment.create(SASS_PREFIX + "sass_tool/extra.js");
    extra.put(other.getPathString(), new Tool(Kind.FILE, other, null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(sassKey(sassArgs(), extra), outputs))
        .isFalse();
    Map<String, Tool> wrongCompilerConfiguration = new HashMap<>(tools);
    PathFragment compiler = PathFragment.create(SASS_PREFIX + "sass_tool/sass.node.js");
    wrongCompilerConfiguration.remove(compiler.getPathString());
    PathFragment execCompiler = PathFragment.create(SASS_EXEC_PREFIX + "sass_tool/sass.node.js");
    wrongCompilerConfiguration.put(execCompiler.getPathString(),
        new Tool(Kind.FILE, execCompiler, null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(sassArgs(), wrongCompilerConfiguration), outputs)).isFalse();
    Map<String, Tool> aliasedNode = new HashMap<>(tools);
    aliasedNode.put(SASS_EXEC_PREFIX + "node",
        new Tool(Kind.FILE, PathFragment.create(SASS_PREFIX + "node"), null,
            ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(sassArgs(), aliasedNode), outputs)).isFalse();
    PathFragment wrongConfigCss = PathFragment.create(SASS_EXEC_PREFIX + "worker/selector.css");
    PathFragment wrongConfigMap = PathFragment.create(wrongConfigCss.getPathString() + ".map");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(sassKey(sassArgs(), tools),
        SandboxOutputs.create(
            ImmutableMap.of(wrongConfigCss, wrongConfigCss, wrongConfigMap, wrongConfigMap),
            ImmutableMap.of()))).isFalse();
    PathFragment css = PathFragment.create(SASS_PREFIX + "worker/selector.css");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(sassKey(sassArgs(), tools),
        SandboxOutputs.create(ImmutableMap.of(css, css), ImmutableMap.of()))).isFalse();
    PathFragment wrong = PathFragment.create(SASS_PREFIX + "worker/selector.css.other.map");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(sassKey(sassArgs(), tools),
        SandboxOutputs.create(ImmutableMap.of(css, css, wrong, wrong), ImmutableMap.of()))).isFalse();
  }

  @Test
  public void sass119PairPinsReviewedToolBytesAndOriginalOutputs() {
    Map<String, Tool> tools = sass119Tools();
    PathFragment css = PathFragment.create(SASS_PREFIX + "input19.css");
    PathFragment map = PathFragment.create(css.getPathString() + ".map");
    SandboxOutputs outputs = SandboxOutputs.create(
        ImmutableMap.of(css, css, map, map), ImmutableMap.of());
    WorkerKey key = sassKey(sass119Args(), tools, "/tmp", "//:sass_project_owner");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(key, outputs)).isTrue();
    ImmutableList<String> canonicalArgs = ImmutableList.<String>builder()
        .addAll(sass119Args().subList(0, 4))
        .add("--cohort=//:sass_project_owner")
        .addAll(sass119Args().subList(5, sass119Args().size()))
        .build();
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(canonicalArgs, tools, "/tmp", "//:sass_project_owner"), outputs)).isTrue();
    for (String name : tools.keySet()) {
      Map<String, Tool> replaced = new HashMap<>(tools);
      PathFragment path = PathFragment.create(name);
      replaced.put(name, new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
      assertWithMessage("substituted Sass 1.19 tool %s", name)
          .that(DarwinCloneSingleplexWorker.sassPairStartup(
              sassKey(sass119Args(), replaced, "/tmp", "//:sass_project_owner"), outputs))
          .isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(
        sassKey(sass119Args(), tools), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(key,
        sassOutputs("entry_019"))).isFalse();
    for (int number = 1; number <= 40; number++) {
      PathFragment output = PathFragment.create(SASS_PREFIX + "input" + number + ".css");
      PathFragment sourceMap = PathFragment.create(output.getPathString() + ".map");
      assertWithMessage("original entry %s", number)
          .that(DarwinCloneSingleplexWorker.sassPairStartup(key,
              SandboxOutputs.create(ImmutableMap.of(output, output, sourceMap, sourceMap),
                  ImmutableMap.of())))
          .isTrue();
    }
  }

  @Test
  public void sass119PairRequestRequiresExactFlagsAndInputs() {
    PathFragment css = PathFragment.create(SASS_PREFIX + "input19.css");
    PathFragment map = PathFragment.create(css.getPathString() + ".map");
    SandboxOutputs outputs = SandboxOutputs.create(
        ImmutableMap.of(css, css, map, map), ImmutableMap.of());
    List<String> args = List.of("--input=input19.scss", "--output=" + css.getPathString(),
        "--style=compressed", "--source-map=true", "--embed-sources=false",
        "--load-path=./", "--load-path=./includes",
        "--load-path=" + SASS_PREFIX.substring(0, SASS_PREFIX.length() - 1) + "/",
        "--load-path=" + SASS_PREFIX + "includes",
        "--load-path=" + SASS_PREFIX.substring(0, SASS_PREFIX.length() - 1) + "/",
        "--load-path=" + SASS_PREFIX + "includes");
    Set<String> inputs = Set.of("input19.scss", "includes/_palette.scss",
        "manifest_unregistered.json", SASS_PREFIX + "sass_project_owner.requests/bin19.flags");
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(args, inputs, outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(args,
        Set.of("input19.scss", "manifest_unregistered.json",
            SASS_PREFIX + "sass_project_owner.requests/bin19.flags"), outputs)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=input18.scss", "--output=" + css.getPathString()), inputs, outputs))
        .isFalse();
  }

  @Test
  public void sassPairRequestRequiresExactMappedSourceIncludeAndOutput() {
    SandboxOutputs selector = sassOutputs("selector");
    String css = SASS_PREFIX + "worker/selector.css";
    String flags = SASS_PREFIX + "worker/selector.flags";
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/selector.scss", "--output=" + css),
        Set.of("fixture.json", "inputs/selector.scss", flags), selector)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/selector.scss", "--output=" + css),
        Set.of("fixture.json", "inputs/selector.scss"), selector)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/selector.scss", "--output=" + css, "--style=compressed"),
        Set.of("fixture.json", "inputs/selector.scss", flags), selector)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/selector.scss", "--output=" + css),
        Set.of("fixture.json", "inputs/selector.scss", flags, "other.scss"), selector)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/entry.scss", "--include=inputs/includes/_palette.scss",
            "--output=" + SASS_PREFIX + "worker/import.css"),
        Set.of("fixture.json", "inputs/entry.scss", "inputs/includes/_palette.scss",
            SASS_PREFIX + "worker/import.flags"),
        sassOutputs("import"))).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/entry.scss", "--output=" + SASS_PREFIX + "worker/import.css"),
        Set.of("fixture.json", "inputs/entry.scss", "inputs/includes/_palette.scss",
            SASS_PREFIX + "worker/import.flags"),
        sassOutputs("import"))).isFalse();
  }

  @Test
  public void indexedSassPairAcceptsExactlyFortyFixtureActions() {
    WorkerKey key = sassKey(sassArgs(), sassTools());
    for (int i = 0; i < 40; i++) {
      String kind = String.format(java.util.Locale.ROOT, "entry_%03d", i);
      String css = SASS_PREFIX + "worker/" + kind + ".css";
      String source = "inputs/" + kind + ".scss";
      SandboxOutputs outputs = sassOutputs(kind);
      List<String> args = List.of("--input=" + source,
          "--include=inputs/includes/_palette.scss", "--output=" + css);
      Set<String> inputs = Set.of("fixture.json", source,
          "inputs/includes/_palette.scss", SASS_PREFIX + "worker/" + kind + ".flags");

      assertWithMessage("startup %s", kind)
          .that(DarwinCloneSingleplexWorker.sassPairStartup(key, outputs)).isTrue();
      assertWithMessage("request %s", kind)
          .that(DarwinCloneSingleplexWorker.safeSassPairRequest(args, inputs, outputs)).isTrue();
    }
  }

  @Test
  public void indexedSassPairRejectsOtherNamesAndMismatchedOutputs() {
    WorkerKey key = sassKey(sassArgs(), sassTools());
    for (String kind : List.of("entry_04", "entry_040", "entry_100", "entry_0000",
        "entry_00x", "entry_0_0", "entry_039_extra")) {
      SandboxOutputs outputs = sassOutputs(kind);
      assertWithMessage("startup %s", kind)
          .that(DarwinCloneSingleplexWorker.sassPairStartup(key, outputs)).isFalse();
      assertWithMessage("request %s", kind).that(
          DarwinCloneSingleplexWorker.safeSassPairRequest(
              List.of("--input=inputs/" + kind + ".scss",
                  "--include=inputs/includes/_palette.scss",
                  "--output=" + SASS_PREFIX + "worker/" + kind + ".css"),
              Set.of("fixture.json", "inputs/" + kind + ".scss",
                  "inputs/includes/_palette.scss", SASS_PREFIX + "worker/" + kind + ".flags"),
              outputs)).isFalse();
    }
    PathFragment css = PathFragment.create(SASS_PREFIX + "worker/entry_000.css");
    PathFragment wrongMap = PathFragment.create(SASS_PREFIX + "worker/entry_001.css.map");
    SandboxOutputs mismatched = SandboxOutputs.create(
        ImmutableMap.of(css, css, wrongMap, wrongMap), ImmutableMap.of());
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(key, mismatched)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(
        List.of("--input=inputs/entry_000.scss", "--include=inputs/includes/_palette.scss",
            "--output=" + css.getPathString()),
        Set.of("fixture.json", "inputs/entry_000.scss", "inputs/includes/_palette.scss",
            SASS_PREFIX + "worker/entry_000.flags"), mismatched)).isFalse();
    PathFragment execCss = PathFragment.create(SASS_EXEC_PREFIX + "worker/entry_000.css");
    PathFragment execMap = PathFragment.create(execCss.getPathString() + ".map");
    assertThat(DarwinCloneSingleplexWorker.sassPairStartup(key, SandboxOutputs.create(
        ImmutableMap.of(execCss, execCss, execMap, execMap), ImmutableMap.of()))).isFalse();
  }

  @Test
  public void indexedSassPairRequestRequiresSourceIncludeFlagsAndExactClosure() {
    SandboxOutputs outputs = sassOutputs("entry_019");
    String css = SASS_PREFIX + "worker/entry_019.css";
    String source = "inputs/entry_019.scss";
    String include = "--include=inputs/includes/_palette.scss";
    List<String> args = List.of("--input=" + source, include, "--output=" + css);
    Set<String> inputs = Set.of("fixture.json", source, "inputs/includes/_palette.scss",
        SASS_PREFIX + "worker/entry_019.flags");
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(args, inputs, outputs)).isTrue();
    for (List<String> invalid : List.of(
        List.of("--input=inputs/entry_018.scss", include, "--output=" + css),
        List.of("--input=" + source, "--output=" + css),
        List.of("--input=" + source, "--include=inputs/includes/other.scss",
            "--output=" + css),
        List.of(include, "--input=" + source, "--output=" + css),
        List.of("--input=" + source, include,
            "--output=" + SASS_PREFIX + "worker/entry_018.css"),
        List.of("--input=" + source, include, "--output=" + css, "--style=compressed"))) {
      assertWithMessage("args %s", invalid)
          .that(DarwinCloneSingleplexWorker.safeSassPairRequest(invalid, inputs, outputs))
          .isFalse();
    }
    for (String missing : inputs) {
      java.util.HashSet<String> incomplete = new java.util.HashSet<>(inputs);
      incomplete.remove(missing);
      assertWithMessage("missing %s", missing)
          .that(DarwinCloneSingleplexWorker.safeSassPairRequest(args, incomplete, outputs))
          .isFalse();
    }
    java.util.HashSet<String> extra = new java.util.HashSet<>(inputs);
    extra.add("inputs/undeclared.scss");
    assertThat(DarwinCloneSingleplexWorker.safeSassPairRequest(args, extra, outputs)).isFalse();
  }

  @Test
  public void sassPairResponseRequiresBothFieldsAndCombinedBoundWithoutFallback() {
    WorkResponse valid = WorkResponse.newBuilder().setRequestId(9)
        .setInlineOutput(ByteString.copyFromUtf8("css"))
        .setInlineSourceMap(ByteString.EMPTY).build();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(9, valid)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(8, valid)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().clearInlineSourceMap().build())).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().clearInlineOutput().build())).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().setClonePrivateFallbackReason(
            ClonePrivateFallbackReason.OUTPUT_TOO_LARGE).build())).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().setOutput("unexpected").build())).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().setUnknownFields(
            UnknownFieldSet.newBuilder().addField(8,
                UnknownFieldSet.Field.newBuilder().addVarint(1).build()).build()).build()))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().setInlineSourceMap(ByteString.copyFrom(new byte[1024 * 1024 - 2]))
            .build())).isFalse();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, WorkResponse.newBuilder().setRequestId(9).setExitCode(1)
            .setOutput("compilation failed").build())).isTrue();
    assertThat(DarwinCloneSingleplexWorker.validSassPairResponse(
        9, valid.toBuilder().setExitCode(1).build())).isFalse();
  }

  @Test
  public void nativeFallbackRequiresExactTypedEmptyReply() {
    for (ClonePrivateFallbackReason reason :
        ImmutableList.of(
            ClonePrivateFallbackReason.UNSUPPORTED_CONFIG,
            ClonePrivateFallbackReason.OUTPUT_TOO_LARGE)) {
      WorkResponse valid =
          WorkResponse.newBuilder()
              .setRequestId(7)
              .setExitCode(125)
              .setClonePrivateFallbackReason(reason)
              .build();
      assertThat(DarwinCloneSingleplexWorker.validFallbackResponse(7, valid)).isTrue();
      assertThat(DarwinCloneSingleplexWorker.validFallbackResponse(8, valid)).isFalse();
      assertThat(
              DarwinCloneSingleplexWorker.validFallbackResponse(
                  7, valid.toBuilder().setInlineOutput(ByteString.EMPTY).build()))
          .isFalse();
      assertThat(
              DarwinCloneSingleplexWorker.validFallbackResponse(
                  7, valid.toBuilder().setOutput("diagnostic").build()))
          .isFalse();
      assertThat(
              DarwinCloneSingleplexWorker.validFallbackResponse(
                  7, valid.toBuilder().setExitCode(0).build()))
          .isFalse();
    }
    assertThat(
            DarwinCloneSingleplexWorker.validFallbackResponse(
                7,
                WorkResponse.newBuilder()
                    .setRequestId(7)
                    .setExitCode(125)
                    .setClonePrivateFallbackReasonValue(99)
                    .build()))
        .isFalse();
  }

  @Test
  public void nativeStartupRequiresExactPrivateExecutableAndFlags() {
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("bin/swcx-worker", "--clone-private-inline", "--persistent_worker")))
        .isTrue();
    for (String binary : ImmutableList.of("swc-darwin-arm64", "swc-darwin-x64")) {
      assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
          ImmutableList.of("bin/" + binary, "--clone-private-inline", "--persistent_worker")))
          .isTrue();
    }
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("bin/swcx-worker", "--persistent_worker", "--clone-private-inline")))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("bin/swcx-worker", "--clone-private-inline", "--persistent_worker",
            "--imports"))).isFalse();
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("/bin/swcx-worker", "--clone-private-inline", "--persistent_worker")))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("../bin/swcx-worker", "--clone-private-inline", "--persistent_worker")))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("bin/node", "--clone-private-inline", "--persistent_worker")))
        .isFalse();
    assertThat(DarwinCloneSingleplexWorker.nativeSwcStartup(
        ImmutableList.of("bin/swc-linux-x64-gnu", "--clone-private-inline", "--persistent_worker")))
        .isFalse();
  }

  @Test
  public void nativeRequestRequiresCompileMappedSourceAndExactDeclaredOutput() {
    Set<String> fixtureInputs = Set.of(".swcrc", "sources/entry_000.ts");
    SandboxOutputs fixtureOutputs =
        SandboxOutputs.create(
            ImmutableMap.of(
                PathFragment.create("native_worker_private_probe/sources/entry_000.js"),
                PathFragment.create("native_worker_private_probe/sources/entry_000.js")),
            ImmutableMap.of());
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(
        ImmutableList.of("compile", "--config-file=.swcrc", "--source-maps=false",
            "--out-file=native_worker_private_probe/sources/entry_000.js",
            "sources/entry_000.ts"), fixtureInputs, fixtureOutputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(
        ImmutableList.of("compile", "--config-file=bazel-out/manifest.json",
            "--source-maps=false", "--out-file=bazel-out/result.js", "src/input.js"),
        INPUTS, OUTPUTS)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(
        ImmutableList.of("compile", "src/input.js", "--config-file=bazel-out/manifest.json",
            "--source-maps=false", "--out-file=bazel-out/result.js"),
        INPUTS, OUTPUTS)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(
        ImmutableList.of("compile", "compile", "--out-file=bazel-out/result.js"),
        Set.of("compile"), OUTPUTS)).isFalse();
    for (ImmutableList<String> args : ImmutableList.of(
        ImmutableList.of("src/input.js", "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "--source-maps=false",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "--config-file=bazel-out/manifest.json",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "compile", "src/input.js", "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/unknown.js", "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "--out-file=bazel-out/other.js"),
        ImmutableList.of("compile", "src/input.js", "--out-file=bazel-out/result.js",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "src/input.js",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "--config-file=missing.json",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "--source-maps=true",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "src/input.js", "--unknown=foo",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "@bazel-out/manifest.json", "src/input.js",
            "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "/tmp/host", "--out-file=bazel-out/result.js"),
        ImmutableList.of("compile", "../src/input.js", "--out-file=bazel-out/result.js"))) {
      assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(args, INPUTS, OUTPUTS))
          .isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument("compile", INPUTS, OUTPUTS))
        .isFalse();
  }

  @Test
  public void swcPairStartupRequiresNativeExecutableAndExactlyDeclaredSiblingOutputs() {
    WorkerKey key = swcPairKey("bin/swcx-worker");
    SandboxOutputs pair = swcOutputs(SWC_JS, SWC_JS + ".map");
    assertThat(DarwinCloneSingleplexWorker.swcPairStartup(key, pair)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.swcPairStartup(
        swcPairKey("bin/node"), pair)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.swcPairStartup(key, OUTPUTS)).isFalse();
    for (SandboxOutputs bad : List.of(
        swcOutputs(SWC_JS, "dist/conversion/other.js.map"),
        swcOutputs("dist/conversion/convert.css", "dist/conversion/convert.css.map"),
        swcOutputs("../dist/conversion/convert.js", "../dist/conversion/convert.js.map"))) {
      assertThat(DarwinCloneSingleplexWorker.swcPairStartup(key, bad)).isFalse();
    }
  }

  private static WorkerKey addonPairKey(ImmutableList<String> args, Map<String, Tool> tools) {
    return sassKey(args, tools);
  }

  private static ImmutableList<String> addonArgs() {
    return ImmutableList.of(ADDON_TOOL_ROOT + "/bin/node", "--preserve-symlinks-main",
        ADDON_TOOL_ROOT + "/worker.js", "--imports", "--cohort=//:worker",
        "--manifest=" + SASS_PREFIX + "manifest.json", "--inline-output",
        "--private-input-root=../../inputs", "--persistent_worker");
  }

  private static Map<String, Tool> addonTools() {
    Map<String, Tool> tools = new HashMap<>();
    for (String name : List.of(ADDON_TOOL_ROOT + "/bin/node", ADDON_TOOL_ROOT + "/worker.js")) {
      PathFragment path = PathFragment.create(name);
      tools.put(name, new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
    }
    return tools;
  }

  @Test
  public void addonPairStartupRequiresExactNodeAdapterAndDirectOutputs() {
    SandboxOutputs pair = swcOutputs(SWC_JS, SWC_JS + ".map");
    assertThat(DarwinCloneSingleplexWorker.swcAddonPairStartup(
        addonPairKey(addonArgs(), addonTools()), pair)).isTrue();
    for (int i = 0; i < addonArgs().size(); i++) {
      ImmutableList.Builder<String> changed = ImmutableList.builder();
      for (int j = 0; j < addonArgs().size(); j++) {
        changed.add(i == j ? "--untrusted" : addonArgs().get(j));
      }
      assertWithMessage("startup arg %s", i).that(DarwinCloneSingleplexWorker.swcAddonPairStartup(
          addonPairKey(changed.build(), addonTools()), pair)).isFalse();
    }
    for (SandboxOutputs bad : List.of(OUTPUTS,
        swcOutputs(SWC_JS, "dist/conversion/other.js.map"),
        swcOutputs("../dist/conversion/convert.js", "../dist/conversion/convert.js.map"))) {
      assertThat(DarwinCloneSingleplexWorker.swcAddonPairStartup(
          addonPairKey(addonArgs(), addonTools()), bad)).isFalse();
    }
    Map<String, Tool> symlink = addonTools();
    PathFragment script = PathFragment.create(ADDON_TOOL_ROOT + "/worker.js");
    symlink.put(script.getPathString(),
        new Tool(Kind.LINK, script, PathFragment.create("bin/node"), null));
    assertThat(DarwinCloneSingleplexWorker.swcAddonPairStartup(
        addonPairKey(addonArgs(), symlink), pair)).isFalse();
    Map<String, Tool> redirected = addonTools();
    redirected.put(script.getPathString(), new Tool(Kind.FILE,
        PathFragment.create("outside/worker.js"), null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.swcAddonPairStartup(
        addonPairKey(addonArgs(), redirected), pair)).isFalse();
    ImmutableList<String> arbitraryScript = ImmutableList.<String>builder()
        .addAll(addonArgs().subList(0, 2)).add(ADDON_TOOL_ROOT + "/arbitrary.js")
        .addAll(addonArgs().subList(3, addonArgs().size())).build();
    Map<String, Tool> arbitraryTools = addonTools();
    PathFragment arbitrary = PathFragment.create(ADDON_TOOL_ROOT + "/arbitrary.js");
    arbitraryTools.put(arbitrary.getPathString(),
        new Tool(Kind.FILE, arbitrary, null, ByteString.copyFrom(new byte[32])));
    assertThat(DarwinCloneSingleplexWorker.swcAddonPairStartup(
        addonPairKey(arbitraryScript, arbitraryTools), pair)).isFalse();
  }

  @Test
  public void addonPairRequestRequiresDeclaredSourceDirectOutputAndLogicalMapName() {
    String js = "bazel-out/darwin_arm64-fastbuild/bin/pkg/worker/foo.js";
    String src = "pkg/foo.ts";
    SandboxOutputs outputs = swcOutputs(js, js + ".map");
    Set<String> inputs = Set.of(src, "pkg/import.ts", "pkg/worker/manifest.json");
    List<String> args = List.of("--src=" + src, "--out-file=" + js,
        "--source-maps=true", "--source-file-name=../foo.ts", "--import=pkg/import.ts");
    assertThat(DarwinCloneSingleplexWorker.safeSwcAddonPairRequest(args, inputs, outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeSwcAddonPairRequest(
        args.subList(0, 4), inputs, outputs)).isTrue();
    for (List<String> bad : List.of(
        List.of("--src=pkg/missing.ts", args.get(1), args.get(2), args.get(3)),
        List.of("--src=../pkg/foo.ts", args.get(1), args.get(2), args.get(3)),
        List.of(args.get(0), "--out-file=pkg/other.js", args.get(2), args.get(3)),
        List.of(args.get(0), args.get(1), "--source-maps=false", args.get(3)),
        List.of(args.get(0), args.get(1), args.get(2), "--source-file-name=../../foo.ts"),
        List.of(args.get(0), args.get(1), args.get(2), "--import=pkg/import.ts"),
        List.of(args.get(0), args.get(1), args.get(2), args.get(3), "--import=../outside"),
        List.of(args.get(0), args.get(1), args.get(2), args.get(3), "@flags"),
        List.of(args.get(0), args.get(1), args.get(2), args.get(3),
            "--import=pkg/import.ts", "--import=pkg/import.ts"))) {
      assertWithMessage("request %s", bad)
          .that(DarwinCloneSingleplexWorker.safeSwcAddonPairRequest(bad, inputs, outputs))
          .isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.safeSwcAddonPairRequest(
        args, inputs, swcOutputs(js, "pkg/else.js.map"))).isFalse();
  }

  @Test
  public void swcPairRequestProvesGeneratedConfigAndOutputRelativeSourceFileName() {
    SandboxOutputs pair = swcOutputs(SWC_JS, SWC_JS + ".map");
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        SWC_PAIR_ARGS, SWC_INPUTS, pair)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(
        SWC_PAIR_ARGS, SWC_INPUTS, pair)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        SWC_PAIR_ARGS, Set.of(SWC_SOURCE), pair)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        SWC_PAIR_ARGS, Set.of(SWC_CONFIG), pair)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        SWC_PAIR_ARGS, SWC_INPUTS, swcOutputs(SWC_JS, "dist/other.js.map"))).isFalse();
    for (String replacement : List.of(
        "--source-file-name=" + SWC_SOURCE,
        "--source-file-name=../../../" + SWC_SOURCE,
        "--source-file-name=/tmp/host.ts",
        "--source-file-name=../../src/./conversion/convert.ts",
        "--source-maps=false", "--config-file=/tmp/host.swcrc",
        "--config-file=src/conversion/convert.ts", "--out-file=dist/other.js",
        "src/conversion/other.ts")) {
      List<String> changed = new java.util.ArrayList<>(SWC_PAIR_ARGS);
      int index = replacement.startsWith("--source-file-name=") ? 3
          : replacement.startsWith("--source-maps=") ? 2
          : replacement.startsWith("--config-file=") ? 1
          : replacement.startsWith("--out-file=") ? 4 : 5;
      changed.set(index, replacement);
      assertWithMessage("replacement %s", replacement)
          .that(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(changed, SWC_INPUTS, pair))
          .isFalse();
    }
    for (String duplicate : SWC_PAIR_ARGS.subList(1, SWC_PAIR_ARGS.size())) {
      List<String> changed = new java.util.ArrayList<>(SWC_PAIR_ARGS);
      changed.add(duplicate);
      assertWithMessage("duplicate %s", duplicate)
          .that(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(changed, SWC_INPUTS, pair))
          .isFalse();
    }
    List<String> reordered = new java.util.ArrayList<>(SWC_PAIR_ARGS);
    java.util.Collections.swap(reordered, 2, 3);
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        reordered, SWC_INPUTS, pair)).isFalse();
    List<String> sourceAsConfig = new java.util.ArrayList<>(SWC_PAIR_ARGS);
    sourceAsConfig.set(1, "--config-file=" + SWC_SOURCE);
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        sourceAsConfig, SWC_INPUTS, pair)).isFalse();
  }

  @Test
  public void swcPairRequestMatchesBazelOutputPathRelativeSourceName() {
    String source = "pkgs/time-utils/src/clock/clock.ts";
    String output = "bazel-out/darwin_arm64-fastbuild/bin/pkgs/time-utils/dist/clock/clock.js";
    String config = "bazel-out/darwin_arm64-fastbuild/bin/pkgs/time-utils/time-utils_swcrc.json";
    SandboxOutputs outputs = swcOutputs(output, output + ".map");
    List<String> arguments = List.of("compile", "--config-file=" + config,
        "--source-maps=true", "--source-file-name=../../src/clock/clock.ts",
        "--out-file=" + output, source);
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        arguments, Set.of(source, config), outputs)).isTrue();
    List<String> forged = new java.util.ArrayList<>(arguments);
    forged.set(3, "--source-file-name=../../../src/clock/clock.ts");
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        forged, Set.of(source, config), outputs)).isFalse();
  }

  @Test
  public void swcPairRequestMatchesGeneratedSourceRelativeToSameBazelOutputRoot() {
    String prefix = "bazel-out/darwin_arm64-fastbuild/bin/";
    String source = prefix + "pkg/src/file.ts";
    String output = prefix + "pkg/dist/file.js";
    String config = prefix + "pkg/generated.swcrc";
    SandboxOutputs outputs = swcOutputs(output, output + ".map");
    List<String> arguments = List.of("compile", "--config-file=" + config,
        "--source-maps=true", "--source-file-name=../src/file.ts",
        "--out-file=" + output, source);
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        arguments, Set.of(source, config), outputs)).isTrue();
    List<String> forged = new java.util.ArrayList<>(arguments);
    forged.set(3, "--source-file-name=../../bazel-out/darwin_arm64-fastbuild/bin/pkg/src/file.ts");
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcPairRequest(
        forged, Set.of(source, config), outputs)).isFalse();
  }

  @Test
  public void swcPairResponseRequiresBothFieldsCombinedLimitAndNoUnexpectedData() {
    WorkResponse valid = WorkResponse.newBuilder().setRequestId(9)
        .setInlineOutput(ByteString.copyFromUtf8("js"))
        .setInlineSourceMap(ByteString.copyFromUtf8("map")).build();
    assertThat(DarwinCloneSingleplexWorker.validSwcPairResponse(9, valid)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.validSwcPairResponse(8, valid)).isFalse();
    for (WorkResponse bad : List.of(
        valid.toBuilder().clearInlineSourceMap().build(),
        valid.toBuilder().clearInlineOutput().build(),
        valid.toBuilder().setInlineSourceMap(ByteString.copyFrom(new byte[1024 * 1024 - 1]))
            .build(),
        valid.toBuilder().setClonePrivateFallbackReason(
            ClonePrivateFallbackReason.OUTPUT_TOO_LARGE).build(),
        valid.toBuilder().setOutput("unexpected").build(),
        valid.toBuilder().setWasCancelled(true).build(),
        valid.toBuilder().setUnknownFields(UnknownFieldSet.newBuilder().addField(8,
            UnknownFieldSet.Field.newBuilder().addVarint(1).build()).build()).build(),
        valid.toBuilder().setExitCode(1).build())) {
      assertThat(DarwinCloneSingleplexWorker.validSwcPairResponse(9, bad)).isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.validSwcPairResponse(9,
        WorkResponse.newBuilder().setRequestId(9).setExitCode(1)
            .setOutput("compilation failed").build())).isTrue();
  }

  @Test
  public void acceptsOnlyDeclaredPrivatePathsAndInlineOutputAsRequestValues() {
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--input=src/input.js", INPUTS, OUTPUTS)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--output=bazel-out/result.js", INPUTS, OUTPUTS)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--imports", INPUTS, OUTPUTS)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--manifest=bazel-out/other.json", INPUTS, OUTPUTS)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--input=/private/tmp/host", INPUTS, OUTPUTS)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--input=../src/input.js", INPUTS, OUTPUTS)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "@bazel-out/manifest.json", INPUTS, OUTPUTS)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--output=bazel-out/unlisted.js", INPUTS, OUTPUTS)).isFalse();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--input=src/input.js;touch /tmp/host", INPUTS, OUTPUTS)).isFalse();
  }

  @Test
  public void nativeRequestAcceptsDeclaredFilenamesWithLiteralDotsAndAtSigns() {
    String source = "src/entry..draft@team.ts";
    String config = "configs/team@v1..draft.swcrc";
    String output = "bazel-out/entry..draft@team.js";
    SandboxOutputs outputs = SandboxOutputs.create(
        ImmutableMap.of(PathFragment.create(output), PathFragment.create(output)), ImmutableMap.of());
    assertThat(DarwinCloneSingleplexWorker.safeNativeSwcRequest(
        ImmutableList.of("compile", "--config-file=" + config, "--source-maps=false",
            "--out-file=" + output, source), Set.of(source, config), outputs)).isTrue();
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--input=src/part\\name..draft.ts", Set.of("src/part\\name..draft.ts"), outputs))
        .isEqualTo(File.separatorChar != '\\');
  }

  @Test
  public void mappedRequestPathsRejectTraversalAliasesAndResponseFiles() {
    for (String path : ImmutableList.of(
        "src/../input.js", "src/./input.js", "src//input.js", "../input.js",
        "/tmp/host", "@flags", "src/line\ninput.js", "src/line\rinput.js")) {
      assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(path, Set.of(path), OUTPUTS))
          .isFalse();
      assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
          "--input=" + path, Set.of(path), OUTPUTS)).isFalse();
    }
    assertThat(DarwinCloneSingleplexWorker.safeRequestArgument(
        "--mode=..", INPUTS, OUTPUTS)).isFalse();
  }

  @Test
  public void genericPreparationNeverStagesInputs() throws IOException {
    InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var root = fs.getPath("/private-worker");
    var worker =
        new DarwinCloneSingleplexWorker(
            WorkerTestUtils.createWorkerKey(fs, false, true, false), 1,
            root, root.getChild("worker"), root.getRelative("worker/logs/stderr"),
            WorkerOptions.DEFAULTS, null, null, null);

    assertThrows(
        IOException.class,
        () -> worker.prepareExecution(null, OUTPUTS, Set.of(), ImmutableMap.of()));
    assertThat(root.exists()).isFalse();
  }

  @Test
  public void destroyingUnstartedWorkerDoesNotDeletePreexistingTree() throws IOException {
    InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var root = fs.getPath("/clone-private-1");
    root.createDirectory();
    root.getChild("stale").createDirectory();
    var worker =
        new DarwinCloneSingleplexWorker(
            WorkerTestUtils.createWorkerKey(fs, false, true, false), 1,
            root, root.getChild("worker"), root.getRelative("worker/logs/stderr"),
            WorkerOptions.DEFAULTS, null, null, null);

    worker.destroy();

    assertThat(root.getChild("stale").isDirectory()).isTrue();
  }
}
