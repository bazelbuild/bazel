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
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.hash.HashCode;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerTools;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkRequest;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import com.google.devtools.common.options.Options;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.attribute.PosixFilePermission;
import java.security.MessageDigest;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.SortedMap;
import java.util.TreeMap;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Real APFS, process-wrapper, Seatbelt, and inline-protobuf lifecycle with a direct Node tool. */
@RunWith(JUnit4.class)
public final class DarwinCloneSingleplexIntegrationTest {
  private static final Label TARGET = Label.parseCanonicalUnchecked("//:clone_integration_worker");
  private static final PathFragment NODE = PathFragment.create("bin/node");
  private static final PathFragment SCRIPT = PathFragment.create("bin/adapter.js");
  private static final PathFragment PAIR_NODE =
      PathFragment.create("bazel-out/darwin_arm64-opt-exec/bin/probe_worker_tools/bin/node");
  private static final PathFragment PAIR_SCRIPT =
      PathFragment.create("bazel-out/darwin_arm64-opt-exec/bin/probe_worker_tools/worker.js");
  private static final PathFragment SASS_NODE = PathFragment.create(
      "bazel-out/darwin_arm64-opt-exec/bin/clone_integration_worker_sass_worker_tools/bin/node");
  private static final PathFragment SASS_SCRIPT = PathFragment.create(
      "bazel-out/darwin_arm64-opt-exec/bin/clone_integration_worker_sass_worker_tools/worker.js");
  private static final PathFragment SASS_COMPILER = PathFragment.create(
      "bazel-out/darwin_arm64-opt-exec/bin/clone_integration_worker_sass_worker_tools/sass/sass.dart.js");
  private static final PathFragment SOURCE = PathFragment.create("src/data.txt");
  private static final PathFragment SASS_SOURCE = PathFragment.create("src/data.scss");
  private static final PathFragment MANIFEST = PathFragment.create("bazel-out/adapter.json");
  private static final PathFragment FLAG = PathFragment.create("flags/request.txt");
  private static final PathFragment RESULT = PathFragment.create("result.txt");
  private static final PathFragment PAIR_RESULT =
      PathFragment.create("bazel-out/darwin_arm64-fastbuild/bin/result.js");
  private static final PathFragment PAIR_MAP = PathFragment.create(PAIR_RESULT + ".map");
  private static final PathFragment SASS_RESULT =
      PathFragment.create("bazel-out/darwin_arm64-fastbuild/bin/result.css");
  private static final PathFragment SASS_MAP = PathFragment.create(SASS_RESULT + ".map");
  private static final SandboxOutputs OUTPUTS =
      SandboxOutputs.create(ImmutableMap.of(RESULT, RESULT), ImmutableMap.of());
  private static final SandboxOutputs PAIR_OUTPUTS =
      SandboxOutputs.create(
          ImmutableMap.of(PAIR_RESULT, PAIR_RESULT, PAIR_MAP, PAIR_MAP),
          ImmutableMap.of());
  private static final SandboxOutputs SASS_OUTPUTS =
      SandboxOutputs.create(
          ImmutableMap.of(SASS_RESULT, SASS_RESULT, SASS_MAP, SASS_MAP),
          ImmutableMap.of());

  // Only synchronous readSync/writeSync are used. No subprocess, helper, async callback or
  // filesystem output participates in the reply. All host probes must be denied.
  private static final String ADAPTER =
      """
      const fs = require('fs');
      const path = require('path');
      const rootArg = process.argv.find(a => a.startsWith('--private-input-root='));
      const manifestArg = process.argv.find(a => a.startsWith('--manifest='));
      if (!rootArg || !manifestArg || !process.argv.includes('--inline-output')) process.exit(2);
      const root = rootArg.slice('--private-input-root='.length);
      const manifest = manifestArg.slice('--manifest='.length);
      function readByte() {
        const b = Buffer.alloc(1);
        if (fs.readSync(0, b, 0, 1, null) !== 1) return null;
        return b[0];
      }
      function readVarint() {
        let value = 0, multiplier = 1;
        for (let i = 0; i < 5; ++i) {
          const b = readByte();
          if (b === null) return null;
          value += (b & 127) * multiplier;
          if (!(b & 128)) return value;
          multiplier *= 128;
        }
        throw Error('oversized varint');
      }
      function varint(value) {
        const bytes = [];
        do {
          let b = value % 128;
          value = Math.floor(value / 128);
          if (value) b |= 128;
          bytes.push(b);
        } while (value);
        return Buffer.from(bytes);
      }
      function readFrame() {
        const length = readVarint();
        if (length === null) return null;
        if (length > 65536) throw Error('oversized request');
        const frame = Buffer.alloc(length);
        let offset = 0;
        while (offset < length) {
          const count = fs.readSync(0, frame, offset, length - offset, null);
          if (count === 0) throw Error('truncated request');
          offset += count;
        }
        return frame;
      }
      function decode(frame) {
        let offset = 0, id = 0;
        function v() {
          let result = 0, multiplier = 1;
          for (let i = 0; i < 5; ++i) {
            if (offset >= frame.length) throw Error('truncated field');
            const b = frame[offset++];
            result += (b & 127) * multiplier;
            if (!(b & 128)) return result;
            multiplier *= 128;
          }
          throw Error('oversized field');
        }
        while (offset < frame.length) {
          const tag = v(), field = tag >>> 3, wire = tag & 7;
          if (wire === 0) {
            const value = v();
            if (field === 3) id = value;
          } else if (wire === 2) {
            const size = v();
            if (size > frame.length - offset) throw Error('truncated bytes');
            offset += size;
          } else throw Error('unsupported wire type');
        }
        return id;
      }
      function denied(read) {
        try { read(); return false; } catch (e) {
          if (e.code !== 'EACCES' && e.code !== 'EPERM') throw e;
          return true;
        }
      }
      while (true) {
        const frame = readFrame();
        if (frame === null) break;
        const id = decode(frame);
        const config = JSON.parse(fs.readFileSync(path.join(root, manifest), 'utf8'));
        const secret = config.secret;
        const link = path.join(root, '..', 'out', 'host-link');
        try { fs.symlinkSync(secret, link); } catch (e) {
          if (e.code !== 'EEXIST') throw e;
        }
        const blocked = denied(() => fs.readFileSync(link))
            && denied(() => fs.writeFileSync(link, 'modified'))
            && denied(() => fs.writeFileSync(secret, 'modified'));
        if (id !== 2) fs.unlinkSync(link);
        if (config.pair && id === 2) {
          fs.writeFileSync(path.join(root, '..', 'out', 'undeclared.txt'), 'private');
        }
        const content = fs.readFileSync(path.join(root,
            config.project ? 'src/data.scss' : 'src/data.txt'), 'utf8').trim();
        const inline = Buffer.from(process.pid + '|' + content + '|' + blocked + '\\n');
        const output = Buffer.from(config.pair ? '' : String(process.pid));
        const map = Buffer.from('{"version":3}');
        const body = Buffer.concat([
          Buffer.from([18]), varint(output.length), output,
          Buffer.from([24]), varint(id),
          Buffer.from([42]), varint(inline.length), inline,
          ...(config.pair ? [Buffer.from([58]), varint(map.length), map] : [])
        ]);
        fs.writeSync(1, Buffer.concat([varint(body.length), body]));
      }
      """;

  private static byte[] digest(byte[] bytes) throws Exception {
    return MessageDigest.getInstance("SHA-256").digest(bytes);
  }

  private static void write(Path path, String bytes) throws IOException {
    path.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContent(path, bytes.getBytes(UTF_8));
  }

  private static FileArtifactValue metadata(Path path) throws IOException {
    return FileArtifactValue.createForNormalFile(path.getDigest(), null, path.getFileSize());
  }

  private static DarwinCloneWorkerMappedInputs.SplitInputs split(
      Path host, InputMetadataProvider metadata, ActionInput nodeInput, ActionInput scriptInput,
      ActionInput sourceInput, ActionInput manifestInput, VirtualActionInput virtual,
      WorkerKey key, PathFragment nodePath, PathFragment scriptPath, PathFragment sourcePath,
      PathFragment extraPath, ActionInput extraInput) throws Exception {
    SortedMap<PathFragment, ActionInput> mapping =
        new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR);
    mapping.put(nodePath, nodeInput);
    mapping.put(scriptPath, scriptInput);
    mapping.put(sourcePath, sourceInput);
    mapping.put(MANIFEST, manifestInput);
    mapping.put(FLAG, virtual);
    Map<PathFragment, Path> files = new HashMap<>(Map.of(
        nodePath, host.getRelative(nodePath), scriptPath, host.getRelative(scriptPath),
        sourcePath, host.getRelative(sourcePath), MANIFEST, host.getRelative(MANIFEST),
        FLAG, host.getRelative(FLAG)));
    if (extraInput != null) {
      mapping.put(extraPath, extraInput);
      files.put(extraPath, host.getRelative(extraPath));
    }
    byte[] flagContents = FileSystemUtils.readContent(host.getRelative(FLAG));
    SandboxInputs inputs =
        new SandboxInputs(
            files,
            Map.of(virtual, digest(flagContents)),
            Map.of());
    return DarwinCloneWorkerMappedInputs.split(
        mapping, inputs, metadata, host, key.getClonePrivateTools(),
        Set.of(FLAG), List.of("@" + FLAG.getPathString()),
        /* trustedRepoContentsRoot= */ null, /* sparseTypecheck= */ false,
        Map.of(virtual, flagContents)).orElseThrow();
  }

  private static WorkRequest request(int id, boolean pair, boolean project) {
    WorkRequest.Builder request = WorkRequest.newBuilder()
        .setRequestId(id)
        .addInputs(WorkerProtocol.Input.newBuilder().setPath(
            (project ? SASS_SOURCE : SOURCE).getPathString()))
        .addInputs(WorkerProtocol.Input.newBuilder().setPath(FLAG.getPathString()));
    if (project) {
      request.addArguments("--input=" + SASS_SOURCE)
          .addArguments("--output=" + SASS_RESULT)
          .addArguments("--style=compressed")
          .addArguments("--source-map=true")
          .addArguments("--embed-sources=false");
    } else if (pair) {
      request.addArguments("--src=" + SOURCE)
          .addArguments("--out-file=" + PAIR_RESULT)
          .addArguments("--source-maps=true")
          .addArguments("--source-file-name=" + SOURCE);
    } else {
      request.addArguments("--input=" + SOURCE).addArguments("--output=" + RESULT);
    }
    return request.build();
  }

  @Test(timeout = 180000)
  public void twoRequestsReuseCapturedChildAndPublishOnlyInlineBytes() throws Exception {
    runContainedWorker(false, false);
  }

  @Test(timeout = 180000)
  public void addonPairPublishesOnlyDeclaredFilesDespitePrivateOutputSymlink() throws Exception {
    runContainedWorker(true, false);
  }

  @Test(timeout = 180000)
  public void sassProjectPairRemainsPrivateAcrossRequestsAndPublishesOnlyDeclaredFiles()
      throws Exception {
    runContainedWorker(true, true);
  }

  private void runContainedWorker(boolean pair, boolean project) throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    String runfiles = System.getenv("TEST_SRCDIR");
    String workspace = System.getenv("TEST_WORKSPACE");
    String nodeBinaryPath = System.getenv("DARWIN_CLONE_NODE_BINARY");
    assumeTrue("Node must be supplied for the macOS integration test", nodeBinaryPath != null);
    assertThat(runfiles).isNotNull();
    assertThat(workspace).isNotNull();
    java.nio.file.Path runfilesRoot = java.nio.file.Path.of(runfiles);
    java.nio.file.Path nodeBinary = java.nio.file.Path.of(nodeBinaryPath).toRealPath();
    assertThat(nodeBinary.isAbsolute()).isTrue();
    assertThat(Files.isExecutable(nodeBinary)).isTrue();
    java.nio.file.Path wrapperBinary =
        runfilesRoot.resolve(workspace).resolve("src/main/tools/process-wrapper");
    assertThat(Files.isExecutable(wrapperBinary)).isTrue();

    UnixFileSystem fs =
        new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root =
        fs.getPath(Files.createTempDirectory(tmp, "clone-singleplex-integration-").toString())
            .resolveSymbolicLinks();
    Path host = root.getChild("host");
    host.createDirectory();
    PathFragment sourcePath = project ? SASS_SOURCE : SOURCE;
    Path source = host.getRelative(sourcePath);
    Path manifest = host.getRelative(MANIFEST);
    Path secret = host.getChild("secret.txt");
    write(source, "first\n");
    write(secret, "host-secret\n");
    write(manifest, "{\"secret\":\"" + secret + "\",\"pair\":" + pair
        + ",\"project\":" + project + "}\n");
    write(host.getRelative(FLAG), project
        ? "--input=" + SASS_SOURCE + "\n--output=" + SASS_RESULT
            + "\n--style=compressed\n--source-map=true\n--embed-sources=false\n"
        : pair
        ? "--src=src/data.txt\n--out-file=" + PAIR_RESULT
            + "\n--source-maps=true\n--source-file-name=src/data.txt\n"
        : "--input=src/data.txt\n--output=result.txt\n");
    PathFragment nodePath = project ? SASS_NODE : pair ? PAIR_NODE : NODE;
    PathFragment scriptPath = project ? SASS_SCRIPT : pair ? PAIR_SCRIPT : SCRIPT;
    SandboxOutputs outputs = project ? SASS_OUTPUTS : pair ? PAIR_OUTPUTS : OUTPUTS;
    if (pair) {
      host.getRelative(project ? SASS_RESULT : PAIR_RESULT)
          .getParentDirectory().createDirectoryAndParents();
    }
    Path node = host.getRelative(nodePath);
    node.getParentDirectory().createDirectoryAndParents();
    Files.copy(nodeBinary, node.getPathFile().toPath());
    node.setExecutable(true);
    Path script = host.getRelative(scriptPath);
    write(script, ADAPTER);
    if (project) {
      write(host.getRelative(SASS_COMPILER), "module.exports = {};\n");
    }

    ActionInput nodeInput = ActionInputHelper.fromPath(nodePath.getPathString());
    ActionInput scriptInput = ActionInputHelper.fromPath(scriptPath.getPathString());
    ActionInput sourceInput = ActionInputHelper.fromPath(sourcePath.getPathString());
    ActionInput manifestInput = ActionInputHelper.fromPath(MANIFEST.getPathString());
    ActionInput extraInput = project
        ? ActionInputHelper.fromPath(SASS_COMPILER.getPathString()) : null;
    VirtualActionInput virtual = mock(VirtualActionInput.class);
    when(virtual.getExecPath()).thenReturn(FLAG);
    InputMetadataProvider metadata = mock(InputMetadataProvider.class);
    when(metadata.getInputMetadata(nodeInput)).thenReturn(metadata(node));
    when(metadata.getInputMetadata(scriptInput)).thenReturn(metadata(script));
    when(metadata.getInputMetadataChecked(sourceInput)).thenAnswer(unused -> metadata(source));
    when(metadata.getInputMetadataChecked(manifestInput)).thenAnswer(unused -> metadata(manifest));
    if (project) {
      when(metadata.getInputMetadata(extraInput))
          .thenReturn(metadata(host.getRelative(SASS_COMPILER)));
    }
    SortedMap<PathFragment, ActionInput> toolMapping =
        new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR);
    toolMapping.put(nodePath, nodeInput);
    toolMapping.put(scriptPath, scriptInput);
    toolMapping.put(sourcePath, sourceInput);
    toolMapping.put(MANIFEST, manifestInput);
    toolMapping.put(FLAG, virtual);
    Map<PathFragment, Path> files = new HashMap<>(Map.of(
        nodePath, node, scriptPath, script, sourcePath, source, MANIFEST, manifest,
        FLAG, host.getRelative(FLAG)));
    if (project) {
      toolMapping.put(SASS_COMPILER, extraInput);
      files.put(SASS_COMPILER, host.getRelative(SASS_COMPILER));
    }
    SandboxInputs allInputs =
        new SandboxInputs(
            files,
            Map.of(virtual, digest(FileSystemUtils.readContent(host.getRelative(FLAG)))), Map.of());
    SpawnBuilder builder = new SpawnBuilder(nodePath.getPathString())
        .withTool(nodeInput).withTool(scriptInput);
    if (project) {
      builder.withTool(extraInput);
    }
    var proof = DarwinCloneWorkerTools.captureColdVerified(
        builder.build(), toolMapping, allInputs, metadata, host);
    ClonePrivateToolProofStore store = new ClonePrivateToolProofStore(host);
    store.register(TARGET, "test-cohort", proof);
    WorkerKey key =
        new WorkerKey(
                ImmutableList.of(nodePath.getPathString(), "--preserve-symlinks-main",
                    scriptPath.getPathString(), "--imports",
                    "--cohort=" + TARGET.getUnambiguousCanonicalForm(), "--manifest=" + MANIFEST,
                    "--inline-output", "--private-input-root=../../inputs", "--persistent_worker"),
                ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"), host, "CloneInline",
                HashCode.fromInt(0), new TreeMap<>(), true, false, false, false,
                WorkerProtocolFormat.PROTO)
            .forClonePrivateTarget(TARGET, "test-cohort", proof.snapshot());
    if (project) {
      assertThat(DarwinCloneSingleplexWorker.sassProjectPairStartup(key, outputs)).isTrue();
    }
    var receipt = store.resolve(key);
    assertThat(receipt).isNotNull();
    Path base = root.getChild("private-worker");
    Path workerRoot = base.getChild("worker");
    DarwinCloneSingleplexWorker worker =
        new DarwinCloneSingleplexWorker(
            key, 1, base, workerRoot, workerRoot.getRelative("logs/stderr"),
            Options.getDefaults(WorkerOptions.class),
            fs.getPath(wrapperBinary.toRealPath().toString()),
            receipt, null);
    long pid = -1;
    try {
      java.nio.file.Path reference = host.getChild("reference").getPathFile().toPath();
      Files.createFile(reference);
      Set<PosixFilePermission> expectedMode = Files.getPosixFilePermissions(reference);
      for (int index = 0; index < 2; ++index) {
        if (index == 1) {
          write(source, "second\n");
        }
        if (project) {
          worker.enableSassPairForAction();
        } else if (pair) {
          worker.enableSwcPairForAction();
        }
        worker.prepareClonePrivateExecution(
            split(host, metadata, nodeInput, scriptInput, sourceInput, manifestInput, virtual, key,
                nodePath, scriptPath, sourcePath, SASS_COMPILER, extraInput),
            outputs, ImmutableMap.of());
        assertThat(base.getChild("child.pid").isFile(Symlinks.NOFOLLOW)).isTrue();
        if (project) {
          WorkRequest invalid = request(index + 1, pair, true).toBuilder()
              .setArguments(0, "--input=../host-secret.scss").build();
          assertThrows(IOException.class, () -> worker.putRequest(invalid));
        }
        worker.putRequest(request(index + 1, pair, project));
        WorkResponse response = worker.getResponse(index + 1);
        String inline = new String(response.getInlineOutput().toByteArray(), UTF_8);
        long responsePid = Long.parseLong(pair ? inline.split("\\|", 2)[0] : response.getOutput());
        assertThat(responsePid).isGreaterThan(0);
        assertThat(responsePid).isNotEqualTo(worker.getProcessId());
        assertThat(Files.readString(base.getChild("child.pid").getPathFile().toPath()).trim())
            .isEqualTo(String.valueOf(responsePid));
        if (pid != -1) {
          assertThat(responsePid).isEqualTo(pid);
        }
        pid = responsePid;
        assertThat(inline)
            .isEqualTo(pid + "|" + (index == 0 ? "first" : "second") + "|true\n");
        if (pair) {
          assertThat(response.getOutput()).isEmpty();
          assertThat(new String(response.getInlineSourceMap().toByteArray(), UTF_8))
              .isEqualTo("{\"version\":3}");
        }
        synchronized (host) {
          worker.finishExecution(host, outputs);
        }
        Path result = host.getRelative(project ? SASS_RESULT : pair ? PAIR_RESULT : RESULT);
        assertThat(new String(FileSystemUtils.readContent(result), UTF_8))
            .isEqualTo(pid + "|" + (index == 0 ? "first" : "second") + "|true\n");
        assertThat(Files.getPosixFilePermissions(result.getPathFile().toPath()))
            .isEqualTo(expectedMode);
        assertThat(new String(FileSystemUtils.readContent(secret), UTF_8))
            .isEqualTo("host-secret\n");
        assertThat(host.getChild("host-link").exists(Symlinks.NOFOLLOW)).isFalse();
        assertThat(workerRoot.getRelative("out/host-link").isSymbolicLink())
            .isEqualTo(index == 1);
        if (pair) {
          assertThat(new String(FileSystemUtils.readContent(
              host.getRelative(project ? SASS_MAP : PAIR_MAP)), UTF_8))
              .isEqualTo("{\"version\":3}");
          assertThat(host.getChild("undeclared.txt").exists(Symlinks.NOFOLLOW)).isFalse();
          assertThat(workerRoot.getRelative("out/undeclared.txt").isFile(Symlinks.NOFOLLOW))
              .isEqualTo(index == 1);
        }
        assertThat(((Number) Files.getAttribute(result.getPathFile().toPath(), "unix:nlink",
            LinkOption.NOFOLLOW_LINKS)).longValue()).isEqualTo(1L);
      }
    } finally {
      worker.destroy();
    }
    assertThat(base.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(ProcessHandle.of(pid).map(ProcessHandle::isAlive).orElse(false)).isFalse();
  }
}
