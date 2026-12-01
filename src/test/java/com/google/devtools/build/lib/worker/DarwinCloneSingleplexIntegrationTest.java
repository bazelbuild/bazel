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
  private static final PathFragment SOURCE = PathFragment.create("src/data.txt");
  private static final PathFragment MANIFEST = PathFragment.create("bazel-out/adapter.json");
  private static final PathFragment FLAG = PathFragment.create("flags/request.txt");
  private static final PathFragment RESULT = PathFragment.create("result.txt");
  private static final SandboxOutputs OUTPUTS =
      SandboxOutputs.create(ImmutableMap.of(RESULT, RESULT), ImmutableMap.of());

  // Only synchronous readSync/writeSync are used. No subprocess, helper, async callback or
  // filesystem output participates in the reply. The two host probes must both be denied.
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
        const secret = JSON.parse(fs.readFileSync(path.join(root, manifest), 'utf8')).secret;
        const link = path.join(root, '..', 'out', 'host-link');
        try { fs.symlinkSync(secret, link); } catch (e) {
          if (e.code !== 'EEXIST') throw e;
        }
        const blocked = denied(() => fs.readFileSync(link))
            && denied(() => fs.writeFileSync(link, 'modified'))
            && denied(() => fs.writeFileSync(secret, 'modified'));
        const content = fs.readFileSync(path.join(root, 'src/data.txt'), 'utf8').trim();
        const inline = Buffer.from(process.pid + '|' + content + '|' + blocked + '\\n');
        const output = Buffer.from(String(process.pid));
        const body = Buffer.concat([
          Buffer.from([18]), varint(output.length), output,
          Buffer.from([24]), varint(id),
          Buffer.from([42]), varint(inline.length), inline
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
      WorkerKey key) throws Exception {
    SortedMap<PathFragment, ActionInput> mapping =
        new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR);
    mapping.put(NODE, nodeInput);
    mapping.put(SCRIPT, scriptInput);
    mapping.put(SOURCE, sourceInput);
    mapping.put(MANIFEST, manifestInput);
    mapping.put(FLAG, virtual);
    SandboxInputs inputs =
        new SandboxInputs(
            Map.of(NODE, host.getRelative(NODE), SCRIPT, host.getRelative(SCRIPT),
                SOURCE, host.getRelative(SOURCE), MANIFEST, host.getRelative(MANIFEST),
                FLAG, host.getRelative(FLAG)),
            Map.of(virtual, digest(FileSystemUtils.readContent(host.getRelative(FLAG)))),
            Map.of());
    return DarwinCloneWorkerMappedInputs.split(
        mapping, inputs, metadata, host, key.getClonePrivateTools(),
        Set.of(FLAG), List.of("@" + FLAG.getPathString())).orElseThrow();
  }

  private static WorkRequest request(int id) {
    return WorkRequest.newBuilder()
        .setRequestId(id)
        .addArguments("--input=" + SOURCE)
        .addArguments("--output=" + RESULT)
        .addInputs(WorkerProtocol.Input.newBuilder().setPath(SOURCE.getPathString()))
        .addInputs(WorkerProtocol.Input.newBuilder().setPath(FLAG.getPathString()))
        .build();
  }

  @Test(timeout = 180000)
  public void twoRequestsReuseCapturedChildAndPublishOnlyInlineBytes() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    String runfiles = System.getenv("TEST_SRCDIR");
    String workspace = System.getenv("TEST_WORKSPACE");
    String nodePath = System.getenv("DARWIN_CLONE_NODE_BINARY");
    assumeTrue("Node must be supplied for the macOS integration test", nodePath != null);
    assertThat(runfiles).isNotNull();
    assertThat(workspace).isNotNull();
    java.nio.file.Path runfilesRoot = java.nio.file.Path.of(runfiles);
    java.nio.file.Path nodeBinary = java.nio.file.Path.of(nodePath).toRealPath();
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
    Path source = host.getRelative(SOURCE);
    Path manifest = host.getRelative(MANIFEST);
    Path secret = host.getChild("secret.txt");
    write(source, "first\n");
    write(secret, "host-secret\n");
    write(manifest, "{\"secret\":\"" + secret + "\"}\n");
    write(host.getRelative(FLAG), "--input=src/data.txt\n--output=result.txt\n");
    Path node = host.getRelative(NODE);
    node.getParentDirectory().createDirectoryAndParents();
    Files.copy(nodeBinary, node.getPathFile().toPath());
    node.setExecutable(true);
    Path script = host.getRelative(SCRIPT);
    write(script, ADAPTER);

    ActionInput nodeInput = ActionInputHelper.fromPath(NODE.getPathString());
    ActionInput scriptInput = ActionInputHelper.fromPath(SCRIPT.getPathString());
    ActionInput sourceInput = ActionInputHelper.fromPath(SOURCE.getPathString());
    ActionInput manifestInput = ActionInputHelper.fromPath(MANIFEST.getPathString());
    VirtualActionInput virtual = mock(VirtualActionInput.class);
    when(virtual.getExecPath()).thenReturn(FLAG);
    InputMetadataProvider metadata = mock(InputMetadataProvider.class);
    when(metadata.getInputMetadata(nodeInput)).thenReturn(metadata(node));
    when(metadata.getInputMetadata(scriptInput)).thenReturn(metadata(script));
    when(metadata.getInputMetadataChecked(sourceInput)).thenAnswer(unused -> metadata(source));
    when(metadata.getInputMetadataChecked(manifestInput)).thenAnswer(unused -> metadata(manifest));
    SortedMap<PathFragment, ActionInput> toolMapping =
        new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR);
    toolMapping.put(NODE, nodeInput);
    toolMapping.put(SCRIPT, scriptInput);
    toolMapping.put(SOURCE, sourceInput);
    toolMapping.put(MANIFEST, manifestInput);
    toolMapping.put(FLAG, virtual);
    SandboxInputs allInputs =
        new SandboxInputs(
            Map.of(NODE, node, SCRIPT, script, SOURCE, source, MANIFEST, manifest,
                FLAG, host.getRelative(FLAG)),
            Map.of(virtual, digest(FileSystemUtils.readContent(host.getRelative(FLAG)))), Map.of());
    var proof =
        DarwinCloneWorkerTools.captureColdVerified(
            new SpawnBuilder(NODE.getPathString())
                .withTool(nodeInput).withTool(scriptInput).build(),
            toolMapping, allInputs, metadata, host);
    ClonePrivateToolProofStore store = new ClonePrivateToolProofStore(host);
    store.register(TARGET, "test-cohort", proof);
    WorkerKey key =
        new WorkerKey(
                ImmutableList.of(NODE.getPathString(), "--preserve-symlinks-main",
                    SCRIPT.getPathString(), "--imports",
                    "--cohort=" + TARGET.getUnambiguousCanonicalForm(), "--manifest=" + MANIFEST,
                    "--inline-output", "--private-input-root=../../inputs", "--persistent_worker"),
                ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"), host, "CloneInline",
                HashCode.fromInt(0), new TreeMap<>(), true, false, false, false,
                WorkerProtocolFormat.PROTO)
            .forClonePrivateTarget(TARGET, "test-cohort", proof.snapshot());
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
        worker.prepareClonePrivateExecution(
            split(host, metadata, nodeInput, scriptInput, sourceInput, manifestInput, virtual, key),
            OUTPUTS, ImmutableMap.of());
        assertThat(base.getChild("child.pid").isFile(Symlinks.NOFOLLOW)).isTrue();
        worker.putRequest(request(index + 1));
        WorkResponse response = worker.getResponse(index + 1);
        long responsePid = Long.parseLong(response.getOutput());
        assertThat(responsePid).isGreaterThan(0);
        assertThat(responsePid).isNotEqualTo(worker.getProcessId());
        assertThat(Files.readString(base.getChild("child.pid").getPathFile().toPath()).trim())
            .isEqualTo(String.valueOf(responsePid));
        if (pid != -1) {
          assertThat(responsePid).isEqualTo(pid);
        }
        pid = responsePid;
        assertThat(new String(response.getInlineOutput().toByteArray(), UTF_8))
            .isEqualTo(pid + "|" + (index == 0 ? "first" : "second") + "|true\n");
        synchronized (host) {
          worker.finishExecution(host, OUTPUTS);
        }
        Path result = host.getRelative(RESULT);
        assertThat(new String(FileSystemUtils.readContent(result), UTF_8))
            .isEqualTo(pid + "|" + (index == 0 ? "first" : "second") + "|true\n");
        assertThat(Files.getPosixFilePermissions(result.getPathFile().toPath()))
            .isEqualTo(expectedMode);
        assertThat(new String(FileSystemUtils.readContent(secret), UTF_8))
            .isEqualTo("host-secret\n");
        assertThat(host.getChild("host-link").exists(Symlinks.NOFOLLOW)).isFalse();
        assertThat(workerRoot.getRelative("out/host-link").isSymbolicLink()).isTrue();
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
