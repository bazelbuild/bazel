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

package com.google.devtools.build.lib.sandbox;

import static java.nio.charset.StandardCharsets.UTF_8;

import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import javax.annotation.Nullable;

/**
 * An opt-in, process-lifetime Seatbelt policy for a worker with private, cloned inputs.
 *
 * <p>This only writes a policy; it does not launch or enable workers. The caller must create and
 * exclusively own the physical private tree, ensure cloned files have no hardlink aliases to host
 * inputs, launch through {@code sandbox-exec -f}, and arrange for no writable host file descriptors
 * to reach the worker. Seatbelt path checks do not revoke already-open descriptors. The same
 * policy must remain installed for the worker's entire lifetime, not just one request. The worker
 * can write its private tree, except its executable; this is not a read-only input policy.
 */
public final class DarwinCloneWorkerSandboxPolicy {
  private DarwinCloneWorkerSandboxPolicy() {}

  /**
   * Writes a policy confined to {@code workerRoot}; no host input or temporary directory grants.
   *
   * <p>All private paths must already have physical, non-symlinked parents. The executable must
   * exist in the private tree; the log leaves may be absent. {@code hostWorkspace} may be null.
   */
  public static void write(
      Path policy,
      Path workerRoot,
      Path hostExecRoot,
      @Nullable Path hostWorkspace,
      Path workerExecutable,
      Path stdout,
      Path stderr)
      throws IOException {
    requirePhysicalDirectory(workerRoot, "worker root");
    requireDirectory(hostExecRoot, "host execroot");
    if (hostWorkspace != null) {
      requireDirectory(hostWorkspace, "host workspace");
    }
    for (Path host :
        hostWorkspace == null
            ? ImmutableSet.of(hostExecRoot)
            : ImmutableSet.of(hostExecRoot, hostWorkspace)) {
      if (host.getFileSystem() != workerRoot.getFileSystem()
          || overlaps(workerRoot, host)
          || overlaps(workerRoot, host.resolveSymbolicLinks())) {
        throw new IOException("Worker root overlaps host root: " + host);
      }
    }
    requirePrivateFile(workerRoot, policy, "policy");
    requirePrivateFile(workerRoot, workerExecutable, "worker executable");
    requirePrivateFile(workerRoot, stdout, "stdout");
    requirePrivateFile(workerRoot, stderr, "stderr");
    if (!workerExecutable.isFile(Symlinks.NOFOLLOW) || !workerExecutable.isExecutable()) {
      throw new IOException("Worker executable must be an executable private file: " + workerExecutable);
    }
    if (policy.equals(workerExecutable)
        || policy.equals(stdout)
        || policy.equals(stderr)
        || stdout.equals(stderr)
        || workerExecutable.equals(stdout)
        || workerExecutable.equals(stderr)) {
      throw new IOException("Worker policy, executable and logs must be distinct files");
    }

    Path staged =
        policy.getParentDirectory().getChild(policy.getBaseName() + ".staging-" + UUID.randomUUID());
    requirePrivateFile(workerRoot, staged, "staged policy");
    if (staged.exists(Symlinks.NOFOLLOW)) {
      throw new IOException("Staged worker policy already exists: " + staged);
    }
    try {
      DarwinSandboxedSpawnRunner.writeConfig(
          staged,
          ImmutableSet.of(workerRoot),
          ImmutableSet.of(),
          // Do not emit action-sandbox loopback exceptions: an unqualified later deny does not
          // override their more specific Seatbelt rules. Deny all network operations below.
          /* allowNetwork= */ true,
          /* statisticsPath= */ null,
          hostExecRoot,
          hostWorkspace,
          workerRoot,
          new FileOutErr(stdout, stderr),
          workerExecutable,
          workerRoot);
      // writeConfig permits unsandboxed /bin/ps for actions; block it for long-lived workers.
      try (PrintWriter out =
          new PrintWriter(
              new BufferedWriter(new OutputStreamWriter(staged.getOutputStream(true), UTF_8)))) {
        out.println("(deny network*)");
        out.println("(deny process-exec (literal \"/bin/ps\"))");
        out.println("(deny file-write* (literal \"" + escape(workerExecutable) + "\"))");
        if (out.checkError()) {
          throw new IOException("Could not finish worker Seatbelt policy: " + staged);
        }
      }
      staged.renameTo(policy);
    } finally {
      staged.delete();
    }
  }

  /**
   * Writes an alternative, default-off policy with immutable inputs/tools and disjoint writable
   * out/tmp/logs trees. Does not prepare inputs, launch a worker, or establish response quiescence.
   * The caller must exclusively own these trees during validation and policy installation; later
   * input refreshes must preserve the same physical layout and revalidate contained relative
   * symlinks in read-only trees. No writable input/host FDs may be inherited by the worker. Only
   * the six named direct children may contain worker data; {@code execroot/_main} is a physical,
   * read-only cwd, not an output directory.
   */
  public static void writeReadOnlyInputs(
      Path policy,
      Path workerRoot,
      Path hostExecRoot,
      @Nullable Path hostWorkspace,
      Path inputsRoot,
      Path toolsRoot,
      Path outRoot,
      Path tmpRoot,
      Path logsRoot,
      Path execRoot,
      Path workerExecutable,
      Path stdout,
      Path stderr)
      throws IOException {
    writeReadOnlyInputs(
        policy, workerRoot, hostExecRoot, hostWorkspace, inputsRoot, toolsRoot, outRoot,
        tmpRoot, logsRoot, execRoot, workerExecutable, stdout, stderr,
        /* denyFork= */ false);
  }

  /** As above, but optionally disallows all descendants of a single-process worker adapter. */
  public static void writeReadOnlyInputs(
      Path policy,
      Path workerRoot,
      Path hostExecRoot,
      @Nullable Path hostWorkspace,
      Path inputsRoot,
      Path toolsRoot,
      Path outRoot,
      Path tmpRoot,
      Path logsRoot,
      Path execRoot,
      Path workerExecutable,
      Path stdout,
      Path stderr,
      boolean denyFork)
      throws IOException {
    if (OS.getCurrent() != OS.DARWIN) {
      throw new IOException("Read-only worker inputs require macOS Seatbelt");
    }
    requirePhysicalDirectory(workerRoot, "worker root");
    requireDirectory(hostExecRoot, "host execroot");
    if (hostWorkspace != null) {
      requireDirectory(hostWorkspace, "host workspace");
    }
    for (Path host :
        hostWorkspace == null
            ? ImmutableSet.of(hostExecRoot)
            : ImmutableSet.of(hostExecRoot, hostWorkspace)) {
      if (host.getFileSystem() != workerRoot.getFileSystem()
          || overlaps(workerRoot, host)
          || overlaps(workerRoot, host.resolveSymbolicLinks())) {
        throw new IOException("Worker root overlaps host root: " + host);
      }
    }
    ImmutableSet<Path> compartments =
        ImmutableSet.of(inputsRoot, toolsRoot, outRoot, tmpRoot, logsRoot, execRoot);
    if (compartments.size() != 6) {
      throw new IOException("Clone-private worker compartments must be distinct");
    }
    for (Path compartment : compartments) {
      if (compartment.getFileSystem() != workerRoot.getFileSystem()
          || !workerRoot.equals(compartment.getParentDirectory())) {
        throw new IOException("Clone-private worker compartment must be a direct child: " + compartment);
      }
      requirePhysicalDirectory(compartment, "worker compartment");
    }
    requireNamedCompartment(workerRoot, inputsRoot, "inputs");
    requireNamedCompartment(workerRoot, toolsRoot, "tools");
    requireNamedCompartment(workerRoot, outRoot, "out");
    requireNamedCompartment(workerRoot, tmpRoot, "tmp");
    requireNamedCompartment(workerRoot, logsRoot, "logs");
    requireNamedCompartment(workerRoot, execRoot, "execroot");
    requirePhysicalDirectory(execRoot.getChild("_main"), "worker cwd");
    ImmutableSet<java.nio.file.Path> readonlyRoots =
        ImmutableSet.of(nioPath(inputsRoot), nioPath(toolsRoot), nioPath(execRoot));
    java.nio.file.Path nioWorkerRoot = nioPath(workerRoot);
    for (Path readonly : ImmutableSet.of(inputsRoot, toolsRoot, execRoot)) {
      requireAliasFreeTree(readonly, nioWorkerRoot, readonlyRoots);
    }
    for (Path writable : ImmutableSet.of(outRoot, tmpRoot, logsRoot)) {
      requireAliasFreeTree(writable, nioWorkerRoot, ImmutableSet.of());
    }
    requirePrivateFile(workerRoot, policy, "policy");
    requirePrivateFile(workerRoot, workerExecutable, "worker executable");
    requirePrivateFile(workerRoot, stdout, "stdout");
    requirePrivateFile(workerRoot, stderr, "stderr");
    if (!workerRoot.equals(policy.getParentDirectory())
        || !workerExecutable.startsWith(toolsRoot)
        || !workerExecutable.isFile(Symlinks.NOFOLLOW)
        || !workerExecutable.isExecutable()
        || !logsRoot.equals(stdout.getParentDirectory())
        || !logsRoot.equals(stderr.getParentDirectory())
        || policy.equals(workerExecutable)
        || stdout.equals(stderr)) {
      throw new IOException("Unsafe read-only worker policy, executable or logs");
    }
    for (Dirent entry : workerRoot.readdir(Symlinks.NOFOLLOW)) {
      Path child = workerRoot.getChild(entry.getName());
      if (!compartments.contains(child) && !child.equals(policy)) {
        throw new IOException("Unexpected read-visible worker root entry: " + child);
      }
    }

    Path staged =
        policy.getParentDirectory().getChild(policy.getBaseName() + ".staging-" + UUID.randomUUID());
    requirePrivateFile(workerRoot, staged, "staged policy");
    if (staged.exists(Symlinks.NOFOLLOW)) {
      throw new IOException("Staged worker policy already exists: " + staged);
    }
    try {
      DarwinSandboxedSpawnRunner.writeConfig(
          staged,
          ImmutableSet.of(),
          ImmutableSet.of(),
          /* allowNetwork= */ true,
          /* statisticsPath= */ null,
          hostExecRoot,
          hostWorkspace,
          workerRoot,
          new FileOutErr(stdout, stderr),
          workerExecutable,
          workerRoot);
      try (PrintWriter out =
          new PrintWriter(
              new BufferedWriter(new OutputStreamWriter(staged.getOutputStream(true), UTF_8)))) {
        out.println("(deny network*)");
        out.println("(deny process-exec (literal \"/bin/ps\"))");
        if (denyFork) {
          out.println("(deny process-fork)");
        }
        // writeConfig grants workerRoot for actions. Revoke it before granting only disjoint
        // writable compartments. The input/tool and host denies must follow every write allow.
        out.println("(deny file-write* (subpath \"" + escape(workerRoot) + "\"))");
        for (Path writable : ImmutableSet.of(outRoot, tmpRoot, logsRoot)) {
          out.println("(allow file-write* (subpath \"" + escape(writable) + "\"))");
        }
        for (Path readonly : ImmutableSet.of(inputsRoot, toolsRoot, execRoot)) {
          out.println("(deny file-write* (subpath \"" + escape(readonly) + "\"))");
        }
        for (Path host :
            hostWorkspace == null
                ? ImmutableSet.of(hostExecRoot)
                : ImmutableSet.of(hostExecRoot, hostWorkspace)) {
          out.println("(deny file-write* (subpath \"" + escape(host.resolveSymbolicLinks()) + "\"))");
          out.println("(deny file-write* (subpath \"" + escape(host) + "\"))");
        }
        out.println("(deny process-exec (subpath \"" + escape(workerRoot) + "\"))");
        out.println("(allow process-exec (subpath \"" + escape(toolsRoot) + "\"))");
        if (out.checkError()) {
          throw new IOException("Could not finish read-only worker policy: " + staged);
        }
      }
      staged.renameTo(policy);
    } finally {
      staged.delete();
    }
  }

  private static java.nio.file.Path nioPath(Path path) throws IOException {
    java.nio.file.Path nio = path.getFileSystem().getNioPath(path.asFragment());
    if (nio == null) {
      throw new IOException("Cannot inspect worker compartment: " + path);
    }
    return nio;
  }

  private static void requireAliasFreeTree(
      Path root, java.nio.file.Path workerRoot, ImmutableSet<java.nio.file.Path> readonlyRoots)
      throws IOException {
    java.nio.file.Path nio = nioPath(root);
    Files.walkFileTree(
        nio,
        new SimpleFileVisitor<>() {
          @Override
          public FileVisitResult visitFile(java.nio.file.Path file, BasicFileAttributes attributes)
              throws IOException {
            if (attributes.isSymbolicLink() && !readonlyRoots.isEmpty()) {
              requireContainedLink(file, workerRoot, readonlyRoots);
            } else if (!attributes.isRegularFile()
                || ((Number) Files.getAttribute(file, "unix:nlink", LinkOption.NOFOLLOW_LINKS))
                        .longValue() != 1L) {
              throw new IOException("Worker compartment contains a link or special file: " + file);
            }
            return FileVisitResult.CONTINUE;
          }
        });
  }

  private static void requireContainedLink(
      java.nio.file.Path link,
      java.nio.file.Path workerRoot,
      ImmutableSet<java.nio.file.Path> readonlyRoots)
      throws IOException {
    ArrayDeque<String> remaining = new ArrayDeque<>();
    remaining.addLast(link.getFileName().toString());
    java.nio.file.Path current = link.getParent();
    int links = 0;
    while (!remaining.isEmpty()) {
      String component = remaining.removeFirst();
      if (component.equals(".") || component.isEmpty()) {
        continue;
      }
      if (component.equals("..")) {
        current = current.getParent();
        if (current == null || !current.startsWith(workerRoot)) {
          throw new IOException("Worker link escapes its private root: " + link);
        }
        continue;
      }
      java.nio.file.Path next = current.resolve(component);
      if (!readonlyRoots.stream().anyMatch(next::startsWith)) {
        throw new IOException("Worker link reaches a writable or external path: " + link);
      }
      BasicFileAttributes attributes =
          Files.readAttributes(next, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
      if (attributes.isSymbolicLink()) {
        if (++links > 40) {
          throw new IOException("Worker link has a cycle or excessive indirection: " + link);
        }
        java.nio.file.Path target = Files.readSymbolicLink(next);
        if (target.isAbsolute()) {
          throw new IOException("Worker link has an absolute target: " + next);
        }
        List<String> parts = new ArrayList<>();
        for (java.nio.file.Path part : target) {
          parts.add(part.toString());
        }
        for (int i = parts.size() - 1; i >= 0; --i) {
          remaining.addFirst(parts.get(i));
        }
      } else {
        if (!attributes.isDirectory() && !attributes.isRegularFile()) {
          throw new IOException("Worker link reaches a special file: " + next);
        }
        if (!remaining.isEmpty() && !attributes.isDirectory()) {
          throw new IOException("Worker link traverses a non-directory: " + next);
        }
        current = next;
      }
    }
    if (current.equals(workerRoot)) {
      throw new IOException("Worker link targets the policy-bearing root: " + link);
    }
  }

  private static void requireDirectory(Path path, String name) throws IOException {
    if (!path.asFragment().isAbsolute() || !path.isDirectory()) {
      throw new IOException("Expected an existing absolute " + name + ": " + path);
    }
  }

  private static void requireNamedCompartment(Path workerRoot, Path compartment, String name)
      throws IOException {
    if (!compartment.equals(workerRoot.getChild(name))) {
      throw new IOException(
          "Clone-private worker " + name + " compartment has wrong path: " + compartment);
    }
  }

  private static void requirePhysicalDirectory(Path path, String name) throws IOException {
    requireDirectory(path, name);
    if (!path.equals(path.resolveSymbolicLinks())) {
      throw new IOException("Expected a physical " + name + ": " + path);
    }
  }

  private static void requirePrivateFile(Path root, Path path, String name) throws IOException {
    if (path.getFileSystem() != root.getFileSystem()
        || !path.startsWith(root)
        || path.equals(root)
        || path.isSymbolicLink()) {
      throw new IOException("Unsafe private " + name + ": " + path);
    }
    Path parent = path.getParentDirectory();
    requirePhysicalDirectory(parent, name + " parent");
    if (path.exists(Symlinks.NOFOLLOW) && !path.isFile(Symlinks.NOFOLLOW)) {
      throw new IOException("Expected a private file for " + name + ": " + path);
    }
    if (path.exists(Symlinks.NOFOLLOW) && OS.getCurrent() == OS.DARWIN) {
      java.nio.file.Path nioPath = path.getFileSystem().getNioPath(path.asFragment());
      if (nioPath == null) {
        throw new IOException("Cannot verify link count of private " + name + ": " + path);
      }
      try {
        Object links = Files.getAttribute(nioPath, "unix:nlink", LinkOption.NOFOLLOW_LINKS);
        if (!(links instanceof Number count) || count.longValue() != 1) {
          throw new IOException("Private " + name + " has a hardlink alias: " + path);
        }
      } catch (UnsupportedOperationException | SecurityException e) {
        throw new IOException("Cannot verify link count of private " + name + ": " + path, e);
      }
    }
  }

  private static String escape(Path path) {
    return path.getPathString().replace("\\", "\\\\").replace("\"", "\\\"");
  }

  private static boolean overlaps(Path left, Path right) {
    return left.startsWith(right) || right.startsWith(left);
  }
}
