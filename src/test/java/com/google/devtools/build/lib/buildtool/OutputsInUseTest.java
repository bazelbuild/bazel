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
package com.google.devtools.build.lib.buildtool;

import static org.junit.Assert.assertThrows;

import com.google.common.eventbus.Subscribe;
import com.google.devtools.build.lib.actions.ActionOutputsInUseEvent;
import com.google.devtools.build.lib.actions.BuildFailedException;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.IOException;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests rebuilding an output that a process uses, which Windows refuses to delete. */
@RunWith(JUnit4.class)
public class OutputsInUseTest extends BuildIntegrationTestCase {

  private volatile boolean outputInUse = false;

  @Override
  protected boolean realFileSystem() {
    // Must have real filesystem for MockTools to give us an environment we can execute actions in.
    return true;
  }

  @Override
  protected FileSystem createFileSystem() {
    return new UnixFileSystem(DigestHashFunction.SHA256, /* hashAttributeName= */ "") {
      @Override
      public boolean delete(PathFragment path) throws IOException {
        if (outputInUse && path.endsWith(PathFragment.create("foo/tool.exe"))) {
          throw new IOException(path.getPathString() + " (Permission denied)");
        }
        return super.delete(path);
      }
    };
  }

  @Before
  public void buildToolThenUseIt() throws Exception {
    write("foo/BUILD", "genrule(name = 'foo', outs = ['tool.exe'], cmd = 'echo old > $@')");
    buildTarget("//foo:foo");
    outputInUse = true;
    write("foo/BUILD", "genrule(name = 'foo', outs = ['tool.exe'], cmd = 'echo new > $@')");
  }

  @Test
  public void releasedOutputIsRebuilt() throws Exception {
    runtimeWrapper.registerSubscriber(
        new Object() {
          @Subscribe
          public void release(ActionOutputsInUseEvent event) {
            outputInUse = false;
            event.markReleased();
          }
        });

    buildTarget("//foo:foo");

    assertContents("new", "//foo:foo");
  }

  @Test
  public void outputStillInUseFailsTheAction() throws Exception {
    assertThrows(BuildFailedException.class, () -> buildTarget("//foo:foo"));

    events.assertContainsError("failed to delete output files before executing action");
  }

  @Test
  public void outputNotReleasedFailsTheAction() throws Exception {
    runtimeWrapper.registerSubscriber(
        new Object() {
          @Subscribe
          public void ignore(ActionOutputsInUseEvent event) {
            outputInUse = false;
          }
        });

    // Even though the output could now be deleted, it isn't retried without a release.
    assertThrows(BuildFailedException.class, () -> buildTarget("//foo:foo"));

    events.assertContainsError("failed to delete output files before executing action");
  }
}
