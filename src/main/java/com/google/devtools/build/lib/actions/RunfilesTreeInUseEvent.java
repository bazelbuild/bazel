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

package com.google.devtools.build.lib.actions;

import com.google.devtools.build.lib.events.ExtendedEventHandler.Postable;
import com.google.devtools.build.lib.vfs.PathFragment;

/**
 * Posted when a runfiles tree with copies in place of symlinks couldn't be updated, which on
 * Windows happens while a process uses an outdated copy.
 *
 * <p>Subscribers must release the files that Bazel's own idle processes use before they return,
 * because the update is then tried again.
 *
 * @param runfilesDir the exec path of the runfiles tree
 */
public record RunfilesTreeInUseEvent(PathFragment runfilesDir) implements Postable {}
