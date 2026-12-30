// Copyright 2014 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.util;

import com.google.common.base.Ascii;
import java.util.Comparator;

/**
 * Detects the running operating system and returns a describing enum value.
 */
public enum OS {
  DARWIN("osx", "Mac OS X", true),
  FREEBSD("freebsd", "FreeBSD", true),
  OPENBSD("openbsd", "OpenBSD", true),
  LINUX("linux", "Linux", true),
  WINDOWS("windows", "Windows", false),
  UNKNOWN("unknown", "", false);

  private final String canonicalName;
  private final String detectionName;
  private final boolean isPosixCompatible;

  OS(String canonicalName, String detectionName, boolean isPosixCompatible) {
    this.canonicalName = canonicalName;
    this.detectionName = detectionName;
    this.isPosixCompatible = isPosixCompatible;
  }

  public String getCanonicalName() {
    return canonicalName;
  }

  public boolean isPosixCompatible() {
    return isPosixCompatible;
  }

  @Override
  public String toString() {
    return getCanonicalName();
  }

  private static final OS HOST_SYSTEM = determineCurrentOs();

  /**
   * The current operating system.
   */
  public static OS getCurrent() {
    return HOST_SYSTEM;
  }

  public static String getVersion() {
    return System.getProperty("os.version");
  }

  /**
   * Orders environment variable names. On Windows, names that only differ in case refer to the same
   * variable and thus compare as equal.
   */
  public static final Comparator<String> ENV_VAR_NAME_ORDER =
      Comparator.comparing(OS::canonicalEnvVarName);

  /**
   * Returns the spelling of the environment variable name {@code name} that is shared by all names
   * referring to the same variable. On Windows, this upper-cases ASCII letters, which also works
   * for names in Bazel's internal string encoding.
   */
  public static String canonicalEnvVarName(String name) {
    return HOST_SYSTEM == WINDOWS ? Ascii.toUpperCase(name) : name;
  }

  // We inject an OS name through blaze.os, so we can have
  // some coverage for Windows specific code on Linux.
  private static OS determineCurrentOs() {
    String osName = System.getProperty("blaze.os");
    if (osName == null) {
      osName = System.getProperty("os.name");
    }

    if (osName == null) {
      return OS.UNKNOWN;
    }

    for (OS os : OS.values()) {
      // Windows have many names, all starting with "Windows".
      if (osName.startsWith(os.detectionName)) {
        return os;
      }
    }

    return OS.UNKNOWN;
  }
}
