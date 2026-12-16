// Copyright 2024 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.skyframe.serialization;

import static com.google.common.truth.Truth.assertThat;

import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedList;
import java.util.List;
import net.bytebuddy.ByteBuddy;
import net.bytebuddy.NamingStrategy;
import net.bytebuddy.description.type.TypeDescription;
import net.bytebuddy.implementation.FixedValue;
import net.bytebuddy.matcher.ElementMatchers;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class CodecScannerTest {
  @SuppressWarnings({"JdkObsolete"})
  private static final List<Object> UNMODIFIABLE_SEQUENTIAL_LIST_EXAMPLE =
      Collections.unmodifiableList(new LinkedList<>());

  @Test
  public void testInitializeRegistry() throws Exception {
    ObjectCodecRegistry registry = AutoRegistry.get();
    assertThat(registry.getCodecDescriptorForObject(PathFragment.create("foo/bar"))).isNotNull();

    assertThat(registry.getCodecDescriptorForObject(UNMODIFIABLE_SEQUENTIAL_LIST_EXAMPLE).codec())
        .isInstanceOf(DynamicCodec.class);
    assertThat(
            registry
                .getCodecDescriptorForObject(Collections.unmodifiableList(new ArrayList<>()))
                .codec())
        .isInstanceOf(DynamicCodec.class);

    assertThat(registry.classNames()).isInOrder();
    assertThat(
            registry.classNames().stream()
                .filter(name ->
                    name.startsWith("com.google.devtools.build.lib.skyframe.serialization")))
        .isEmpty();
  }

  /** Verifies that dynamically injected classes do not affect the results of the codec scan. */
  @Test
  public void testClassInjection() throws Exception {
    // Setup. Creates a codec registry before and after injecting a synthetic class into the
    // system class loader.
    ObjectCodecRegistry before = createRegistry();

    Class<?> dynamicType =
        new ByteBuddy()
            .with(
                new NamingStrategy.AbstractBase() {
                  @Override
                  public String name(TypeDescription unused) {
                    return "com.google.devtools.build.lib.SynthesizedTypeForTesting";
                  }
                })
            .subclass(Object.class)
            .method(ElementMatchers.named("toString"))
            .intercept(FixedValue.value("Hello World!"))
            .make()
            .load(ClassLoader.getSystemClassLoader())
            .getLoaded();
    // Sanity checks the sythesized type.
    Object syntheticObject = dynamicType.getConstructor().newInstance();
    assertThat(syntheticObject.getClass().getName())
        .isEqualTo("com.google.devtools.build.lib.SynthesizedTypeForTesting");
    assertThat(syntheticObject.toString()).isEqualTo("Hello World!");

    ObjectCodecRegistry after = createRegistry();

    // Verifies that the registry contents are not affected by the injected class.
    assertThat(before.classNames()).isEqualTo(after.classNames());
  }

  private static ObjectCodecRegistry createRegistry() {
    try {
      return CodecScanner.initializeCodecRegistry((name) -> name.startsWith("com.google.devtools"))
          .build();
    } catch (IOException | ReflectiveOperationException e) {
      throw new IllegalStateException(e);
    }
  }
}
