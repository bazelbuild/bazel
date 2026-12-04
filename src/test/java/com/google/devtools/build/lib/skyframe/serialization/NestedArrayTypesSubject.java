// Copyright 2023 The Bazel Authors. All rights reserved.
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

import static java.nio.charset.StandardCharsets.UTF_8;

import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;
import java.util.Random;

/** A subject covering nested arrays for serialization testing. */
@AutoCodec
class NestedArrayTypesSubject {
  private static final int MAX_SUB_ARR_LENGTH = 100;

  final boolean[][] boolArrArr;
  final byte[][] byteArrArr;
  final short[][] shortArrArr;
  final int[][] intArrArr;
  final long[][] longArrArr;
  final float[][] floatArrArr;
  final double[][] doubleArrArr;
  final String[][] objectArrArr;

  @AutoCodec.Instantiator
  NestedArrayTypesSubject(
      boolean[][] boolArrArr,
      byte[][] byteArrArr,
      short[][] shortArrArr,
      int[][] intArrArr,
      long[][] longArrArr,
      float[][] floatArrArr,
      double[][] doubleArrArr,
      String[][] objectArrArr) {
    this.boolArrArr = boolArrArr;
    this.byteArrArr = byteArrArr;
    this.shortArrArr = shortArrArr;
    this.intArrArr = intArrArr;
    this.longArrArr = longArrArr;
    this.floatArrArr = floatArrArr;
    this.doubleArrArr = doubleArrArr;
    this.objectArrArr = objectArrArr;
  }

  /**
   * Non-default constructor to prevent accidental default-construction with initialized values.
   *
   * @param unused ensures that constructor is not called unintentionally in deserialization.
   */
  NestedArrayTypesSubject(Void unused) {
    var rng = new Random(0);

    this.boolArrArr = new boolean[][] {null, null, null, new boolean[] {}, null};
    for (int i = 0; i < 3; i++) {
      int length = rng.nextInt(MAX_SUB_ARR_LENGTH);
      var arr = boolArrArr[i] = new boolean[length];
      for (int j = 0; j < length; j++) {
        arr[j] = rng.nextBoolean();
      }
    }

    this.byteArrArr = new byte[][] {null, null, null, new byte[] {}, null};
    for (int i = 0; i < 3; i++) {
      int length = rng.nextInt(MAX_SUB_ARR_LENGTH);
      var arr = byteArrArr[i] = new byte[length];
      rng.nextBytes(arr);
    }

    this.shortArrArr = new short[][] {null, null, null, new short[] {}, null};
    for (int i = 0; i < 3; i++) {
      int length = rng.nextInt(MAX_SUB_ARR_LENGTH);
      var arr = shortArrArr[i] = new short[length];
      for (int j = 0; j < length; j++) {
        arr[j] = (short) rng.nextInt();
      }
    }

    this.intArrArr = new int[][] {null, null, null, new int[] {}, null};
    for (int i = 0; i < 3; i++) {
      int length = rng.nextInt(MAX_SUB_ARR_LENGTH);
      var arr = intArrArr[i] = new int[length];
      for (int j = 0; j < length; j++) {
        arr[j] = rng.nextInt();
      }
    }

    this.longArrArr = new long[][] {null, null, null, new long[] {}, null};
    for (int i = 0; i < 3; i++) {
      int length = rng.nextInt(MAX_SUB_ARR_LENGTH);
      var arr = longArrArr[i] = new long[length];
      for (int j = 0; j < length; j++) {
        arr[j] = rng.nextLong();
      }
    }

    this.floatArrArr = new float[][] {null, null, null, new float[] {}, null};
    for (int i = 0; i < 3; i++) {
      int length = rng.nextInt(MAX_SUB_ARR_LENGTH);
      var arr = floatArrArr[i] = new float[length];
      for (int j = 0; j < length; j++) {
        arr[j] = rng.nextFloat();
      }
    }

    this.doubleArrArr = new double[][] {null, null, null, new double[] {}, null};
    for (int i = 0; i < 3; i++) {
      int length = rng.nextInt(MAX_SUB_ARR_LENGTH);
      var arr = doubleArrArr[i] = new double[length];
      for (int j = 0; j < length; j++) {
        arr[j] = rng.nextDouble();
      }
    }

    this.objectArrArr = new String[][] {null, null, null, new String[] {}, null};
    for (int i = 0; i < 3; i++) {
      int length = rng.nextInt(MAX_SUB_ARR_LENGTH);
      var arr = objectArrArr[i] = new String[length];
      for (int j = 0; j < length; j++) {
        arr[j] = randomString(rng);
      }
    }
  }

  private static String randomString(Random rng) {
    var arr = new byte[80];
    rng.nextBytes(arr);
    return new String(arr, UTF_8);
  }

  @AutoCodec
  static class NestedArrayTypesInternedSubject extends NestedArrayTypesSubject {
    NestedArrayTypesInternedSubject(Void unused) {
      super(unused);
    }

    @AutoCodec.Interner
    public static NestedArrayTypesInternedSubject intern(NestedArrayTypesInternedSubject subject) {
      return subject;
    }
  }
}
