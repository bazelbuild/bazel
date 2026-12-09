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

import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;

/** Subject covering array types for serialization testing. */
@AutoCodec
class ArrayTypesSubject {
  final boolean[] boolArr;
  final byte[] byteArr;
  final short[] shortArr;
  final char[] charArr;
  final int[] intArr;
  final long[] longArr;
  final float[] floatArr;
  final double[] doubleArr;
  final String[] objectArr;

  final transient boolean[] tBoolArr;
  final transient byte[] tByteArr;
  final transient short[] tShortArr;
  final transient char[] tCharArr;
  final transient int[] tIntArr;
  final transient long[] tLongArr;
  final transient float[] tFloatArr;
  final transient double[] tDoubleArr;
  final transient String[] tObjectArr;

  @AutoCodec.Instantiator
  ArrayTypesSubject(
      boolean[] boolArr,
      byte[] byteArr,
      short[] shortArr,
      char[] charArr,
      int[] intArr,
      long[] longArr,
      float[] floatArr,
      double[] doubleArr,
      String[] objectArr) {
    this.boolArr = boolArr;
    this.byteArr = byteArr;
    this.shortArr = shortArr;
    this.charArr = charArr;
    this.intArr = intArr;
    this.longArr = longArr;
    this.floatArr = floatArr;
    this.doubleArr = doubleArr;
    this.objectArr = objectArr;

    this.tBoolArr = null;
    this.tByteArr = null;
    this.tShortArr = null;
    this.tCharArr = null;
    this.tIntArr = null;
    this.tLongArr = null;
    this.tFloatArr = null;
    this.tDoubleArr = null;
    this.tObjectArr = null;
  }

  /**
   * Non-default constructor to prevent accidental default-construction with initialized values.
   *
   * @param unused ensures that constructor is not called unintentionally in deserialization.
   */
  ArrayTypesSubject(Void unused) {
    boolArr = new boolean[] {false, true, true};
    byteArr = new byte[] {(byte) 0xDE, (byte) 0xAD, (byte) 0xBE, (byte) 0xEF};
    shortArr = new short[] {Short.MIN_VALUE, Short.MAX_VALUE, (short) 1234, (short) 0};
    charArr = "tedium".toCharArray();
    intArr = new int[] {Integer.MIN_VALUE, Integer.MAX_VALUE, 0, 10, 15};
    longArr = new long[] {Long.MIN_VALUE, Long.MAX_VALUE, 0, -1};
    // TODO(b/376069650): should this be -MAX_VALUE?
    floatArr = new float[] {Float.MIN_VALUE, Float.MAX_VALUE, -1F};
    // TODO(b/376069650): should this be -MAX_VALUE?
    doubleArr = new double[] {Double.MIN_VALUE, Double.MAX_VALUE, 1e16, 10e-15, -1e90};
    objectArr = new String[] {"abc", "def", ""};

    tBoolArr = boolArr;
    tByteArr = byteArr;
    tShortArr = shortArr;
    tCharArr = charArr;
    tIntArr = intArr;
    tLongArr = longArr;
    tFloatArr = floatArr;
    tDoubleArr = doubleArr;
    tObjectArr = objectArr;
  }

  @AutoCodec
  static class ArrayTypesInternedSubject extends ArrayTypesSubject {
    ArrayTypesInternedSubject(Void unused) {
      super(unused);
    }

    @AutoCodec.Interner
    public static ArrayTypesInternedSubject intern(ArrayTypesInternedSubject subject) {
      return subject;
    }
  }
}
