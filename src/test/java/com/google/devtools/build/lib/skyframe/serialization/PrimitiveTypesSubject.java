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

/** A test subject covering primitive field types for serialization testing. */
@AutoCodec
class PrimitiveTypesSubject {
  final boolean aBool;
  final byte aByte;
  final short aShort;
  final char aChar;
  final int anInt;
  final long aLong;
  final float aFloat;
  final double aDouble;
  final String anObject;

  final transient boolean tBool;
  final transient byte tByte;
  final transient short tShort;
  final transient char tChar;
  final transient int tInt;
  final transient long tLong;
  final transient float tFloat;
  final transient double tDouble;
  final transient String tObject;

  @AutoCodec.Instantiator
  PrimitiveTypesSubject(
      boolean aBool,
      byte aByte,
      short aShort,
      char aChar,
      int anInt,
      long aLong,
      float aFloat,
      double aDouble,
      String anObject) {
    this.aBool = aBool;
    this.aByte = aByte;
    this.aShort = aShort;
    this.aChar = aChar;
    this.anInt = anInt;
    this.aLong = aLong;
    this.aFloat = aFloat;
    this.aDouble = aDouble;
    this.anObject = anObject;

    tBool = false;
    tByte = 0;
    tShort = 0;
    tChar = 0;
    tInt = 0;
    tLong = 0;
    tFloat = 0;
    tDouble = 0;
    tObject = null;
  }

  /**
   * Non-default constructor to prevent accidental default-construction with initialized values.
   *
   * @param unused ensures that constructor is not called unintentionally in deserialization.
   */
  PrimitiveTypesSubject(Void unused) {
    aBool = true;
    aByte = (byte) 0x15;
    aShort = Short.MIN_VALUE;
    aChar = (char) 32768;
    anInt = -1;
    aLong = Long.MAX_VALUE;
    aFloat = -0.01F;
    aDouble = 1e100;
    anObject = "hello";

    tBool = true;
    tByte = (byte) 0xFF;
    tShort = (short) 0xABCD;
    tChar = (char) 0xFFFF;
    tInt = 0x80_00_00_00;
    tLong = Long.MIN_VALUE;
    tFloat = Float.MAX_VALUE;
    tDouble = -1e100;
    tObject = "transient";
  }

  @AutoCodec
  static class PrimitiveTypesInternedSubject extends PrimitiveTypesSubject {
    PrimitiveTypesInternedSubject(Void unused) {
      super(unused);
    }

    @AutoCodec.Interner
    public static PrimitiveTypesInternedSubject intern(PrimitiveTypesInternedSubject subject) {
      return subject;
    }
  }
}
