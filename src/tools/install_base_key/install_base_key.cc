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

#include <cstdio>
#include <iostream>
#include <optional>
#include <string>

#include "src/main/cpp/util/md5.h"

namespace {

// Returns the hex MD5 hash of the data passed to `digest` so far.
std::string HexDigest(blaze_util::Md5Digest* digest) {
  unsigned char unused[blaze_util::Md5Digest::kDigestLength];
  digest->Finish(unused);
  return digest->String();
}

// Returns the hex MD5 hash of the file at `path`, or std::nullopt, after
// printing an error, if the file can't be read.
std::optional<std::string> FileMd5(const char* path) {
  FILE* in = fopen(path, "rb");
  if (in == nullptr) {
    std::cerr << "Error opening input file: " << path << "\n";
    return std::nullopt;
  }
  blaze_util::Md5Digest digest;
  char buf[64 * 1024];
  size_t n;
  while ((n = fread(buf, 1, sizeof(buf), in)) > 0) {
    digest.Update(buf, static_cast<unsigned int>(n));
  }
  // Unlike std::ifstream, this also catches a directory, which Linux opens
  // but can't read.
  bool ok = !ferror(in);
  fclose(in);
  if (!ok) {
    std::cerr << "Error reading input file: " << path << "\n";
    return std::nullopt;
  }
  return HexDigest(&digest);
}

}  // namespace

/**
 * Prints the install base key for the given files: the MD5 hash of the
 * installation manifest, which lists the MD5 hash of each file. See
 * `installBase` in https://bazel.build/remote/output-directories.
 *
 * Usage: install_base_key <file>...
 */
int main(int argc, char* argv[]) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <file>...\n";
    return 1;
  }

  std::string manifest;
  for (int i = 1; i < argc; ++i) {
    std::optional<std::string> md5 = FileMd5(argv[i]);
    if (!md5.has_value()) {
      return 1;
    }
    manifest += *md5 + "  " + argv[i] + "\n";
  }

  blaze_util::Md5Digest digest;
  digest.Update(manifest.data(), static_cast<unsigned int>(manifest.size()));
  std::cout << HexDigest(&digest) << std::flush;
  if (!std::cout) {
    std::cerr << "Error writing the install base key\n";
    return 1;
  }
  return 0;
}
