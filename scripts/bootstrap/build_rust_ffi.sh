#!/usr/bin/env bash

# Copyright 2026 The Bazel Authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Compiles server Rust FFI crates from the generated offline Cargo workspace
# under derived/rust_bootstrap/<platform>/ into a shared library (`cdylib`).

set -euo pipefail

PLATFORM="$1"
OUT="$2"

BOOTSTRAP_DIR="${RUST_BOOTSTRAP_DIR:-derived/rust_bootstrap}"
OS_DIR="${BOOTSTRAP_DIR}/${PLATFORM}"
# macOS uses darwin; Unix platforms without a dedicated workspace (e.g.
# FreeBSD/OpenBSD) fall back to linux.
if [[ ! -d "${OS_DIR}" && "${PLATFORM}" != "windows" && -d "${BOOTSTRAP_DIR}/linux" ]]; then
  OS_DIR="${BOOTSTRAP_DIR}/linux"
fi
if [[ ! -d "${OS_DIR}" ]]; then
  echo >&2 "ERROR: Missing ${OS_DIR}. Stage 1 bootstrapping requires bazel-distfile."
  exit 1
fi
if [[ ! -f "${OS_DIR}/Cargo.toml" ]]; then
  exit 0
fi

RUSTC_BIN="$(command -v "${RUSTC:-rustc}" || true)"
if [[ -z "${RUSTC_BIN}" ]]; then
  echo >&2 "ERROR: Could not find '${RUSTC:-rustc}'. Install rustc or set RUSTC=/path/to/rustc."
  exit 1
fi

RUSTC_HOST="$("${RUSTC_BIN}" -vV | sed -n 's/^host: //p' | tr -d '\r')"
RUSTC_SYSROOT=""
RUSTC_SYSROOT_ARGS=()
candidate="$(dirname "$(dirname "${RUSTC_BIN}")")"
if ls "${candidate}/lib/rustlib/${RUSTC_HOST}/lib/"*.rlib >/dev/null 2>&1; then
  if [[ "${PLATFORM}" == "windows" ]]; then
    candidate="$(cygpath -m "${candidate}")"
  fi
  RUSTC_SYSROOT="${candidate}"
  RUSTC_SYSROOT_ARGS=(--sysroot "${candidate}")
else
  # Bypass rustup shims so build scripts running inside third-party crate
  # directories (which may ship a rust-toolchain.toml) do not trigger rustup
  # toolchain lookups or network downloads.
  sysroot="$("${RUSTC_BIN}" --print sysroot | tr -d '\r')"
  if [[ "${PLATFORM}" == "windows" ]]; then
    real_rustc="$(cygpath -u "${sysroot}")/bin/rustc.exe"
  else
    real_rustc="${sysroot}/bin/rustc"
  fi
  if [[ -x "${real_rustc}" ]]; then
    RUSTC_BIN="${real_rustc}"
  fi
fi

EXE_EXT=""
if [[ "${PLATFORM}" == "windows" ]]; then
  EXE_EXT=".exe"
fi

CARGO_BIN=""
if [[ -n "${CARGO:-}" ]]; then
  CARGO_BIN="$(command -v "${CARGO}" || true)"
elif [[ -x "$(dirname "${RUSTC_BIN}")/cargo${EXE_EXT}" ]]; then
  CARGO_BIN="$(dirname "${RUSTC_BIN}")/cargo${EXE_EXT}"
else
  CARGO_BIN="$(command -v cargo || true)"
fi
if [[ -z "${CARGO_BIN}" ]]; then
  echo >&2 "ERROR: Could not find '${CARGO:-cargo}'. Install cargo or set CARGO=/path/to/cargo."
  exit 1
fi

TMPDIR_RS="$(mktemp -d)"
trap 'rm -rf "${TMPDIR_RS}"' EXIT

if [[ "${PLATFORM}" == "windows" ]]; then
  TMPDIR_OUT="$(cygpath -m "${TMPDIR_RS}")"
  OUT="$(cygpath -m "${OUT}")"
  RUSTC_BIN_HOST="$(cygpath -m "${RUSTC_BIN}")"
  # Stage the host sysroot under TMPDIR_RS so MSVC link.exe does not hit
  # MAX_PATH (260 chars) when opening .rlib files inside deep output trees.
  if [[ -n "${RUSTC_SYSROOT}" ]]; then
    mkdir -p "${TMPDIR_RS}/sysroot/lib/rustlib"
    cp -RLf "$(cygpath -u "${RUSTC_SYSROOT}")/lib/rustlib/${RUSTC_HOST}" \
      "${TMPDIR_RS}/sysroot/lib/rustlib/${RUSTC_HOST}"
    RUSTC_SYSROOT="${TMPDIR_OUT}/sysroot"
    RUSTC_SYSROOT_ARGS=(--sysroot "${RUSTC_SYSROOT}")
  fi
else
  TMPDIR_OUT="${TMPDIR_RS}"
  RUSTC_BIN_HOST="${RUSTC_BIN}"
fi

# Stage the workspace in TMPDIR so Cargo never writes Cargo.lock or target/
# into the distfile tree.
mkdir -p "${TMPDIR_RS}/ws" "${TMPDIR_RS}/cargo_home"
if [[ -d src/rust ]]; then
  mkdir -p "${TMPDIR_RS}/ws/src"
  cp -Rf src/rust "${TMPDIR_RS}/ws/src/rust"
fi
cp -Rf "${OS_DIR}/." "${TMPDIR_RS}/ws/"

# Populate a local Cargo vendor directory from .crate archives already cached
# in derived/repository_cache (for Stage 2) matching bundled Cargo.lock files.
lockfiles=()
if [[ -d "${BOOTSTRAP_DIR}/lockfiles" ]]; then
  for lockfile in "${BOOTSTRAP_DIR}/lockfiles"/*.lock; do
    if [[ -f "${lockfile}" ]]; then
      lockfiles+=("${lockfile}")
    fi
  done
fi
if [[ ${#lockfiles[@]} -gt 0 && -d derived/repository_cache/content_addressable/sha256 ]]; then
  mkdir -p "${TMPDIR_RS}/vendor"
  sed -n 's/^checksum = "\([0-9a-f]*\)".*/\1/p' "${lockfiles[@]}" \
    | tr -d '\r' | sort -u > "${TMPDIR_RS}/crate_shas"
  while IFS= read -r sha; do
    archive="derived/repository_cache/content_addressable/sha256/${sha}/file"
    if [[ -f "${archive}" ]]; then
      tar xzf "${archive}" -C "${TMPDIR_RS}/vendor"
    fi
  done < "${TMPDIR_RS}/crate_shas"
  for crate_dir in "${TMPDIR_RS}/vendor"/*; do
    if [[ -d "${crate_dir}" ]]; then
      printf '{"files":{}}\n' > "${crate_dir}/.cargo-checksum.json"
    fi
  done
  cat > "${TMPDIR_RS}/cargo_home/config.toml" <<EOF
[source.crates-io]
replace-with = "vendored-sources"

[source.vendored-sources]
directory = "${TMPDIR_OUT}/vendor"
EOF
fi

cc_lib_dir=""
if [[ -s "${TMPDIR_RS}/ws/cc/srcs.txt" ]]; then
  mkdir -p "${TMPDIR_RS}/cc_obj" "${TMPDIR_RS}/cc_out"
  cc_flags=()
  if [[ -f "${TMPDIR_RS}/ws/cc/includes.txt" ]]; then
    while IFS= read -r inc || [[ -n "${inc}" ]]; do
      inc="${inc%$'\r'}"
      if [[ -n "${inc}" ]]; then
        cc_flags+=("-I${TMPDIR_OUT}/ws/${inc}")
      fi
    done < "${TMPDIR_RS}/ws/cc/includes.txt"
  fi
  if [[ -f "${TMPDIR_RS}/ws/cc/defines.txt" ]]; then
    while IFS= read -r def || [[ -n "${def}" ]]; do
      def="${def%$'\r'}"
      if [[ -n "${def}" ]]; then
        cc_flags+=("-D${def}")
      fi
    done < "${TMPDIR_RS}/ws/cc/defines.txt"
  fi

  if [[ "${PLATFORM}" != "windows" ]]; then
    CC_BIN="$(command -v "${CC:-cc}" || command -v gcc || command -v clang || true)"
    if [[ -z "${CC_BIN}" ]]; then
      echo >&2 "ERROR: Could not find C compiler (${CC:-cc}). Install cc or set CC=/path/to/cc."
      exit 1
    fi
    AR_BIN="$(command -v "${AR:-ar}" || true)"
    if [[ -z "${AR_BIN}" ]]; then
      echo >&2 "ERROR: Could not find archiver (${AR:-ar}). Install ar or set AR=/path/to/ar."
      exit 1
    fi
  fi

  cc_objs=()
  cc_idx=0
  while IFS= read -r src || [[ -n "${src}" ]]; do
    src="${src%$'\r'}"
    if [[ -z "${src}" ]]; then
      continue
    fi
    if [[ "${PLATFORM}" == "windows" ]]; then
      obj="${TMPDIR_OUT}/cc_obj/c_${cc_idx}.obj"
      MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" cl.exe -nologo -c -O2 -MT -TC \
        ${cc_flags[@]+"${cc_flags[@]}"} "-Fo${obj}" "${TMPDIR_OUT}/ws/${src}"
    else
      obj="${TMPDIR_RS}/cc_obj/c_${cc_idx}.o"
      "${CC_BIN}" -O2 -fPIC -std=c99 ${cc_flags[@]+"${cc_flags[@]}"} \
        -c "${TMPDIR_RS}/ws/${src}" -o "${obj}"
    fi
    cc_objs+=("${obj}")
    cc_idx=$((cc_idx + 1))
  done < "${TMPDIR_RS}/ws/cc/srcs.txt"

  if [[ "${PLATFORM}" == "windows" ]]; then
    MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" lib.exe -nologo \
      "-OUT:${TMPDIR_OUT}/cc_out/bootstrap_cc.lib" "${cc_objs[@]}"
  else
    "${AR_BIN}" rcs "${TMPDIR_RS}/cc_out/libbootstrap_cc.a" "${cc_objs[@]}"
  fi
  cc_lib_dir="${TMPDIR_OUT}/cc_out"
fi

rustflags=()
if [[ "${PLATFORM}" == "windows" ]]; then
  rustflags+=(-C target-feature=+crt-static)
  if [[ -n "${RUSTC_SYSROOT}" ]]; then
    rustflags+=(--sysroot "${RUSTC_SYSROOT}")
  fi
  artifact="${TMPDIR_RS}/target/release/rust_ffi_umbrella.dll"
else
  rustflags+=(-C relocation-model=pic)
  # Let the C compiler driver add its runtime library (libgcc or compiler-rt),
  # which libbootstrap_cc.a may need and -nodefaultlibs would drop. See the
  # comment on -Cdefault-linker-libraries in bootstrap.sh.
  rustflags+=(-C default-linker-libraries)
  if [[ -n "${RUSTC_SYSROOT}" ]]; then
    rustflags+=(--sysroot "${RUSTC_SYSROOT}")
  fi
  # Rust 1.90+ enables self-contained rust-lld by default on x86_64-unknown-linux-gnu,
  # which requires <sysroot>/lib/rustlib/<triple>/bin/gcc-ld/. That directory is not
  # always staged in hermetic sandboxes (e.g. RBE) or distro rustc packages, so fall
  # back to the host C compiler's default linker.
  if "${RUSTC_BIN}" \
      ${RUSTC_SYSROOT_ARGS[@]+"${RUSTC_SYSROOT_ARGS[@]}"} \
      --print=sysroot \
      -C linker-features=-lld >/dev/null 2>&1; then
    rustflags+=(-C linker-features=-lld)
  fi
  if [[ "${PLATFORM}" == "darwin" ]]; then
    artifact="${TMPDIR_RS}/target/release/librust_ffi_umbrella.dylib"
  else
    artifact="${TMPDIR_RS}/target/release/librust_ffi_umbrella.so"
  fi
fi

encoded_flags=""
for flag in "${rustflags[@]}"; do
  if [[ -n "${encoded_flags}" ]]; then
    encoded_flags+=$'\x1f'
  fi
  encoded_flags+="${flag}"
done

(
  unset RUSTFLAGS CARGO_BUILD_RUSTFLAGS CARGO_ENCODED_RUSTFLAGS \
    CARGO_BUILD_TARGET RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER
  export CARGO_HOME="${TMPDIR_OUT}/cargo_home"
  export RUSTC="${RUSTC_BIN_HOST}"
  if [[ -n "${cc_lib_dir}" ]]; then
    export BAZEL_BOOTSTRAP_CC_LIB_DIR="${cc_lib_dir}"
  fi
  if [[ -n "${encoded_flags}" ]]; then
    export CARGO_ENCODED_RUSTFLAGS="${encoded_flags}"
  fi
  "${CARGO_BIN}" build --offline --release \
    --manifest-path "${TMPDIR_OUT}/ws/Cargo.toml" \
    --target-dir "${TMPDIR_OUT}/target"
)

cp "${artifact}" "${OUT}"
