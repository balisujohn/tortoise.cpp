# Third-party notices

tortoise.cpp itself is MIT (see `LICENSE`). The components below are
used under their own licenses; all are permissive and compatible with
an MIT distribution. License files are preserved with the vendored
sources.

## Vendored, compiled from source

- **c2pa-rs / c2pa-c-ffi 0.92.10** (`third_party/c2pa-rs/`) —
  MIT OR Apache-2.0. Used as the C2PA signing library; every build
  includes it (no opt-out). Compiled by Cargo `--offline --locked`
  from its vendored dependencies (`third_party/c2pa-rs/vendor/`, 558
  crates, `Cargo.lock` pinned). No prebuilt binaries.
- **ggml** (`ggml/`, git submodule) — MIT.

## Audit of vendored Rust dependencies (2026-12-30)

License fields parsed from every vendored crate's `Cargo.toml`
(`license-file` crates checked by hand):

- c2pa-rs vendor: 558 crates — MIT, Apache-2.0, MIT OR Apache-2.0,
  BSD-2/3-Clause, Zlib, ISC, Unlicense, Unicode-3.0, CDLA-Permissive-2.0,
  `stringmetrics` (Apache-2.0 via `LICENSE` file). No GPL/AGPL/SSPL/BUSL
  or non-commercial licenses.
- The only MPL-2.0 crates in the tree are `cbindgen` (a build-time
  header generator for the FFI, not linked into the binary) and
  `colored` (not in the `c2pa-c-ffi` dependency tree at all). The
  `r-efi` crates list LGPL as one alternative but are not in the
  `c2pa-c-ffi` tree for this target.
- `openssl-src` builds OpenSSL 4.1.1 from source under Apache-2.0, so
  C2PA builds do not depend on a system OpenSSL library.
- `c2patool` 0.29.1 vendor tree (spike validation tool only, not
  shipped): 512 crates, same permissive families, no review-flagged
  licenses.

## Other dependencies (not vendored)

- **tortoise-tts** (model architecture / weight source) — Apache-2.0.
  See `README.md`.
- At runtime, C2PA signing uses the system `openssl` command only to
  generate a throwaway root CA and leaf certificate for each output
  file, in a temporary directory that is deleted after signing.
  Signing itself happens in-process via the vendored FFI. The
  `openssl` command is a user-system dependency, not a vendored
  component.
