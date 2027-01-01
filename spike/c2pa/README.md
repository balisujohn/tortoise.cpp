# C2PA spike (Phase 3, step 1)

Local-root signing tested with the vendored `c2patool` 0.29.1
(c2pa 0.92.8 from its lockfile), built offline from `vendor/`.

## Reproduce

```sh
cd spike/c2pa/c2patool-src
cargo build --offline --locked -j8          # uses .cargo/config.toml -> vendor/
cd ..
./gen-certs.sh                              # throwaway root + one leaf per EKU
python3 make-manifest.py email              # repeat: c2pa, docsign
./c2patool-src/target/debug/c2patool ../../build/test-phrase-marked.wav \
    -m manifests/email.json -o out/email.wav --force
./c2patool-src/target/debug/c2patool out/email.wav   # validate
```

Requires rustc >= 1.96 (c2patool's `rust-version`); a current stable
toolchain works. The prebuilt `c2patool` release binary needs glibc
>= 2.39 and does not run on this Ubuntu 20.04 box, hence the vendored
source build. Private keys in `certs/` are spike fixtures only and are
gitignored; `gen-certs.sh` regenerates them.

## Results (2026-12-30, input: build/test-phrase-marked.wav)

All three EKU variants signed and validated identically:

| EKU | Verdict |
|---|---|
| `emailProtection` (1.3.6.1.5.5.7.3.4) | `claimSignature.validated`, `assertion.dataHash.match`, `signingCredential.untrusted` |
| C2PA Signing (1.3.6.1.4.1.62558.2.1) | same |
| `documentSigning` (1.3.6.1.5.5.7.3.36) | same |

No variant was `invalid`. `signingCredential.untrusted` is the
expected outcome for a local root — the manifest is readable and the
signature checks out; only trust-anchor membership is missing.
`signingCredential.ocsp.skipped` is also expected (no TSA configured).

Dual-write confirmed: C2PA appends a `C2PA` RIFF chunk; the `TORT`
chunk and audio bytes are preserved bit-identically, `ffprobe` still
parses the file, and `tools/verify/verify.py` still finds the mark.

Tamper test: flipping one audio sample byte produces
`assertion.dataHash.mismatch` — but `c2patool` still exits 0, so any
verifier integration must parse the validation codes, not the exit
status.

## Open questions for integration

- Cert generation inside `tortoise`: openssl subprocess vs. Rust
  helper (the C FFI signer consumes PEM cert + key).
- FFI build cost/size (Rust toolchain, static vs. shared) for the
  C++ binary.
- Manifest fields to mirror from `provenance_make()`: currently
  `claim_generator`, `softwareAgent`, `digitalSourceType`
  (`trainedAlgorithmicMedia`), action `c2pa.created`. Provider name
  and unique ID are not yet in the C2PA manifest — decide whether to
  add them as assertions before integration.
