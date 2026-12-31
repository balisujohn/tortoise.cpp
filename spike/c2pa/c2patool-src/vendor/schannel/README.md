schannel-rs [![.github/workflows/ci.yaml](https://github.com/steffengy/schannel-rs/actions/workflows/ci.yaml/badge.svg)](https://github.com/steffengy/schannel-rs/actions/workflows/ci.yaml)
=====

[Documentation](https://docs.rs/schannel/0/x86_64-pc-windows-msvc/schannel/)

Rust bindings to the Windows SChannel APIs providing TLS client and server functionality.

Run the runtime tests on Windows with `cargo test`. The bindings generation test
runs separately with Rust 1.95 or newer and `rustfmt` installed:

```sh
cargo test --manifest-path tests/codegen/Cargo.toml
```
