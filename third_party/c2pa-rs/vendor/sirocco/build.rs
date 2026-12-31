//! Finds out whether the compiler has a safe prefetch.

use std::{env, process::Command};

/// The first Rust 1.x where `_mm_prefetch` is safe to call.
const SAFE_PREFETCH: u32 = 93;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(sirocco_prefetch)");
    // Without it the decoder still works, just slower. So if the version isn't
    // as expected, do without.
    if rustc_minor().is_some_and(|minor| minor >= SAFE_PREFETCH) {
        println!("cargo::rustc-cfg=sirocco_prefetch");
    }
}

/// The `x` of `rustc 1.x.y`.
fn rustc_minor() -> Option<u32> {
    let rustc = env::var_os("RUSTC")?;
    let output = Command::new(rustc).arg("--version").output().ok()?;
    let version = String::from_utf8(output.stdout).ok()?;
    let mut parts = version.strip_prefix("rustc 1.")?.split('.');
    parts.next()?.parse().ok()
}
