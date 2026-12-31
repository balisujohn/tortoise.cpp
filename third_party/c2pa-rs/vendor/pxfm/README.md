# pxfm

Fast and accurate math functions for `f32` and `f64` in pure Rust.

Most functions have an error of 0.5 ULP or less. Each function's documentation gives its measured maximum error.
Accuracy is tested against MPFR.

```toml
pxfm = "0.2"
```

```rust
let y = pxfm::f_exp(1.0);
let z = pxfm::f_sinpif(0.25);
```

## Functions

Every function is available for `f64` (`f_name`) and `f32` (`f_namef`), unless noted otherwise.

- **Exponents:** `exp`, `exp2`, `exp10`, `expm1`, `exp2m1`, `exp10m1`, `logistic`
- **Logarithms:** `log`, `log2`, `log10`, `log1p`, `log2p1`, `log10p1`, `log1pmx`, `logit`
- **Powers and roots:** `pow`, `powm1`, `compound`, `compound_m1`, `compound_rootn_m1`, `cbrt`, `rcbrt`, `rsqrt`,
  `sqrt1pm1`, `hypot`, `cathetus`, `hypot3f` (f32 only)
- **Trigonometry:** `sin`, `cos`, `tan`, `sincos`, `sec`, `csc`, `cot`, `cosm1`, `sinmx`, `sinc`, and the `π`-scaled
  `sinpi`, `cospi`, `tanpi`, `cotpi`, `sincospi`, `sincpi`
- **Inverse trigonometry:** `asin`, `acos`, `atan`, `atan2`, `asinpi`, `acospi`, `atanpi`, `atan2pi`
- **Hyperbolic:** `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`

Constant-context (`const fn`) helpers are also provided: `exp`, `log`, `pow`, `floor`, `ceil`, `round`, `trunc`, etc.
These are simpler approximations and are not as accurate as the `f_*` functions.

## Optional features

Some function families are behind Cargo features, all off by default, to keep the crate's compile time down:

- `gamma`: `tgamma`, `lgamma`, `lgamma_r`, `digamma`, `trigamma`, `beta`, `lnbeta`, `betainc_reg`, `gamma_p`, `gamma_q`
- `bessel`: `j0`, `j1`, `y0`, `y1`, `i0`, `i1`, `i2`, `k0`, `k1`, the exponentially scaled `i0e`, `i1e`, `k0e`, `k1e`,
  `jincpi`, and `k2f` (f32 only)
- `erf`: `erf`, `erfc`, `erfcx`, `erfinv`, `erfcinv`, `rerf`

```toml
pxfm = { version = "0.2", features = ["gamma", "bessel", "erf"] }
```

## License

BSD-3-Clause OR Apache-2.0.
