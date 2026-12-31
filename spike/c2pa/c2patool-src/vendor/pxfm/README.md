# Math routines

Mostly fast and accurate math.

Most of the methods have ULP less than 0.5.

## Features

Some function families are behind Cargo features, all off by default, to keep the crate's compile time down:

- `gamma`: `f_tgamma`, `f_lgamma`, `f_lgamma_r`, `f_digamma`, `f_trigamma`, `f_beta`, `f_lnbeta`, `f_betainc_reg`,
  `f_gamma_p`, `f_gamma_q` and their `f32` counterparts.
- `bessel`: Bessel functions `f_j0`, `f_j1`, `f_y0`, `f_y1`, `f_i0`, `f_i1`, `f_i2`, `f_k0`, `f_k1`, the exponentially
  scaled `f_i0e`, `f_i1e`, `f_k0e`, `f_k1e`, `f_jincpi` and their `f32` counterparts (plus `f_k2f`).
- `erf`: `f_erf`, `f_erfc`, `f_erfcx`, `f_erfinv`, `f_erfcinv`, `f_rerf` and their `f32` counterparts.

```toml
pxfm = { version = "0.2", features = ["gamma", "bessel", "erf"] }
```
