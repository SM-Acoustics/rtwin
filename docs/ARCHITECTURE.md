<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Architecture (`docs/ARCHITECTURE.md`)

## 1. What this crate is

`rtwin` is a **Layer-1 (L1)** window-function crate (`SM-ENG-001`): it synthesizes spectral and FIR windows, measures them metrologically (coherent gain, ENBW, processing gain, scalloping loss, COLA/NOLA) and applies them to buffers, in `f64`, `f32`, `Double64`, `Q1.31` and `Q1.15`. It is `#![no_std]`, `#![forbid(unsafe_code)]` and allocation-free (caller-owned output and scratch), and builds only on `rtcore-dsp` (L0). It knows nothing about the FFT, filter design or application that consumes its windows.

## 2. Layers and dependency rules

```
 tier 3   generate     metrics     quantize     apply/          synthesis facade, metrics, conversion, application
              │           │           │           │
 tier 2   cosine_sum   kaiser   parametric   chebyshev          window families
              │           │           │           │
 tier 1   spec         math_f64     trig                        specifications and portable f64 math
              │           │           │
 tier 0   ──────────────── error ─────────────────               WinError

 lib.rs   facade: module declarations and re-exports only
```

An arrow means "may import". Rules:

1. A module imports only modules of strictly lower tiers; there are no lateral edges (no family imports another family, no tier-3 module imports another tier-3 module).
2. Tier 1 (`spec`, `math_f64`, `trig`) and tier 0 (`error`) import nothing from the crate.
3. Internal code imports the canonical layer path (`crate::error::WinError`), never the crate-root facade (`crate::WinError`).
4. `lib.rs` contains no logic: `pub mod`, `pub use` and `cfg` attributes only.

The real `src/` graph today has 31 import edges, all downward: tier 3 → tiers 2, 1, 0 (`generate` uses every family plus `spec` and `error`; `metrics` uses `math_f64`, `trig`, `spec`, `error`; `quantize` and `apply` use only `error`), and tier 2 → tiers 1, 0 (`kaiser` → `math_f64`, `spec`; `chebyshev` → `math_f64`, `trig`, `spec`; `cosine_sum` and `parametric` → `trig`, `spec`; all → `error`). No internal import goes through the facade.

[`scripts/check-layering.py`](../scripts/check-layering.py) enforces rules 1–4 in CI (`sm-rust-hygiene.yml`, `check_layering: true`). Its `--self-test` proves that it rejects upward imports, lateral imports, imports from tier 0, root-facade imports, unowned root macros, logic in `lib.rs` and modules outside every tier, while ignoring comments and `#[cfg(test)]` modules. There is no tolerated layering debt.

## 3. Crate layout

```
src/
├── lib.rs           facade: crate docs, `pub mod`, root re-exports (generate_*, apply_window_*, metrics, spec types)
├── error.rs         WinError (wraps rtcore_dsp::CoreError)
├── spec.rs          WindowKind, WindowSymmetry, FlatTopVariant, WindowMetrics, ColaReport
├── math_f64.rs      portable no_std f64 exp/ln/log10/sqrt/pow
├── trig.rs          portable no_std f64 cos/sin (range reduction + Taylor–Horner)
├── cosine_sum.rs    generalized cosine-sum windows (Hann … Nuttall, flat-tops)
├── kaiser.rs        Kaiser–Bessel window and FIR order/beta estimators
├── parametric.rs    Tukey, Gaussian, Bartlett, triangular, Bohman, Lanczos
├── chebyshev.rs     Dolph–Chebyshev synthesis with caller-owned scratch
├── generate.rs      one entry point per precision (f64, f32, Double64, Q1.31, Q1.15), symmetric mirroring
├── metrics.rs       window_metrics (CG, ENBW, PG, SL) and check_cola (COLA/NOLA), Neumaier sums
├── quantize.rs      f64 → f32 / Q1.31 / Q1.15 window conversion
└── apply/           float_simd.rs (f32/f64, scalar and rtcore-dsp SIMD port)  fixed.rs (Q1.31/Q1.15, i64 RNE)
```

## 4. Features by layer

| Feature | Adds | Tiers |
| :--- | :--- | :--- |
| `f64` *(default)* | `f64` synthesis, `kaiser`, `chebyshev`, `metrics`, `math_f64` | 1–3 |
| `f32` *(default)* | `f32` synthesis and application | 2, 3 |
| `double64` (implies `f64`) | `Double64` synthesis through `rtcore-dsp/double64` | 2, 3 |
| `q31`, `q15` | FPU-free fixed-point application; quantized synthesis when `f64` is also on | 3 |
| `simd` | SIMD window application through the rtcore-dsp port (`apply_window_*_with`) | 3 |
| `std` | runtime CPU probe (`Backend::auto()`), never pulling floats into `q31`/`q15` | 3 |

## 5. Verification hooks

- **Oracle:** `tests/windows_oracle.rs` compares every family (150 vectors, `Symmetric` and `Periodic`) with a 50-digit `mpmath` oracle (`scripts/windows_oracle.py`), plus seeded properties: bitwise symmetry over random even and odd lengths in every precision, ENBW invariance under positive scaling, and negative/adversarial COLA/NOLA cases. With `SM_ORACLE_RESIDUALS_OUT` set it writes `target/sm-audit/windows_oracle_residuals.json`.
- **Assembly:** CI audits `apply_window_*` hot kernels on `x86-64-v3`, `x86-64-v4` and `aarch64`, and the FPU-less `q31` build on `riscv32imac` and `thumbv6m` (no soft-float, stack `<= 512 B`).
