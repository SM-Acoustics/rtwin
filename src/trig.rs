// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Portable `#![no_std]` `f64` cosine/sine (range reduction + Taylor–Horner on `[0, pi/2]`).
//!
//! Used only by the non-`double64` fallback paths and by metric scalloping evaluation;
//! absolute error `< 1e-15` (truncation term `(pi/2)^22 / 22! ≈ 4e-20`).

/// Taylor coefficients `(-1)^k / (2k)!` for `k = 0..=10` (ascending powers of `t^2`).
const COS_COEFFS: [f64; 11] = [
    1.0,
    -0.5,
    1.0 / 24.0,
    -1.0 / 720.0,
    1.0 / 40_320.0,
    -1.0 / 3_628_800.0,
    1.0 / 479_001_600.0,
    -1.0 / 87_178_291_200.0,
    1.0 / 20_922_789_888_000.0,
    -1.0 / 6_402_373_705_728_000.0,
    1.0 / 2_432_902_008_176_640_000.0,
];

/// Cosine of `x` (radians) in `f64`.
#[inline]
pub(crate) fn cos_f64(x: f64) -> f64 {
    use core::f64::consts::{FRAC_PI_2, PI, TAU};
    let mut t = x % TAU;
    if t < 0.0 {
        t += TAU;
    }
    if t > PI {
        t = TAU - t;
    }
    let negate = t > FRAC_PI_2;
    if negate {
        t = PI - t;
    }
    let t2 = t * t;
    let mut acc = 0.0_f64;
    for &c in COS_COEFFS.iter().rev() {
        acc = acc * t2 + c;
    }
    if negate { -acc } else { acc }
}

/// Sine of `x` (radians) in `f64`.
#[inline]
pub(crate) fn sin_f64(x: f64) -> f64 {
    cos_f64(x - core::f64::consts::FRAC_PI_2)
}
