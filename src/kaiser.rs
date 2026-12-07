// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Kaiser–Bessel `I0`-sinh window and FIR order/beta estimators (Kaiser 1974; Kaiser & Schafer 1980).

use crate::error::WinError;
use crate::spec::WindowSymmetry;

/// Computes the Kaiser shape parameter `beta` for a desired stopband attenuation `attenuation_db`
/// using Kaiser's empirical piecewise formula (Kaiser 1974).
#[inline]
pub fn kaiser_beta(attenuation_db: f64) -> Result<f64, WinError> {
    if !attenuation_db.is_finite() || attenuation_db < 0.0 {
        return Err(WinError::InvalidParameter);
    }
    if attenuation_db > 50.0 {
        Ok(0.1102 * (attenuation_db - 8.7))
    } else if attenuation_db >= 21.0 {
        let d = attenuation_db - 21.0;
        // d^0.4 evaluated via exp(0.4 * ln(d)) when d > 0.
        let p = if d == 0.0 { 0.0 } else { pow_f64_pos(d, 0.4) };
        Ok(0.5842 * p + 0.07886 * d)
    } else {
        Ok(0.0)
    }
}

/// Estimates the FIR filter order `M` (number of taps `N = M + 1`) required for a given
/// `attenuation_db` and normalized transition width `delta_f_norm = delta_f / (fs / 2)`
/// in `(0.0, 1.0]` (Kaiser 1974).
#[inline]
pub fn kaiser_order(attenuation_db: f64, delta_f_norm: f64) -> Result<usize, WinError> {
    if !attenuation_db.is_finite()
        || attenuation_db <= 0.0
        || !delta_f_norm.is_finite()
        || delta_f_norm <= 0.0
        || delta_f_norm > 1.0
    {
        return Err(WinError::InvalidParameter);
    }
    let m = (attenuation_db - 7.95) / (2.285 * core::f64::consts::PI * delta_f_norm);
    if m <= 1.0 {
        Ok(1)
    } else {
        let floor = m as usize;
        let ceil = if (floor as f64) < m { floor + 1 } else { floor };
        Ok(ceil)
    }
}

/// Evaluates the modified Bessel function of the first kind, order zero, `I0(x)`,
/// using its power series (accurate to `< 1e-15` for moderate `x`; Stage-0 agent will
/// add `Double64` / asymptotic scaling for `beta > 20`).
#[inline]
pub fn bessel_i0_f64(x: f64) -> f64 {
    let ax = x.abs();
    let half = 0.5 * ax;
    let half_sq = half * half;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let mut k = 1.0_f64;
    while k <= 64.0 {
        term *= half_sq / (k * k);
        sum += term;
        if term <= sum * 1e-17 {
            break;
        }
        k += 1.0;
    }
    sum
}

/// Generates a Kaiser–Bessel window into `out` in `f64` precision.
pub fn generate_kaiser_f64(
    beta: f64,
    symmetry: WindowSymmetry,
    out: &mut [f64],
) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if !beta.is_finite() || beta < 0.0 {
        return Err(WinError::InvalidParameter);
    }
    let n = out.len();
    if n == 1 {
        out[0] = 1.0;
        return Ok(());
    }
    let denom = symmetry.denominator(n) as f64;
    let inv_i0 = 1.0 / bessel_i0_f64(beta);
    if !inv_i0.is_finite() {
        return Err(WinError::NonFiniteInput);
    }
    let limit = match symmetry {
        WindowSymmetry::Symmetric => n.div_ceil(2),
        WindowSymmetry::Periodic => n,
    };
    for (idx, dst) in out.iter_mut().enumerate().take(limit) {
        let u = (2.0 * (idx as f64) / denom) - 1.0;
        let radicand = (1.0 - u * u).max(0.0);
        *dst = bessel_i0_f64(beta * sqrt_f64(radicand)) * inv_i0;
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

/// Portable `#![no_std]` square root via Newton–Raphson on positive finite `f64`.
#[inline]
fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    // Initial guess from IEEE 754 exponent halving.
    let bits = x.to_bits();
    let guess_bits = ((bits >> 1) + (0x3ff0_0000_0000_0000_u64 >> 1)) & 0x7fff_ffff_ffff_ffff;
    let mut y = f64::from_bits(guess_bits);
    for _ in 0..6 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Portable `#![no_std]` `base^exp` for `base > 0` via `exp(exp * ln(base))`.
#[inline]
fn pow_f64_pos(base: f64, exp: f64) -> f64 {
    exp_f64(exp * ln_f64(base))
}

#[inline]
fn ln_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let e = ((bits >> 52) as i64) - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let mut term = t;
    let mut sum = t;
    let mut k = 3.0;
    while k <= 25.0 {
        term *= t2;
        sum += term / k;
        k += 2.0;
    }
    2.0 * sum + (e as f64) * core::f64::consts::LN_2
}

#[inline]
fn exp_f64(x: f64) -> f64 {
    let k = if x >= 0.0 {
        (x * core::f64::consts::LOG2_E + 0.5) as i64
    } else {
        (x * core::f64::consts::LOG2_E - 0.5) as i64
    };
    let r = x - (k as f64) * core::f64::consts::LN_2;
    let mut sum = 1.0;
    let mut term = 1.0;
    let mut i = 1.0;
    while i <= 20.0 {
        term *= r / i;
        sum += term;
        i += 1.0;
    }
    let scale_bits = ((k + 1023) as u64) << 52;
    sum * f64::from_bits(scale_bits)
}
