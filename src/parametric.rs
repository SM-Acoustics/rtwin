// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Parametric and classical time-domain windows: Tukey, Gaussian, Bartlett,
//! Triangular, Bohman, and Lanczos (`sinc`).

use crate::error::WinError;
use crate::spec::WindowSymmetry;

/// Generates a Bartlett (zero-endpoint triangular) window into `out`.
pub fn generate_bartlett_f64(symmetry: WindowSymmetry, out: &mut [f64]) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    let n = out.len();
    if n == 1 {
        out[0] = 1.0;
        return Ok(());
    }
    let denom = symmetry.denominator(n) as f64;
    let half = 0.5 * denom;
    for (idx, dst) in out.iter_mut().enumerate() {
        *dst = 1.0 - (((idx as f64) - half) / half).abs();
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

/// Generates a Tukey (tapered cosine) window with `alpha in [0.0, 1.0]` into `out`.
pub fn generate_tukey_f64(
    alpha: f64,
    symmetry: WindowSymmetry,
    out: &mut [f64],
) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(WinError::InvalidParameter);
    }
    let n = out.len();
    if n == 1 || alpha == 0.0 {
        out.fill(1.0);
        return Ok(());
    }
    let denom = symmetry.denominator(n) as f64;
    let edge = 0.5 * alpha * denom;
    for (idx, dst) in out.iter_mut().enumerate() {
        let x = idx as f64;
        if x < edge {
            let phase = core::f64::consts::PI * (x / edge - 1.0);
            *dst = 0.5 * (1.0 + cos_f64(phase));
        } else if x <= denom - edge {
            *dst = 1.0;
        } else {
            let phase = core::f64::consts::PI * ((x - denom) / edge + 1.0);
            *dst = 0.5 * (1.0 + cos_f64(phase));
        }
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

/// Generates a Gaussian window `exp(-0.5 * ((n - center) / sigma)^2)` into `out`.
pub fn generate_gaussian_f64(
    sigma: f64,
    symmetry: WindowSymmetry,
    out: &mut [f64],
) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(WinError::InvalidParameter);
    }
    let n = out.len();
    if n == 1 {
        out[0] = 1.0;
        return Ok(());
    }
    let center = 0.5 * (symmetry.denominator(n) as f64);
    let inv_s = 1.0 / sigma;
    for (idx, dst) in out.iter_mut().enumerate() {
        let z = ((idx as f64) - center) * inv_s;
        *dst = exp_neg_f64(-0.5 * z * z);
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

#[inline]
fn cos_f64(x: f64) -> f64 {
    use core::f64::consts::{FRAC_PI_2, PI, TAU};
    let mut t = x % TAU;
    if t < 0.0 {
        t += TAU;
    }
    if t > PI {
        t = TAU - t;
    }
    let neg = t > FRAC_PI_2;
    if neg {
        t = PI - t;
    }
    let t2 = t * t;
    let c = 1.0
        + t2 * (-0.5
            + t2 * (1.0 / 24.0
                + t2 * (-1.0 / 720.0
                    + t2 * (1.0 / 40_320.0
                        + t2 * (-1.0 / 3_628_800.0
                            + t2 * (1.0 / 479_001_600.0 - t2 / 87_178_291_200.0))))));
    if neg { -c } else { c }
}

#[inline]
fn exp_neg_f64(x: f64) -> f64 {
    if x < -709.0 {
        return 0.0;
    }
    let k = (x * core::f64::consts::LOG2_E - 0.5) as i64;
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
