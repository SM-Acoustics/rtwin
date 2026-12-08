// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Kaiser–Bessel `I0`-sinh window and FIR order/beta estimators (Kaiser 1974; Kaiser & Schafer 1980).

use crate::error::WinError;
use crate::spec::WindowSymmetry;
#[cfg(feature = "double64")]
use rtcore_dsp::Double64;
#[cfg(feature = "double64")]
use rtcore_dsp::double64::elem as dd_elem;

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

/// Evaluates the modified Bessel function of the first kind, order zero, `I0(x)`.
///
/// Uses [`rtcore_dsp::double64::elem::bessel_i0`] when `feature = "double64"` is enabled,
/// or a portable series + Hankel asymptotic expansion (`|x| >= 50`) in pure `f64`.
#[inline]
pub fn bessel_i0_f64(x: f64) -> f64 {
    #[cfg(feature = "double64")]
    {
        dd_elem::bessel_i0(Double64::from_f64(x)).to_f64()
    }
    #[cfg(not(feature = "double64"))]
    {
        let ax = x.abs();
        if !ax.is_finite() {
            return ax;
        }
        if ax < 50.0 {
            bessel_i0_series_f64(ax)
        } else if ax >= 714.0 {
            f64::INFINITY
        } else {
            bessel_i0_asymptotic_scaled_f64(ax) * exp_f64(ax)
        }
    }
}

#[cfg(not(feature = "double64"))]
#[inline]
fn bessel_i0_series_f64(ax: f64) -> f64 {
    let half = 0.5 * ax;
    let half_sq = half * half;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let mut k = 1.0_f64;
    while k <= 96.0 {
        term *= half_sq / (k * k);
        sum += term;
        if term <= sum * 1e-17 {
            break;
        }
        k += 1.0;
    }
    sum
}

#[cfg(not(feature = "double64"))]
#[inline]
fn bessel_i0_asymptotic_scaled_f64(ax: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    let inv_8x = 1.0 / (8.0 * ax);
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    for k in 1..=32 {
        let odd = (2 * k - 1) as f64;
        term *= inv_8x * (odd * odd) / (k as f64);
        sum += term;
        if term.abs() <= sum * 1e-17 {
            break;
        }
    }
    sum * INV_SQRT_2PI / sqrt_f64(ax)
}

/// Evaluates one Kaiser sample in `Double64` precision with overflow-free asymptotic scaling
/// when `beta > 20`.
#[cfg(feature = "double64")]
#[inline]
pub(crate) fn eval_kaiser_dd(
    beta_dd: Double64,
    inv_denom_i0: Double64,
    idx: usize,
    denom: usize,
) -> Double64 {
    let u =
        (Double64::from_f64((2 * idx) as f64) / Double64::from_f64(denom as f64)) - Double64::ONE;
    let rad_sq = Double64::ONE - u * u;
    if rad_sq.hi <= 0.0 {
        // Endpoint: u = +-1 -> I0(0) / I0(beta) = 1 / I0(beta).
        return if beta_dd.hi <= 50.0 {
            inv_denom_i0
        } else {
            dd_elem::exp(beta_dd.neg()) * inv_denom_i0
        };
    }
    let s = dd_elem::sqrt(rad_sq);
    let arg = beta_dd * s;
    if beta_dd.hi <= 50.0 {
        dd_elem::bessel_i0(arg) * inv_denom_i0
    } else {
        dd_elem::exp(beta_dd * (s - Double64::ONE)) * dd_elem::bessel_i0_scaled(arg) * inv_denom_i0
    }
}

/// Evaluates one Kaiser sample in `f64` precision (overflow-free even for `beta > 700`).
#[inline]
pub(crate) fn eval_kaiser_f64(beta: f64, idx: usize, denom: usize) -> f64 {
    #[cfg(feature = "double64")]
    {
        let beta_dd = Double64::from_f64(beta);
        let inv_denom = if beta <= 50.0 {
            Double64::ONE / dd_elem::bessel_i0(beta_dd)
        } else {
            Double64::ONE / dd_elem::bessel_i0_scaled(beta_dd)
        };
        eval_kaiser_dd(beta_dd, inv_denom, idx, denom).to_f64()
    }
    #[cfg(not(feature = "double64"))]
    {
        let u = (2.0 * (idx as f64) / (denom as f64)) - 1.0;
        let radicand = (1.0 - u * u).max(0.0);
        let s = sqrt_f64(radicand);
        let arg = beta * s;
        if beta <= 50.0 {
            bessel_i0_series_f64(arg) / bessel_i0_series_f64(beta)
        } else {
            let num_scaled = if arg < 50.0 {
                bessel_i0_series_f64(arg) * exp_f64(-arg)
            } else {
                bessel_i0_asymptotic_scaled_f64(arg)
            };
            exp_f64(beta * (s - 1.0)) * num_scaled / bessel_i0_asymptotic_scaled_f64(beta)
        }
    }
}

/// Generates a Kaiser–Bessel window into `out` in `f64` precision.
///
/// Uses `rtcore_dsp::double64::elem::bessel_i0` / `bessel_i0_scaled` when `feature = "double64"`
/// is enabled, preventing overflow for arbitrarily large `beta` (`beta > 20`, including `beta > 700`).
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
    let denom = symmetry.denominator(n);
    let limit = match symmetry {
        WindowSymmetry::Symmetric => n.div_ceil(2),
        WindowSymmetry::Periodic => n,
    };
    #[cfg(feature = "double64")]
    {
        let beta_dd = Double64::from_f64(beta);
        let inv_denom = if beta <= 50.0 {
            Double64::ONE / dd_elem::bessel_i0(beta_dd)
        } else {
            Double64::ONE / dd_elem::bessel_i0_scaled(beta_dd)
        };
        for (idx, dst) in out.iter_mut().enumerate().take(limit) {
            *dst = eval_kaiser_dd(beta_dd, inv_denom, idx, denom).to_f64();
        }
    }
    #[cfg(not(feature = "double64"))]
    {
        for (idx, dst) in out.iter_mut().enumerate().take(limit) {
            *dst = eval_kaiser_f64(beta, idx, denom);
        }
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

/// Generates a Kaiser–Bessel window into `out` in [`Double64`] precision (~106 bits).
#[cfg(feature = "double64")]
pub fn generate_kaiser_double64(
    beta: f64,
    symmetry: WindowSymmetry,
    out: &mut [Double64],
) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if !beta.is_finite() || beta < 0.0 {
        return Err(WinError::InvalidParameter);
    }
    let n = out.len();
    if n == 1 {
        out[0] = Double64::ONE;
        return Ok(());
    }
    let denom = symmetry.denominator(n);
    let limit = match symmetry {
        WindowSymmetry::Symmetric => n.div_ceil(2),
        WindowSymmetry::Periodic => n,
    };
    let beta_dd = Double64::from_f64(beta);
    let inv_denom = if beta <= 50.0 {
        Double64::ONE / dd_elem::bessel_i0(beta_dd)
    } else {
        Double64::ONE / dd_elem::bessel_i0_scaled(beta_dd)
    };
    for (idx, dst) in out.iter_mut().enumerate().take(limit) {
        *dst = eval_kaiser_dd(beta_dd, inv_denom, idx, denom);
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

/// Portable `#![no_std]` square root via Newton–Raphson on positive finite `f64`.
#[cfg(not(feature = "double64"))]
#[inline]
fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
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
    if x < -745.0 {
        return 0.0;
    }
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
