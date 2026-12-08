// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Parametric and classical time-domain windows: Tukey, Gaussian, Bartlett,
//! Triangular, Bohman, and Lanczos (`sinc`).

use crate::error::WinError;
use crate::spec::WindowSymmetry;
#[cfg(not(feature = "double64"))]
use crate::trig::{cos_f64, sin_f64};
#[cfg(feature = "double64")]
use rtcore_dsp::Double64;
#[cfg(feature = "double64")]
use rtcore_dsp::double64::elem as dd_elem;

/// Evaluates one Bartlett sample at `idx` for length `n` and `symmetry`.
#[inline]
pub(crate) fn eval_bartlett_f64(idx: usize, n: usize, symmetry: WindowSymmetry) -> f64 {
    if n == 1 {
        return 1.0;
    }
    let denom = symmetry.denominator(n) as f64;
    let half = 0.5 * denom;
    (1.0 - (((idx as f64) - half) / half).abs()).max(0.0)
}

/// Evaluates one non-zero-endpoint Triangular sample (`scipy.signal.windows.triang`) at `idx`.
#[inline]
pub(crate) fn eval_triangular_f64(idx: usize, n: usize, symmetry: WindowSymmetry) -> f64 {
    if n == 1 {
        return 1.0;
    }
    let m = match symmetry {
        WindowSymmetry::Symmetric => n,
        WindowSymmetry::Periodic => n + 1,
    };
    let k = if idx < m.div_ceil(2) {
        idx
    } else {
        m - 1 - idx
    };
    if (m & 1) == 1 {
        (2 * (k + 1)) as f64 / ((m + 1) as f64)
    } else {
        (2 * k + 1) as f64 / (m as f64)
    }
}

/// Evaluates one Tukey sample at `idx` for length `n` and `symmetry`.
#[inline]
pub(crate) fn eval_tukey_f64(alpha: f64, idx: usize, n: usize, symmetry: WindowSymmetry) -> f64 {
    #[cfg(feature = "double64")]
    {
        eval_tukey_dd(alpha, idx, n, symmetry).to_f64()
    }
    #[cfg(not(feature = "double64"))]
    {
        if n == 1 || alpha == 0.0 {
            return 1.0;
        }
        let denom = symmetry.denominator(n) as f64;
        let edge = 0.5 * alpha * denom;
        let x = idx as f64;
        if x < edge {
            let phase = core::f64::consts::PI * (x / edge - 1.0);
            0.5 * (1.0 + cos_f64(phase))
        } else if x <= denom - edge {
            1.0
        } else {
            let phase = core::f64::consts::PI * ((x - denom) / edge + 1.0);
            0.5 * (1.0 + cos_f64(phase))
        }
    }
}

/// Evaluates one Gaussian sample at `idx` for length `n` and `symmetry`.
#[inline]
pub(crate) fn eval_gaussian_f64(sigma: f64, idx: usize, n: usize, symmetry: WindowSymmetry) -> f64 {
    #[cfg(feature = "double64")]
    {
        eval_gaussian_dd(sigma, idx, n, symmetry).to_f64()
    }
    #[cfg(not(feature = "double64"))]
    {
        if n == 1 {
            return 1.0;
        }
        let center = 0.5 * (symmetry.denominator(n) as f64);
        let z = ((idx as f64) - center) / sigma;
        exp_neg_f64(-0.5 * z * z)
    }
}

/// Evaluates one Bohman sample at `idx` for length `n` and `symmetry`.
#[inline]
pub(crate) fn eval_bohman_f64(idx: usize, n: usize, symmetry: WindowSymmetry) -> f64 {
    #[cfg(feature = "double64")]
    {
        eval_bohman_dd(idx, n, symmetry).to_f64()
    }
    #[cfg(not(feature = "double64"))]
    {
        if n == 1 {
            return 1.0;
        }
        let denom = symmetry.denominator(n);
        if idx == 0 || (symmetry == WindowSymmetry::Symmetric && idx == n - 1) {
            return 0.0;
        }
        let x = ((2 * idx) as f64 / (denom as f64) - 1.0).abs();
        if x >= 1.0 {
            return 0.0;
        }
        let px = core::f64::consts::PI * x;
        (1.0 - x) * cos_f64(px) + sin_f64(px) / core::f64::consts::PI
    }
}

/// Evaluates one Lanczos (`sinc(2n/D - 1)`) sample at `idx` for length `n` and `symmetry`.
#[inline]
pub(crate) fn eval_lanczos_f64(idx: usize, n: usize, symmetry: WindowSymmetry) -> f64 {
    #[cfg(feature = "double64")]
    {
        eval_lanczos_dd(idx, n, symmetry).to_f64()
    }
    #[cfg(not(feature = "double64"))]
    {
        if n == 1 {
            return 1.0;
        }
        let denom = symmetry.denominator(n);
        if idx == 0 || (symmetry == WindowSymmetry::Symmetric && idx == n - 1) {
            return 0.0;
        }
        if 2 * idx == denom {
            return 1.0;
        }
        let x = (2 * idx) as f64 / (denom as f64) - 1.0;
        let px = core::f64::consts::PI * x;
        sin_f64(px) / px
    }
}

#[cfg(feature = "double64")]
#[inline]
pub(crate) fn eval_bartlett_dd(idx: usize, n: usize, symmetry: WindowSymmetry) -> Double64 {
    if n == 1 {
        return Double64::ONE;
    }
    let denom = Double64::from_f64(symmetry.denominator(n) as f64);
    let half = denom.scale_pow2(-1);
    let d = ((Double64::from_f64(idx as f64) - half) / half).abs();
    let v = Double64::ONE - d;
    if v.hi < 0.0 { Double64::ZERO } else { v }
}

#[cfg(feature = "double64")]
#[inline]
pub(crate) fn eval_triangular_dd(idx: usize, n: usize, symmetry: WindowSymmetry) -> Double64 {
    if n == 1 {
        return Double64::ONE;
    }
    let m = match symmetry {
        WindowSymmetry::Symmetric => n,
        WindowSymmetry::Periodic => n + 1,
    };
    let k = if idx < m.div_ceil(2) {
        idx
    } else {
        m - 1 - idx
    };
    if (m & 1) == 1 {
        Double64::from_f64((2 * (k + 1)) as f64) / Double64::from_f64((m + 1) as f64)
    } else {
        Double64::from_f64((2 * k + 1) as f64) / Double64::from_f64(m as f64)
    }
}

#[cfg(feature = "double64")]
#[inline]
pub(crate) fn eval_tukey_dd(
    alpha: f64,
    idx: usize,
    n: usize,
    symmetry: WindowSymmetry,
) -> Double64 {
    if n == 1 || alpha == 0.0 {
        return Double64::ONE;
    }
    let denom = Double64::from_f64(symmetry.denominator(n) as f64);
    let edge = (Double64::from_f64(alpha) * denom).scale_pow2(-1);
    let x = Double64::from_f64(idx as f64);
    if x.hi < edge.hi {
        let phase = Double64::PI * (x / edge - Double64::ONE);
        (Double64::ONE + dd_elem::cos(phase)).scale_pow2(-1)
    } else if x.hi <= (denom - edge).hi {
        Double64::ONE
    } else {
        let phase = Double64::PI * ((x - denom) / edge + Double64::ONE);
        (Double64::ONE + dd_elem::cos(phase)).scale_pow2(-1)
    }
}

#[cfg(feature = "double64")]
#[inline]
pub(crate) fn eval_gaussian_dd(
    sigma: f64,
    idx: usize,
    n: usize,
    symmetry: WindowSymmetry,
) -> Double64 {
    if n == 1 {
        return Double64::ONE;
    }
    let center = Double64::from_f64(symmetry.denominator(n) as f64).scale_pow2(-1);
    let z = (Double64::from_f64(idx as f64) - center) / Double64::from_f64(sigma);
    dd_elem::exp(-(z * z).scale_pow2(-1))
}

#[cfg(feature = "double64")]
#[inline]
pub(crate) fn eval_bohman_dd(idx: usize, n: usize, symmetry: WindowSymmetry) -> Double64 {
    if n == 1 {
        return Double64::ONE;
    }
    let denom = symmetry.denominator(n);
    if idx == 0 || (symmetry == WindowSymmetry::Symmetric && idx == n - 1) {
        return Double64::ZERO;
    }
    let x = ((Double64::from_f64((2 * idx) as f64) / Double64::from_f64(denom as f64))
        - Double64::ONE)
        .abs();
    if x.hi >= 1.0 {
        return Double64::ZERO;
    }
    let (s, c) = dd_elem::sin_cos(Double64::PI * x);
    (Double64::ONE - x) * c + s / Double64::PI
}

#[cfg(feature = "double64")]
#[inline]
pub(crate) fn eval_lanczos_dd(idx: usize, n: usize, symmetry: WindowSymmetry) -> Double64 {
    if n == 1 {
        return Double64::ONE;
    }
    let denom = symmetry.denominator(n);
    if idx == 0 || (symmetry == WindowSymmetry::Symmetric && idx == n - 1) {
        return Double64::ZERO;
    }
    if 2 * idx == denom {
        return Double64::ONE;
    }
    let x =
        (Double64::from_f64((2 * idx) as f64) / Double64::from_f64(denom as f64)) - Double64::ONE;
    let px = Double64::PI * x;
    dd_elem::sin(px) / px
}

/// Generates a Bartlett (zero-endpoint triangular) window into `out`.
pub fn generate_bartlett_f64(symmetry: WindowSymmetry, out: &mut [f64]) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    let n = out.len();
    let limit = match symmetry {
        WindowSymmetry::Symmetric => n.div_ceil(2),
        WindowSymmetry::Periodic => n,
    };
    for (idx, dst) in out.iter_mut().enumerate().take(limit) {
        *dst = eval_bartlett_f64(idx, n, symmetry);
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

/// Generates a non-zero-endpoint Triangular window (`scipy.signal.windows.triang`) into `out`.
pub fn generate_triangular_f64(symmetry: WindowSymmetry, out: &mut [f64]) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    let n = out.len();
    for (idx, dst) in out.iter_mut().enumerate() {
        *dst = eval_triangular_f64(idx, n, symmetry);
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
    for (idx, dst) in out.iter_mut().enumerate() {
        *dst = eval_tukey_f64(alpha, idx, n, symmetry);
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
    for (idx, dst) in out.iter_mut().enumerate() {
        *dst = eval_gaussian_f64(sigma, idx, n, symmetry);
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

/// Generates a Bohman window into `out`.
pub fn generate_bohman_f64(symmetry: WindowSymmetry, out: &mut [f64]) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    let n = out.len();
    let limit = match symmetry {
        WindowSymmetry::Symmetric => n.div_ceil(2),
        WindowSymmetry::Periodic => n,
    };
    for (idx, dst) in out.iter_mut().enumerate().take(limit) {
        *dst = eval_bohman_f64(idx, n, symmetry);
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

/// Generates a Lanczos (`sinc`) window into `out`.
pub fn generate_lanczos_f64(symmetry: WindowSymmetry, out: &mut [f64]) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    let n = out.len();
    let limit = match symmetry {
        WindowSymmetry::Symmetric => n.div_ceil(2),
        WindowSymmetry::Periodic => n,
    };
    for (idx, dst) in out.iter_mut().enumerate().take(limit) {
        *dst = eval_lanczos_f64(idx, n, symmetry);
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

#[cfg(not(feature = "double64"))]
#[inline]
fn exp_neg_f64(x: f64) -> f64 {
    if x < -745.0 {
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
