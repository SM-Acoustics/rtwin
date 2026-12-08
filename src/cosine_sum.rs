// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Generalized cosine-sum windows:
//! `w[n] = sum_{k=0}^{K-1} (-1)^k * a_k * cos(2 * pi * k * n / D)`
//! with exact coefficients from Harris (1978), Nuttall (1981), and Heinzel et al. (2002).

use crate::error::WinError;
use crate::spec::{FlatTopVariant, WindowKind, WindowSymmetry};
#[cfg(not(feature = "double64"))]
use crate::trig::cos_f64;
#[cfg(feature = "double64")]
use rtcore_dsp::Double64;

/// Exact cosine-sum coefficients `a_k` (with alternating `(-1)^k` sign convention).
pub fn coefficients(kind: WindowKind) -> Result<&'static [f64], WinError> {
    const RECT: [f64; 1] = [1.0];
    const HANN: [f64; 2] = [0.5, 0.5];
    const HAMMING: [f64; 2] = [0.54, 0.46];
    const BLACKMAN: [f64; 3] = [0.42, 0.5, 0.08];
    const BLACKMAN_EXACT: [f64; 3] = [7_938.0 / 18_608.0, 9_240.0 / 18_608.0, 1_430.0 / 18_608.0];
    const BH3: [f64; 3] = [0.42323, 0.49755, 0.07922];
    const BH4: [f64; 4] = [0.35875, 0.48829, 0.14128, 0.01168];
    const NUTTALL4_C1: [f64; 4] = [0.355768, 0.487396, 0.144232, 0.012604];
    const NUTTALL4_MIN: [f64; 4] = [0.3635819, 0.4891775, 0.1365995, 0.0106411];
    const HFT90D: [f64; 5] = [1.0, 1.942604, 1.340318, 0.440811, 0.043097];
    const HFT95: [f64; 5] = [1.0, 1.9383379, 1.3045202, 0.4028270, 0.0350665];
    const HFT116D: [f64; 6] = [1.0, 1.9575375, 1.4780705, 0.6367431, 0.1228389, 0.0066288];
    const HFT144D: [f64; 7] = [
        1.0, 1.96760033, 1.57983607, 0.81123644, 0.22583558, 0.02773848, 0.00090360,
    ];
    const HFT248D: [f64; 11] = [
        1.0,
        1.985844164102,
        1.791176438506,
        1.282075284005,
        0.667777530266,
        0.240160796576,
        0.056656381764,
        0.008134974479,
        0.000624544650,
        0.000019808998,
        0.000000132974,
    ];

    match kind {
        WindowKind::Rectangular => Ok(&RECT),
        WindowKind::Hann => Ok(&HANN),
        WindowKind::Hamming => Ok(&HAMMING),
        WindowKind::Blackman => Ok(&BLACKMAN),
        WindowKind::BlackmanExact => Ok(&BLACKMAN_EXACT),
        WindowKind::BlackmanHarris3 => Ok(&BH3),
        WindowKind::BlackmanHarris4 => Ok(&BH4),
        WindowKind::NuttallC1 => Ok(&NUTTALL4_C1),
        WindowKind::NuttallMin4 => Ok(&NUTTALL4_MIN),
        WindowKind::FlatTop(FlatTopVariant::Hft90d) => Ok(&HFT90D),
        WindowKind::FlatTop(FlatTopVariant::Hft95) => Ok(&HFT95),
        WindowKind::FlatTop(FlatTopVariant::Hft116d) => Ok(&HFT116D),
        WindowKind::FlatTop(FlatTopVariant::Hft144d) => Ok(&HFT144D),
        WindowKind::FlatTop(FlatTopVariant::Hft248d) => Ok(&HFT248D),
        _ => Err(WinError::InvalidParameter),
    }
}

/// Evaluates a single cosine-sum sample at index `idx` with denominator `denom` in `Double64`.
#[cfg(feature = "double64")]
#[inline]
pub(crate) fn eval_cosine_sum_dd(coeffs: &[f64], idx: usize, denom: usize) -> Double64 {
    let theta = (Double64::TAU * Double64::from_f64(idx as f64)) / Double64::from_f64(denom as f64);
    let mut acc = Double64::ZERO;
    for (k, &a_k) in coeffs.iter().enumerate() {
        let sign = if (k & 1) == 0 { 1.0 } else { -1.0 };
        let term = Double64::from_f64(sign * a_k);
        if k == 0 {
            acc += term;
        } else {
            let c = (theta * Double64::from_f64(k as f64)).cos();
            acc += term * c;
        }
    }
    if idx == 0 && acc.to_f64().abs() <= 4.0 * f64::EPSILON {
        Double64::ZERO
    } else {
        acc
    }
}

/// Evaluates a single cosine-sum sample at index `idx` with denominator `denom` in `f64`.
#[inline]
pub(crate) fn eval_cosine_sum_f64(coeffs: &[f64], idx: usize, denom: usize) -> f64 {
    #[cfg(feature = "double64")]
    {
        eval_cosine_sum_dd(coeffs, idx, denom).to_f64()
    }
    #[cfg(not(feature = "double64"))]
    {
        let theta = core::f64::consts::TAU * (idx as f64) / (denom as f64);
        let mut acc = 0.0_f64;
        for (k, &a_k) in coeffs.iter().enumerate() {
            let sign = if (k & 1) == 0 { 1.0 } else { -1.0 };
            acc += sign * a_k * cos_f64(theta * (k as f64));
        }
        if idx == 0 && acc.abs() <= 4.0 * f64::EPSILON {
            0.0
        } else {
            acc
        }
    }
}

/// Evaluates a generalized cosine-sum window into `out` in `f64` precision.
///
/// Uses [`Double64::sin_cos`] when `feature = "double64"` is enabled (essential for
/// `HFT144D`/`HFT248D` and large `N`), and enforces exact symmetry `out[n] == out[N - 1 - n]`
/// when `symmetry == WindowSymmetry::Symmetric`.
pub fn generate_cosine_sum_f64(
    coeffs: &[f64],
    symmetry: WindowSymmetry,
    out: &mut [f64],
) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if coeffs.is_empty() {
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
    for (idx, dst) in out.iter_mut().enumerate().take(limit) {
        *dst = eval_cosine_sum_f64(coeffs, idx, denom);
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

/// Evaluates a generalized cosine-sum window into `out` in [`Double64`] precision (~106 bits).
#[cfg(feature = "double64")]
pub fn generate_cosine_sum_double64(
    coeffs: &[f64],
    symmetry: WindowSymmetry,
    out: &mut [Double64],
) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if coeffs.is_empty() {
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
    for (idx, dst) in out.iter_mut().enumerate().take(limit) {
        *dst = eval_cosine_sum_dd(coeffs, idx, denom);
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}
