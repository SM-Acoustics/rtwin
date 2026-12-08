// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Unified high-level window generation facade across `f64`, `f32`, `Double64`, `Q1.31`, and `Q1.15`.

#[cfg(feature = "double64")]
use crate::chebyshev::generate_chebyshev_double64;
#[cfg(feature = "f64")]
use crate::chebyshev::{chebyshev_scratch_len, generate_chebyshev_mapped};
#[cfg(feature = "double64")]
use crate::cosine_sum::generate_cosine_sum_double64;
#[cfg(any(feature = "f32", feature = "f64"))]
use crate::cosine_sum::{coefficients, eval_cosine_sum_f64};
#[cfg(any(feature = "f32", feature = "f64"))]
use crate::error::WinError;
#[cfg(feature = "double64")]
use crate::kaiser::generate_kaiser_double64;
#[cfg(feature = "f64")]
use crate::kaiser::{eval_kaiser_f64, generate_kaiser_f64};
#[cfg(feature = "double64")]
use crate::parametric::{
    eval_bartlett_dd, eval_bohman_dd, eval_gaussian_dd, eval_lanczos_dd, eval_triangular_dd,
    eval_tukey_dd,
};
#[cfg(any(feature = "f32", feature = "f64"))]
use crate::parametric::{
    eval_bartlett_f64, eval_bohman_f64, eval_gaussian_f64, eval_lanczos_f64, eval_triangular_f64,
    eval_tukey_f64,
};
use crate::spec::{WindowKind, WindowSymmetry};
#[cfg(feature = "double64")]
use rtcore_dsp::Double64;

/// Returns the caller-owned `f64` (or `Double64`) scratch length required for generating
/// `kind` of length `len` and `symmetry` (`0` for all scratch-free window families).
#[must_use]
#[inline]
pub const fn window_scratch_len(kind: WindowKind, len: usize, symmetry: WindowSymmetry) -> usize {
    match kind {
        WindowKind::DolphChebyshev { .. } => match symmetry {
            WindowSymmetry::Symmetric => len,
            WindowSymmetry::Periodic => len + 1,
        },
        _ => 0,
    }
}

/// Core sample-by-sample dispatcher for scratch-free `WindowKind`s (`f64` synthesis precision).
#[cfg(any(feature = "f32", feature = "f64"))]
fn generate_mapped_no_scratch<F: FnMut(usize, f64)>(
    kind: WindowKind,
    symmetry: WindowSymmetry,
    n: usize,
    mut emit: F,
) -> Result<(), WinError> {
    if n == 0 {
        return Err(WinError::EmptyBuffer);
    }
    let limit = match symmetry {
        WindowSymmetry::Symmetric => n.div_ceil(2),
        WindowSymmetry::Periodic => n,
    };
    let denom = symmetry.denominator(n);
    match kind {
        WindowKind::Rectangular
        | WindowKind::Hann
        | WindowKind::Hamming
        | WindowKind::Blackman
        | WindowKind::BlackmanExact
        | WindowKind::BlackmanHarris3
        | WindowKind::BlackmanHarris4
        | WindowKind::NuttallC1
        | WindowKind::NuttallMin4
        | WindowKind::FlatTop(_) => {
            let coeffs = coefficients(kind)?;
            for idx in 0..limit {
                let v = if n == 1 {
                    1.0
                } else {
                    eval_cosine_sum_f64(coeffs, idx, denom)
                };
                emit(idx, v);
            }
            Ok(())
        }
        WindowKind::Bartlett => {
            for idx in 0..limit {
                emit(idx, eval_bartlett_f64(idx, n, symmetry));
            }
            Ok(())
        }
        WindowKind::Triangular => {
            for idx in 0..limit {
                emit(idx, eval_triangular_f64(idx, n, symmetry));
            }
            Ok(())
        }
        WindowKind::Tukey { alpha } => {
            if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                return Err(WinError::InvalidParameter);
            }
            for idx in 0..limit {
                emit(idx, eval_tukey_f64(alpha, idx, n, symmetry));
            }
            Ok(())
        }
        WindowKind::Gaussian { sigma } => {
            if !sigma.is_finite() || sigma <= 0.0 {
                return Err(WinError::InvalidParameter);
            }
            for idx in 0..limit {
                emit(idx, eval_gaussian_f64(sigma, idx, n, symmetry));
            }
            Ok(())
        }
        WindowKind::Bohman => {
            for idx in 0..limit {
                emit(idx, eval_bohman_f64(idx, n, symmetry));
            }
            Ok(())
        }
        WindowKind::Lanczos => {
            for idx in 0..limit {
                emit(idx, eval_lanczos_f64(idx, n, symmetry));
            }
            Ok(())
        }
        WindowKind::Kaiser { beta } => {
            if !beta.is_finite() || beta < 0.0 {
                return Err(WinError::InvalidParameter);
            }
            #[cfg(feature = "f64")]
            {
                for idx in 0..limit {
                    let v = if n == 1 {
                        1.0
                    } else {
                        eval_kaiser_f64(beta, idx, denom)
                    };
                    emit(idx, v);
                }
                Ok(())
            }
            #[cfg(not(feature = "f64"))]
            {
                let _ = beta;
                Err(WinError::InvalidParameter)
            }
        }
        WindowKind::DolphChebyshev { .. } => Err(WinError::InsufficientScratch),
    }
}

#[cfg(any(feature = "f32", feature = "f64"))]
#[inline]
fn mirror_symmetric<T: Copy>(symmetry: WindowSymmetry, out: &mut [T]) {
    if symmetry == WindowSymmetry::Symmetric {
        let n = out.len();
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
}

/// Generates any scratch-free window in [`WindowKind`] into `out` (`f64` precision).
///
/// For [`WindowKind::DolphChebyshev`], use [`generate_f64_with_scratch`].
#[cfg(feature = "f64")]
pub fn generate_f64(
    kind: WindowKind,
    symmetry: WindowSymmetry,
    out: &mut [f64],
) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if let WindowKind::Kaiser { beta } = kind {
        return generate_kaiser_f64(beta, symmetry, out);
    }
    let n = out.len();
    generate_mapped_no_scratch(kind, symmetry, n, |idx, val| out[idx] = val)?;
    mirror_symmetric(symmetry, out);
    Ok(())
}

/// Generates any window in [`WindowKind`] (including [`WindowKind::DolphChebyshev`]) into `out` (`f64`).
#[cfg(feature = "f64")]
pub fn generate_f64_with_scratch(
    kind: WindowKind,
    symmetry: WindowSymmetry,
    out: &mut [f64],
    scratch: &mut [f64],
) -> Result<(), WinError> {
    match kind {
        WindowKind::DolphChebyshev { attenuation_db } => {
            let n = out.len();
            if n == 0 {
                return Err(WinError::EmptyBuffer);
            }
            let req = chebyshev_scratch_len(window_scratch_len(kind, n, symmetry));
            if scratch.len() < req {
                return Err(WinError::InsufficientScratch);
            }
            generate_chebyshev_mapped(attenuation_db, symmetry, n, scratch, |idx, val| {
                out[idx] = val;
            })?;
            mirror_symmetric(symmetry, out);
            Ok(())
        }
        _ => generate_f64(kind, symmetry, out),
    }
}

/// Generates any scratch-free window in [`WindowKind`] into `out` in [`Double64`] precision (~106 bits).
#[cfg(feature = "double64")]
pub fn generate_double64(
    kind: WindowKind,
    symmetry: WindowSymmetry,
    out: &mut [Double64],
) -> Result<(), WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    let n = out.len();
    let limit = match symmetry {
        WindowSymmetry::Symmetric => n.div_ceil(2),
        WindowSymmetry::Periodic => n,
    };
    match kind {
        WindowKind::Rectangular
        | WindowKind::Hann
        | WindowKind::Hamming
        | WindowKind::Blackman
        | WindowKind::BlackmanExact
        | WindowKind::BlackmanHarris3
        | WindowKind::BlackmanHarris4
        | WindowKind::NuttallC1
        | WindowKind::NuttallMin4
        | WindowKind::FlatTop(_) => {
            let coeffs = coefficients(kind)?;
            generate_cosine_sum_double64(coeffs, symmetry, out)
        }
        WindowKind::Kaiser { beta } => generate_kaiser_double64(beta, symmetry, out),
        WindowKind::Bartlett => {
            for (idx, dst) in out.iter_mut().enumerate().take(limit) {
                *dst = eval_bartlett_dd(idx, n, symmetry);
            }
            mirror_symmetric(symmetry, out);
            Ok(())
        }
        WindowKind::Triangular => {
            for (idx, dst) in out.iter_mut().enumerate().take(limit) {
                *dst = eval_triangular_dd(idx, n, symmetry);
            }
            mirror_symmetric(symmetry, out);
            Ok(())
        }
        WindowKind::Tukey { alpha } => {
            if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                return Err(WinError::InvalidParameter);
            }
            for (idx, dst) in out.iter_mut().enumerate().take(limit) {
                *dst = eval_tukey_dd(alpha, idx, n, symmetry);
            }
            mirror_symmetric(symmetry, out);
            Ok(())
        }
        WindowKind::Gaussian { sigma } => {
            if !sigma.is_finite() || sigma <= 0.0 {
                return Err(WinError::InvalidParameter);
            }
            for (idx, dst) in out.iter_mut().enumerate().take(limit) {
                *dst = eval_gaussian_dd(sigma, idx, n, symmetry);
            }
            mirror_symmetric(symmetry, out);
            Ok(())
        }
        WindowKind::Bohman => {
            for (idx, dst) in out.iter_mut().enumerate().take(limit) {
                *dst = eval_bohman_dd(idx, n, symmetry);
            }
            mirror_symmetric(symmetry, out);
            Ok(())
        }
        WindowKind::Lanczos => {
            for (idx, dst) in out.iter_mut().enumerate().take(limit) {
                *dst = eval_lanczos_dd(idx, n, symmetry);
            }
            mirror_symmetric(symmetry, out);
            Ok(())
        }
        WindowKind::DolphChebyshev { .. } => Err(WinError::InsufficientScratch),
    }
}

/// Generates any window in [`WindowKind`] (including [`WindowKind::DolphChebyshev`]) into `out`
/// in [`Double64`] precision (~106 bits).
#[cfg(feature = "double64")]
pub fn generate_double64_with_scratch(
    kind: WindowKind,
    symmetry: WindowSymmetry,
    out: &mut [Double64],
    scratch: &mut [Double64],
) -> Result<(), WinError> {
    match kind {
        WindowKind::DolphChebyshev { attenuation_db } => {
            generate_chebyshev_double64(attenuation_db, symmetry, out, scratch)
        }
        _ => generate_double64(kind, symmetry, out),
    }
}

/// Generates any scratch-free window in [`WindowKind`] into `out` (`f32`, rounded RNE from `f64`).
#[cfg(feature = "f32")]
pub fn generate_f32(
    kind: WindowKind,
    symmetry: WindowSymmetry,
    out: &mut [f32],
) -> Result<(), WinError> {
    let n = out.len();
    generate_mapped_no_scratch(kind, symmetry, n, |idx, val| out[idx] = val as f32)?;
    mirror_symmetric(symmetry, out);
    Ok(())
}

/// Generates any window in [`WindowKind`] (including [`WindowKind::DolphChebyshev`]) into `out` (`f32`).
#[cfg(feature = "f32")]
pub fn generate_f32_with_scratch(
    kind: WindowKind,
    symmetry: WindowSymmetry,
    out: &mut [f32],
    scratch: &mut [f64],
) -> Result<(), WinError> {
    match kind {
        WindowKind::DolphChebyshev { attenuation_db } => {
            #[cfg(feature = "f64")]
            {
                let n = out.len();
                generate_chebyshev_mapped(attenuation_db, symmetry, n, scratch, |idx, val| {
                    out[idx] = val as f32;
                })?;
                mirror_symmetric(symmetry, out);
                Ok(())
            }
            #[cfg(not(feature = "f64"))]
            {
                let _ = (attenuation_db, scratch);
                Err(WinError::InvalidParameter)
            }
        }
        _ => generate_f32(kind, symmetry, out),
    }
}

/// Generates any scratch-free window in [`WindowKind`] into `out` (`Q1.31` `i32`, RNE).
#[cfg(all(feature = "f64", feature = "q31"))]
pub fn generate_q31(
    kind: WindowKind,
    symmetry: WindowSymmetry,
    out: &mut [i32],
) -> Result<(), WinError> {
    let n = out.len();
    generate_mapped_no_scratch(kind, symmetry, n, |idx, val| {
        out[idx] = rtcore_dsp::fixed::q31::f64_to_q31(val);
    })?;
    mirror_symmetric(symmetry, out);
    Ok(())
}

/// Generates any window in [`WindowKind`] (including [`WindowKind::DolphChebyshev`]) into `out` (`Q1.31`).
#[cfg(all(feature = "f64", feature = "q31"))]
pub fn generate_q31_with_scratch(
    kind: WindowKind,
    symmetry: WindowSymmetry,
    out: &mut [i32],
    scratch: &mut [f64],
) -> Result<(), WinError> {
    match kind {
        WindowKind::DolphChebyshev { attenuation_db } => {
            let n = out.len();
            generate_chebyshev_mapped(attenuation_db, symmetry, n, scratch, |idx, val| {
                out[idx] = rtcore_dsp::fixed::q31::f64_to_q31(val);
            })?;
            mirror_symmetric(symmetry, out);
            Ok(())
        }
        _ => generate_q31(kind, symmetry, out),
    }
}

/// Generates any scratch-free window in [`WindowKind`] into `out` (`Q1.15` `i16`).
#[cfg(all(feature = "f64", feature = "q15"))]
pub fn generate_q15(
    kind: WindowKind,
    symmetry: WindowSymmetry,
    out: &mut [i16],
) -> Result<(), WinError> {
    let n = out.len();
    generate_mapped_no_scratch(kind, symmetry, n, |idx, val| {
        out[idx] = rtcore_dsp::fixed::q15::f64_to_q15(val);
    })?;
    mirror_symmetric(symmetry, out);
    Ok(())
}

/// Generates any window in [`WindowKind`] (including [`WindowKind::DolphChebyshev`]) into `out` (`Q1.15`).
#[cfg(all(feature = "f64", feature = "q15"))]
pub fn generate_q15_with_scratch(
    kind: WindowKind,
    symmetry: WindowSymmetry,
    out: &mut [i16],
    scratch: &mut [f64],
) -> Result<(), WinError> {
    match kind {
        WindowKind::DolphChebyshev { attenuation_db } => {
            let n = out.len();
            generate_chebyshev_mapped(attenuation_db, symmetry, n, scratch, |idx, val| {
                out[idx] = rtcore_dsp::fixed::q15::f64_to_q15(val);
            })?;
            mirror_symmetric(symmetry, out);
            Ok(())
        }
        _ => generate_q15(kind, symmetry, out),
    }
}
