// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Quantization and domain-conversion helpers for window buffers (`f64` -> `f32`, `Q1.31`, `Q1.15`).

#[cfg(all(
    feature = "f64",
    any(feature = "f32", feature = "q31", feature = "q15")
))]
use crate::error::WinError;

/// Converts an `f64` window slice into `f32` via IEEE 754 round-to-nearest-even.
#[cfg(all(feature = "f32", feature = "f64"))]
pub fn quantize_f64_to_f32(src: &[f64], dst: &mut [f32]) -> Result<(), WinError> {
    if src.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if src.len() != dst.len() {
        return Err(WinError::LengthMismatch);
    }
    for (&x, y) in src.iter().zip(dst.iter_mut()) {
        if !x.is_finite() {
            return Err(WinError::NonFiniteInput);
        }
        *y = x as f32;
    }
    Ok(())
}

/// Converts an `f64` window slice into `Q1.31` (`i32`) via `rtcore_dsp::fixed::q31::f64_to_q31`
/// (FPU-free bit-level RNE with symmetric saturation).
#[cfg(all(feature = "f64", feature = "q31"))]
pub fn quantize_f64_to_q31(src: &[f64], dst: &mut [i32]) -> Result<(), WinError> {
    if src.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if src.len() != dst.len() {
        return Err(WinError::LengthMismatch);
    }
    for (&x, y) in src.iter().zip(dst.iter_mut()) {
        if !x.is_finite() {
            return Err(WinError::NonFiniteInput);
        }
        *y = rtcore_dsp::fixed::q31::f64_to_q31(x);
    }
    Ok(())
}

/// Converts an `f64` window slice into `Q1.15` (`i16`) via `rtcore_dsp::fixed::q15::f64_to_q15`.
#[cfg(all(feature = "f64", feature = "q15"))]
pub fn quantize_f64_to_q15(src: &[f64], dst: &mut [i16]) -> Result<(), WinError> {
    if src.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if src.len() != dst.len() {
        return Err(WinError::LengthMismatch);
    }
    for (&x, y) in src.iter().zip(dst.iter_mut()) {
        if !x.is_finite() {
            return Err(WinError::NonFiniteInput);
        }
        *y = rtcore_dsp::fixed::q15::f64_to_q15(x);
    }
    Ok(())
}
