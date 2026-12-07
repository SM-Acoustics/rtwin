// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free fixed-point window multiplication (`Q1.31` via `i64` RNE and `Q1.15` via `i64` RNE).

use crate::error::WinError;

/// Applies a `Q1.31` window to a `Q1.31` signal in-place with convergent rounding
/// and symmetric saturation (zero wrap-around, zero floating-point).
#[cfg(feature = "q31")]
pub fn apply_window_q31_in_place(signal: &mut [i32], window: &[i32]) -> Result<(), WinError> {
    if signal.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if signal.len() != window.len() {
        return Err(WinError::LengthMismatch);
    }
    for (s, &w) in signal.iter_mut().zip(window.iter()) {
        *s = rtcore_dsp::fixed::q31::mul_q31(*s, w);
    }
    Ok(())
}

/// Applies a `Q1.31` window out-of-place (`input * window -> output`).
#[cfg(feature = "q31")]
pub fn apply_window_q31(input: &[i32], window: &[i32], output: &mut [i32]) -> Result<(), WinError> {
    if input.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if input.len() != window.len() || input.len() != output.len() {
        return Err(WinError::LengthMismatch);
    }
    for ((&x, &w), y) in input.iter().zip(window.iter()).zip(output.iter_mut()) {
        *y = rtcore_dsp::fixed::q31::mul_q31(x, w);
    }
    Ok(())
}

/// Applies a `Q1.15` window to a `Q1.15` signal in-place with convergent rounding
/// and saturation (zero wrap-around, zero floating-point).
#[cfg(feature = "q15")]
pub fn apply_window_q15_in_place(signal: &mut [i16], window: &[i16]) -> Result<(), WinError> {
    if signal.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if signal.len() != window.len() {
        return Err(WinError::LengthMismatch);
    }
    for (s, &w) in signal.iter_mut().zip(window.iter()) {
        let prod = (i64::from(*s)) * (i64::from(w));
        *s = rtcore_dsp::fixed::q15::round_even_sat_q15_from_i64(prod).0;
    }
    Ok(())
}

/// Applies a `Q1.15` window out-of-place (`input * window -> output`).
#[cfg(feature = "q15")]
pub fn apply_window_q15(input: &[i16], window: &[i16], output: &mut [i16]) -> Result<(), WinError> {
    if input.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if input.len() != window.len() || input.len() != output.len() {
        return Err(WinError::LengthMismatch);
    }
    for ((&x, &w), y) in input.iter().zip(window.iter()).zip(output.iter_mut()) {
        let prod = (i64::from(x)) * (i64::from(w));
        *y = rtcore_dsp::fixed::q15::round_even_sat_q15_from_i64(prod).0;
    }
    Ok(())
}
