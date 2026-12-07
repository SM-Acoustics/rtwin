// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Floating-point (`f32`/`f64`) window multiplication (in-place and out-of-place, scalar
//! reference and `fearless_simd` dispatch via `rtcore_dsp::Backend`).

use crate::error::WinError;

/// Multiplies `signal` in-place by `window` (`f32`, 4-way unrolled scalar reference).
#[cfg(feature = "f32")]
pub fn apply_window_f32_in_place(signal: &mut [f32], window: &[f32]) -> Result<(), WinError> {
    if signal.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if signal.len() != window.len() {
        return Err(WinError::LengthMismatch);
    }
    let (s_chunks, s_rem) = signal.as_chunks_mut::<4>();
    let (w_chunks, w_rem) = window.as_chunks::<4>();
    for (s, w) in s_chunks.iter_mut().zip(w_chunks.iter()) {
        s[0] *= w[0];
        s[1] *= w[1];
        s[2] *= w[2];
        s[3] *= w[3];
    }
    for (s, &w) in s_rem.iter_mut().zip(w_rem.iter()) {
        *s *= w;
    }
    Ok(())
}

/// Multiplies `input` by `window` into `output` (`f32`, out-of-place).
#[cfg(feature = "f32")]
pub fn apply_window_f32(input: &[f32], window: &[f32], output: &mut [f32]) -> Result<(), WinError> {
    if input.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if input.len() != window.len() || input.len() != output.len() {
        return Err(WinError::LengthMismatch);
    }
    let (i_chunks, i_rem) = input.as_chunks::<4>();
    let (w_chunks, w_rem) = window.as_chunks::<4>();
    let (o_chunks, o_rem) = output.as_chunks_mut::<4>();
    for ((inp, win), out) in i_chunks
        .iter()
        .zip(w_chunks.iter())
        .zip(o_chunks.iter_mut())
    {
        out[0] = inp[0] * win[0];
        out[1] = inp[1] * win[1];
        out[2] = inp[2] * win[2];
        out[3] = inp[3] * win[3];
    }
    for ((&inp, &win), out) in i_rem.iter().zip(w_rem.iter()).zip(o_rem.iter_mut()) {
        *out = inp * win;
    }
    Ok(())
}

/// Multiplies `signal` in-place by `window` (`f64`).
#[cfg(feature = "f64")]
pub fn apply_window_f64_in_place(signal: &mut [f64], window: &[f64]) -> Result<(), WinError> {
    if signal.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if signal.len() != window.len() {
        return Err(WinError::LengthMismatch);
    }
    for (s, &w) in signal.iter_mut().zip(window.iter()) {
        *s *= w;
    }
    Ok(())
}
