// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Floating-point (`f32`/`f64`) window multiplication (in-place and out-of-place, scalar
//! reference and `fearless_simd` dispatch via `rtcore_dsp::Backend`).

use crate::error::WinError;
#[cfg(feature = "simd")]
use fearless_simd::{Simd, dispatch, prelude::*};
#[cfg(feature = "simd")]
use fearless_simd_macros::simd;
#[cfg(feature = "simd")]
use rtcore_dsp::Backend;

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

/// Multiplies `input` by `window` into `output` (`f32`, out-of-place scalar reference).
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

/// Multiplies `signal` in-place by `window` (`f64`, scalar reference).
#[cfg(feature = "f64")]
pub fn apply_window_f64_in_place(signal: &mut [f64], window: &[f64]) -> Result<(), WinError> {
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

/// Multiplies `input` by `window` into `output` (`f64`, out-of-place scalar reference).
#[cfg(feature = "f64")]
pub fn apply_window_f64(input: &[f64], window: &[f64], output: &mut [f64]) -> Result<(), WinError> {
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

#[cfg(all(feature = "f32", feature = "simd"))]
#[simd]
fn apply_f32_in_place_simd_impl<S: Simd>(simd: S, signal: &mut [f32], window: &[f32]) {
    let lanes = S::f32s::LEN;
    let mut s_chunks = signal.chunks_exact_mut(lanes);
    let mut w_chunks = window.chunks_exact(lanes);
    for (s, w) in (&mut s_chunks).zip(&mut w_chunks) {
        let sv = S::f32s::from_slice(simd, s);
        let wv = S::f32s::from_slice(simd, w);
        (sv * wv).store_slice(s);
    }
    for (s, &w) in s_chunks
        .into_remainder()
        .iter_mut()
        .zip(w_chunks.remainder().iter())
    {
        *s *= w;
    }
}

#[cfg(all(feature = "f32", feature = "simd"))]
#[simd]
fn apply_f32_simd_impl<S: Simd>(simd: S, input: &[f32], window: &[f32], output: &mut [f32]) {
    let lanes = S::f32s::LEN;
    let i_chunks = input.chunks_exact(lanes);
    let w_chunks = window.chunks_exact(lanes);
    let mut o_chunks = output.chunks_exact_mut(lanes);
    for ((inp, win), out) in i_chunks.clone().zip(w_chunks.clone()).zip(&mut o_chunks) {
        let iv = S::f32s::from_slice(simd, inp);
        let wv = S::f32s::from_slice(simd, win);
        (iv * wv).store_slice(out);
    }
    for ((&inp, &win), out) in i_chunks
        .remainder()
        .iter()
        .zip(w_chunks.remainder().iter())
        .zip(o_chunks.into_remainder().iter_mut())
    {
        *out = inp * win;
    }
}

#[cfg(all(feature = "f64", feature = "simd"))]
#[simd]
fn apply_f64_in_place_simd_impl<S: Simd>(simd: S, signal: &mut [f64], window: &[f64]) {
    let lanes = S::f64s::LEN;
    let mut s_chunks = signal.chunks_exact_mut(lanes);
    let mut w_chunks = window.chunks_exact(lanes);
    for (s, w) in (&mut s_chunks).zip(&mut w_chunks) {
        let sv = S::f64s::from_slice(simd, s);
        let wv = S::f64s::from_slice(simd, w);
        (sv * wv).store_slice(s);
    }
    for (s, &w) in s_chunks
        .into_remainder()
        .iter_mut()
        .zip(w_chunks.remainder().iter())
    {
        *s *= w;
    }
}

#[cfg(all(feature = "f64", feature = "simd"))]
#[simd]
fn apply_f64_simd_impl<S: Simd>(simd: S, input: &[f64], window: &[f64], output: &mut [f64]) {
    let lanes = S::f64s::LEN;
    let i_chunks = input.chunks_exact(lanes);
    let w_chunks = window.chunks_exact(lanes);
    let mut o_chunks = output.chunks_exact_mut(lanes);
    for ((inp, win), out) in i_chunks.clone().zip(w_chunks.clone()).zip(&mut o_chunks) {
        let iv = S::f64s::from_slice(simd, inp);
        let wv = S::f64s::from_slice(simd, win);
        (iv * wv).store_slice(out);
    }
    for ((&inp, &win), out) in i_chunks
        .remainder()
        .iter()
        .zip(w_chunks.remainder().iter())
        .zip(o_chunks.into_remainder().iter_mut())
    {
        *out = inp * win;
    }
}

/// Applies `window` in-place to `signal` (`f32`) using the pre-selected `rtcore_dsp::Backend`.
#[cfg(all(feature = "f32", feature = "simd"))]
pub fn apply_window_f32_in_place_with(
    backend: Backend,
    signal: &mut [f32],
    window: &[f32],
) -> Result<(), WinError> {
    if signal.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if signal.len() != window.len() {
        return Err(WinError::LengthMismatch);
    }
    if backend.is_scalar() {
        return apply_window_f32_in_place(signal, window);
    }
    dispatch!(backend.level(), simd => apply_f32_in_place_simd_impl(simd, signal, window));
    Ok(())
}

/// Applies `window` out-of-place (`input * window -> output`, `f32`) using `rtcore_dsp::Backend`.
#[cfg(all(feature = "f32", feature = "simd"))]
pub fn apply_window_f32_with(
    backend: Backend,
    input: &[f32],
    window: &[f32],
    output: &mut [f32],
) -> Result<(), WinError> {
    if input.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if input.len() != window.len() || input.len() != output.len() {
        return Err(WinError::LengthMismatch);
    }
    if backend.is_scalar() {
        return apply_window_f32(input, window, output);
    }
    dispatch!(backend.level(), simd => apply_f32_simd_impl(simd, input, window, output));
    Ok(())
}

/// Applies `window` in-place to `signal` (`f64`) using the pre-selected `rtcore_dsp::Backend`.
#[cfg(all(feature = "f64", feature = "simd"))]
pub fn apply_window_f64_in_place_with(
    backend: Backend,
    signal: &mut [f64],
    window: &[f64],
) -> Result<(), WinError> {
    if signal.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if signal.len() != window.len() {
        return Err(WinError::LengthMismatch);
    }
    if backend.is_scalar() {
        return apply_window_f64_in_place(signal, window);
    }
    dispatch!(backend.level(), simd => apply_f64_in_place_simd_impl(simd, signal, window));
    Ok(())
}

/// Applies `window` out-of-place (`input * window -> output`, `f64`) using `rtcore_dsp::Backend`.
#[cfg(all(feature = "f64", feature = "simd"))]
pub fn apply_window_f64_with(
    backend: Backend,
    input: &[f64],
    window: &[f64],
    output: &mut [f64],
) -> Result<(), WinError> {
    if input.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if input.len() != window.len() || input.len() != output.len() {
        return Err(WinError::LengthMismatch);
    }
    if backend.is_scalar() {
        return apply_window_f64(input, window, output);
    }
    dispatch!(backend.level(), simd => apply_f64_simd_impl(simd, input, window, output));
    Ok(())
}
