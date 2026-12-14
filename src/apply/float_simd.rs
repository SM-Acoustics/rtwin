// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Floating-point (`f32`/`f64`) window multiplication (in-place and out-of-place, scalar
//! reference and SIMD kernels written once against the vendor-neutral `rtcore_dsp::simd` port,
//! dispatched through `rtcore_dsp::Backend`).

use crate::error::WinError;
#[cfg(feature = "simd")]
use rtcore_dsp::Backend;
#[cfg(feature = "simd")]
use rtcore_dsp::simd::{FloatVec, Isa, Kernel};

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

/// In-place `signal *= window` over native-width vectors of the port; the short tail is scalar.
/// Lengths are validated by the public entry points, so both slices run out together.
#[cfg(feature = "simd")]
#[inline(always)]
fn apply_window_vec_in_place<I: Isa, V: FloatVec<I>>(
    isa: I,
    mut signal: &mut [V::Elem],
    mut window: &[V::Elem],
) {
    while let (Some((s, _)), Some((w, w_rest))) =
        (V::split_load(isa, signal), V::split_load(isa, window))
    {
        match (s * w).split_store(signal) {
            Ok(s_rest) => (signal, window) = (s_rest, w_rest),
            Err(back) => {
                signal = back;
                break;
            }
        }
    }
    for (s, &w) in signal.iter_mut().zip(window) {
        *s *= w;
    }
}

/// Out-of-place `output = input * window` over native-width vectors of the port; the short tail
/// is scalar.
#[cfg(feature = "simd")]
#[inline(always)]
fn apply_window_vec<I: Isa, V: FloatVec<I>>(
    isa: I,
    mut input: &[V::Elem],
    mut window: &[V::Elem],
    mut output: &mut [V::Elem],
) {
    while let (Some((x, i_rest)), Some((w, w_rest))) =
        (V::split_load(isa, input), V::split_load(isa, window))
    {
        match (x * w).split_store(output) {
            Ok(o_rest) => (input, window, output) = (i_rest, w_rest, o_rest),
            Err(back) => {
                output = back;
                break;
            }
        }
    }
    for ((&x, &w), o) in input.iter().zip(window).zip(output.iter_mut()) {
        *o = x * w;
    }
}

#[cfg(all(feature = "f32", feature = "simd"))]
struct ApplyWindowF32InPlace<'a> {
    signal: &'a mut [f32],
    window: &'a [f32],
}

#[cfg(all(feature = "f32", feature = "simd"))]
impl Kernel for ApplyWindowF32InPlace<'_> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        apply_window_vec_in_place::<I, I::F32>(isa, self.signal, self.window);
    }
}

#[cfg(all(feature = "f32", feature = "simd"))]
struct ApplyWindowF32<'a> {
    input: &'a [f32],
    window: &'a [f32],
    output: &'a mut [f32],
}

#[cfg(all(feature = "f32", feature = "simd"))]
impl Kernel for ApplyWindowF32<'_> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        apply_window_vec::<I, I::F32>(isa, self.input, self.window, self.output);
    }
}

#[cfg(all(feature = "f64", feature = "simd"))]
struct ApplyWindowF64InPlace<'a> {
    signal: &'a mut [f64],
    window: &'a [f64],
}

#[cfg(all(feature = "f64", feature = "simd"))]
impl Kernel for ApplyWindowF64InPlace<'_> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        apply_window_vec_in_place::<I, I::F64>(isa, self.signal, self.window);
    }
}

#[cfg(all(feature = "f64", feature = "simd"))]
struct ApplyWindowF64<'a> {
    input: &'a [f64],
    window: &'a [f64],
    output: &'a mut [f64],
}

#[cfg(all(feature = "f64", feature = "simd"))]
impl Kernel for ApplyWindowF64<'_> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        apply_window_vec::<I, I::F64>(isa, self.input, self.window, self.output);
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
    backend.dispatch(ApplyWindowF32InPlace { signal, window });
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
    backend.dispatch(ApplyWindowF32 {
        input,
        window,
        output,
    });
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
    backend.dispatch(ApplyWindowF64InPlace { signal, window });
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
    backend.dispatch(ApplyWindowF64 {
        input,
        window,
        output,
    });
    Ok(())
}
