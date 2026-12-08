// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `rtwin`: Layer-1 allocation-free, `#![no_std]`, `#![forbid(unsafe_code)]` spectral and FIR
//! window functions, metrological metrics (coherent gain, ENBW, scalloping loss, COLA/NOLA),
//! and scalar/SIMD/fixed-point windowing built on [`rtcore_dsp`].

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod apply;
#[cfg(feature = "f64")]
pub mod chebyshev;
#[cfg(any(feature = "f32", feature = "f64"))]
pub mod cosine_sum;
pub mod error;
pub mod generate;
#[cfg(feature = "f64")]
pub mod kaiser;
#[cfg(feature = "f64")]
mod math_f64;
#[cfg(feature = "f64")]
pub mod metrics;
#[cfg(any(feature = "f32", feature = "f64"))]
pub mod parametric;
pub mod quantize;
pub mod spec;
#[cfg(any(feature = "f32", feature = "f64"))]
mod trig;

#[cfg(feature = "q15")]
pub use apply::fixed::{apply_window_q15, apply_window_q15_in_place};
#[cfg(feature = "q31")]
pub use apply::fixed::{apply_window_q31, apply_window_q31_in_place};
#[cfg(feature = "f32")]
pub use apply::float_simd::{apply_window_f32, apply_window_f32_in_place};
#[cfg(all(feature = "f32", feature = "simd"))]
pub use apply::float_simd::{apply_window_f32_in_place_with, apply_window_f32_with};
#[cfg(feature = "f64")]
pub use apply::float_simd::{apply_window_f64, apply_window_f64_in_place};
#[cfg(all(feature = "f64", feature = "simd"))]
pub use apply::float_simd::{apply_window_f64_in_place_with, apply_window_f64_with};
pub use error::WinError;
pub use generate::window_scratch_len;
#[cfg(feature = "double64")]
pub use generate::{generate_double64, generate_double64_with_scratch};
#[cfg(feature = "f32")]
pub use generate::{generate_f32, generate_f32_with_scratch};
#[cfg(feature = "f64")]
pub use generate::{generate_f64, generate_f64_with_scratch};
#[cfg(all(feature = "f64", feature = "q15"))]
pub use generate::{generate_q15, generate_q15_with_scratch};
#[cfg(all(feature = "f64", feature = "q31"))]
pub use generate::{generate_q31, generate_q31_with_scratch};
#[cfg(feature = "f64")]
pub use metrics::{check_cola, window_metrics};
#[cfg(feature = "simd")]
pub use rtcore_dsp::Backend;
#[cfg(feature = "double64")]
pub use rtcore_dsp::Double64;
pub use spec::{ColaReport, FlatTopVariant, WindowKind, WindowMetrics, WindowSymmetry};
