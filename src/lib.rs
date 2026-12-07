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
pub mod cosine_sum;
pub mod error;
#[cfg(feature = "f64")]
pub mod kaiser;
#[cfg(feature = "f64")]
pub mod metrics;
pub mod parametric;
pub mod quantize;
pub mod spec;

pub use error::WinError;
pub use spec::{ColaReport, FlatTopVariant, WindowKind, WindowMetrics, WindowSymmetry};
