// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Real-time allocation-free window application kernels (`f32`/`f64` SIMD and `Q1.31`/`Q1.15` fixed-point).

#[cfg(any(feature = "q31", feature = "q15"))]
pub mod fixed;
#[cfg(any(feature = "f32", feature = "f64"))]
pub mod float_simd;
