// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Error types for window generation, metrological evaluation, and real-time windowing.

use core::fmt;
use rtcore_dsp::CoreError;

/// Errors returned by `rtwin` generators, metrics, and window-application kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WinError {
    /// Output or input buffer is empty when at least one sample is required.
    EmptyBuffer,
    /// Input, output, or window slice lengths do not match the required contract.
    LengthMismatch,
    /// Caller-supplied scratch slice is smaller than required by the algorithm.
    InsufficientScratch,
    /// A window parameter (`beta`, `alpha`, `sigma`, `attenuation_db`, `hop`) is out of domain.
    InvalidParameter,
    /// A non-finite floating-point value (`NaN` or `±Inf`) was encountered.
    NonFiniteInput,
    /// Underlying `rtcore-dsp` error propagated from Layer 0.
    Core(CoreError),
}

impl From<CoreError> for WinError {
    #[inline]
    fn from(err: CoreError) -> Self {
        Self::Core(err)
    }
}

impl fmt::Display for WinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::EmptyBuffer => "window buffer must be non-empty",
            Self::LengthMismatch => "mismatched signal and window buffer lengths",
            Self::InsufficientScratch => "caller-provided scratch buffer is too small",
            Self::InvalidParameter => "window parameter outside mathematically valid domain",
            Self::NonFiniteInput => "non-finite floating-point input rejected",
            Self::Core(_) => "underlying rtcore-dsp error",
        };
        f.write_str(msg)
    }
}

impl core::error::Error for WinError {}
