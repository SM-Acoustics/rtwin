// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Dolph–Chebyshev equiripple window synthesis (`no_alloc`, caller-owned scratch)
//! following Dolph (1946) and Lynch (1997).

use crate::error::WinError;
use crate::spec::WindowSymmetry;

/// Required caller-owned scratch length (in `f64` elements) for Dolph–Chebyshev synthesis.
#[inline]
pub const fn chebyshev_scratch_len(len: usize) -> usize {
    len
}

/// Evaluates the Chebyshev polynomial of the first kind `T_n(x)` via the stable
/// three-term recurrence `T_0 = 1`, `T_1 = x`, `T_{k+1} = 2 x T_k - T_{k-1}`.
#[inline]
pub fn chebyshev_t(order: usize, x: f64) -> f64 {
    if order == 0 {
        return 1.0;
    }
    if order == 1 {
        return x;
    }
    let mut t_prev = 1.0_f64;
    let mut t_curr = x;
    for _ in 2..=order {
        let t_next = 2.0 * x * t_curr - t_prev;
        t_prev = t_curr;
        t_curr = t_next;
    }
    t_curr
}

/// Validates inputs for Dolph–Chebyshev synthesis.
///
/// Stage-0 agent will complete the full frequency-domain Chebyshev spectrum and
/// inverse real-symmetric DFT synthesis (plus `Double64` precision path for high `attenuation_db`
/// and large `N`), validated against `scipy.signal.windows.chebwin`.
pub fn validate_chebyshev_args(
    attenuation_db: f64,
    symmetry: WindowSymmetry,
    out: &[f64],
    scratch: &[f64],
) -> Result<usize, WinError> {
    if out.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if !attenuation_db.is_finite() || attenuation_db <= 0.0 {
        return Err(WinError::InvalidParameter);
    }
    let n = out.len();
    let m = match symmetry {
        WindowSymmetry::Symmetric => n,
        WindowSymmetry::Periodic => n + 1,
    };
    if scratch.len() < chebyshev_scratch_len(m) {
        return Err(WinError::InsufficientScratch);
    }
    Ok(m)
}
