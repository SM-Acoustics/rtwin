// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Dolph–Chebyshev equiripple window synthesis (`no_alloc`, caller-owned scratch)
//! following Dolph (1946) and Lynch (1997).

use crate::error::WinError;
use crate::spec::WindowSymmetry;
#[cfg(not(feature = "double64"))]
use crate::trig::cos_f64;
#[cfg(feature = "double64")]
use rtcore_dsp::Double64;
#[cfg(feature = "double64")]
use rtcore_dsp::double64::elem as dd_elem;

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

/// Evaluates `T_n(x)` in [`Double64`] precision (~106 bits) via the three-term recurrence.
#[cfg(feature = "double64")]
#[inline]
pub fn chebyshev_t_dd(order: usize, x: Double64) -> Double64 {
    if order == 0 {
        return Double64::ONE;
    }
    if order == 1 {
        return x;
    }
    let two_x = x.scale_pow2(1);
    let mut t_prev = Double64::ONE;
    let mut t_curr = x;
    for _ in 2..=order {
        let t_next = two_x * t_curr - t_prev;
        t_prev = t_curr;
        t_curr = t_next;
    }
    t_curr
}

/// Validates inputs for Dolph–Chebyshev synthesis, returning the effective symmetric length `M`.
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

/// Generates a peak-normalized Dolph–Chebyshev window into `out` using caller-supplied `scratch`.
///
/// Uses `Double64` (~106-bit) synthesis when `feature = "double64"` is enabled, avoiding
/// cancellation in the alternating IDFT sum at high attenuation (`attenuation_db > 100 dB`).
pub fn generate_chebyshev_f64(
    attenuation_db: f64,
    symmetry: WindowSymmetry,
    out: &mut [f64],
    scratch: &mut [f64],
) -> Result<(), WinError> {
    let n = out.len();
    generate_chebyshev_mapped(attenuation_db, symmetry, n, scratch, |idx, val| {
        out[idx] = val;
    })?;
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

/// Synthesizes a peak-normalized Dolph–Chebyshev window of length `n` into `scratch` and
/// invokes `emit(idx, value)` for `idx in 0..limit` (`n.div_ceil(2)` if `Symmetric`, else `n`).
pub(crate) fn generate_chebyshev_mapped<F: FnMut(usize, f64)>(
    attenuation_db: f64,
    symmetry: WindowSymmetry,
    n: usize,
    scratch: &mut [f64],
    mut emit: F,
) -> Result<(), WinError> {
    if n == 0 {
        return Err(WinError::EmptyBuffer);
    }
    if !attenuation_db.is_finite() || attenuation_db <= 0.0 {
        return Err(WinError::InvalidParameter);
    }
    let m = match symmetry {
        WindowSymmetry::Symmetric => n,
        WindowSymmetry::Periodic => n + 1,
    };
    if scratch.len() < chebyshev_scratch_len(m) {
        return Err(WinError::InsufficientScratch);
    }
    let limit = match symmetry {
        WindowSymmetry::Symmetric => n.div_ceil(2),
        WindowSymmetry::Periodic => n,
    };
    if n == 1 || m == 2 {
        for idx in 0..limit {
            emit(idx, 1.0);
        }
        return Ok(());
    }

    #[cfg(feature = "double64")]
    {
        generate_chebyshev_mapped_dd(attenuation_db, n, m, scratch, emit)
    }
    #[cfg(not(feature = "double64"))]
    {
        generate_chebyshev_mapped_scalar(attenuation_db, n, m, scratch, emit)
    }
}

/// Generates a peak-normalized Dolph–Chebyshev window into `out` in [`Double64`] precision.
#[cfg(feature = "double64")]
pub fn generate_chebyshev_double64(
    attenuation_db: f64,
    symmetry: WindowSymmetry,
    out: &mut [Double64],
    scratch: &mut [Double64],
) -> Result<(), WinError> {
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
    if n == 1 || m == 2 {
        out.fill(Double64::ONE);
        return Ok(());
    }

    let (gamma, beta) = chebyshev_params_dd(attenuation_db, m)?;
    let order = m - 1;
    let kmax = (m - 1) / 2;
    let m_dd = Double64::from_f64(m as f64);

    for k in 1..=kmax {
        let arg = beta * dd_elem::cos((Double64::PI * Double64::from_f64(k as f64)) / m_dd);
        let t = chebyshev_t_dd(order, arg);
        let signed = if (k & 1) == 1 { t.neg() } else { t };
        scratch[k - 1] = signed;
    }

    let limit = match symmetry {
        WindowSymmetry::Symmetric => n.div_ceil(2),
        WindowSymmetry::Periodic => n,
    };
    let mut peak = Double64::ZERO;
    for (idx, dst) in out.iter_mut().enumerate().take(limit) {
        let mut s = gamma;
        let phase_base = (Double64::PI * Double64::from_f64((2 * idx + 1) as f64)) / m_dd;
        for (k_idx, &pk) in scratch.iter().enumerate().take(kmax) {
            let k = k_idx + 1;
            let c = dd_elem::cos(phase_base * Double64::from_f64(k as f64));
            s += (pk * c).scale_pow2(1);
        }
        if s.hi > peak.hi {
            peak = s;
        }
        *dst = s;
    }
    if !peak.is_finite() || peak.hi <= 0.0 {
        return Err(WinError::InvalidParameter);
    }
    for dst in out.iter_mut().take(limit) {
        *dst /= peak;
    }
    if symmetry == WindowSymmetry::Symmetric {
        for idx in 0..(n / 2) {
            out[n - 1 - idx] = out[idx];
        }
    }
    Ok(())
}

#[cfg(feature = "double64")]
fn chebyshev_params_dd(attenuation_db: f64, m: usize) -> Result<(Double64, Double64), WinError> {
    const LN10: Double64 =
        Double64::from_raw(core::f64::consts::LN_10, -2.170_756_223_382_249_4e-16);
    let gamma =
        dd_elem::exp((Double64::from_f64(attenuation_db) / Double64::from_f64(20.0)) * LN10);
    if !gamma.is_finite() || gamma.hi <= 1.0 {
        return Err(WinError::InvalidParameter);
    }
    let acosh_gamma = if gamma.hi > 1.0e4 {
        let inv_g2 = Double64::ONE / (gamma * gamma);
        dd_elem::ln(gamma) + dd_elem::ln(Double64::ONE + dd_elem::sqrt(Double64::ONE - inv_g2))
    } else {
        dd_elem::ln(gamma + dd_elem::sqrt((gamma - Double64::ONE) * (gamma + Double64::ONE)))
    };
    let t = acosh_gamma / Double64::from_f64((m - 1) as f64);
    let ep = dd_elem::exp(t);
    let beta = (ep + Double64::ONE / ep).scale_pow2(-1);
    Ok((gamma, beta))
}

#[cfg(feature = "double64")]
fn generate_chebyshev_mapped_dd<F: FnMut(usize, f64)>(
    attenuation_db: f64,
    n: usize,
    m: usize,
    scratch: &mut [f64],
    mut emit: F,
) -> Result<(), WinError> {
    let (gamma, beta) = chebyshev_params_dd(attenuation_db, m)?;
    let order = m - 1;
    let kmax = (m - 1) / 2;
    let m_dd = Double64::from_f64(m as f64);

    // Pack (hi, lo) of each k in 1..=kmax into scratch[..2*kmax] (always < m <= scratch.len()).
    for k in 1..=kmax {
        let arg = beta * dd_elem::cos((Double64::PI * Double64::from_f64(k as f64)) / m_dd);
        let t = chebyshev_t_dd(order, arg);
        let signed = if (k & 1) == 1 { t.neg() } else { t };
        scratch[2 * (k - 1)] = signed.hi;
        scratch[2 * (k - 1) + 1] = signed.lo;
    }

    let limit = if m == n { n.div_ceil(2) } else { n };
    let eval_at = |idx: usize| -> Double64 {
        let mut s = gamma;
        let phase_base = (Double64::PI * Double64::from_f64((2 * idx + 1) as f64)) / m_dd;
        for k in 1..=kmax {
            let pk = Double64::from_raw(scratch[2 * (k - 1)], scratch[2 * (k - 1) + 1]);
            let c = dd_elem::cos(phase_base * Double64::from_f64(k as f64));
            s += (pk * c).scale_pow2(1);
        }
        s
    };

    let mut peak = Double64::ZERO;
    for idx in 0..limit {
        let s = eval_at(idx);
        if s.hi > peak.hi {
            peak = s;
        }
    }
    if !peak.is_finite() || peak.hi <= 0.0 {
        return Err(WinError::InvalidParameter);
    }
    let inv_peak = Double64::ONE / peak;
    for idx in 0..limit {
        emit(idx, (eval_at(idx) * inv_peak).to_f64());
    }
    Ok(())
}

#[cfg(not(feature = "double64"))]
fn generate_chebyshev_mapped_scalar<F: FnMut(usize, f64)>(
    attenuation_db: f64,
    n: usize,
    m: usize,
    scratch: &mut [f64],
    mut emit: F,
) -> Result<(), WinError> {
    let gamma = exp_f64((attenuation_db / 20.0) * core::f64::consts::LN_10);
    if !gamma.is_finite() || gamma <= 1.0 {
        return Err(WinError::InvalidParameter);
    }
    let acosh_gamma = if gamma > 1.0e4 {
        ln_f64(gamma) + ln_f64(1.0 + sqrt_f64(1.0 - 1.0 / (gamma * gamma)))
    } else {
        ln_f64(gamma + sqrt_f64((gamma - 1.0) * (gamma + 1.0)))
    };
    let t = acosh_gamma / ((m - 1) as f64);
    let ep = exp_f64(t);
    let beta = 0.5 * (ep + 1.0 / ep);
    let order = m - 1;
    let kmax = (m - 1) / 2;

    for (k_idx, dst) in scratch.iter_mut().enumerate().take(kmax) {
        let k = k_idx + 1;
        let arg = beta * cos_f64(core::f64::consts::PI * (k as f64) / (m as f64));
        let tv = chebyshev_t(order, arg);
        *dst = if (k & 1) == 1 { -tv } else { tv };
    }

    let limit = if m == n { n.div_ceil(2) } else { n };
    let eval_at = |idx: usize| -> f64 {
        let mut s = gamma;
        let phase_base = core::f64::consts::PI * ((2 * idx + 1) as f64) / (m as f64);
        for (k_idx, &pk) in scratch.iter().enumerate().take(kmax) {
            let k = k_idx + 1;
            s += 2.0 * pk * cos_f64(phase_base * (k as f64));
        }
        s
    };

    let mut peak = 0.0_f64;
    for idx in 0..limit {
        let s = eval_at(idx);
        if s > peak {
            peak = s;
        }
    }
    if !peak.is_finite() || peak <= 0.0 {
        return Err(WinError::InvalidParameter);
    }
    let inv_peak = 1.0 / peak;
    for idx in 0..limit {
        emit(idx, eval_at(idx) * inv_peak);
    }
    Ok(())
}

#[cfg(not(feature = "double64"))]
#[inline]
fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    let guess_bits = ((bits >> 1) + (0x3ff0_0000_0000_0000_u64 >> 1)) & 0x7fff_ffff_ffff_ffff;
    let mut y = f64::from_bits(guess_bits);
    for _ in 0..6 {
        y = 0.5 * (y + x / y);
    }
    y
}

#[cfg(not(feature = "double64"))]
#[inline]
fn ln_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let e = ((bits >> 52) as i64) - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let mut term = t;
    let mut sum = t;
    let mut k = 3.0;
    while k <= 25.0 {
        term *= t2;
        sum += term / k;
        k += 2.0;
    }
    2.0 * sum + (e as f64) * core::f64::consts::LN_2
}

#[cfg(not(feature = "double64"))]
#[inline]
fn exp_f64(x: f64) -> f64 {
    let k = if x >= 0.0 {
        (x * core::f64::consts::LOG2_E + 0.5) as i64
    } else {
        (x * core::f64::consts::LOG2_E - 0.5) as i64
    };
    let r = x - (k as f64) * core::f64::consts::LN_2;
    let mut sum = 1.0;
    let mut term = 1.0;
    let mut i = 1.0;
    while i <= 20.0 {
        term *= r / i;
        sum += term;
        i += 1.0;
    }
    let scale_bits = ((k + 1023) as u64) << 52;
    sum * f64::from_bits(scale_bits)
}
