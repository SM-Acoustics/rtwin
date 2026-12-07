// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Metrological spectral window metrics (Harris 1978; Heinzel et al. 2002) and
//! STFT COLA/NOLA verification (Smith 2011) using compensated summation from `rtcore-dsp`.

use crate::error::WinError;
use crate::spec::{ColaReport, WindowMetrics};
use rtcore_dsp::vec::compensated::NeumaierSumF64;

/// Computes coherent gain, ENBW, processing gain, and worst-case half-bin scalloping loss
/// for a sampled window `w`.
pub fn window_metrics(w: &[f64]) -> Result<WindowMetrics, WinError> {
    if w.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    let n = w.len();
    let mut s1 = NeumaierSumF64::new();
    let mut s2 = NeumaierSumF64::new();
    let mut sc_re = NeumaierSumF64::new();
    let mut sc_im = NeumaierSumF64::new();
    let n_f = n as f64;
    for (idx, &val) in w.iter().enumerate() {
        if !val.is_finite() {
            return Err(WinError::NonFiniteInput);
        }
        s1.add(val);
        s2.add(val * val);
        let angle = core::f64::consts::PI * (idx as f64) / n_f;
        sc_re.add(val * cos_f64(angle));
        sc_im.add(-val * sin_f64(angle));
    }
    let sum = s1.finish();
    let sum_sq = s2.finish();
    if sum == 0.0 || sum_sq == 0.0 {
        return Err(WinError::InvalidParameter);
    }
    let coherent_gain = sum / n_f;
    let enbw_bins = n_f * sum_sq / (sum * sum);
    let processing_gain_db = -10.0 * log10_f64(enbw_bins);
    let half_bin_mag = sqrt_f64(sc_re.finish() * sc_re.finish() + sc_im.finish() * sc_im.finish());
    let scalloping_loss_db = 20.0 * log10_f64(half_bin_mag / sum.abs());
    Ok(WindowMetrics {
        len: n,
        sum,
        sum_sq,
        coherent_gain,
        enbw_bins,
        processing_gain_db,
        scalloping_loss_db,
    })
}

/// Verifies Constant Overlap-Add (COLA) and Nonzero Overlap-Add (NOLA) for `w` at hop size `hop`.
pub fn check_cola(w: &[f64], hop: usize, tolerance: f64) -> Result<ColaReport, WinError> {
    if w.is_empty() {
        return Err(WinError::EmptyBuffer);
    }
    if hop == 0 || hop > w.len() || !tolerance.is_finite() || tolerance < 0.0 {
        return Err(WinError::InvalidParameter);
    }
    let mut min_sum = f64::INFINITY;
    let mut max_sum = f64::NEG_INFINITY;
    let mut total = NeumaierSumF64::new();
    for phase in 0..hop {
        let mut acc = NeumaierSumF64::new();
        let mut i = phase;
        while i < w.len() {
            let v = w[i];
            if !v.is_finite() {
                return Err(WinError::NonFiniteInput);
            }
            acc.add(v);
            i += hop;
        }
        let s = acc.finish();
        if s < min_sum {
            min_sum = s;
        }
        if s > max_sum {
            max_sum = s;
        }
        total.add(s);
    }
    let mean_sum = total.finish() / (hop as f64);
    let max_dev = (max_sum - mean_sum).abs().max((mean_sum - min_sum).abs());
    let max_rel_error = if mean_sum.abs() > 0.0 {
        max_dev / mean_sum.abs()
    } else {
        f64::INFINITY
    };
    Ok(ColaReport {
        hop,
        min_sum,
        max_sum,
        mean_sum,
        max_relative_error: max_rel_error,
        satisfies_cola: max_rel_error <= tolerance,
        satisfies_nola: min_sum > 0.0,
    })
}

#[inline]
fn sin_f64(x: f64) -> f64 {
    cos_f64(x - core::f64::consts::FRAC_PI_2)
}

#[inline]
fn cos_f64(x: f64) -> f64 {
    use core::f64::consts::{FRAC_PI_2, PI, TAU};
    let mut t = x % TAU;
    if t < 0.0 {
        t += TAU;
    }
    if t > PI {
        t = TAU - t;
    }
    let neg = t > FRAC_PI_2;
    if neg {
        t = PI - t;
    }
    let t2 = t * t;
    let c = 1.0
        + t2 * (-0.5
            + t2 * (1.0 / 24.0
                + t2 * (-1.0 / 720.0
                    + t2 * (1.0 / 40_320.0
                        + t2 * (-1.0 / 3_628_800.0
                            + t2 * (1.0 / 479_001_600.0 - t2 / 87_178_291_200.0))))));
    if neg { -c } else { c }
}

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

#[inline]
fn log10_f64(x: f64) -> f64 {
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
    let ln_x = 2.0 * sum + (e as f64) * core::f64::consts::LN_2;
    ln_x * core::f64::consts::LOG10_E
}
