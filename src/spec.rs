// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Window specifications, symmetry modes, metrological metrics, and COLA/NOLA reports.

/// Controls the normalized phase denominator for window synthesis.
///
/// - [`WindowSymmetry::Symmetric`]: denominator `N - 1` (`w[n] == w[N - 1 - n]`), mandatory
///   for Type-I/II linear-phase FIR filter design.
/// - [`WindowSymmetry::Periodic`]: denominator `N` (DFT-even), mandatory for STFT and
///   periodic spectral analysis so the implied period equals `N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowSymmetry {
    /// Symmetric window (`n / (N - 1)`): use for FIR filter design.
    Symmetric,
    /// Periodic (DFT-even) window (`n / N`): use for DFT/STFT spectral analysis.
    Periodic,
}

impl WindowSymmetry {
    /// Returns the integer phase denominator for a window of length `len >= 1`.
    ///
    /// For `len == 1`, returns `1` to avoid division by zero (single sample is `1.0`).
    #[must_use]
    #[inline(always)]
    pub const fn denominator(self, len: usize) -> usize {
        if len <= 1 {
            1
        } else {
            match self {
                Self::Symmetric => len - 1,
                Self::Periodic => len,
            }
        }
    }
}

/// Metrological flat-top window variants from Heinzel, Rüdiger & Schilling (2002).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlatTopVariant {
    /// 3-term flat-top (`-90.2 dB` sidelobes, `ENBW ≈ 3.885`).
    Hft90d,
    /// 4-term flat-top (`-95.0 dB` sidelobes, `ENBW ≈ 3.811`).
    Hft95,
    /// 5-term flat-top (`-116.8 dB` sidelobes, `ENBW ≈ 4.219`).
    Hft116d,
    /// 6-term flat-top (`-144.1 dB` sidelobes, `ENBW ≈ 4.539`).
    Hft144d,
    /// 10-term ultra-high-dynamic-range flat-top (`-248.4 dB` sidelobes, `ENBW ≈ 5.651`).
    Hft248d,
}

/// Declarative specification of a window family supported by `rtwin`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindowKind {
    /// Rectangular (boxcar / Dirichlet) window.
    Rectangular,
    /// Hann (raised cosine) window.
    Hann,
    /// Hamming window (`0.54 - 0.46 cos`).
    Hamming,
    /// Truncated 3-term Blackman window (`0.42, 0.50, 0.08`).
    Blackman,
    /// Exact 3-term Blackman window (`7938/18608, 9240/18608, 1430/18608`).
    BlackmanExact,
    /// 3-term Blackman–Harris window (`-67 dB` sidelobe).
    BlackmanHarris3,
    /// 4-term minimum Blackman–Harris window (`-92 dB` sidelobe; AES17 reference).
    BlackmanHarris4,
    /// 4-term Nuttall window with continuous first derivative (`-93.3 dB`).
    NuttallC1,
    /// 4-term minimum-sidelobe Nuttall window (`-98.17 dB`).
    NuttallMin4,
    /// Flat-top calibration window from Heinzel et al. (2002).
    FlatTop(FlatTopVariant),
    /// Kaiser–Bessel `I0-sinh` window parameterized by shape `beta >= 0`.
    Kaiser {
        /// Kaiser shape parameter (`beta >= 0.0`).
        beta: f64,
    },
    /// Tukey tapered-cosine window with taper fraction `alpha in [0.0, 1.0]`.
    Tukey {
        /// Cosine-tapered fraction (`0.0` = Rectangular, `1.0` = Hann).
        alpha: f64,
    },
    /// Gaussian window with standard deviation `sigma > 0.0` (in samples or normalized).
    Gaussian {
        /// Standard deviation parameter (`sigma > 0.0`).
        sigma: f64,
    },
    /// Bartlett (zero-endpoint triangular) window.
    Bartlett,
    /// Non-zero-endpoint triangular window.
    Triangular,
    /// Bohman window.
    Bohman,
    /// Lanczos (`sinc`) window.
    Lanczos,
    /// Dolph–Chebyshev equiripple window with sidelobe attenuation in dB (`> 0.0`).
    DolphChebyshev {
        /// Sidelobe attenuation in positive decibels (e.g., `100.0` for `-100 dB`).
        attenuation_db: f64,
    },
}

/// Metrological spectral figures of merit for a discrete window `w[0..N]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowMetrics {
    /// Window length `N`.
    pub len: usize,
    /// Compensated sum `S1 = sum(w[n])`.
    pub sum: f64,
    /// Compensated energy `S2 = sum(w[n]^2)`.
    pub sum_sq: f64,
    /// Coherent amplitude gain `CG = S1 / N`.
    pub coherent_gain: f64,
    /// Equivalent Noise Bandwidth in FFT bins `ENBW = N * S2 / S1^2`.
    pub enbw_bins: f64,
    /// Processing gain `PG = 10 * log10(1 / ENBW)` in dB (when available).
    pub processing_gain_db: f64,
    /// Scalloping loss at half-bin offset (`|W(0.5)| / |W(0)|`) in dB (when available).
    pub scalloping_loss_db: f64,
}

/// Constant Overlap-Add (COLA) and Non-zero Overlap-Add (NOLA) diagnostics for STFT hop `H`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColaReport {
    /// Hop size in samples (`1 <= hop <= len`).
    pub hop: usize,
    /// Minimum overlap-add sum across one hop period.
    pub min_sum: f64,
    /// Maximum overlap-add sum across one hop period.
    pub max_sum: f64,
    /// Mean overlap-add sum across one hop period.
    pub mean_sum: f64,
    /// Maximum relative deviation `max(|s - mean|) / mean`.
    pub max_relative_error: f64,
    /// `true` when `min_sum > 0.0` (invertible under weighted overlap-add / NOLA).
    pub satisfies_nola: bool,
    /// `true` when `max_relative_error <= tol` (strict COLA).
    pub satisfies_cola: bool,
}
