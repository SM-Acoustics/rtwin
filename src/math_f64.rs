// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Portable `#![no_std]` `f64` elementary functions shared by Kaiser, Dolph–Chebyshev, and
//! window metrics (`sqrt`, `ln`, `log10`, `exp`, `pow` for positive bases).
//!
//! `ln` reduces the mantissa to `[sqrt(1/2), sqrt(2)]` (`|t| <= 0.1716`) and `exp` uses a
//! Cody–Waite split of `ln 2`, so both stay within 2 ULP of the correctly rounded result.

/// High part of `ln 2` with 21 trailing zero bits: `k * LN2_HI` is exact for `|k| < 2^21`.
const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
/// `ln 2 - LN2_HI`.
const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);
/// High part of `log10 2` with trailing zero bits (fdlibm `log10_2hi`).
const LOG10_2_HI: f64 = f64::from_bits(0x3FD3_4413_509F_6000);
/// `log10 2 - LOG10_2_HI`.
const LOG10_2_LO: f64 = f64::from_bits(0x3D59_FEF3_11F1_2B36);
/// `2^54`, used to lift subnormal inputs into the normal range.
const TWO_P54: f64 = f64::from_bits(0x4350_0000_0000_0000);
/// `2^-54`.
const TWO_M54: f64 = f64::from_bits(0x3C90_0000_0000_0000);
/// `ln(f64::MAX)`: larger arguments overflow `exp` to `+inf`.
const EXP_OVERFLOW: f64 = f64::from_bits(0x4086_2E42_FEFA_39EF); // 709.782712893384
/// `ln(2^-1075)`: smaller arguments round `exp` to `+0`.
const EXP_UNDERFLOW: f64 = f64::from_bits(0xC087_4910_D52D_3051); // -745.133219101941
const MANTISSA_MASK: u64 = 0x000f_ffff_ffff_ffff;
const ONE_BITS: u64 = 0x3ff0_0000_0000_0000;

/// `2^i` for `-1022 <= i <= 1023`.
#[inline]
fn pow2(i: i64) -> f64 {
    f64::from_bits(((i + 1023) as u64) << 52)
}

/// Square root via Newton–Raphson; returns `0` for `x <= 0` and propagates `NaN`/`+inf`.
#[inline]
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x < f64::MIN_POSITIVE {
        return sqrt_f64(x * TWO_P54) * f64::from_bits(0x3E40_0000_0000_0000); // 2^-27
    }
    let bits = x.to_bits();
    let mut y = f64::from_bits((bits >> 1) + (ONE_BITS >> 1));
    for _ in 0..6 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Splits finite `x > 0` into `(e, ln m)` with `x = 2^e * m`, `m` in `[sqrt(1/2), sqrt(2)]`;
/// `Err` carries the IEEE result of `ln` for `NaN`, `x < 0`, `0`, and `+inf`.
#[inline]
fn ln_split(x: f64) -> Result<(f64, f64), f64> {
    if x.is_nan() || x < 0.0 {
        return Err(f64::NAN);
    }
    if x == 0.0 {
        return Err(f64::NEG_INFINITY);
    }
    if x == f64::INFINITY {
        return Err(x);
    }
    let (x, bias) = if x < f64::MIN_POSITIVE {
        (x * TWO_P54, 54)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let mut e = ((bits >> 52) as i64) - 1023 - bias;
    let mut m = f64::from_bits((bits & MANTISSA_MASK) | ONE_BITS);
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // ln m = 2 atanh(s), s = (m - 1)/(m + 1), |s| <= 0.1716. With f = m - 1 (exact) and
    // R = sum_{k>=1} 2 s^(2k)/(2k+1), ln m = f - (f^2/2 - s (f^2/2 + R)) keeps the large part
    // exact (fdlibm arrangement); the s^26 truncation term is < 1e-21 relative.
    let f = m - 1.0;
    let s = f / (2.0 + f);
    let z = s * s;
    let mut r = 0.0_f64;
    let mut k = 25.0;
    while k >= 3.0 {
        r = (r + 2.0 / k) * z;
        k -= 2.0;
    }
    let hfsq = 0.5 * f * f;
    Ok((e as f64, f - (hfsq - s * (hfsq + r))))
}

/// Natural logarithm: `NaN` for `x < 0` or `NaN`, `-inf` at `0`, `+inf` at `+inf`.
#[inline]
pub(crate) fn ln_f64(x: f64) -> f64 {
    match ln_split(x) {
        Ok((e, ln_m)) => e * LN2_HI + (ln_m + e * LN2_LO),
        Err(special) => special,
    }
}

/// Base-10 logarithm with the special cases of [`ln_f64`].
#[inline]
pub(crate) fn log10_f64(x: f64) -> f64 {
    match ln_split(x) {
        Ok((e, ln_m)) => e * LOG10_2_HI + (e * LOG10_2_LO + ln_m * core::f64::consts::LOG10_E),
        Err(special) => special,
    }
}

/// Exponential with explicit `NaN`, overflow (`+inf`), underflow (`+0`), and subnormal results.
#[inline]
pub(crate) fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > EXP_OVERFLOW {
        return f64::INFINITY;
    }
    if x < EXP_UNDERFLOW {
        return 0.0;
    }
    let k = if x >= 0.0 {
        (x * core::f64::consts::LOG2_E + 0.5) as i64
    } else {
        (x * core::f64::consts::LOG2_E - 0.5) as i64
    };
    let kf = k as f64;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    // |r| <= ln(2)/2: the degree-17 Taylor truncation term is < 1e-22 relative.
    let mut p = 1.0_f64;
    let mut i = 17.0;
    while i >= 1.0 {
        p = 1.0 + p * r / i;
        i -= 1.0;
    }
    if k > 1023 {
        p * 2.0 * pow2(k - 1)
    } else if k < -1022 {
        p * pow2(k + 54) * TWO_M54
    } else {
        p * pow2(k)
    }
}

/// `base^exp` for `base > 0` via `exp(exp * ln(base))`.
#[inline]
pub(crate) fn pow_f64_pos(base: f64, exp: f64) -> f64 {
    exp_f64(exp * ln_f64(base))
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    fn ulps(a: f64, b: f64) -> u64 {
        let key = |v: f64| {
            let i = v.to_bits() as i64;
            if i < 0 { i64::MIN - i } else { i }
        };
        key(a).abs_diff(key(b))
    }

    /// Log-spaced positive arguments covering subnormal, near-1, and extreme magnitudes.
    fn sweep() -> impl Iterator<Item = f64> {
        let near_one = (1..2000).map(|i| 1.0 + (i as f64 - 1000.0) * 1e-6);
        let wide =
            (-1074..1024).flat_map(|e| [1.0, 1.25, 1.4, 1.5, 1.999].map(move |m| m * 2f64.powi(e)));
        near_one.chain(wide).filter(|v| v.is_finite() && *v > 0.0)
    }

    #[test]
    fn ln_log10_sqrt_within_2_ulp_of_std() {
        let (mut ln_max, mut lg_max, mut sq_max) = (0, 0, 0);
        for x in sweep() {
            ln_max = ln_max.max(ulps(ln_f64(x), x.ln()));
            lg_max = lg_max.max(ulps(log10_f64(x), x.log10()));
            sq_max = sq_max.max(ulps(sqrt_f64(x), x.sqrt()));
        }
        std::println!("math_f64 max ULP vs std: ln={ln_max} log10={lg_max} sqrt={sq_max}");
        assert!(
            ln_max <= 2 && lg_max <= 2 && sq_max <= 1,
            "{ln_max} {lg_max} {sq_max}"
        );
    }

    #[test]
    fn exp_within_2_ulp_of_std_including_subnormal_results() {
        let mut worst = 0;
        let mut x = -745.0;
        while x <= 709.7 {
            worst = worst.max(ulps(exp_f64(x), x.exp()));
            x += 0.013_7;
        }
        for x in [-745.1, -744.44, -708.5, -0.5, 0.0, 1e-300, 709.78] {
            worst = worst.max(ulps(exp_f64(x), x.exp()));
        }
        std::println!("math_f64 max ULP vs std: exp={worst}");
        assert!(worst <= 2, "exp max ulp {worst}");
    }

    #[test]
    fn special_values() {
        assert!(ln_f64(f64::NAN).is_nan() && ln_f64(-1.0).is_nan());
        assert_eq!(ln_f64(0.0), f64::NEG_INFINITY);
        assert_eq!(ln_f64(f64::INFINITY), f64::INFINITY);
        assert!(exp_f64(f64::NAN).is_nan());
        assert_eq!(exp_f64(710.0), f64::INFINITY);
        assert_eq!(exp_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp_f64(-746.0), 0.0);
        assert_eq!(exp_f64(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp_f64(-745.1), 5e-324);
        assert_eq!(sqrt_f64(-1.0), 0.0);
        assert_eq!(sqrt_f64(f64::INFINITY), f64::INFINITY);
        assert!((pow_f64_pos(8.0, 1.0 / 3.0) - 2.0).abs() <= 4.0 * f64::EPSILON);
    }
}
