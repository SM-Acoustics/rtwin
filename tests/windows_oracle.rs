// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Independent 50-digit `mpmath` oracle (`scripts/windows_oracle.py`, data in
//! `tests/data/windows_oracle.txt`): all families, `Symmetric` and `Periodic`, plus seeded
//! properties. With `SM_ORACLE_RESIDUALS_OUT` set, the oracle test writes the SM-ENG-006 v3
//! residual JSON after all of its assertions passed.

#![cfg(feature = "f64")]

extern crate std;

mod support;

use support::{Family, SplitMix64, write_report};

#[cfg(feature = "f32")]
use rtwin::generate_f32_with_scratch;
use rtwin::{
    FlatTopVariant, WindowKind, WindowSymmetry, generate_f64_with_scratch, window_metrics,
    window_scratch_len,
};

const DATA: &str = include_str!("data/windows_oracle.txt");

fn kind_from_key(key: &str) -> WindowKind {
    match key {
        "WindowKind::Rectangular" => WindowKind::Rectangular,
        "WindowKind::Hann" => WindowKind::Hann,
        "WindowKind::Hamming" => WindowKind::Hamming,
        "WindowKind::Blackman" => WindowKind::Blackman,
        "WindowKind::BlackmanExact" => WindowKind::BlackmanExact,
        "WindowKind::BlackmanHarris3" => WindowKind::BlackmanHarris3,
        "WindowKind::BlackmanHarris4" => WindowKind::BlackmanHarris4,
        "WindowKind::NuttallC1" => WindowKind::NuttallC1,
        "WindowKind::NuttallMin4" => WindowKind::NuttallMin4,
        "WindowKind::FlatTop(FlatTopVariant::Hft90d)" => {
            WindowKind::FlatTop(FlatTopVariant::Hft90d)
        }
        "WindowKind::FlatTop(FlatTopVariant::Hft95)" => WindowKind::FlatTop(FlatTopVariant::Hft95),
        "WindowKind::FlatTop(FlatTopVariant::Hft116d)" => {
            WindowKind::FlatTop(FlatTopVariant::Hft116d)
        }
        "WindowKind::FlatTop(FlatTopVariant::Hft144d)" => {
            WindowKind::FlatTop(FlatTopVariant::Hft144d)
        }
        "WindowKind::FlatTop(FlatTopVariant::Hft248d)" => {
            WindowKind::FlatTop(FlatTopVariant::Hft248d)
        }
        "WindowKind::Kaiser { beta: 8.6 }" => WindowKind::Kaiser { beta: 8.6 },
        "WindowKind::Kaiser { beta: 25.0 }" => WindowKind::Kaiser { beta: 25.0 },
        "WindowKind::Kaiser { beta: 60.0 }" => WindowKind::Kaiser { beta: 60.0 },
        "WindowKind::Tukey { alpha: 0.25 }" => WindowKind::Tukey { alpha: 0.25 },
        "WindowKind::Gaussian { sigma: 7.0 }" => WindowKind::Gaussian { sigma: 7.0 },
        "WindowKind::Bartlett" => WindowKind::Bartlett,
        "WindowKind::Triangular" => WindowKind::Triangular,
        "WindowKind::Bohman" => WindowKind::Bohman,
        "WindowKind::Lanczos" => WindowKind::Lanczos,
        "WindowKind::DolphChebyshev { attenuation_db: 80.0 }" => WindowKind::DolphChebyshev {
            attenuation_db: 80.0,
        },
        "WindowKind::DolphChebyshev { attenuation_db: 140.0 }" => WindowKind::DolphChebyshev {
            attenuation_db: 140.0,
        },
        other => panic!("unknown oracle kind {other}"),
    }
}

#[cfg(feature = "f32")]
fn ulp_diff_f32(a: f32, b: f32) -> u32 {
    if a == b {
        return 0;
    }
    let map = |x: f32| {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            i32::MIN.wrapping_sub(bits)
        } else {
            bits
        }
    };
    map(a).abs_diff(map(b))
}

#[test]
fn all_windows_match_mpmath_50_digit_oracle() {
    let (mut max_f64, mut max_cg, mut max_enbw) = (0.0f64, 0.0f64, 0.0f64);
    let (mut max_kaiser, mut max_cheb, mut max_pg_db, mut max_sl_db) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    #[cfg(feature = "f32")]
    let mut max_ulp = 0u32;
    let mut vectors = 0usize;
    for line in DATA.lines() {
        let mut it = line.split('|');
        let kind = kind_from_key(it.next().unwrap());
        let n: usize = it.next().unwrap().parse().unwrap();
        let sym = match it.next().unwrap() {
            "S" => WindowSymmetry::Symmetric,
            _ => WindowSymmetry::Periodic,
        };
        let ref_cg: f64 = it.next().unwrap().parse().unwrap();
        let ref_enbw: f64 = it.next().unwrap().parse().unwrap();
        let ref_pg_db: f64 = it.next().unwrap().parse().unwrap();
        let ref_sl_db: f64 = it.next().unwrap().parse().unwrap();
        let ref_w: Vec<f64> = it
            .next()
            .unwrap()
            .split(',')
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(ref_w.len(), n);

        let mut scratch = vec![0.0_f64; window_scratch_len(kind, n, sym)];
        let mut out = vec![0.0_f64; n];
        generate_f64_with_scratch(kind, sym, &mut out, &mut scratch).unwrap();
        for (idx, (&got, &want)) in out.iter().zip(&ref_w).enumerate() {
            let diff = (got - want).abs();
            max_f64 = max_f64.max(diff);
            match kind {
                WindowKind::Kaiser { .. } => max_kaiser = max_kaiser.max(diff),
                WindowKind::DolphChebyshev { .. } => max_cheb = max_cheb.max(diff),
                _ => {}
            }
            let tol_f64 = if cfg!(feature = "double64") {
                1e-14
            } else {
                1e-13
            };
            assert!(
                diff < tol_f64,
                "{kind:?} n={n} {sym:?} idx={idx}: got={got} want={want} diff={diff:e}"
            );
        }
        if sym == WindowSymmetry::Symmetric {
            for idx in 0..(n / 2) {
                assert_eq!(
                    out[idx].to_bits(),
                    out[n - 1 - idx].to_bits(),
                    "{kind:?} n={n} idx={idx}"
                );
            }
        }
        let m = window_metrics(&out).unwrap();
        max_cg = max_cg.max((m.coherent_gain - ref_cg).abs());
        max_enbw = max_enbw.max((m.enbw_bins - ref_enbw).abs());
        assert!(
            (m.coherent_gain - ref_cg).abs() < 1e-12,
            "{kind:?} n={n} {sym:?} cg"
        );
        assert!(
            (m.enbw_bins - ref_enbw).abs() < 1e-12,
            "{kind:?} n={n} {sym:?} enbw"
        );
        // processing gain and scalloping loss exercise the crate's own log10/sqrt.
        let (pg_err, sl_err) = (
            (m.processing_gain_db - ref_pg_db).abs(),
            (m.scalloping_loss_db - ref_sl_db).abs(),
        );
        max_pg_db = max_pg_db.max(pg_err);
        max_sl_db = max_sl_db.max(sl_err);
        assert!(
            pg_err < 1e-11,
            "{kind:?} n={n} {sym:?} PG err={pg_err:e} dB"
        );
        assert!(
            sl_err < 1e-11,
            "{kind:?} n={n} {sym:?} SL err={sl_err:e} dB"
        );

        #[cfg(feature = "f32")]
        {
            let mut out32 = vec![0.0_f32; n];
            generate_f32_with_scratch(kind, sym, &mut out32, &mut scratch).unwrap();
            for (idx, (&got, &want)) in out32.iter().zip(&ref_w).enumerate() {
                let ulp = ulp_diff_f32(got, want as f32);
                max_ulp = max_ulp.max(ulp);
                assert!(
                    ulp <= 1,
                    "{kind:?} f32 n={n} {sym:?} idx={idx}: got={got} want={} ulp={ulp}",
                    want as f32
                );
            }
        }
        vectors += 1;
    }
    assert_eq!(vectors, 150);
    let tol_f64 = if cfg!(feature = "double64") {
        1e-14
    } else {
        1e-13
    };
    #[cfg(feature = "f32")]
    let ulp_f32 = Some(f64::from(max_ulp));
    #[cfg(not(feature = "f32"))]
    let ulp_f32 = None;
    let fam = |name, tolerance, max| Family {
        name,
        tolerance,
        max,
    };
    write_report(
        "rtwin",
        "mpmath 50 dps (scripts/windows_oracle.py, tests/data/windows_oracle.txt)",
        &[
            fam("max_f64", tol_f64, Some(max_f64)),
            fam("max_kaiser", tol_f64, Some(max_kaiser)),
            fam("max_cheb", tol_f64, Some(max_cheb)),
            fam("max_cg", 1e-12, Some(max_cg)),
            fam("max_enbw", 1e-12, Some(max_enbw)),
            fam("max_pg_db", 1e-11, Some(max_pg_db)),
            fam("max_sl_db", 1e-11, Some(max_sl_db)),
            // asserted as `ulp <= 1`, not `< 1`
            fam("max_ulp_f32", 1.0, ulp_f32),
        ],
        &[
            ("vectors", vectors.to_string()),
            ("double64", cfg!(feature = "double64").to_string()),
            (
                "units",
                "{\"max_f64\": \"1\", \"max_kaiser\": \"1\", \"max_cheb\": \"1\", \"max_cg\": \"1\", \
                 \"max_enbw\": \"bins\", \"max_pg_db\": \"dB\", \"max_sl_db\": \"dB\", \"max_ulp_f32\": \"ULP\"}"
                    .to_string(),
            ),
        ],
    );
    std::println!(
        "double64={} max|f64 err|={max_f64:e} (Kaiser {max_kaiser:e}, Dolph-Chebyshev {max_cheb:e}) \
         max|CG err|={max_cg:e} max|ENBW err|={max_enbw:e} max|PG err|={max_pg_db:e} dB \
         max|SL err|={max_sl_db:e} dB",
        cfg!(feature = "double64")
    );
    #[cfg(feature = "f32")]
    std::println!("max f32 ULP={max_ulp}");
}

/// Fixed seed: the properties below are randomized (CapCode, arXiv:2606.07379) but reproducible.
const PROPS_SEED: u64 = 0x5EED_0006_0000_0717;

/// A random window family with valid random parameters for a window of length `n`.
fn random_kind(rng: &mut SplitMix64, n: usize) -> WindowKind {
    let flat = [
        FlatTopVariant::Hft90d,
        FlatTopVariant::Hft95,
        FlatTopVariant::Hft116d,
        FlatTopVariant::Hft144d,
        FlatTopVariant::Hft248d,
    ];
    match rng.range(0, 17) {
        0 => WindowKind::Rectangular,
        1 => WindowKind::Hann,
        2 => WindowKind::Hamming,
        3 => WindowKind::Blackman,
        4 => WindowKind::BlackmanExact,
        5 => WindowKind::BlackmanHarris3,
        6 => WindowKind::BlackmanHarris4,
        7 => WindowKind::NuttallC1,
        8 => WindowKind::NuttallMin4,
        9 => WindowKind::FlatTop(flat[rng.range(0, 4) as usize]),
        10 => WindowKind::Kaiser {
            beta: 40.0 * rng.unit(),
        },
        11 => WindowKind::Tukey { alpha: rng.unit() },
        // sigma in samples, >= N/8 so no tail sample underflows
        12 => WindowKind::Gaussian {
            sigma: (n as f64) * (0.125 + 0.375 * rng.unit()),
        },
        13 => WindowKind::Bartlett,
        14 => WindowKind::Triangular,
        15 => WindowKind::Bohman,
        16 => WindowKind::Lanczos,
        _ => WindowKind::DolphChebyshev {
            attenuation_db: 40.0 + 140.0 * rng.unit(),
        },
    }
}

fn random_f64_window(
    rng: &mut SplitMix64,
    n: usize,
    sym: WindowSymmetry,
) -> (WindowKind, Vec<f64>) {
    let kind = random_kind(rng, n);
    let mut scratch = vec![0.0_f64; window_scratch_len(kind, n, sym)];
    let mut w = vec![0.0_f64; n];
    generate_f64_with_scratch(kind, sym, &mut w, &mut scratch).unwrap();
    (kind, w)
}

fn assert_mirrored<T: PartialEq + core::fmt::Debug>(w: &[T], label: &str) {
    let n = w.len();
    for i in 0..n / 2 {
        assert_eq!(
            w[i],
            w[n - 1 - i],
            "{label}: w[{i}] != w[{}] (N={n})",
            n - 1 - i
        );
    }
}

#[test]
fn randomized_symmetric_windows_are_bitwise_symmetric() {
    let mut rng = SplitMix64(PROPS_SEED);
    let sym = WindowSymmetry::Symmetric;
    let (mut even, mut odd) = (0, 0);
    for case in 0..256 {
        let n = rng.range(2, 300) as usize;
        if n.is_multiple_of(2) {
            even += 1
        } else {
            odd += 1
        }
        let (kind, w) = random_f64_window(&mut rng, n, sym);
        let bits: Vec<u64> = w.iter().map(|v| v.to_bits()).collect();
        assert_mirrored(&bits, &format!("case {case} {kind:?} f64"));
        #[cfg(feature = "f32")]
        {
            let mut w32 = vec![0.0_f32; n];
            rtwin::generate_f32_with_scratch(
                kind,
                sym,
                &mut w32,
                &mut vec![0.0; window_scratch_len(kind, n, sym)],
            )
            .unwrap();
            let bits: Vec<u32> = w32.iter().map(|v| v.to_bits()).collect();
            assert_mirrored(&bits, &format!("case {case} {kind:?} f32"));
        }
        #[cfg(feature = "double64")]
        {
            use rtwin::Double64;
            let mut wdd = vec![Double64::ZERO; n];
            let mut sdd = vec![Double64::ZERO; window_scratch_len(kind, n, sym)];
            rtwin::generate_double64_with_scratch(kind, sym, &mut wdd, &mut sdd).unwrap();
            let bits: Vec<(u64, u64)> = wdd
                .iter()
                .map(|v| (v.hi.to_bits(), v.lo.to_bits()))
                .collect();
            assert_mirrored(&bits, &format!("case {case} {kind:?} Double64"));
        }
        #[cfg(feature = "q31")]
        {
            let mut w31 = vec![0_i32; n];
            rtwin::generate_q31_with_scratch(
                kind,
                sym,
                &mut w31,
                &mut vec![0.0; window_scratch_len(kind, n, sym)],
            )
            .unwrap();
            assert_mirrored(&w31, &format!("case {case} {kind:?} Q1.31"));
        }
        #[cfg(feature = "q15")]
        {
            let mut w15 = vec![0_i16; n];
            rtwin::generate_q15_with_scratch(
                kind,
                sym,
                &mut w15,
                &mut vec![0.0; window_scratch_len(kind, n, sym)],
            )
            .unwrap();
            assert_mirrored(&w15, &format!("case {case} {kind:?} Q1.15"));
        }
    }
    assert!(
        even > 0 && odd > 0,
        "both parities must be drawn: even={even} odd={odd}"
    );
}

#[test]
fn randomized_enbw_is_invariant_under_positive_scaling() {
    let mut rng = SplitMix64(PROPS_SEED ^ 1);
    let mut worst = 0.0f64;
    for case in 0..256 {
        let n = rng.range(4, 1024) as usize;
        let sym = if rng.next_u64() & 1 == 0 {
            WindowSymmetry::Symmetric
        } else {
            WindowSymmetry::Periodic
        };
        let (kind, w) = random_f64_window(&mut rng, n, sym);
        let m = window_metrics(&w).unwrap();

        // A power-of-two gain is exact: every metric is bit-identical, CG scales by exactly c.
        let c = f64::powi(2.0, rng.range(-30, 30) as i32);
        let cw: Vec<f64> = w.iter().map(|v| v * c).collect();
        let mc = window_metrics(&cw).unwrap();
        let label = format!("case {case} {kind:?} N={n} {sym:?} c={c:e}");
        assert_eq!(mc.enbw_bins.to_bits(), m.enbw_bins.to_bits(), "{label}");
        assert_eq!(
            mc.processing_gain_db.to_bits(),
            m.processing_gain_db.to_bits(),
            "{label}"
        );
        assert_eq!(
            mc.scalloping_loss_db.to_bits(),
            m.scalloping_loss_db.to_bits(),
            "{label}"
        );
        assert_eq!(
            mc.coherent_gain.to_bits(),
            (m.coherent_gain * c).to_bits(),
            "{label}"
        );

        // Any other positive gain rounds each sample once (<= u), which moves S1 by <= u * kappa
        // (kappa = sum|w| / |sum w|) and S2 by <= 2u; with the sums' and the final ratio's own
        // roundings, ENBW must stay within (16 + 4 kappa) u.
        let c = f64::powf(10.0, 6.0 * rng.unit() - 3.0);
        let cw: Vec<f64> = w.iter().map(|v| v * c).collect();
        let mc = window_metrics(&cw).unwrap();
        let kappa = w.iter().map(|v| v.abs()).sum::<f64>() / m.sum.abs();
        let bound = (16.0 + 4.0 * kappa) * f64::EPSILON;
        let rel = (mc.enbw_bins - m.enbw_bins).abs() / m.enbw_bins;
        assert!(
            rel <= bound,
            "{kind:?} N={n} {sym:?} c={c:e}: rel={rel:e} > {bound:e}"
        );
        worst = worst.max(rel / bound);
    }
    std::println!("ENBW under arbitrary positive gain: worst {worst:.3} of the bound");
}

#[test]
fn cola_nola_negative_and_adversarial_cases() {
    use rtwin::{WinError, check_cola, generate_f64};
    let mut rng = SplitMix64(PROPS_SEED ^ 2);
    for _ in 0..64 {
        let n = 4 * rng.range(4, 512) as usize;
        let window = |kind, sym| {
            let mut w = vec![0.0_f64; n];
            generate_f64(kind, sym, &mut w).unwrap();
            w
        };
        let hann_p = window(WindowKind::Hann, WindowSymmetry::Periodic);
        let hann_s = window(WindowKind::Hann, WindowSymmetry::Symmetric);
        // Positive control: periodic Hann is COLA and NOLA at hops N/2 and N/4.
        for hop in [n / 2, n / 4] {
            let r = check_cola(&hann_p, hop, 1e-12).unwrap();
            assert!(
                r.satisfies_cola && r.satisfies_nola,
                "Hann N={n} hop={hop}: {r:?}"
            );
        }
        // One sample perturbed by 1e-6 breaks COLA at 1e-9 but not NOLA.
        let mut bad = hann_p.clone();
        bad[rng.range(0, n as i64 - 1) as usize] += 1e-6;
        let r = check_cola(&bad, n / 2, 1e-9).unwrap();
        assert!(
            !r.satisfies_cola && r.satisfies_nola,
            "perturbed Hann N={n}: {r:?}"
        );
        // Symmetric Hann has period N - 1, so hop N/2 is not COLA.
        let r = check_cola(&hann_s, n / 2, 1e-12).unwrap();
        assert!(!r.satisfies_cola, "symmetric Hann N={n}: {r:?}");
        // Truncated Blackman's cos(4 pi n / N) term survives a hop of N/2.
        let r = check_cola(
            &window(WindowKind::Blackman, WindowSymmetry::Periodic),
            n / 2,
            1e-12,
        );
        assert!(!r.unwrap().satisfies_cola, "Blackman N={n} hop N/2");
        // NOLA fails where a hop phase only sees zero endpoints.
        let r = check_cola(&hann_p, n, 1e-12).unwrap();
        assert!(
            !r.satisfies_nola && !r.satisfies_cola,
            "periodic Hann hop N: {r:?}"
        );
        let r = check_cola(&hann_s, n - 1, 1e-12).unwrap();
        assert!(!r.satisfies_nola, "symmetric Hann hop N-1: {r:?}");
    }
    // Invalid inputs are rejected, never reported as COLA.
    let w = [0.5_f64; 8];
    assert_eq!(check_cola(&[], 1, 1e-12), Err(WinError::EmptyBuffer));
    assert_eq!(check_cola(&w, 0, 1e-12), Err(WinError::InvalidParameter));
    assert_eq!(check_cola(&w, 9, 1e-12), Err(WinError::InvalidParameter));
    for tol in [f64::NAN, f64::INFINITY, -1e-12] {
        assert_eq!(check_cola(&w, 2, tol), Err(WinError::InvalidParameter));
    }
    let mut nan_w = w;
    nan_w[3] = f64::NAN;
    assert_eq!(check_cola(&nan_w, 2, 1e-12), Err(WinError::NonFiniteInput));
    // An all-zero window has no overlap-add mean: neither COLA nor NOLA.
    let r = check_cola(&[0.0; 8], 2, 1e-12).unwrap();
    assert!(
        !r.satisfies_cola && !r.satisfies_nola,
        "all-zero window: {r:?}"
    );
}
