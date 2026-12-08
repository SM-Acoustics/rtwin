// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Independent 50-digit `mpmath` oracle (`scripts/windows_oracle.py`, data in
//! `tests/data/windows_oracle.txt`): all families, `Symmetric` and `Periodic`.

#![cfg(all(feature = "f32", feature = "f64"))]

extern crate std;

use rtwin::{
    FlatTopVariant, WindowKind, WindowSymmetry, generate_f32_with_scratch,
    generate_f64_with_scratch, window_metrics, window_scratch_len,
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
            let tol_f64 = if cfg!(feature = "double64") {
                1e-14
            } else if matches!(kind, WindowKind::DolphChebyshev { .. }) {
                1e-8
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

        let mut out32 = vec![0.0_f32; n];
        generate_f32_with_scratch(kind, sym, &mut out32, &mut scratch).unwrap();
        for (idx, (&got, &want)) in out32.iter().zip(&ref_w).enumerate() {
            let ulp = ulp_diff_f32(got, want as f32);
            max_ulp = max_ulp.max(ulp);
            let ulp_ok = if cfg!(feature = "double64") {
                ulp <= 1
            } else if matches!(kind, WindowKind::DolphChebyshev { .. }) {
                (got - want as f32).abs() < 1e-6
            } else {
                ulp <= 1
            };
            assert!(
                ulp_ok,
                "{kind:?} f32 n={n} {sym:?} idx={idx}: got={got} want={} ulp={ulp}",
                want as f32
            );
        }
        vectors += 1;
    }
    assert_eq!(vectors, 150);
    std::println!(
        "max|f64 err|={max_f64:e} max|CG err|={max_cg:e} max|ENBW err|={max_enbw:e} max f32 ULP={max_ulp}"
    );
}
