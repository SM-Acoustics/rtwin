// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

#[cfg(feature = "f64")]
#[test]
fn cola_nola_for_hann_hamming_blackman() {
    use rtwin::{WindowKind, WindowSymmetry, check_cola, generate_f64};

    for n in [64usize, 256, 1024] {
        for (kind, hops) in [
            (WindowKind::Hann, &[n / 2, n / 4][..]),
            (WindowKind::Hamming, &[n / 2, n / 4][..]),
            (WindowKind::Blackman, &[n / 4][..]),
            (WindowKind::BlackmanExact, &[n / 4][..]),
        ] {
            let mut w = vec![0.0; n];
            generate_f64(kind, WindowSymmetry::Periodic, &mut w).unwrap();
            for &hop in hops {
                let report = check_cola(&w, hop, 1e-12).unwrap();
                assert!(
                    report.satisfies_cola && report.satisfies_nola,
                    "{kind:?} n={n} hop={hop}: {report:?}"
                );
            }
        }
    }
}

#[cfg(all(feature = "f32", feature = "f64", feature = "simd"))]
#[test]
fn simd_window_application_matches_scalar_and_errors() {
    use rtwin::{
        Backend, WinError, WindowKind, WindowSymmetry, apply_window_f32, apply_window_f32_in_place,
        apply_window_f32_in_place_with, apply_window_f32_with, apply_window_f64,
        apply_window_f64_in_place, apply_window_f64_in_place_with, apply_window_f64_with,
        generate_f32, generate_f64,
    };

    let bits32 = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let bits64 = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

    // Every instruction set the host can run, plus the portable fallback, so each vector width
    // (and each scalar tail length) is checked bit for bit against the scalar reference.
    let mut backends = vec![Backend::baseline(), Backend::auto()];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    backends.extend(
        [
            Backend::try_sse2(),
            Backend::try_sse4_2(),
            Backend::try_avx2(),
            Backend::try_avx512(),
        ]
        .into_iter()
        .flatten(),
    );
    for backend in backends {
        for n in [1usize, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 129, 257] {
            let mut w32 = vec![0.0_f32; n];
            generate_f32(
                WindowKind::BlackmanHarris4,
                WindowSymmetry::Symmetric,
                &mut w32,
            )
            .unwrap();
            let inp32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
            let mut out_scalar = vec![0.0_f32; n];
            let mut out_simd = vec![0.0_f32; n];
            apply_window_f32(&inp32, &w32, &mut out_scalar).unwrap();
            apply_window_f32_with(backend, &inp32, &w32, &mut out_simd).unwrap();
            assert_eq!(
                bits32(&out_scalar),
                bits32(&out_simd),
                "{} n={n}",
                backend.name()
            );

            let mut ip_scalar = inp32.clone();
            let mut ip_simd = inp32.clone();
            apply_window_f32_in_place(&mut ip_scalar, &w32).unwrap();
            apply_window_f32_in_place_with(backend, &mut ip_simd, &w32).unwrap();
            assert_eq!(
                bits32(&ip_scalar),
                bits32(&ip_simd),
                "{} n={n}",
                backend.name()
            );

            let mut w64 = vec![0.0_f64; n];
            generate_f64(
                WindowKind::Kaiser { beta: 14.0 },
                WindowSymmetry::Periodic,
                &mut w64,
            )
            .unwrap();
            let inp64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).cos()).collect();
            let mut o64_sc = vec![0.0_f64; n];
            let mut o64_sm = vec![0.0_f64; n];
            apply_window_f64(&inp64, &w64, &mut o64_sc).unwrap();
            apply_window_f64_with(backend, &inp64, &w64, &mut o64_sm).unwrap();
            assert_eq!(bits64(&o64_sc), bits64(&o64_sm), "{} n={n}", backend.name());

            let mut ip64_sc = inp64.clone();
            let mut ip64_sm = inp64.clone();
            apply_window_f64_in_place(&mut ip64_sc, &w64).unwrap();
            apply_window_f64_in_place_with(backend, &mut ip64_sm, &w64).unwrap();
            assert_eq!(
                bits64(&ip64_sc),
                bits64(&ip64_sm),
                "{} n={n}",
                backend.name()
            );
        }
    }

    let backend = Backend::auto();
    assert_eq!(
        apply_window_f32(&[], &[], &mut []),
        Err(WinError::EmptyBuffer)
    );
    assert_eq!(
        apply_window_f32_with(backend, &[1.0], &[1.0, 2.0], &mut [0.0]),
        Err(WinError::LengthMismatch)
    );
}

#[cfg(all(feature = "f64", feature = "double64"))]
#[test]
fn double64_windows_high_dynamic_range_and_large_beta() {
    use rtwin::{
        Double64, FlatTopVariant, WindowKind, WindowSymmetry, generate_double64,
        generate_double64_with_scratch, generate_f64, window_scratch_len,
    };

    // Kaiser beta = 800 (overflows naive I0(beta) in f64!) must remain finite and exact.
    let mut w_k = [0.0_f64; 33];
    generate_f64(
        WindowKind::Kaiser { beta: 800.0 },
        WindowSymmetry::Symmetric,
        &mut w_k,
    )
    .unwrap();
    assert!((w_k[16] - 1.0).abs() < 1e-14);
    assert!(w_k.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

    // Double64 HFT248D and Dolph-Chebyshev 180 dB
    let mut dd_hft = [Double64::ZERO; 65];
    generate_double64(
        WindowKind::FlatTop(FlatTopVariant::Hft248d),
        WindowSymmetry::Symmetric,
        &mut dd_hft,
    )
    .unwrap();
    assert_eq!(dd_hft[0].hi, dd_hft[64].hi);
    assert_eq!(dd_hft[0].lo, dd_hft[64].lo);

    let kind = WindowKind::DolphChebyshev {
        attenuation_db: 180.0,
    };
    let s_len = window_scratch_len(kind, 32, WindowSymmetry::Symmetric);
    let mut dd_cheb = [Double64::ZERO; 32];
    let mut scratch = vec![Double64::ZERO; s_len];
    generate_double64_with_scratch(kind, WindowSymmetry::Symmetric, &mut dd_cheb, &mut scratch)
        .unwrap();
    assert!(dd_cheb.iter().all(|v| v.is_finite() && v.hi > 0.0));
}

#[cfg(all(feature = "f64", feature = "q31", feature = "q15"))]
#[test]
fn fixed_point_generation_and_application() {
    use rtwin::{
        WindowKind, WindowSymmetry, apply_window_q15, apply_window_q15_in_place, apply_window_q31,
        apply_window_q31_in_place, generate_q15, generate_q31,
    };

    let mut w31 = [0i32; 32];
    generate_q31(WindowKind::Hann, WindowSymmetry::Symmetric, &mut w31).unwrap();
    assert_eq!(w31[0], 0);
    assert_eq!(w31[31], 0);

    let sig31 = [i32::MAX / 2; 32];
    let mut out31 = [0i32; 32];
    apply_window_q31(&sig31, &w31, &mut out31).unwrap();
    let mut ip31 = sig31;
    apply_window_q31_in_place(&mut ip31, &w31).unwrap();
    assert_eq!(out31, ip31);

    let mut w15 = [0i16; 32];
    generate_q15(WindowKind::Hamming, WindowSymmetry::Periodic, &mut w15).unwrap();
    let sig15 = [16_384i16; 32];
    let mut out15 = [0i16; 32];
    apply_window_q15(&sig15, &w15, &mut out15).unwrap();
    let mut ip15 = sig15;
    apply_window_q15_in_place(&mut ip15, &w15).unwrap();
    assert_eq!(out15, ip15);
}
