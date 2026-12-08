// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Standalone zero-allocation real-time harness (`harness = false`) with positive control.

#![cfg(all(
    feature = "f32",
    feature = "f64",
    feature = "double64",
    feature = "q31",
    feature = "q15",
    feature = "simd"
))]

use core::alloc::{GlobalAlloc, Layout};
use core::hint::black_box;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn main() {
    // 1. Positive control
    ALLOCS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let probe = black_box(Box::new(7u64));
    drop(probe);
    TRACKING.store(false, Ordering::SeqCst);
    assert!(
        ALLOCS.load(Ordering::SeqCst) >= 2,
        "positive control failed: GlobalAlloc hook did not observe Box alloc/dealloc"
    );

    // 2. Zero-allocation proof across window synthesis, metrics, COLA, and SIMD/fixed apply.
    let backend = rtcore_dsp::Backend::auto();
    let mut w64 = [0.0f64; 64];
    let mut w32 = [0.0f32; 64];
    let mut wq31 = [0i32; 64];
    let mut wq15 = [0i16; 64];
    let mut sig32 = [0.5f32; 64];
    let mut sig31 = [1 << 28; 64];
    let mut sig15 = [1 << 12; 64];
    let mut scratch = [0.0f64; 128];

    ALLOCS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    rtwin::generate_f64(
        rtwin::WindowKind::Hann,
        rtwin::WindowSymmetry::Periodic,
        &mut w64,
    )
    .unwrap();
    let _ = black_box(rtwin::window_metrics(&w64).unwrap());
    let _ = black_box(rtwin::check_cola(&w64, 32, 1e-12).unwrap());

    rtwin::generate_f64_with_scratch(
        rtwin::WindowKind::DolphChebyshev {
            attenuation_db: 100.0,
        },
        rtwin::WindowSymmetry::Symmetric,
        &mut w64,
        &mut scratch,
    )
    .unwrap();
    rtwin::quantize::quantize_f64_to_f32(&w64, &mut w32).unwrap();
    rtwin::quantize::quantize_f64_to_q31(&w64, &mut wq31).unwrap();
    rtwin::quantize::quantize_f64_to_q15(&w64, &mut wq15).unwrap();

    rtwin::apply::float_simd::apply_window_f32_in_place_with(backend, &mut sig32, &w32).unwrap();
    rtwin::apply::fixed::apply_window_q31_in_place(&mut sig31, &wq31).unwrap();
    rtwin::apply::fixed::apply_window_q15_in_place(&mut sig15, &wq15).unwrap();
    black_box((&sig32, &sig31, &sig15));

    TRACKING.store(false, Ordering::SeqCst);
    let count = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "rtwin performed {count} heap operations in RT path"
    );
    println!("rtwin no_alloc_rt: PASS (0 allocations; positive control verified)");
}
