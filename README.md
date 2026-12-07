<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# `rtwin`

Layer-1 window functions, metrological spectral metrics, and real-time window application crate for the **SM Acoustics** modular DSP ecosystem. Built exclusively on top of [`rtcore-dsp`](https://github.com/SM-Acoustics/rtcore-dsp) with zero dependency on `rtfft-rs`.

## Core Guarantees

- `#![no_std]` and `#![forbid(unsafe_code)]`; strictly `no_alloc` (all generators and appliers operate on caller-supplied slices and scratch buffers).
- **Explicit symmetry separation:** `WindowSymmetry::Symmetric` (`n / (N - 1)`) for FIR filter design vs. `WindowSymmetry::Periodic` (`n / N`) for DFT/STFT spectral analysis.
- **Full numeric domain coverage:** generates and applies windows in `f32`, `f64`, `Double64`, `Q1.31`, and `Q1.15`.
- **Metrological metrics:** coherent gain, Equivalent Noise Bandwidth (ENBW), processing gain, scalloping loss, and Constant Overlap-Add (COLA/NOLA) verification.
- **Anti-monolith modular layout:** every source file under `src/` stays below 500 lines (`scripts/agentic_guard.py`).

## Documentation

- Scientific and normative references: [`docs/REFERENCES.md`](./docs/REFERENCES.md)
- Contributing & governance: [`CONTRIBUTING.md`](./CONTRIBUTING.md) · [`CLA.md`](./CLA.md) · [`CODE_OF_CONDUCT.md`](./CODE_OF_CONDUCT.md) · [`SECURITY.md`](./SECURITY.md)

## License

Licensed under the Mozilla Public License, version 2.0 ([`MPL-2.0`](./LICENSE)), a file-level copyleft: you may use `rtwin` in any product, open or closed; if you distribute it you tell recipients where to get the source of its files, and if you modify one of its files you publish that modified file under the MPL. Files of your own that only use the crate stay yours.

**Trademark Notice:** This license applies exclusively to the source code and does not grant any rights to use the name, acronym, logo, or visual identity of **SM Acoustics**. Derivative projects (*forks*) must use their own names and visual identities, and may not imply an official connection or endorsement without prior written authorization.

Copyright© 2026 Salatiel Mangabeira Barbosa (SM Acoustics). External contributions are governed by [`CLA.md`](./CLA.md). Every file carries an SPDX header and the repository follows the [REUSE](https://reuse.software) specification.
