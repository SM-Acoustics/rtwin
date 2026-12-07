<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Scientific & Normative References — `rtwin`

Every window formula, coefficient table, order estimator, and spectral metric in `rtwin` must match its primary peer-reviewed source and be validated against an independent `f64` / `mpmath` / `scipy.signal.windows` oracle.

## 1. Cosine-Sum, Sidelobe-Optimal & Flat-Top Windows (`cosine_sum.rs`, `metrics.rs`)

1. **Harris, F. J. (1978).** *On the Use of Windows for Harmonic Analysis with the Discrete Fourier Transform*. Proceedings of the IEEE, 66(1), 51–83. DOI: `10.1109/PROC.1978.10837`. (Foundational taxonomy: Rectangular, Hann, Hamming, Blackman, 3/4-term Blackman–Harris, coherent gain, ENBW, processing gain, scalloping loss, and periodic vs. symmetric DFT definitions.)
2. **Nuttall, A. H. (1981).** *Some Windows with Very Good Sidelobe Behavior*. IEEE Transactions on Acoustics, Speech, and Signal Processing, 29(1), 84–91. DOI: `10.1109/TASSP.1981.1163506`. (Exact high-precision cosine-sum coefficients: 4-term continuous first derivative `-93.3 dB` and minimum 4-term `-98.17 dB`.)
3. **Heinzel, G., Rüdiger, A., & Schilling, R. (2002).** *Spectrum and spectral density estimation by the Discrete Fourier transform (DFT), including a comprehensive list of window functions and some new flat-top windows*. Max-Planck-Institut für Gravitationsphysik (Albert-Einstein-Institut), Hannover. (Exact definitions for `HFT90D`, `HFT95`, `HFT116D`, `HFT144D`, `HFT248D`, ENBW, NENBW, and amplitude calibration accuracy.)

## 2. Parametric, Equiripple & Band-Concentration Windows (`kaiser.rs`, `chebyshev.rs`, `parametric.rs`)

4. **Kaiser, J. F. (1974).** *Nonrecursive Digital Filter Design Using the $I_0$-Sinh Window Function*. Proc. IEEE International Symposium on Circuits and Systems (ISCAS), pp. 20–23. (Kaiser–Bessel window, $\beta(A)$ empirical piece-wise formula, and FIR order estimate $N \approx (A - 7.95) / (14.36\,\Delta f_{\text{norm}})$.)
5. **Kaiser, J. F., & Schafer, R. W. (1980).** *On the Use of the $I_0$-Sinh Window for Spectrum Analysis*. IEEE Transactions on Acoustics, Speech, and Signal Processing, 28(1), 105–107. DOI: `10.1109/TASSP.1980.1163349`.
6. **Dolph, C. L. (1946).** *A Current Distribution for Broadside Arrays Which Optimizes the Relationship Between Beam Width and Side-Lobe Level*. Proceedings of the IRE, 34(6), 335–348. DOI: `10.1109/JRPROC.1946.225956`. (Dolph–Chebyshev equiripple window via Chebyshev polynomials $T_{N-1}$.)
7. **Lynch, P. (1997).** *The Dolph–Chebyshev Window: A Simple Optimal Filter*. Monthly Weather Review, 125(4), 655–660. (Numerically stable closed-form real synthesis for moderate $N$.)
8. **Slepian, D. (1978).** *Prolate Spheroidal Wave Functions, Fourier Analysis, and Uncertainty — V: The Discrete Case*. Bell System Technical Journal, 57(5), 1371–1430. DOI: `10.1002/j.1538-7305.1978.tb02104.x`. (Discrete Prolate Spheroidal Sequences / DPSS for future multitaper expansion.)

## 3. STFT Overlap-Add Reconstruction & Audio Metrology (`metrics.rs`, `apply/`)

9. **Smith, J. O. (2011).** *Spectral Audio Signal Processing*. W3K Publishing. (COLA / NOLA conditions for STFT analysis–synthesis frames.)
10. **AES17-2020** — *AES standard method for digital audio engineering — Measurement of digital audio equipment*. (4-term Blackman–Harris and coherent FFT metrology for THD+N and dynamic range.)
11. **Oppenheim, A. V., & Schafer, R. W. (2010).** *Discrete-Time Signal Processing* (3rd ed.), Chapter 7. (Symmetric Type-I/II linear-phase FIR window design vs. periodic DFT windows.)
