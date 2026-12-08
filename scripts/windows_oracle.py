# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: MPL-2.0

"""50-digit mpmath oracle generator for all rtwin window families, ENBW, and coherent gain."""

from __future__ import annotations

import argparse
import mpmath as mp

mp.mp.dps = 50


def cosine_sum_mp(coeffs: list[mp.mpf], n: int, denom: int) -> list[mp.mpf]:
    if n == 1:
        return [mp.mpf(1)]
    out = []
    for idx in range(n):
        theta = 2 * mp.pi * idx / denom
        acc = mp.mpf(0)
        for k, ak in enumerate(coeffs):
            sign = 1 if (k % 2 == 0) else -1
            acc += sign * ak * mp.cos(k * theta)
        out.append(acc)
    return out


def kaiser_mp(beta: mp.mpf, n: int, denom: int) -> list[mp.mpf]:
    if n == 1:
        return [mp.mpf(1)]
    d_i0 = mp.besseli(0, beta)
    out = []
    for idx in range(n):
        u = mp.mpf(2 * idx) / denom - 1
        rad = max(mp.mpf(0), 1 - u * u)
        out.append(mp.besseli(0, beta * mp.sqrt(rad)) / d_i0)
    return out


def bartlett_mp(n: int, denom: int) -> list[mp.mpf]:
    if n == 1:
        return [mp.mpf(1)]
    half = mp.mpf(denom) / 2
    return [max(mp.mpf(0), 1 - abs(mp.mpf(idx) - half) / half) for idx in range(n)]


def triangular_mp(n: int, sym: bool) -> list[mp.mpf]:
    if n == 1:
        return [mp.mpf(1)]
    m = n if sym else n + 1
    out = []
    for idx in range(n):
        k = idx if idx < (m + 1) // 2 else m - 1 - idx
        if m % 2 == 1:
            out.append(mp.mpf(2 * (k + 1)) / (m + 1))
        else:
            out.append(mp.mpf(2 * k + 1) / m)
    return out


def tukey_mp(alpha: mp.mpf, n: int, denom: int) -> list[mp.mpf]:
    if n == 1 or alpha == 0:
        return [mp.mpf(1)] * n
    edge = mp.mpf("0.5") * alpha * denom
    out = []
    for idx in range(n):
        x = mp.mpf(idx)
        if x < edge:
            out.append(mp.mpf("0.5") * (1 + mp.cos(mp.pi * (x / edge - 1))))
        elif x <= denom - edge:
            out.append(mp.mpf(1))
        else:
            out.append(mp.mpf("0.5") * (1 + mp.cos(mp.pi * ((x - denom) / edge + 1))))
    return out


def gaussian_mp(sigma: mp.mpf, n: int, denom: int) -> list[mp.mpf]:
    if n == 1:
        return [mp.mpf(1)]
    center = mp.mpf(denom) / 2
    return [mp.exp(-mp.mpf("0.5") * ((idx - center) / sigma) ** 2) for idx in range(n)]


def bohman_mp(n: int, sym: bool, denom: int) -> list[mp.mpf]:
    if n == 1:
        return [mp.mpf(1)]
    out = []
    for idx in range(n):
        if idx == 0 or (sym and idx == n - 1):
            out.append(mp.mpf(0))
            continue
        x = abs(mp.mpf(2 * idx) / denom - 1)
        if x >= 1:
            out.append(mp.mpf(0))
        else:
            out.append((1 - x) * mp.cos(mp.pi * x) + mp.sin(mp.pi * x) / mp.pi)
    return out


def lanczos_mp(n: int, sym: bool, denom: int) -> list[mp.mpf]:
    if n == 1:
        return [mp.mpf(1)]
    out = []
    for idx in range(n):
        if idx == 0 or (sym and idx == n - 1):
            out.append(mp.mpf(0))
        elif 2 * idx == denom:
            out.append(mp.mpf(1))
        else:
            x = mp.mpf(2 * idx) / denom - 1
            px = mp.pi * x
            out.append(mp.sin(px) / px)
    return out


def cheb_T_mp(order: int, x: mp.mpf) -> mp.mpf:
    return mp.cos(order * mp.acos(x)) if abs(x) <= 1 else mp.cosh(order * mp.acosh(x))


def chebyshev_mp(at_db: mp.mpf, n: int, sym: bool) -> list[mp.mpf]:
    if n == 1:
        return [mp.mpf(1)]
    m = n if sym else n + 1
    if m == 2:
        return [mp.mpf(1)] * n
    gamma = mp.power(10, at_db / 20)
    order = m - 1
    beta = mp.cosh(mp.acosh(gamma) / order)
    kmax = (m - 1) // 2
    coeffs = [((-1) ** k) * cheb_T_mp(order, beta * mp.cos(mp.pi * k / m)) for k in range(1, kmax + 1)]
    raw = []
    for idx in range(n):
        s = gamma
        for k, pk in enumerate(coeffs, 1):
            s += 2 * pk * mp.cos(mp.pi * k * (2 * idx + 1) / m)
        raw.append(s)
    peak = max(raw)
    return [v / peak for v in raw]


CASES = [
    ("WindowKind::Rectangular", lambda n, sym, d: cosine_sum_mp([mp.mpf(1)], n, d)),
    ("WindowKind::Hann", lambda n, sym, d: cosine_sum_mp([mp.mpf("0.5"), mp.mpf("0.5")], n, d)),
    ("WindowKind::Hamming", lambda n, sym, d: cosine_sum_mp([mp.mpf("0.54"), mp.mpf("0.46")], n, d)),
    ("WindowKind::Blackman", lambda n, sym, d: cosine_sum_mp([mp.mpf("0.42"), mp.mpf("0.5"), mp.mpf("0.08")], n, d)),
    (
        "WindowKind::BlackmanExact",
        lambda n, sym, d: cosine_sum_mp(
            [mp.mpf(7938) / 18608, mp.mpf(9240) / 18608, mp.mpf(1430) / 18608], n, d
        ),
    ),
    (
        "WindowKind::BlackmanHarris3",
        lambda n, sym, d: cosine_sum_mp([mp.mpf("0.42323"), mp.mpf("0.49755"), mp.mpf("0.07922")], n, d),
    ),
    (
        "WindowKind::BlackmanHarris4",
        lambda n, sym, d: cosine_sum_mp(
            [mp.mpf("0.35875"), mp.mpf("0.48829"), mp.mpf("0.14128"), mp.mpf("0.01168")], n, d
        ),
    ),
    (
        "WindowKind::NuttallC1",
        lambda n, sym, d: cosine_sum_mp(
            [mp.mpf("0.355768"), mp.mpf("0.487396"), mp.mpf("0.144232"), mp.mpf("0.012604")], n, d
        ),
    ),
    (
        "WindowKind::NuttallMin4",
        lambda n, sym, d: cosine_sum_mp(
            [mp.mpf("0.3635819"), mp.mpf("0.4891775"), mp.mpf("0.1365995"), mp.mpf("0.0106411")], n, d
        ),
    ),
    (
        "WindowKind::FlatTop(FlatTopVariant::Hft90d)",
        lambda n, sym, d: cosine_sum_mp(
            [mp.mpf("1.0"), mp.mpf("1.942604"), mp.mpf("1.340318"), mp.mpf("0.440811"), mp.mpf("0.043097")],
            n,
            d,
        ),
    ),
    (
        "WindowKind::FlatTop(FlatTopVariant::Hft95)",
        lambda n, sym, d: cosine_sum_mp(
            [mp.mpf("1.0"), mp.mpf("1.9383379"), mp.mpf("1.3045202"), mp.mpf("0.4028270"), mp.mpf("0.0350665")],
            n,
            d,
        ),
    ),
    (
        "WindowKind::FlatTop(FlatTopVariant::Hft116d)",
        lambda n, sym, d: cosine_sum_mp(
            [
                mp.mpf("1.0"),
                mp.mpf("1.9575375"),
                mp.mpf("1.4780705"),
                mp.mpf("0.6367431"),
                mp.mpf("0.1228389"),
                mp.mpf("0.0066288"),
            ],
            n,
            d,
        ),
    ),
    (
        "WindowKind::FlatTop(FlatTopVariant::Hft144d)",
        lambda n, sym, d: cosine_sum_mp(
            [
                mp.mpf("1.0"),
                mp.mpf("1.96760033"),
                mp.mpf("1.57983607"),
                mp.mpf("0.81123644"),
                mp.mpf("0.22583558"),
                mp.mpf("0.02773848"),
                mp.mpf("0.00090360"),
            ],
            n,
            d,
        ),
    ),
    (
        "WindowKind::FlatTop(FlatTopVariant::Hft248d)",
        lambda n, sym, d: cosine_sum_mp(
            [
                mp.mpf("1.0"),
                mp.mpf("1.985844164102"),
                mp.mpf("1.791176438506"),
                mp.mpf("1.282075284005"),
                mp.mpf("0.667777530266"),
                mp.mpf("0.240160796576"),
                mp.mpf("0.056656381764"),
                mp.mpf("0.008134974479"),
                mp.mpf("0.000624544650"),
                mp.mpf("0.000019808998"),
                mp.mpf("0.000000132974"),
            ],
            n,
            d,
        ),
    ),
    ("WindowKind::Kaiser { beta: 8.6 }", lambda n, sym, d: kaiser_mp(mp.mpf("8.6"), n, d)),
    ("WindowKind::Kaiser { beta: 25.0 }", lambda n, sym, d: kaiser_mp(mp.mpf("25.0"), n, d)),
    ("WindowKind::Kaiser { beta: 60.0 }", lambda n, sym, d: kaiser_mp(mp.mpf("60.0"), n, d)),
    ("WindowKind::Tukey { alpha: 0.25 }", lambda n, sym, d: tukey_mp(mp.mpf("0.25"), n, d)),
    ("WindowKind::Gaussian { sigma: 7.0 }", lambda n, sym, d: gaussian_mp(mp.mpf("7.0"), n, d)),
    ("WindowKind::Bartlett", lambda n, sym, d: bartlett_mp(n, d)),
    ("WindowKind::Triangular", lambda n, sym, d: triangular_mp(n, sym)),
    ("WindowKind::Bohman", lambda n, sym, d: bohman_mp(n, sym, d)),
    ("WindowKind::Lanczos", lambda n, sym, d: lanczos_mp(n, sym, d)),
    ("WindowKind::DolphChebyshev { attenuation_db: 80.0 }", lambda n, sym, d: chebyshev_mp(mp.mpf("80.0"), n, sym)),
    ("WindowKind::DolphChebyshev { attenuation_db: 140.0 }", lambda n, sym, d: chebyshev_mp(mp.mpf("140.0"), n, sym)),
]


DATA_PATH = "tests/data/windows_oracle.txt"


def emit_data() -> str:
    """One line per vector: kind|n|sym|coherent_gain|enbw|processing_gain_db|scalloping_loss_db|w0,...

    50-digit mpmath, printed as repr(f64).
    """
    rows = []
    for kind_expr, fn in CASES:
        for n in [16, 17, 64]:
            for sym_name, sym in [("S", True), ("P", False)]:
                denom = (n - 1) if sym else n
                w = fn(n, sym, denom)
                s1 = sum(w)
                s2 = sum(v * v for v in w)
                cg = float(s1 / n)
                enbw_mp = n * s2 / (s1 * s1)
                enbw = float(enbw_mp)
                pg = float(-10 * mp.log10(enbw_mp))
                half_bin = abs(sum(v * mp.expjpi(-mp.mpf(i) / n) for i, v in enumerate(w)))
                sl = float(20 * mp.log10(half_bin / abs(s1)))
                vals = ",".join(repr(float(v)) for v in w)
                rows.append(f"{kind_expr}|{n}|{sym_name}|{cg!r}|{enbw!r}|{pg!r}|{sl!r}|{vals}")
    return "\n".join(rows) + "\n"


def emit_kind_match() -> str:
    arms = [f'        "{k}" => {k},' for k, _ in CASES]
    return "\n".join(arms)


def main() -> int:
    parser = argparse.ArgumentParser(description="50-digit mpmath oracle for rtwin")
    parser.add_argument("--emit-data", action="store_true", help="print the oracle data file")
    parser.add_argument("--emit-kinds", action="store_true", help="print Rust match arms")
    args = parser.parse_args()
    if args.emit_data:
        print(emit_data(), end="")
    elif args.emit_kinds:
        print(emit_kind_match())
    else:
        print(f"Configured {len(CASES)} window families x 6 shapes = {len(CASES) * 6} vectors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
