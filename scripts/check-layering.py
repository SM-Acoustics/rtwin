#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: MPL-2.0

"""Fails when `src/` breaks the layering rules of docs/ARCHITECTURE.md.

Tiers (a module may import only modules of lower tiers):

    tier 3   generate, metrics, quantize, apply         -> tiers 2, 1, 0
    tier 2   cosine_sum, kaiser, parametric, chebyshev  -> tiers 1, 0
    tier 1   spec, math_f64, trig                       -> tier 0
    tier 0   error                                      -> (nothing)

Real code is checked, not comments or `#[cfg(test)]` modules. Internal code must import from
the canonical layer paths, never through the crate-root facade (`crate::WinError`), so that
"who depends on whom" stays visible. `#[macro_export]` macros live at the crate root by language
rule; ROOT_MACROS maps each to the layer that defines it. `lib.rs` is a pure facade: module
declarations and re-exports only. No layering debt is allowed in this Layer-1 crate.

Usage (from the repository root):
    python3 scripts/check-layering.py              check src/
    python3 scripts/check-layering.py --self-test  check the checker itself
"""
import glob
import re
import sys

TIERS = (
    {"error"},
    {"spec", "math_f64", "trig"},
    {"cosine_sum", "kaiser", "parametric", "chebyshev"},
    {"generate", "metrics", "quantize", "apply"},
)
LAYERS = set().union(*TIERS)
ALLOWED = {m: set().union(*TIERS[:k]) for k, tier in enumerate(TIERS) for m in tier}
ROOT_MACROS = {}  # rtwin defines no #[macro_export] macro
FACADE_ITEM_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:fn|impl|struct|enum|trait|const|static|macro_rules!|type)\b")


def layer_of(path):
    rel = path.replace("\\", "/").split("src/", 1)[1]
    for name in LAYERS:
        if rel.startswith(name + "/") or rel == name + ".rs":
            return name
    return None  # lib.rs: the root facade, not a layer


def code_of(text):
    text = text.split("#[cfg(test)]")[0]
    return "\n".join(l for l in text.splitlines() if not l.strip().startswith("//"))


def scan(sources):
    """`sources` maps a path such as `src/vec/dot.rs` to its text. Returns a list of problems."""
    problems = []
    for path in sorted(sources):
        code = code_of(sources[path])
        src = layer_of(path)
        if src is None:
            if path.replace("\\", "/").endswith("src/lib.rs"):
                for line in code.splitlines():
                    if FACADE_ITEM_RE.match(line):
                        problems.append(f"{path}: lib.rs must stay a facade (mod/use only): {line.strip()}")
            else:
                problems.append(f"{path}: module outside every layer; add it to the tier lists")
            continue
        for m in re.finditer(r"crate::(\w+)(!?)", code):
            name, is_macro = m.group(1), m.group(2) == "!"
            dst = ROOT_MACROS.get(name) if is_macro else name
            if dst is None:
                problems.append(f"{path}: macro `crate::{name}!` has no ROOT_MACROS owner layer")
            elif dst in LAYERS:
                if dst != src and dst not in ALLOWED[src]:
                    problems.append(f"{path}: layer '{src}' must not import '{dst}'")
            else:
                problems.append(
                    f"{path}: `crate::{name}` goes through the root facade or a non-layer path; "
                    "import from the canonical layer module"
                )
    return problems


def self_test():
    """The checker must accept a valid tree and reject each kind of violation."""
    ok = {
        "src/generate.rs": "use crate::kaiser::generate_kaiser_f64;\nuse crate::spec::WindowKind;",
        "src/metrics.rs": "use crate::math_f64::sqrt_f64;\nuse crate::trig::cos_f64;",
        "src/apply/fixed.rs": "use crate::error::WinError;",
        "src/kaiser.rs": "use crate::math_f64::exp_f64;\nuse crate::spec::WindowSymmetry;",
        "src/lib.rs": "pub mod apply;\n#[cfg(feature = \"f64\")]\npub use metrics::window_metrics;",
    }
    assert scan(ok) == [], f"valid tree rejected: {scan(ok)}"
    cases = {
        "upward import (tier 1 -> tier 2)": {"src/trig.rs": "use crate::kaiser::eval_kaiser_f64;"},
        "upward import (tier 2 -> tier 3)": {"src/kaiser.rs": "use crate::generate::generate_f64;"},
        "lateral import (tier 2 -> tier 2)": {"src/chebyshev.rs": "use crate::cosine_sum::coefficients;"},
        "lateral import (tier 3 -> tier 3)": {"src/metrics.rs": "use crate::quantize::quantize_q31;"},
        "tier 0 importing anything": {"src/error.rs": "use crate::spec::WindowKind;"},
        "root-facade import": {"src/kaiser.rs": "use crate::WinError;"},
        "root macro without owner": {"src/kaiser.rs": "crate::some_macro!(x)"},
        "logic in lib.rs": {"src/lib.rs": "pub mod apply;\nfn helper() {}"},
        "module outside the layers": {"src/newmod.rs": "pub fn f() {}"},
    }
    for label, tree in cases.items():
        assert scan(tree), f"{label} not rejected"
    hidden = {"src/trig.rs": "// use crate::generate::x;\n#[cfg(test)]\nmod t { use crate::generate::y; }"}
    assert scan(hidden) == [], "comments and test modules must be ignored"
    print(f"check-layering self-test: {2 + len(cases)} PASS")


def main():
    if "--self-test" in sys.argv:
        self_test()
        return 0
    sources = {p: open(p, encoding="utf-8").read() for p in glob.glob("src/**/*.rs", recursive=True)}
    problems = scan(sources)
    for p in problems:
        print("ERROR:", p)
    print(f"check-layering: {len(problems)} problem(s), 0 known debt(s), {len(sources)} file(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
