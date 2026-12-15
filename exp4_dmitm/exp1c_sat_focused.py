#!/usr/bin/env python3
"""
Task 1 & 2a Focused PySAT (CaDiCaL 1.9.5) Exact Half-Branch & 8R/9R Feasibility Probes.
Uses compact kmtotalizer cardinality encoding and strict multiprocessing timeouts so every
query finishes cleanly within seconds.
"""
import os
import sys
import time
import json
import multiprocessing as mp

from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp1b_sat_exact_bounds import run_sat_guarded

OUT_DIR = str(_REPO_ROOT / "results")

def test_one(tag, rounds, order, zero_idx, bound, timeout, fixed_delta=None, solver="cadical195"):
    st, w, rws, tr, yp, dt, tb = run_sat_guarded(
        rounds, order, zero_idx, bound, timeout=timeout, fixed_delta=fixed_delta, solver_name=solver
    )
    d_hex = f"{tr[zero_idx][1]:016x}" if (tr and zero_idx is not None) else None
    print(f"  [{tag:28s}] b<={bound:3d} -> {st:7s} w={str(w):4s} rws={rws} delta={d_hex} [{dt:.2f}s]", flush=True)
    return {
        "tag": tag, "rounds": rounds, "order": order, "zero_idx": zero_idx,
        "bound": bound, "fixed_delta": f"{fixed_delta:016x}" if fixed_delta is not None else None,
        "solver": solver, "status": st, "w": w, "rws": rws, "delta": d_hex,
        "time_s": round(dt, 2),
        "trail": [(f"{a:016x}", f"{b:016x}") for a, b in tr] if tr else None,
        "y_pairs": [(f"{a:016x}", f"{b:016x}") for a, b in yp] if yp else None,
    }

if __name__ == "__main__":
    t_all = time.time()
    out = []

    print("=== A. Exact 2R Half-Branch Minima (Free delta, nibble-0 symbreak) ===", flush=True)
    # 2R half-branch = 3 rounds with zero_idx=0
    for order, bnds in [("fig", [24, 25, 26]), ("code", [28, 29, 30])]:
        for b in bnds:
            out.append(test_one(f"{order}_2R_HB_free", 3, order, 0, b, timeout=10.0))

    print("\n=== B. Exact 3R Half-Branch Probes (Free delta, nibble-0 symbreak) ===", flush=True)
    # 3R half-branch = 4 rounds with zero_idx=0
    for order, bnds in [("fig", [44, 47, 48]), ("code", [48, 52, 56])]:
        for b in bnds:
            out.append(test_one(f"{order}_3R_HB_free", 4, order, 0, b, timeout=12.0))

    print("\n=== C. Fixed-Delta Exact 3R & 4R Probes for Top 'code' & 'fig' Deltas ===", flush=True)
    # code delta=0x8 gave heuristic w3=56, w4=93 (p8=149)
    out.append(test_one("code_3R_d08", 4, "code", 0, 55, timeout=10.0, fixed_delta=0x8))
    out.append(test_one("code_4R_d08", 5, "code", 0, 74, timeout=15.0, fixed_delta=0x8))
    out.append(test_one("code_4R_d40", 5, "code", 0, 74, timeout=15.0, fixed_delta=0x40))
    # fig delta=0x6 gave heuristic w3=48, w4=78 (p8=126)
    out.append(test_one("fig_3R_d06", 4, "fig", 0, 47, timeout=10.0, fixed_delta=0x6))
    out.append(test_one("fig_4R_d06_w76", 5, "fig", 0, 76, timeout=15.0, fixed_delta=0x6))
    out.append(test_one("fig_4R_d06_w63", 5, "fig", 0, 63, timeout=15.0, fixed_delta=0x6))

    print("\n=== D. Free-Delta 4R Half-Branch (fig w<=63 for 9R 4+1+4 <= 126) & Direct 8R code (w<=126) ===", flush=True)
    out.append(test_one("fig_4R_HB_free_w63", 5, "fig", 0, 63, timeout=20.0))
    out.append(test_one("code_8R_413_free_w126", 8, "code", 4, 126, timeout=25.0))
    out.append(test_one("fig_9R_414_free_w126", 9, "fig", 4, 126, timeout=25.0))

    print(f"\nTotal wall-clock: {time.time() - t_all:.1f}s", flush=True)
    out_path = os.path.join(OUT_DIR, "sat_focused_probes.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}", flush=True)
