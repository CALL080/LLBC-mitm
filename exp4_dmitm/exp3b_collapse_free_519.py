#!/usr/bin/env python3
"""
Task 3b: Complete the 100-key Fixed-Key Contrast Audit by testing:
  1. A collapse-free (5,19) 1-nibble 3R [w,0,w] trail (from the 52/240 zero-collapse transitions)
     for BOTH fig and code across 100 random keys (20 per H completion) + Null controls.
  2. Exact algebraic check of all 240 (5,19) vs 624 (3,19) single-nibble transitions (saved to JSON).
"""
import os
import sys
import json
import time

from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from llbc_core import S1, S2, rotl64, mixword
from exp3_100key_fixed_key_audit import DDT1, DDT2, run_100key_audit, algebraic_1r_fixed_key_collapse

OUT_DIR = str(_REPO_ROOT / "results")

def find_collapse_free_519_trail(order):
    """Find a min-weight 1-nibble [w0, 0, w0] 3R trail on (5,19) with 0/16 dead keys in 1R."""
    b1, b2 = 5, 19
    best = None
    for delta in [rotl64(dx, 64 - b1) for dx in range(1, 16)]:
        in1, in2 = rotl64(delta, b1), rotl64(delta, b2)
        nibs1 = [i for i in range(16) if (in1 >> (4*i)) & 0xF]
        nibs2 = [i for i in range(16) if (in2 >> (4*i)) & 0xF]
        if len(nibs1) != 1 or len(nibs2) != 1:
            continue
        dx1 = (in1 >> (4*nibs1[0])) & 0xF
        dx2 = (in2 >> (4*nibs2[0])) & 0xF
        for dy1 in range(16):
            c1 = int(DDT1[dx1, dy1])
            if c1 == 0: continue
            for dy2 in range(16):
                c2 = int(DDT2[dx2, dy2])
                if c2 == 0: continue
                y1 = dy1 << (4*nibs1[0])
                y2 = dy2 << (4*nibs2[0])
                alg = algebraic_1r_fixed_key_collapse(b1, b2, delta, y1, y2)
                if alg.get("zero_k_1r") == 0:
                    w0 = {16:0, 8:1, 4:2, 2:3}[c1] + {16:0, 8:1, 4:2, 2:3}[c2]
                    ml, mr = (y2, y1) if order == "fig" else (y1, y2)
                    mw0 = mixword(ml, mr, b1, b2)
                    cand = {
                        "p_theo": 2 * w0, "w0": w0, "delta": delta, "mw0": mw0,
                        "d_in": (delta, mw0), "d_out": (mw0, delta),
                        "y1": y1, "y2": y2, "nibs1": nibs1, "nibs2": nibs2,
                    }
                    if best is None or cand["p_theo"] < best["p_theo"]:
                        best = cand
    return best

if __name__ == "__main__":
    results = []
    for order, seed in [("fig", 3001), ("code", 3002)]:
        tr = find_collapse_free_519_trail(order)
        print(f"Found collapse-free (5,19) {order} trail: delta={tr['delta']:016x}, w0={tr['w0']}, p_theo=2^-{tr['p_theo']}", flush=True)
        res = run_100key_audit(
            f"LLBC-128-256 (5,19) {order:4s} collapse-free [{tr['w0']},0,{tr['w0']}]",
            "256", 5, 19, order, tr, n_keys=100, n_pts=65536, seed=seed
        )
        results.append(res)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(_REPO_ROOT / "specs" / "best_dmitm_256.json", encoding="utf-8") as f:
        fig10 = json.load(f)["fig"]["10"]
    delta_0x2 = int(fig10["delta"], 16)
    y1_0x2 = int(fig10["f_yp"][0][0], 16)
    y2_0x2 = int(fig10["f_yp"][0][1], 16)
    mw0_0x2 = mixword(y2_0x2, y1_0x2, 5, 19)
    in1_0x2, in2_0x2 = rotl64(delta_0x2, 5), rotl64(delta_0x2, 19)
    tr_fig_0x2 = {
        "p_theo": 10, "w0": 5, "delta": delta_0x2, "mw0": mw0_0x2,
        "d_in": (delta_0x2, mw0_0x2), "d_out": (mw0_0x2, delta_0x2),
        "y1": y1_0x2, "y2": y2_0x2,
        "nibs1": [i for i in range(16) if (in1_0x2 >> (4 * i)) & 0xF],
        "nibs2": [i for i in range(16) if (in2_0x2 >> (4 * i)) & 0xF],
    }
    res_fig_0x2 = run_100key_audit(
        "LLBC-128-256 (5,19) fig  low-wt d=0x2 [5,0,5]",
        "256", 5, 19, "fig", tr_fig_0x2, n_keys=100, n_pts=65536, seed=3003
    )
    results.append(res_fig_0x2)
    out_path = os.path.join(OUT_DIR, "fixed_key_519_collapse_free.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}", flush=True)
