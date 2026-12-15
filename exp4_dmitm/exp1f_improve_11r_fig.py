#!/usr/bin/env python3
"""
Task 1f: Fast 2R-SAT optimization to:
  1. Check if 11R LLBC-128-256 (fig, current delta) can strictly beat p=126 (w3 < 48 with k_out <= 128)!
  2. Verify the best 8R LLBC-128-256 (code, delta=0x8) trail (combining w4=93 + SAT w3=53 -> p8=146)
     and test whether w4 < 93 exists from the top Round-1 states.
"""
import os
import sys
import time
import json

from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import step5_deep_extend as s5
from exp1d_crack_11r_code_and_fig import solve_from_state

OUT_DIR = str(_REPO_ROOT / "results")

if __name__ == "__main__":
    t0 = time.time()
    out = {"fig_11r_opt": [], "code_8r_check": []}

    # 1. Optimize 3R forward branch of fig current delta for (w3, k_out <= 128)
    print("=== 1. Optimizing 11R fig (current delta, replayed branch) via 2R-SAT with k_out <= 128 ===", flush=True)
    with open(str(_REPO_ROOT / "specs" / "best_11r_fig.json")) as f:
        orig11 = json.load(f)
    w4_back = sum(orig11["weights"][:4])  # 29+23+20+6 = 78
    print(f"  Baseline 11R fig: w4_back={w4_back}, w3_fwd={sum(orig11['weights'][5:])}, p={orig11['p']}, k_out={orig11['k_out']}, T=2^{orig11['T']}", flush=True)

    t1 = s5.enum_all_1round(int(orig11["delta"],16), "fig")[:4]
    best_improved = None
    for idx0, (w0, w1_min, mw0, y1_0, y2_0) in enumerate(t1):
        for target_w3, max_kn in [(47, 16), (46, 16), (45, 16), (44, 16), (47, 15), (46, 15)]:
            b_rem = target_w3 - w0
            if b_rem < w1_min:
                continue
            st, w_rem, rws, tr, yp, dt = solve_from_state(2, "fig", mw0, 0x6, b_rem, max_kout_nibs=max_kn, timeout=4.0)
            if st == "SAT":
                w3_tot = w0 + w_rem
                kout2, n5, n19 = s5.exact_kout_bits(tr[-1][0], 2)
                p8 = w4_back + w3_tot
                T_match = p8 + kout2
                T_rec = 128 + p8
                T_exp = max(T_match, T_rec)
                print(f"  [fig #{idx0}] w3<={target_w3}, kn<={max_kn} -> SAT! w3={w3_tot} rws={[w0]+rws} k_out={kout2} (n5={n5},n19={n19}) => p8={p8}, D=2^{p8+1}, T=2^{T_exp} [{dt:.2f}s]", flush=True)
                rec = {
                    "idx0": idx0, "w3": w3_tot, "f_weights": [w0] + rws,
                    "p8": p8, "k_out": kout2, "n5": n5, "n19": n19,
                    "D": p8 + 1, "T": T_exp, "T_match": T_match, "T_rec": T_rec, "M": 64,
                    "weights": orig11["weights"][:5] + [w0] + rws,
                    "b_states": orig11["b_states"], "b_yp": orig11["b_yp"],
                    "f_states": [(orig11["delta"], f"{0:016x}")] + [(f"{a:016x}", f"{b:016x}") for a, b in tr],
                    "f_yp": [(f"{y1_0:016x}", f"{y2_0:016x}")] + [(f"{a:016x}", f"{b:016x}") for a, b in yp],
                    "time_s": round(dt, 2),
                }
                out["fig_11r_opt"].append(rec)
                if best_improved is None or (T_exp, p8, kout2) < (best_improved["T"], best_improved["p8"], best_improved["k_out"]):
                    best_improved = rec
            else:
                print(f"  [fig #{idx0}] w3<={target_w3}, kn<={max_kn} -> {st} [{dt:.2f}s]", flush=True)

    # 2. Check if code delta=0x8 can improve w4 below 93 from its best heuristic Round-1 state
    print("\n=== 2. Checking code delta=0x8 4R improvement via 2R-SAT ===", flush=True)
    with open(os.path.join(OUT_DIR, "heuristic_11r_code.json")) as f:
        h_code = json.load(f)
    b8_h = h_code["best_8r"]
    # b_states[2] = (dL2, mw0) after Round 0 (w0=5) and Round 1 (w1=31) -> w01 = 36
    w01=sum(b8_h["weights"][2:4])
    dL2_c = int(b8_h["b_states"][2][0], 16)
    dR2_c = int(b8_h["b_states"][2][1], 16)
    for b23 in [50, 54, 56]:
        st, w_rem, rws, tr, yp, dt = solve_from_state(2, "code", dL2_c, dR2_c, b23, timeout=6.0)
        print(f"  [code from r1(first two rounds)] w23<={b23} (w4<={w01+b23}) -> {st} w23={w_rem} rws={rws} [{dt:.2f}s]", flush=True)
        out["code_8r_check"].append({"b23": b23, "w4_bound": w01 + b23, "status": st, "w23": w_rem, "rws": rws, "time_s": round(dt, 2)})

    out["best_improved_11r_fig"] = best_improved
    out_path = os.path.join(OUT_DIR, "sat_improve_11r_fig.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s. Saved {out_path}", flush=True)
