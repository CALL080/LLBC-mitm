#!/usr/bin/env python3
"""
Task 1e & 2a: Ultra-fast 2-round-at-a-time SAT extension (solves in ~0.15s per call!)
to find the exact best 4R half-branches for 'fig' and 'code', testing:
  1. Can LLBC-128-256 (code) reach 8R core <= 126 (11R code D-MITM)?
  2. Can LLBC-128-256 (fig) beat p=126 on 8R core (improving 11R fig)?
  3. Can LLBC-128-256 (fig) reach 9R core <= 126 (12R fig 1_PP+9+2)?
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

from llbc_core import rotl64, mixword
import step5_deep_extend as s5
from exp1d_crack_11r_code_and_fig import solve_from_state

OUT_DIR = str(_REPO_ROOT / "results")
B1, B2 = 5, 19

def extend_1r_min(dL3, dL2, order):
    in1, in2 = rotl64(dL3, B1), rotl64(dL3, B2)
    y1, y2, w3 = 0, 0, 0
    for nib in range(16):
        dx1 = (in1 >> (4*nib)) & 0xF
        if dx1:
            dy, wc = s5.DDT1[dx1][0]
            y1 |= dy << (4*nib); w3 += wc
        dx2 = (in2 >> (4*nib)) & 0xF
        if dx2:
            dy, wc = s5.DDT2[dx2][0]
            y2 |= dy << (4*nib); w3 += wc
    ml, mr = (y2, y1) if order == "fig" else (y1, y2)
    dL4 = dL2 ^ mixword(ml, mr, B1, B2)
    return w3, dL4, y1, y2

def deep_4r_via_2r_sat(order, deltas):
    print(f"\n=== Fast 2R-SAT 4R Extension ({order}) ===", flush=True)
    results = {}
    for delta in deltas:
        t1 = s5.enum_all_1round(delta, order)[:4]
        hb3_list = []
        hb4_list = []
        for idx0, (w0, w1_min, mw0, y1_0, y2_0) in enumerate(t1):
            # Step 1: get top 2nd-round states (mw0, delta) -> (dL2, mw0) via fast 1-opt
            s2_list = s5.optimize_round_step(mw0, delta, order, n_restarts=30, seed=42, obj_mode="weight")[:4]
            # Also get exact 3R SAT from (mw0, delta)
            b3 = 48 - w0 if order == "fig" else 58 - w0
            if b3 >= w1_min:
                st3, w_r3, rws3, tr3, yp3, dt3 = solve_from_state(2, order, mw0, delta, b3, timeout=4.0)
                if st3 == "SAT":
                    w3_tot = w0 + w_r3
                    kout2, n5, n19 = s5.exact_kout_bits(tr3[-1][0], 2)
                    hb3_list.append({
                        "w": w3_tot, "weights": [w0] + rws3,
                        "states": [(delta, 0)] + tr3, "yp": [(y1_0, y2_0)] + yp3,
                        "k_out": kout2, "n5": n5, "n19": n19,
                    })
                    # Immediately extend this SAT 3R by 1 round!
                    w_last, dL4, y1_3, y2_3 = extend_1r_min(tr3[-1][0], tr3[-1][1], order)
                    hb4_list.append({
                        "w": w3_tot + w_last, "weights": [w0] + rws3 + [w_last],
                        "states": [(delta, 0)] + tr3 + [(dL4, tr3[-1][0])],
                        "yp": [(y1_0, y2_0)] + yp3 + [(y1_3, y2_3)],
                    })
                    # AND optimize 2 rounds (r2, r3) from tr3[1] = (dL2, mw0) using 2-round SAT!
                    dL2_sat, dR2_sat = tr3[1]
                    w01_sat = w0 + rws3[0]
                    b23 = (75 - w01_sat) if order == "fig" else (82 - w01_sat)
                    st23, w_r23, rws23, tr23, yp23, dt23 = solve_from_state(2, order, dL2_sat, dR2_sat, b23, timeout=5.0)
                    if st23 == "SAT":
                        w4_sat = w01_sat + w_r23
                        print(f"  [{order} d={delta:02x} #{idx0} from-SAT-r1] 4R SAT! w4={w4_sat} rws={[w0, rws3[0]]+rws23} [{dt23:.2f}s]", flush=True)
                        hb4_list.append({
                            "w": w4_sat, "weights": [w0, rws3[0]] + rws23,
                            "states": [(delta, 0), (mw0, delta)] + tr23,
                            "yp": [(y1_0, y2_0), yp3[0]] + yp23,
                        })

            # Step 2: from each heuristic Round-1 output (dL2, mw0), solve Rounds 2+3 EXACTLY with 2-round SAT!
            for idx1, (_, w1, w2_min, dL2, y1_1, y2_1) in enumerate(s2_list[:3]):
                w01 = w0 + w1
                b23 = (74 - w01) if order == "fig" else (80 - w01)
                if b23 < w2_min + 4:
                    continue
                st23, w_r23, rws23, tr23, yp23, dt23 = solve_from_state(2, order, dL2, mw0, b23, timeout=4.0)
                if st23 == "SAT":
                    w4_sat = w01 + w_r23
                    print(f"  [{order} d={delta:02x} #{idx0}.{idx1}] 4R SAT! w4={w4_sat} rws={[w0, w1]+rws23} [{dt23:.2f}s]", flush=True)
                    hb4_list.append({
                        "w": w4_sat, "weights": [w0, w1] + rws23,
                        "states": [(delta, 0), (mw0, delta)] + tr23,
                        "yp": [(y1_0, y2_0), (y1_1, y2_1)] + yp23,
                    })
                    # Also extract its 3R prefix!
                    dL3 = tr23[1][0]
                    kout2, n5, n19 = s5.exact_kout_bits(dL3, 2)
                    hb3_list.append({
                        "w": w01 + rws23[0], "weights": [w0, w1, rws23[0]],
                        "states": [(delta, 0), (mw0, delta), tr23[1]],
                        "yp": [(y1_0, y2_0), (y1_1, y2_1), yp23[0]],
                        "k_out": kout2, "n5": n5, "n19": n19,
                    })

        if hb3_list and hb4_list:
            hb3_list.sort(key=lambda x: (x["w"], x["k_out"]))
            hb4_list.sort(key=lambda x: x["w"])
            b4 = hb4_list[0]
            b3 = hb3_list[0]
            # Also find best b3 for 11R T_match = p8 + kout2
            best_11r_f = min(hb3_list, key=lambda f: max(b4["w"] + f["w"] + f["k_out"], 128 + b4["w"] + f["w"]))
            p8_min = b4["w"] + b3["w"]
            p9_min = 2 * b4["w"]
            p8_atk = b4["w"] + best_11r_f["w"]
            T_atk = max(p8_atk + best_11r_f["k_out"], 128 + p8_atk)
            print(f"  ==> [{order} d={delta:02x}] min_w3={b3['w']} {b3['weights']}, min_w4={b4['w']} {b4['weights']} | p8_min={p8_min}, p9_min={p9_min} | best 11R: p8={p8_atk}, k_out={best_11r_f['k_out']}, T=2^{T_atk}", flush=True)
            results[f"{delta:016x}"] = {
                "min_w3": b3["w"], "w3_weights": b3["weights"],
                "min_w4": b4["w"], "w4_weights": b4["weights"],
                "p8_min": p8_min, "p9_min": p9_min,
                "best_11r_p8": p8_atk, "best_11r_kout": best_11r_f["k_out"],
                "best_11r_n5": best_11r_f["n5"], "best_11r_n19": best_11r_f["n19"],
                "best_11r_T": T_atk, "best_11r_D": p8_atk + 1,
                "b4_states": [(f"{x:016x}", f"{y:016x}") for x, y in b4["states"]],
                "b4_yp": [(f"{x:016x}", f"{y:016x}") for x, y in b4["yp"]],
                "f3_states": [(f"{x:016x}", f"{y:016x}") for x, y in best_11r_f["states"]],
                "f3_yp": [(f"{x:016x}", f"{y:016x}") for x, y in best_11r_f["yp"]],
                "f3_weights": best_11r_f["weights"],
            }
    return results

if __name__ == "__main__":
    t0 = time.time()
    res_fig = deep_4r_via_2r_sat("fig", [0x6, 0x2, 0x48, 0x4, 0x8, 0x1])
    res_code = deep_4r_via_2r_sat("code", [0x8, 0x4, 0x2, 0x40, 0x10, 0x1])
    out = {"elapsed_s": round(time.time() - t0, 1), "fig": res_fig, "code": res_code}
    out_path = os.path.join(OUT_DIR, "sat_2r_extend_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s. Saved {out_path}", flush=True)
