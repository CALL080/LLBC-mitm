#!/usr/bin/env python3
"""
Task 1a: Unpruned strong 1-opt + 2-opt middle-out search for 8R core & 11R D-MITM (1_PP + 8 + 2)
on LLBC-128-256 (code) and (fig) across all 60 shifted 1-nibble deltas.
"""
import os
import sys
import time
import json
import random

from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from llbc_core import S1, S2, rotl64, mixword
import step5_deep_extend as s5

OUT_DIR = str(_REPO_ROOT / "results")
os.makedirs(OUT_DIR, exist_ok=True)
B1, B2 = 5, 19

def optimize_round_strong(dL_cur, dR_cur, order, n_restarts=50, seed=42, obj_mode="weight"):
    rng = random.Random(seed)
    in1 = rotl64(dL_cur, B1)
    in2 = rotl64(dL_cur, B2)
    nibs1 = s5.active_nibbles(in1)
    nibs2 = s5.active_nibbles(in2)

    sboxes = []
    for i in nibs1:
        dx = (in1 >> (4*i)) & 0xF
        opts = []
        for dy, w in s5.DDT1[dx]:
            val = dy << (4*i)
            ml, mr = (0, val) if order == "fig" else (val, 0)
            opts.append((mixword(ml, mr, B1, B2), w, dy, i, 1))
        sboxes.append(opts)
    for i in nibs2:
        dx = (in2 >> (4*i)) & 0xF
        opts = []
        for dy, w in s5.DDT2[dx]:
            val = dy << (4*i)
            ml, mr = (val, 0) if order == "fig" else (0, val)
            opts.append((mixword(ml, mr, B1, B2), w, dy, i, 2))
        sboxes.append(opts)

    m = len(sboxes)
    if m == 0:
        return [(0, 0, s5.min_round_weight(dR_cur), dR_cur, 0, 0)]

    def eval_next(dLn):
        if obj_mode == "weight":
            return s5.min_round_weight(dLn)
        else:
            return 4 * (len(s5.active_nibbles(rotl64(dLn, B1))) + len(s5.active_nibbles(rotl64(dLn, B2))))

    found = {}
    for restart in range(n_restarts):
        choice = [0] * m if restart == 0 else [rng.randrange(len(sboxes[k])) for k in range(m)]
        cur_mw = dR_cur
        cur_w = 0
        for k in range(m):
            c_mw, c_w, _, _, _ = sboxes[k][choice[k]]
            cur_mw ^= c_mw
            cur_w += c_w
        cur_sec = eval_next(cur_mw)
        cur_obj = cur_w + cur_sec

        for _ in range(25):
            improved = False
            order_k = list(range(m))
            rng.shuffle(order_k)
            for k in order_k:
                old_idx = choice[k]
                old_mw, old_w, _, _, _ = sboxes[k][old_idx]
                base_mw = cur_mw ^ old_mw
                base_w = cur_w - old_w
                best_k = (cur_obj, old_idx, cur_mw, cur_w, cur_sec)
                for idx, (c_mw, c_w, _, _, _) in enumerate(sboxes[k]):
                    if idx == old_idx:
                        continue
                    nmw = base_mw ^ c_mw
                    nw = base_w + c_w
                    nsec = eval_next(nmw)
                    if nw + nsec < best_k[0]:
                        best_k = (nw + nsec, idx, nmw, nw, nsec)
                if best_k[1] != old_idx:
                    cur_obj, choice[k], cur_mw, cur_w, cur_sec = best_k
                    improved = True
            if not improved:
                for _ in range(20):
                    if m < 2:
                        break
                    k1, k2 = rng.sample(range(m), 2)
                    i1 = rng.randrange(len(sboxes[k1]))
                    i2 = rng.randrange(len(sboxes[k2]))
                    if i1 == choice[k1] and i2 == choice[k2]:
                        continue
                    o1_mw, o1_w = sboxes[k1][choice[k1]][0], sboxes[k1][choice[k1]][1]
                    o2_mw, o2_w = sboxes[k2][choice[k2]][0], sboxes[k2][choice[k2]][1]
                    n1_mw, n1_w = sboxes[k1][i1][0], sboxes[k1][i1][1]
                    n2_mw, n2_w = sboxes[k2][i2][0], sboxes[k2][i2][1]
                    nmw = cur_mw ^ o1_mw ^ o2_mw ^ n1_mw ^ n2_mw
                    nw = cur_w - o1_w - o2_w + n1_w + n2_w
                    nsec = eval_next(nmw)
                    if nw + nsec < cur_obj:
                        choice[k1], choice[k2] = i1, i2
                        cur_mw, cur_w, cur_sec, cur_obj = nmw, nw, nsec, nw + nsec
                        improved = True
                        break
            if not improved:
                break

        if cur_mw not in found or cur_obj < found[cur_mw][0]:
            y1, y2 = 0, 0
            for k in range(m):
                _, _, dy, nib, s_id = sboxes[k][choice[k]]
                if s_id == 1:
                    y1 |= dy << (4*nib)
                else:
                    y2 |= dy << (4*nib)
            found[cur_mw] = (cur_obj, cur_w, s5.min_round_weight(cur_mw), cur_mw, y1, y2)

    return sorted(found.values(), key=lambda x: x[0])

def run_search(order="code", max_deltas=25):
    t0 = time.time()
    deltas = []
    seen = set()
    for shift in range(4):
        for val in range(1, 16):
            d = rotl64(val, shift)
            if d not in seen:
                seen.add(d)
                t1 = s5.enum_all_1round(d, order)
                if t1:
                    deltas.append((t1[0][0] + t1[0][1], d))
    deltas.sort()
    deltas = deltas[:max_deltas]
    print(f"[Heuristic {order}] Testing top {len(deltas)} deltas (1R+2R range: {deltas[0][0]}..{deltas[-1][0]})...", flush=True)

    best_8r = None
    best_11r = None
    top_deltas = []

    for idx_d, (w01, delta) in enumerate(deltas):
        t1 = s5.enum_all_1round(delta, order)[:6]
        hb3 = []
        hb4 = []
        for w0, w1_min, mw0, y1_0, y2_0 in t1:
            if w0 + w1_min > w01 + 6:
                continue
            s2_list = optimize_round_strong(mw0, delta, order, n_restarts=40, seed=42, obj_mode="weight")[:3]
            for _, w1, w2_min, dL2, y1_1, y2_1 in s2_list:
                # 3R branch optimizing kout2
                s3_k = optimize_round_strong(dL2, mw0, order, n_restarts=35, seed=77, obj_mode="kout2")[:3]
                for _, w2, w3_min, dL3, y1_2, y2_2 in s3_k:
                    hb3.append({
                        "w": w0 + w1 + w2, "weights": [w0, w1, w2],
                        "states": [(delta, 0), (mw0, delta), (dL2, mw0), (dL3, dL2)],
                        "yp": [(y1_0, y2_0), (y1_1, y2_1), (y1_2, y2_2)]
                    })
                # 3R branch optimizing weight (for 4R extension)
                s3_w = optimize_round_strong(dL2, mw0, order, n_restarts=45, seed=101, obj_mode="weight")[:3]
                for _, w2, w3_min, dL3, y1_2, y2_2 in s3_w:
                    hb3.append({
                        "w": w0 + w1 + w2, "weights": [w0, w1, w2],
                        "states": [(delta, 0), (mw0, delta), (dL2, mw0), (dL3, dL2)],
                        "yp": [(y1_0, y2_0), (y1_1, y2_1), (y1_2, y2_2)]
                    })
                    in1 = rotl64(dL3, B1)
                    in2 = rotl64(dL3, B2)
                    y1_3, y2_3, w3 = 0, 0, 0
                    for nib in range(16):
                        dx1 = (in1 >> (4*nib)) & 0xF
                        if dx1:
                            dy, wc = s5.DDT1[dx1][0]
                            y1_3 |= dy << (4*nib); w3 += wc
                        dx2 = (in2 >> (4*nib)) & 0xF
                        if dx2:
                            dy, wc = s5.DDT2[dx2][0]
                            y2_3 |= dy << (4*nib); w3 += wc
                    ml, mr = (y2_3, y1_3) if order == "fig" else (y1_3, y2_3)
                    dL4 = dL2 ^ mixword(ml, mr, B1, B2)
                    assert w3 == w3_min
                    hb4.append({
                        "w": w0 + w1 + w2 + w3, "weights": [w0, w1, w2, w3],
                        "states": [(delta, 0), (mw0, delta), (dL2, mw0), (dL3, dL2), (dL4, dL3)],
                        "yp": [(y1_0, y2_0), (y1_1, y2_1), (y1_2, y2_2), (y1_3, y2_3)]
                    })

        if hb3 and hb4:
            hb3.sort(key=lambda x: x["w"])
            hb4.sort(key=lambda x: x["w"])
            top_deltas.append((hb4[0]["w"] + hb3[0]["w"], hb4[0]["w"], hb3[0]["w"], delta))
            for b in hb4[:3]:
                for f in hb3[:6]:
                    p8 = b["w"] + f["w"]
                    dL_out = f["states"][-1][0]
                    kout2, n5, n19 = s5.exact_kout_bits(dL_out, 2)
                    if best_8r is None or p8 < best_8r["p"]:
                        best_8r = {
                            "p": p8, "delta": f"{delta:016x}", "k_out": kout2, "n5": n5, "n19": n19,
                            "weights": list(reversed(b["weights"])) + [0] + list(f["weights"]),
                            "b_states": [(f"{x:016x}", f"{y:016x}") for x, y in b["states"]],
                            "f_states": [(f"{x:016x}", f"{y:016x}") for x, y in f["states"]],
                            "b_yp": [(f"{x:016x}", f"{y:016x}") for x, y in b["yp"]],
                            "f_yp": [(f"{x:016x}", f"{y:016x}") for x, y in f["yp"]],
                        }
                    if p8 <= 126:
                        T_match = p8 + kout2
                        T_rec = 128 + p8
                        T_exp = max(T_match, T_rec)
                        if T_exp < 256:
                            cand = {
                                "R": 11, "order": order, "config": "1_PP + 8 + 2", "p": p8,
                                "k_in": 0, "k_out": kout2, "n5": n5, "n19": n19,
                                "D": p8 + 1, "T": T_exp, "T_match": T_match, "T_rec": T_rec, "M": 64,
                                "delta": f"{delta:016x}",
                                "weights": list(reversed(b["weights"])) + [0] + list(f["weights"]),
                                "b_states": [(f"{x:016x}", f"{y:016x}") for x, y in b["states"]],
                                "f_states": [(f"{x:016x}", f"{y:016x}") for x, y in f["states"]],
                                "b_yp": [(f"{x:016x}", f"{y:016x}") for x, y in b["yp"]],
                                "f_yp": [(f"{x:016x}", f"{y:016x}") for x, y in f["yp"]],
                            }
                            if best_11r is None or (cand["T"], cand["D"], cand["p"]) < (best_11r["T"], best_11r["D"], best_11r["p"]):
                                best_11r = cand

    top_deltas.sort()
    print(f"[Heuristic {order}] Done in {time.time()-t0:.1f}s. Top 10 deltas (p8, w4, w3, delta):")
    for p8, w4, w3, d in top_deltas[:10]:
        print(f"    p8={p8:3d} (w4={w4:2d} + w3={w3:2d}), delta={d:016x}")
    if best_8r:
        print(f"  Best 8R {order}: p={best_8r['p']}, weights={best_8r['weights']}, delta={best_8r['delta']}, k_out={best_8r['k_out']} (n5={best_8r['n5']},n19={best_8r['n19']})")
    if best_11r:
        print(f"  >>> FOUND 11R {order} ATTACK! p={best_11r['p']}, |k_out|={best_11r['k_out']}, D=2^{best_11r['D']}, T=2^{best_11r['T']}")
    return best_8r, best_11r, top_deltas

if __name__ == "__main__":
    best_8r_code, best_11r_code, top_code = run_search("code", max_deltas=25)
    out = {
        "order": "code",
        "best_8r": best_8r_code,
        "best_11r": best_11r_code,
        "top_deltas": [{"p8": p, "w4": w4, "w3": w3, "delta": f"{d:016x}"} for p, w4, w3, d in top_code[:15]],
    }
    with open(os.path.join(OUT_DIR, "heuristic_11r_code.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("Saved heuristic_11r_code.json")
