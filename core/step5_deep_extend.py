#!/usr/bin/env python3
"""
Step 5: Deep multi-round (up to 4 rounds per side -> up to 9R core!) differential trail
optimization for LLBC-128-256 (5,19) in both 'fig' and 'code' orders,
plus exact H-independent D-MITM (standard & Parallel Partitioning) attack evaluation
up to 10R / 11R!
"""
import sys
import time
import json
import random
from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
import numpy as np
from llbc_core import S1, S2, rotl64, mixword

B1, B2 = 5, 19

def build_ddt_map(sbox):
    ddt = np.zeros((16, 16), dtype=int)
    for x in range(16):
        for dx in range(16):
            ddt[dx, sbox[x] ^ sbox[x ^ dx]] += 1
    mp = {}
    for dx in range(16):
        opts = []
        for dy in range(16):
            c = int(ddt[dx, dy])
            if c > 0:
                w = {16: 0, 8: 1, 4: 2, 2: 3}[c]
                opts.append((dy, w))
        opts.sort(key=lambda t: (t[1], bin(t[0]).count("1")))
        mp[dx] = opts
    return mp

DDT1 = build_ddt_map(S1)
DDT2 = build_ddt_map(S2)

def active_nibbles(x):
    return [i for i in range(16) if (x >> (4 * i)) & 0xF]

def min_round_weight(dL):
    in1 = rotl64(dL, B1)
    in2 = rotl64(dL, B2)
    w = 0
    for i in range(16):
        dx1 = (in1 >> (4*i)) & 0xF
        if dx1:
            w += DDT1[dx1][0][1]
        dx2 = (in2 >> (4*i)) & 0xF
        if dx2:
            w += DDT2[dx2][0][1]
    return w

def enum_all_1round(dL, order):
    in1 = rotl64(dL, B1)
    in2 = rotl64(dL, B2)
    nibs1 = active_nibbles(in1)
    nibs2 = active_nibbles(in2)
    def enum_s(in_val, nibs, ddt_map):
        res = [(0, 0)]
        for i in nibs:
            dx = (in_val >> (4*i)) & 0xF
            nxt = []
            for acc_y, acc_w in res:
                for dy, w in ddt_map[dx]:
                    nxt.append((acc_y | (dy << (4*i)), acc_w + w))
            res = nxt
        return res
    o1 = enum_s(in1, nibs1, DDT1)
    o2 = enum_s(in2, nibs2, DDT2)
    cands = []
    for y1, w1 in o1:
        for y2, w2 in o2:
            ml, mr = (y2, y1) if order == "fig" else (y1, y2)
            mw = mixword(ml, mr, B1, B2)
            w_next = min_round_weight(mw)
            cands.append((w1 + w2 + w_next, w1 + w2, w_next, mw, y1, y2))
    cands.sort()
    seen = set()
    out = []
    for tot, w0, w1, mw, y1, y2 in cands:
        if mw not in seen:
            seen.add(mw)
            out.append((w0, w1, mw, y1, y2))
    return out

def optimize_round_step(dL_cur, dR_cur, order, n_restarts=20, seed=42, obj_mode="weight"):
    """
    Optimize 1 round: (dL_cur, dR_cur) -> (dL_next = dR_cur ^ F(dL_cur), dL_cur).
    obj_mode:
      - 'weight': minimize w_cur + min_round_weight(dL_next)
      - 'kout2':  minimize w_cur + 4*(hw4(dL_next<<<5) + hw4(dL_next<<<19)) (for r_out=2!)
    Returns top diverse solutions: list of (obj, w_cur, w_next_min, dL_next, y1, y2).
    """
    rng = random.Random(seed)
    in1 = rotl64(dL_cur, B1)
    in2 = rotl64(dL_cur, B2)
    nibs1 = active_nibbles(in1)
    nibs2 = active_nibbles(in2)

    sboxes = []
    for i in nibs1:
        dx = (in1 >> (4*i)) & 0xF
        opts = []
        for dy, w in DDT1[dx]:
            val = dy << (4*i)
            ml, mr = (0, val) if order == "fig" else (val, 0)
            opts.append((mixword(ml, mr, B1, B2), w, dy, i, 1))
        sboxes.append(opts)
    for i in nibs2:
        dx = (in2 >> (4*i)) & 0xF
        opts = []
        for dy, w in DDT2[dx]:
            val = dy << (4*i)
            ml, mr = (val, 0) if order == "fig" else (0, val)
            opts.append((mixword(ml, mr, B1, B2), w, dy, i, 2))
        sboxes.append(opts)

    m = len(sboxes)
    if m == 0:
        return [(0, 0, min_round_weight(dR_cur), dR_cur, 0, 0)]

    def eval_next(dLn):
        if obj_mode == "weight":
            return min_round_weight(dLn)
        else:
            return 4 * (len(active_nibbles(rotl64(dLn, B1))) + len(active_nibbles(rotl64(dLn, B2))))

    found = {}
    for restart in range(n_restarts):
        if restart == 0:
            choice = [0] * m
        else:
            choice = [rng.randrange(len(sboxes[k])) for k in range(m)]

        cur_mw = dR_cur
        cur_w = 0
        for k in range(m):
            c_mw, c_w, _, _, _ = sboxes[k][choice[k]]
            cur_mw ^= c_mw
            cur_w += c_w
        cur_sec = eval_next(cur_mw)
        cur_obj = cur_w + cur_sec

        improved = True
        while improved:
            improved = False
            for k in range(m):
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

        if cur_mw not in found or cur_obj < found[cur_mw][0]:
            y1, y2 = 0, 0
            for k in range(m):
                _, _, dy, nib, s_id = sboxes[k][choice[k]]
                if s_id == 1:
                    y1 |= dy << (4*nib)
                else:
                    y2 |= dy << (4*nib)
            found[cur_mw] = (cur_obj, cur_w, min_round_weight(cur_mw), cur_mw, y1, y2)

    res = sorted(found.values(), key=lambda x: x[0])
    return res

def exact_kout_bits(dL_out, r_out):
    n5 = len(active_nibbles(rotl64(dL_out, B1)))
    n19 = len(active_nibbles(rotl64(dL_out, B2)))
    if r_out == 1:
        return 4 * n5, n5, n19
    elif r_out == 2:
        return 64 + 4 * n5 + 4 * n19, n5, n19
    elif r_out == 3:
        return 192 + 4 * n5 + 4 * n19, n5, n19
    return 999, n5, n19

def search_deep(order):
    print(f"\n==================== DEEP SEARCH: {order} ====================", flush=True)
    deltas = []
    seen = set()
    for shift in range(4):
        for val in range(1, 16):
            d = rotl64(val, shift)
            if d not in seen:
                seen.add(d)
                deltas.append(d)

    # For each delta, build best half-branches of length 1, 2, 3, 4 rounds from (delta, 0)!
    # Half-branch of length k has rounds 0, 1, ..., k-1 (k active rounds) starting at (delta, 0).
    # Note: the LAST round k-1 of a half-branch can either:
    #   (a) minimize weight (if we stop there for r_out=1 or r_in=1_PP)
    #   (b) minimize w + kout(2R) (if we attach r_out=2!)
    best_cores = {}  # r_m -> best dict
    best_attacks = {}  # total_R -> best attack dict

    for delta in deltas:
        # 1R half-branch: (delta, 0) -> (mw0, delta), weight w0
        t1 = enum_all_1round(delta, order)[:6]

        # Collect half-branches:
        # hb[k] = list of dicts with: w_total, weights, states [(dL,dR),...], y_pairs [(y1,y2),...]
        hb = {1: [], 2: [], 3: [], 4: []}
        for w0, w1_min, mw0, y1_0, y2_0 in t1:
            hb[1].append({
                "w": w0, "weights": [w0],
                "states": [(delta, 0), (mw0, delta)],
                "yp": [(y1_0, y2_0)]
            })
            # 2R half-branch: optimize Round 1 (mw0, delta) -> (dL2, mw0)
            s2_list = optimize_round_step(mw0, delta, order, n_restarts=16, seed=42, obj_mode="weight")[:3]
            for _, w1, w2_min, dL2, y1_1, y2_1 in s2_list:
                hb[2].append({
                    "w": w0 + w1, "weights": [w0, w1],
                    "states": [(delta, 0), (mw0, delta), (dL2, mw0)],
                    "yp": [(y1_0, y2_0), (y1_1, y2_1)]
                })
                # 3R half-branch: optimize Round 2 (dL2, mw0) -> (dL3, dL2)
                s3_list = optimize_round_step(dL2, mw0, order, n_restarts=16, seed=101, obj_mode="weight")[:2]
                for _, w2, w3_min, dL3, y1_2, y2_2 in s3_list:
                    hb[3].append({
                        "w": w0 + w1 + w2, "weights": [w0, w1, w2],
                        "states": [(delta, 0), (mw0, delta), (dL2, mw0), (dL3, dL2)],
                        "yp": [(y1_0, y2_0), (y1_1, y2_1), (y1_2, y2_2)]
                    })
                    # 4R half-branch: optimize Round 3 (dL3, dL2) -> (dL4, dL3) if w0+w1+w2+w3_min < 110
                    if w0 + w1 + w2 + w3_min < 110:
                        s4_list = optimize_round_step(dL3, dL2, order, n_restarts=12, seed=202, obj_mode="weight")[:1]
                        for _, w3, w4_min, dL4, y1_3, y2_3 in s4_list:
                            hb[4].append({
                                "w": w0 + w1 + w2 + w3, "weights": [w0, w1, w2, w3],
                                "states": [(delta, 0), (mw0, delta), (dL2, mw0), (dL3, dL2), (dL4, dL3)],
                                "yp": [(y1_0, y2_0), (y1_1, y2_1), (y1_2, y2_2), (y1_3, y2_3)]
                            })

        for k in (1, 2, 3, 4):
            hb[k].sort(key=lambda d: d["w"])
            hb[k] = hb[k][:5]

        # Combine backward half-branch b (len kb) + 0-weight round + forward half-branch f (len kf)
        # Total core rounds r_m = kb + 1 + kf
        for kb in (1, 2, 3, 4):
            for kf in (1, 2, 3, 4):
                if not hb[kb] or not hb[kf]:
                    continue
                r_m = kb + 1 + kf
                for b in hb[kb][:2]:
                    for f in hb[kf][:2]:
                        p = b["w"] + f["w"]
                        if p >= 127:
                            continue
                        # Record best core
                        if r_m not in best_cores or p < best_cores[r_m]["p"]:
                            best_cores[r_m] = {
                                "r_m": r_m, "p": p, "delta": delta,
                                "weights": list(reversed(b["weights"])) + [0] + list(f["weights"]),
                                "b_end": b["states"][-1], "f_end": f["states"][-1],
                                "b_states": b["states"], "f_states": f["states"],
                                "b_yp": b["yp"], "f_yp": f["yp"],
                            }

                        # Evaluate Parallel Partitioning D-MITM: r_in = 1 (PP, |k_in|=0) + r_m + r_out in {1, 2}
                        dL_out = f["states"][-1][0]
                        for r_out in (1, 2):
                            kout, n5, n19 = exact_kout_bits(dL_out, r_out)
                            # With PP on r_in=1:
                            # Data D = 2^(max(p, 64) + 1)
                            # Time T_match = 2^(max(p, 64) + kout)
                            # Time T_rec   = 2^(128 + p)
                            # Memory M = 2^64 (store one coset of 2^64 ciphertexts)
                            p_eff = max(p, 64)
                            D_exp = p_eff + 1
                            T_match = p_eff + kout
                            T_rec = 128 + p
                            T_exp = max(T_match, T_rec)
                            if D_exp < 128 and T_exp < 256:
                                tot_R = 1 + r_m + r_out
                                cand = {
                                    "R": tot_R, "config": f"1_PP + {r_m} + {r_out}",
                                    "p": p, "k_in": 0, "k_out": kout, "n5": n5, "n19": n19,
                                    "D": D_exp, "T": T_exp, "T_match": T_match, "T_rec": T_rec, "M": 64,
                                    "delta": f"{delta:016x}",
                                    "weights": list(reversed(b["weights"])) + [0] + list(f["weights"]),
                                    "b_states": [(f"{x:016x}", f"{y:016x}") for x, y in b["states"]],
                                    "f_states": [(f"{x:016x}", f"{y:016x}") for x, y in f["states"]],
                                    "b_yp": [(f"{x:016x}", f"{y:016x}") for x, y in b["yp"]],
                                    "f_yp": [(f"{x:016x}", f"{y:016x}") for x, y in f["yp"]],
                                }
                                if tot_R not in best_attacks or (cand["T"], cand["D"]) < (best_attacks[tot_R]["T"], best_attacks[tot_R]["D"]):
                                    best_attacks[tot_R] = cand

    print(f"  Best differential cores ({order}):")
    for rm in sorted(best_cores):
        c = best_cores[rm]
        print(f"    {rm}R core: p={c['p']:3d}  weights={c['weights']}  delta={c['delta']:016x}")
    print(f"  Best H-independent D-MITM attacks ({order}):")
    for R in sorted(best_attacks):
        a = best_attacks[R]
        print(f"    {R:2d}R ({a['config']:12s}): p={a['p']:3d}, |k_in|={a['k_in']}, |k_out|={a['k_out']:3d} (n5={a['n5']},n19={a['n19']}) => D=2^{a['D']}, T=2^{a['T']} (match=2^{a['T_match']}, rec=2^{a['T_rec']}), M=2^{a['M']}")

    return best_attacks

if __name__ == "__main__":
    all_res = {}
    for order in ("fig", "code"):
        all_res[order] = search_deep(order)
    with open("best_dmitm_256.json", "w") as f:
        json.dump(all_res, f, indent=2)
    print("\nSaved best_dmitm_256.json")
