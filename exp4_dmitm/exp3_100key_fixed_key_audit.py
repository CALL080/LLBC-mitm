#!/usr/bin/env python3
"""
Task 3: 100-Key Empirical Fixed-Key Contrast Audit: LLBC-128-128 (3,19) vs LLBC-128-256 (5,19).
Measures empirical 3R single-nibble [w, 0, w] differential probability over 100 random master keys
(and across all 5 H completions for (5,19), 20 keys each = 100 keys total) for:
  - LLBC-128-128 (3,19) fig & code (b2 - b1 = 16 == 0 mod 4 -> severe fixed-key collapse)
  - LLBC-128-256 (5,19) fig & code (b2 - b1 = 14 == 2 mod 4 -> no nibble-alignment collapse)
  - Plus the actual 11R-fig 3R middle sub-trail (delta=0x6, [6,0,6], p=12) on (5,19)
  - Plus Null controls (random input difference) for every single variant.
Also verifies exact algebraic 1-round joint-DDT fixed-key survival fraction over all 16 key nibbles.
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
from llbc_core import RC128, RC256, round_constant
from llbc_core import S1, S2, MASK64, rotl64, mixword, key_schedule_128, round_enc
from verify_all_256 import make_H_completions, key_schedule_256

OUT_DIR = str(_REPO_ROOT / "results")
os.makedirs(OUT_DIR, exist_ok=True)

S1_NP = np.array(S1, dtype=np.uint64)
S2_NP = np.array(S2, dtype=np.uint64)

def rotl64_np(x, r):
    r %= 64
    if r == 0:
        return x
    return (x << np.uint64(r)) | (x >> np.uint64(64 - r))

def apply_sbox64_np(x, sbox_np):
    out = np.zeros_like(x, dtype=np.uint64)
    for i in range(16):
        nib = (x >> np.uint64(4 * i)) & np.uint64(0xF)
        out |= sbox_np[nib] << np.uint64(4 * i)
    return out

def mixword_np(ml, mr, b1, b2):
    a_part = rotl64_np(ml, 2*b1 + b2) ^ rotl64_np(ml, b1 + 2*b2) ^ rotl64_np(ml, 2*b1 + 2*b2)
    b_part = mr ^ rotl64_np(mr, b1 + b2) ^ rotl64_np(mr, 2*b1 + b2) ^ rotl64_np(mr, 2*b1 + 2*b2)
    return a_part ^ b_part

def enc_3r_np(L, R, subkeys, b1, b2, order, rc0=None):
    if rc0 is None: rc0 = RC128 if b1 == 3 else RC256
    for t in range(3):
        lo, hi = np.uint64(subkeys[t][0]), np.uint64(subkeys[t][1])
        rc = np.uint64(round_constant(rc0, t))
        T = L ^ hi ^ rc
        if order == "fig":
            ml = apply_sbox64_np(rotl64_np(T, b2), S2_NP)
            mr = apply_sbox64_np(rotl64_np(L, b1), S1_NP)
        else:
            ml = apply_sbox64_np(rotl64_np(L, b1), S1_NP)
            mr = apply_sbox64_np(rotl64_np(T, b2), S2_NP)
        L_next = R ^ lo ^ mixword_np(ml, mr, b1, b2)
        L, R = L_next, T
    return L, R

def compute_ddt(sbox):
    ddt = np.zeros((16, 16), dtype=int)
    for x in range(16):
        for dx in range(16):
            ddt[dx, sbox[x] ^ sbox[x ^ dx]] += 1
    return ddt

DDT1 = compute_ddt(S1)
DDT2 = compute_ddt(S2)

def find_best_3r_single_nibble_trail(b1, b2, order, prefer_delta=None):
    """Find a clean min-weight [w0, 0, w0] 3R single-nibble sub-trail for (b1, b2, order)."""
    cands = []
    delta_list = [prefer_delta] if prefer_delta is not None else [rotl64(dx, 64 - b1) for dx in range(1, 16)]
    for delta in delta_list:
        in1 = rotl64(delta, b1)
        in2 = rotl64(delta, b2)
        nibs1 = [i for i in range(16) if (in1 >> (4*i)) & 0xF]
        nibs2 = [i for i in range(16) if (in2 >> (4*i)) & 0xF]
        if prefer_delta is None and (len(nibs1) != 1 or len(nibs2) != 1):
            continue
        # Pick min-weight DDT transition for each active nibble
        y1, w1 = 0, 0
        for i in nibs1:
            dx = (in1 >> (4*i)) & 0xF
            best_dy = int(np.argmax(DDT1[dx]))
            c = int(DDT1[dx, best_dy])
            w1 += {16: 0, 8: 1, 4: 2, 2: 3}[c]
            y1 |= best_dy << (4*i)
        y2, w2 = 0, 0
        for i in nibs2:
            dx = (in2 >> (4*i)) & 0xF
            best_dy = int(np.argmax(DDT2[dx]))
            c = int(DDT2[dx, best_dy])
            w2 += {16: 0, 8: 1, 4: 2, 2: 3}[c]
            y2 |= best_dy << (4*i)
        ml, mr = (y2, y1) if order == "fig" else (y1, y2)
        mw0 = mixword(ml, mr, b1, b2)
        w0 = w1 + w2
        cands.append((2 * w0, w0, delta, mw0, y1, y2, nibs1, nibs2))
    cands.sort(key=lambda x: x[0])
    p_theo, w0, delta, mw0, y1, y2, nibs1, nibs2 = cands[0]
    return {
        "p_theo": p_theo, "w0": w0, "delta": delta, "mw0": mw0,
        "d_in": (delta, mw0), "d_out": (mw0, delta),
        "y1": y1, "y2": y2, "nibs1": nibs1, "nibs2": nibs2,
    }

def algebraic_1r_fixed_key_collapse(b1, b2, delta, y1, y2):
    """
    Exact 1-round algebraic probability distribution over fixed key nibble(s) for single-nibble transitions.
    For (3,19) with aligned 1-nibble delta: S1(x)^S1(x^dx)=dy1 AND S2(x^k)^S2(x^k^dx)=dy2 share the SAME 4-bit x!
    """
    in1 = rotl64(delta, b1)
    in2 = rotl64(delta, b2)
    nibs1 = [i for i in range(16) if (in1 >> (4*i)) & 0xF]
    nibs2 = [i for i in range(16) if (in2 >> (4*i)) & 0xF]
    if len(nibs1) == 1 and len(nibs2) == 1:
        dx1 = (in1 >> (4*nibs1[0])) & 0xF
        dy1 = (y1 >> (4*nibs1[0])) & 0xF
        dx2 = (in2 >> (4*nibs2[0])) & 0xF
        dy2 = (y2 >> (4*nibs2[0])) & 0xF
        if (b2 - b1) % 4 == 0:
            # Exact same 4 bits of L enter S1 and S2!
            zero_k = 0
            counts = []
            for k in range(16):
                cnt = sum(1 for x in range(16)
                          if (S1[x] ^ S1[x ^ dx1]) == dy1 and (S2[x ^ k] ^ S2[x ^ k ^ dx2]) == dy2)
                counts.append(cnt)
                if cnt == 0:
                    zero_k += 1
            return {"mode": "aligned_4bit", "zero_k_1r": zero_k, "total_k": 16,
                    "zero_frac_1r": zero_k / 16.0, "expected_3r_zero_frac_indep": 1.0 - (1.0 - zero_k / 16.0)**2,
                    "counts_per_k": counts}
        else:
            # (5,19): b2 - b1 = 14 == 2 mod 4 -> only 2 bits overlap!
            # The 6 relevant bits of L are x6 in 0..63:
            # bits entering S1 are 4 bits, bits entering S2 are shifted by 2 bits (2 overlap, 2 free on each side)
            # Check exact count over all 64 values of the 6-bit window for each 4-bit key nibble k in 0..15
            # Find bit positions of nib1 in L and nib2 in L
            bits1 = [(4*nibs1[0] + j - b1) % 64 for j in range(4)]
            bits2 = [(4*nibs2[0] + j - b2) % 64 for j in range(4)]
            all_bits = sorted(set(bits1) | set(bits2))
            m = len(all_bits)
            pos1 = [all_bits.index(b) for b in bits1]
            pos2 = [all_bits.index(b) for b in bits2]
            zero_k = 0
            counts = []
            for k in range(16):
                cnt = 0
                for v in range(1 << m):
                    x1 = sum(((v >> pos1[j]) & 1) << j for j in range(4))
                    x2 = sum(((v >> pos2[j]) & 1) << j for j in range(4))
                    if (S1[x1] ^ S1[x1 ^ dx1]) == dy1 and (S2[x2 ^ k] ^ S2[x2 ^ k ^ dx2]) == dy2:
                        cnt += 1
                counts.append(cnt)
                if cnt == 0:
                    zero_k += 1
            return {"mode": f"misaligned_{len(set(bits1)&set(bits2))}bit_overlap", "window_bits": m,
                    "zero_k_1r": zero_k, "total_k": 16, "zero_frac_1r": zero_k / 16.0,
                    "expected_3r_zero_frac_indep": 1.0 - (1.0 - zero_k / 16.0)**2,
                    "counts_per_k": counts}
    return {"mode": "multi_nibble"}

def run_100key_audit(label, variant, b1, b2, order, trail, n_keys=100, n_pts=65536, seed=2026):
    t0 = time.time()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    H_list = make_H_completions()

    dL_in, dR_in = np.uint64(trail["d_in"][0]), np.uint64(trail["d_in"][1])
    dL_out, dR_out = np.uint64(trail["d_out"][0]), np.uint64(trail["d_out"][1])
    p_theo = trail["p_theo"]
    prob_theo = 2.0 ** (-p_theo)

    # Fixed random null difference
    dL_null = np.uint64(rng.getrandbits(64))
    dR_null = np.uint64(rng.getrandbits(64))

    probs = []
    hits_list = []
    null_hits_total = 0
    per_H_stats = {}

    for k_idx in range(n_keys):
        if variant == "128":
            k0, k1 = rng.getrandbits(64), rng.getrandbits(64)
            K = key_schedule_128(k0, k1, rounds=4)
            subkeys = [(K[t], K[t + 1]) for t in range(3)]
            h_name = "KS128_G"
        else:
            h_name, H_func, _ = H_list[k_idx % len(H_list)]
            kp0, kp1 = rng.getrandbits(128), rng.getrandbits(128)
            subkeys, _ = key_schedule_256(kp0, kp1, 3, H_func)

        L0 = np_rng.integers(0, 1 << 64, size=n_pts, dtype=np.uint64)
        R0 = np_rng.integers(0, 1 << 64, size=n_pts, dtype=np.uint64)

        cL1, cR1 = enc_3r_np(L0, R0, subkeys, b1, b2, order)
        cL2, cR2 = enc_3r_np(L0 ^ dL_in, R0 ^ dR_in, subkeys, b1, b2, order)
        hits = int(np.sum(((cL1 ^ cL2) == dL_out) & ((cR1 ^ cR2) == dR_out)))
        hits_list.append(hits)
        probs.append(hits / n_pts)

        # Null control (sample on first 20 keys x n_pts = 1.31M pairs per variant, or all 100 keys)
        cL3, cR3 = enc_3r_np(L0 ^ dL_null, R0 ^ dR_null, subkeys, b1, b2, order)
        null_hits_total += int(np.sum(((cL1 ^ cL3) == dL_out) & ((cR1 ^ cR3) == dR_out)))

        per_H_stats.setdefault(h_name, []).append(hits / n_pts)

    probs_arr = np.array(probs, dtype=float)
    zero_keys = int(np.sum(probs_arr == 0.0))
    mean_p = float(np.mean(probs_arr))
    med_p = float(np.median(probs_arr))
    min_p = float(np.min(probs_arr))
    max_p = float(np.max(probs_arr))
    alg = algebraic_1r_fixed_key_collapse(b1, b2, trail["delta"], trail["y1"], trail["y2"])

    dt = time.time() - t0
    print(f"[{label}] ({dt:.1f}s) p_theo=2^-{p_theo} ({prob_theo:.6e}), N={n_pts}/key x {n_keys} keys:")
    print(f"    Zero-prob keys : {zero_keys}/{n_keys} ({100*zero_keys/n_keys:.1f}%)  [algebraic 1R zero_k={alg.get('zero_k_1r')}/16, 3R indep pred={100*alg.get('expected_3r_zero_frac_indep',0):.1f}%]")
    print(f"    Mean emp prob  : {mean_p:.6e} (2^{np.log2(mean_p):.2f} vs theo 2^-{p_theo})")
    print(f"    Median / Min / Max: {med_p:.6e} / {min_p:.6e} / {max_p:.6e}")
    print(f"    Null control   : {null_hits_total}/{n_keys*n_pts} hits (0 expected)")
    if variant == "256":
        h_summary = {hn: {"keys": len(v), "zero_keys": int(sum(x == 0 for x in v)), "mean_prob": float(np.mean(v))}
                     for hn, v in per_H_stats.items()}
        print("    Per-H breakdown:", {hn: f"zero={d['zero_keys']}/{d['keys']}, mean={d['mean_prob']:.2e}" for hn, d in h_summary.items()})
    else:
        h_summary = {}

    return {
        "label": label, "variant": variant, "rotations": [b1, b2], "order": order,
        "delta_hex": f"{trail['delta']:016x}", "d_in": [f"{trail['d_in'][0]:016x}", f"{trail['d_in'][1]:016x}"],
        "d_out": [f"{trail['d_out'][0]:016x}", f"{trail['d_out'][1]:016x}"],
        "p_theo_bits": p_theo, "prob_theo": prob_theo,
        "n_keys": n_keys, "n_pts_per_key": n_pts, "total_pairs": n_keys * n_pts,
        "zero_prob_keys": zero_keys, "zero_prob_fraction": zero_keys / n_keys,
        "mean_emp_prob": mean_p, "mean_emp_log2": float(np.log2(mean_p)) if mean_p > 0 else None,
        "median_emp_prob": med_p, "min_emp_prob": min_p, "max_emp_prob": max_p,
        "null_hits": null_hits_total, "algebraic_1r_audit": alg, "per_H_breakdown": h_summary,
        "elapsed_s": round(dt, 2),
    }

if __name__ == "__main__":
    print("=== TASK 3: 100-Key Empirical Fixed-Key Contrast Audit: (3,19) vs (5,19) ===", flush=True)
    results = []

    # 1. LLBC-128-128 (3,19) fig & code (single-nibble aligned, p_theo=8 -> exp 256 hits/key at N=65536!)
    t_319_fig = find_best_3r_single_nibble_trail(3, 19, "fig")
    t_319_code = find_best_3r_single_nibble_trail(3, 19, "code")
    results.append(run_100key_audit("LLBC-128-128 (3,19) fig  [4,0,4]", "128", 3, 19, "fig", t_319_fig, n_keys=100, n_pts=65536, seed=1001))
    results.append(run_100key_audit("LLBC-128-128 (3,19) code [4,0,4]", "128", 3, 19, "code", t_319_code, n_keys=100, n_pts=65536, seed=1002))

    # 2. LLBC-128-256 (5,19) fig & code (single-nibble 1-bit delta=0x8 -> 1 nibble in S1 & 1 nibble in S2, p_theo=8!)
    t_519_fig = find_best_3r_single_nibble_trail(5, 19, "fig", prefer_delta=0x0000000000000008)
    t_519_code = find_best_3r_single_nibble_trail(5, 19, "code", prefer_delta=0x0000000000000008)
    results.append(run_100key_audit("LLBC-128-256 (5,19) fig  [4,0,4]", "256", 5, 19, "fig", t_519_fig, n_keys=100, n_pts=65536, seed=2001))
    results.append(run_100key_audit("LLBC-128-256 (5,19) code [4,0,4]", "256", 5, 19, "code", t_519_code, n_keys=100, n_pts=65536, seed=2002))

    # 3. Actual 11R-fig 3R middle sub-trail (delta=0x6, [6,0,6], p_theo=12 -> exp 16 hits/key at N=65536)
    t_519_11r = find_best_3r_single_nibble_trail(5, 19, "fig", prefer_delta=0x0000000000000006)
    results.append(run_100key_audit("LLBC-128-256 (5,19) fig 11R-mid [6,0,6]", "256", 5, 19, "fig", t_519_11r, n_keys=100, n_pts=65536, seed=2003))

    out_path = os.path.join(OUT_DIR, "fixed_key_100key_audit.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)
