#!/usr/bin/env python3
"""
Task 2: Complete 12R LLBC-128-256 (fig) Feasibility Audit & Exact 11R/10R Complexity Verification.
Verifies:
  1. Exact key-bit counts (|k_in|, |k_out|), Data, Time (Matching + Recovery in full-round and S-box units),
     and Memory for 11R fig (1_PP+8+2), 10R fig (1_PP+7+2), 10R code (1_PP+7+2), and all 3 candidate
     12R fig architectures (1_PP+9+2, 2+8+2, 1_PP+8+3).
  2. Exact GF(2) rank of the 192-bit constraint system (k_out [128b], hi_0 [64b]) across all 4 linear H
     completions (H_zero, H_id, H_lin1, H_lin2) for 11R fig and 10R code.
  3. Exact S-box / full-round / GE-equivalent time complexity comparison vs 2^256 brute force.
"""
import os
import sys
import math
import json

from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from llbc_core import rotl64, gf2_rank
from verify_all_256 import make_H_completions, key_schedule_256, reconstruct_and_verify_core
import step5_deep_extend as s5

OUT_DIR = str(_REPO_ROOT / "results")
os.makedirs(OUT_DIR, exist_ok=True)
B1, B2 = 5, 19

def compute_exact_complexity(R, p, n5, n19, r_out=2, r_in_pp=True, k_in_bits=0):
    """
    Exact complexity in full-R-encryption equivalents and S-box evaluations.
    Each LLBC round has 32 4-bit S-boxes (16 S1 + 16 S2).
    """
    sboxes_per_enc = 32 * R
    if r_out == 2:
        k_out = 64 + 4 * n5 + 4 * n19
        # Inner loop (amortizing hi_{R-1} backward): 2*(n5+n19) S-boxes for R-2 diff + 32 S-boxes for R-1 fwd
        sboxes_per_match_step = 2 * (n5 + n19) + 32
    elif r_out == 3:
        k_out = 192 + 4 * n5 + 4 * n19
        sboxes_per_match_step = 2 * (n5 + n19) + 64
    else:
        k_out = 4 * n5
        sboxes_per_match_step = 2 * n5

    p_eff = max(p, 64) if r_in_pp else p
    D_log2 = p_eff + 1 if r_in_pp else p + 1 + k_in_bits
    M_log2 = 64 if r_in_pp else 0

    # Matching phase
    T_match_ops_log2 = p_eff + k_in_bits + k_out
    T_match_fullR_log2 = T_match_ops_log2 + math.log2(sboxes_per_match_step / sboxes_per_enc)
    T_match_sbox_log2 = T_match_ops_log2 + math.log2(sboxes_per_match_step)

    # Recovery phase (for linear H: rank(k_out, hi_0) = k_out + 64 -> 2^(p + k_out - 64) * 2^(256 - k_out - 64) = 2^(128 + p))
    # Each candidate verified by 1 full R-round encryption (or 2 rounds early-abort -> 2/R, conservative = 1.0 full R)
    T_rec_linH_fullR_log2 = 128 + p
    T_rec_linH_sbox_log2 = T_rec_linH_fullR_log2 + math.log2(sboxes_per_enc)

    # Total time in full-R equivalents: 2^T_match_fullR + 2^T_rec_linH_fullR
    mx = max(T_match_fullR_log2, T_rec_linH_fullR_log2)
    T_total_fullR_log2 = mx + math.log2(2**(T_match_fullR_log2 - mx) + 2**(T_rec_linH_fullR_log2 - mx))
    T_total_sbox_log2 = T_total_fullR_log2 + math.log2(sboxes_per_enc)
    bf_sbox_log2 = 256.0 + math.log2(sboxes_per_enc)

    return {
        "R": R, "p": p, "k_in": k_in_bits, "k_out": k_out, "n5": n5, "n19": n19,
        "D_log2": D_log2, "M_log2": M_log2,
        "sboxes_per_full_enc": sboxes_per_enc,
        "sboxes_per_match_step": sboxes_per_match_step,
        "T_match_ops_log2": round(T_match_ops_log2, 3),
        "T_match_fullR_log2": round(T_match_fullR_log2, 3),
        "T_rec_linH_fullR_log2": round(T_rec_linH_fullR_log2, 3),
        "T_total_fullR_log2": round(T_total_fullR_log2, 3),
        "T_total_sbox_log2": round(T_total_sbox_log2, 3),
        "BF_256_sbox_log2": round(bf_sbox_log2, 3),
        "margin_vs_256_bits": round(256.0 - T_total_fullR_log2, 3),
        "feasible_sk_cp": bool(D_log2 < 128 and T_total_fullR_log2 < 256.0),
    }

def check_kout_hi0_rank(R, dL_out, dR_in=None):
    """Verify exact GF(2) rank of (hi_0 [64b], hi_{R-1} [64b], mask_lo [4*n19], mask_lo_hi [4*n5]) across all linear H.
    Also reports active-only hi_0 rank if dR_in is provided."""
    n5_mask_rot = sum(0xF << (4*n) for n in range(16) if (rotl64(dL_out, B1) >> (4*n)) & 0xF)
    n19_mask_rot = sum(0xF << (4*n) for n in range(16) if (rotl64(dL_out, B2) >> (4*n)) & 0xF)
    mask_lo_hi = rotl64(n5_mask_rot, 64 - B1)
    mask_lo = rotl64(n19_mask_rot, 64 - B2)
    bits_lo = [b for b in range(64) if (mask_lo >> b) & 1]
    bits_lo_hi = [b for b in range(64) if (mask_lo_hi >> b) & 1]
    total_eqs = 64 + 64 + len(bits_lo) + len(bits_lo_hi)

    active_hi0_bits = None
    if dR_in is not None:
        m5_in = sum(0xF << (4*n) for n in range(16) if (rotl64(dR_in, B1) >> (4*n)) & 0xF)
        m19_in = sum(0xF << (4*n) for n in range(16) if (rotl64(dR_in, B2) >> (4*n)) & 0xF)
        hi0_active_mask = rotl64(m5_in, 64 - B1) | rotl64(m19_in, 64 - B2)
        active_hi0_bits = [b for b in range(64) if (hi0_active_mask >> b) & 1]

    ranks = {}
    for name, H_func, is_lin in make_H_completions():
        if not is_lin:
            continue
        M = np.zeros((total_eqs, 256), dtype=np.uint8)
        M_act = np.zeros((len(active_hi0_bits) + 64 + len(bits_lo) + len(bits_lo_hi), 256), dtype=np.uint8) if active_hi0_bits is not None else None
        for col in range(256):
            kp0 = (1 << col) if col < 128 else 0
            kp1 = (1 << (col - 128)) if col >= 128 else 0
            sk, _ = key_schedule_256(kp0, kp1, R, H_func, rc0=0)
            hi0 = sk[0][1]
            hi_last = sk[R - 1][1]
            lo_last = sk[R - 1][0]
            lo_hi = sk[R - 1][0] ^ sk[R - 2][1]
            row = 0
            for b in range(64):
                M[row, col] = (hi0 >> b) & 1; row += 1
            for b in range(64):
                M[row, col] = (hi_last >> b) & 1; row += 1
            for b in bits_lo:
                M[row, col] = (lo_last >> b) & 1; row += 1
            for b in bits_lo_hi:
                M[row, col] = (lo_hi >> b) & 1; row += 1
            if M_act is not None:
                ra = 0
                for b in active_hi0_bits:
                    M_act[ra, col] = (hi0 >> b) & 1; ra += 1
                for b in range(64):
                    M_act[ra, col] = (hi_last >> b) & 1; ra += 1
                for b in bits_lo:
                    M_act[ra, col] = (lo_last >> b) & 1; ra += 1
                for b in bits_lo_hi:
                    M_act[ra, col] = (lo_hi >> b) & 1; ra += 1
        rk = gf2_rank(M)
        entry = {"eqs": total_eqs, "rank": rk, "remaining_key_bits": 256 - rk}
        if M_act is not None:
            rk_act = gf2_rank(M_act)
            entry["active_hi0_bits"] = len(active_hi0_bits)
            entry["active_hi0_eqs"] = M_act.shape[0]
            entry["active_hi0_rank"] = rk_act
        ranks[name] = entry
    return ranks

if __name__ == "__main__":
    with open(str(_REPO_ROOT / "specs" / "best_11r_fig.json")) as f:
        atk11_fig = json.load(f)
    with open(str(_REPO_ROOT / "specs" / "best_dmitm_256.json")) as f:
        all_dmitm = json.load(f)
    atk10_fig = all_dmitm["fig"]["10"]
    atk10_code = all_dmitm["code"]["10"]

    s11_fig, _, _ = reconstruct_and_verify_core(atk11_fig, "fig")
    s10_fig, _, _ = reconstruct_and_verify_core(atk10_fig, "fig")
    s10_code, _, _ = reconstruct_and_verify_core(atk10_code, "code")

    print("=== 1. Exact Full-Round / S-box Complexity Audit (10R & 11R candidate costs only) ===", flush=True)
    c11_fig = compute_exact_complexity(11, atk11_fig["p"], atk11_fig["n5"], atk11_fig["n19"], r_out=2, r_in_pp=True)
    c10_fig = compute_exact_complexity(10, atk10_fig["p"], atk10_fig["n5"], atk10_fig["n19"], r_out=2, r_in_pp=True)
    c10_code = compute_exact_complexity(10, atk10_code["p"], atk10_code["n5"], atk10_code["n19"], r_out=2, r_in_pp=True)
    for name, c in [("11R fig  (1_PP+8+2)", c11_fig), ("10R fig  (1_PP+7+2)", c10_fig), ("10R code (1_PP+7+2)", c10_code)]:
        print(f"  {name}: D=2^{c['D_log2']}, T_match={c['T_match_fullR_log2']} (ops=2^{c['T_match_ops_log2']}), T_rec={c['T_rec_linH_fullR_log2']}, T_tot=2^{c['T_total_fullR_log2']} (margin={c['margin_vs_256_bits']}b), M=2^{c['M_log2']}")

    print("\n=== 2. Exact GF(2) Rank Audit of (hi_0, k_out) across all 4 Linear H Completions ===", flush=True)
    ranks_10_fig = check_kout_hi0_rank(10, s10_fig[-1][0], s10_fig[0][1])
    ranks_11_fig = check_kout_hi0_rank(11, s11_fig[-1][0], s11_fig[0][1])
    ranks_10_code = check_kout_hi0_rank(10, s10_code[-1][0], s10_code[0][1])
    print("  10R fig :", ranks_10_fig)
    print("  11R fig :", ranks_11_fig)
    print("  10R code:", ranks_10_code)

    print("\n=== 3. Selected 12R LLBC-128-256 (fig) Feasibility Audit ===", flush=True)
    # Replay the four-round branch on both sides. Not a lower bound.
    p9=2*sum(atk11_fig['weights'][:4])
    _,nf,ns=s5.exact_kout_bits(s11_fig[0][1],2)
    c12_192 = compute_exact_complexity(12, p9, nf, ns, r_out=2, r_in_pp=True)
    # 3b) 2 + 8 + 2: exact active nibbles at input side dR_in of 8R fig core
    dL_in, dR_in = s11_fig[0]
    k_in_2r, in_n5, in_n19 = s5.exact_kout_bits(dR_in, 2)
    c12_282_std = compute_exact_complexity(12, atk11_fig["p"], atk11_fig["n5"], atk11_fig["n19"], r_out=2, r_in_pp=False, k_in_bits=k_in_2r)
    # Optimistic hypothetical 2+8+2 where r_in=2 somehow saves 64b of hi_0 AND uses sparser reversed core (n5=7,n19=9 -> k_in=64)
    c12_282_opt = compute_exact_complexity(12, atk11_fig["p"], atk11_fig["n5"], atk11_fig["n19"], r_out=2, r_in_pp=True, k_in_bits=64)
    # 3c) 1_PP + 8 + 3: exact k_out(3R) on 11R fig core (n5=7, n19=9 -> k_out=256) and theoretical min (n5=1, n19=1 -> k_out=200)
    c12_183_actual = compute_exact_complexity(12, atk11_fig["p"], atk11_fig["n5"], atk11_fig["n19"], r_out=3, r_in_pp=True)
    c12_183_min = compute_exact_complexity(12, atk11_fig["p"], 1, 1, r_out=3, r_in_pp=True)

    for name, c in [
        (f"12R fig (1_PP+9+2, p9={p9})     ", c12_192),
        (f"12R fig (2+8+2 std, kin={k_in_2r})   ", c12_282_std),
        ("12R fig (2+8+2 opt-LB, kin=64) ", c12_282_opt),
        ("12R fig (1_PP+8+3 actual)      ", c12_183_actual),
        ("12R fig (1_PP+8+3 theo-min)    ", c12_183_min),
    ]:
        print(f"  {name}: |k_in|={c['k_in']:3d}, |k_out|={c['k_out']:3d}, D=2^{c['D_log2']}, T_tot=2^{c['T_total_fullR_log2']}, feasible={c['feasible_sk_cp']}")

    report = {
        "p9_replay":p9, "candidate_costs": {"11R_fig": c11_fig, "10R_fig": c10_fig, "10R_code": c10_code},
        "linear_H_rank_audit": {"10R_fig": ranks_10_fig, "11R_fig": ranks_11_fig, "10R_code": ranks_10_code},
        "12R_fig_audit": {
            "1_PP_9_2_replay": c12_192,
            "2_8_2_standard": {**c12_282_std, "dR_in_n5": in_n5, "dR_in_n19": in_n19},
            "2_8_2_optimistic_lb": c12_282_opt,
            "1_PP_8_3_actual": c12_183_actual,
            "1_PP_8_3_theoretical_min": c12_183_min,
        },
    }
    out_path = os.path.join(OUT_DIR, "audit_12r_and_complexity.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)
