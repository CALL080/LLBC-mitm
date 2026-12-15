#!/usr/bin/env python3
"""
Witness 4 (System B): LLBC-128-256 (code) 10R Collapse-Free Diff-MITM Outer-Round Recovery Across 5 H Completions.
Targets the surviving 10R code collapse-free Diff-MITM (1_PP + 7 + 2, delta=0x4, p=106, [18,31,4,0,4,31,18], 0/100 dead keys).
Plants the verified 7R differential core at boundaries (X_1, X_1') and (X_8, X_8'), and executes live outer-round
r_in=1 (PP coset + hi_0 recovery) and r_out=2 (k_out 12-bit reduced-key-space recovery + null control) across 5 H completions.
"""

import json
import os
import random
import sys
import time
import numpy as np

from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from llbc_core import RC256, round_constant
from llbc_core import S1, S2, MASK64, rotl64, apply_sbox64, mixword, round_dec, build_mat64
from verify_all_256 import (
    B1, B2, make_H_completions, key_schedule_256, enc_256_subkeys, reconstruct_and_verify_core
)


def build_sbox_sols(sbox):
    sols = {}
    for x in range(16):
        for dx in range(16):
            dy = sbox[x] ^ sbox[x ^ dx]
            sols.setdefault((dx, dy), []).append(x)
    return sols


def build_gf2_pseudoinv_rank63(M):
    """
    For 64x64 GF(2) matrix M of rank 63 (MixWord B has 1-dim kernel = all-ones),
    build a right-pseudoinverse R (64x64) and kernel vector k_vec such that
    for any y in Im(M), the two solutions to M*x = y are x0 = R*y and x0 ^ k_vec.
    """
    n = M.shape[0]
    aug = np.hstack([M.copy() % 2, np.eye(n, dtype=np.uint8)])
    piv_cols = []
    row = 0
    for col in range(n):
        piv = None
        for r in range(row, n):
            if aug[r, col]:
                piv = r
                break
        if piv is None:
            continue
        if piv != row:
            aug[[row, piv]] = aug[[piv, row]]
        for r in range(n):
            if r != row and aug[r, col]:
                aug[r] ^= aug[row]
        piv_cols.append((row, col))
        row += 1
    assert len(piv_cols) == 63, f"Expected rank 63 for MixWord B, got {len(piv_cols)}"
    free_col = next(c for c in range(n) if c not in {pc for _, pc in piv_cols})
    # Kernel vector
    k_vec = 1 << free_col
    for r, pc in piv_cols:
        if aug[r, free_col]:
            k_vec |= (1 << pc)
    # Build row masks for particular solution x0 (with bit free_col = 0)
    pinv_rows = [0] * n
    for r, pc in piv_cols:
        rm = 0
        for j in range(n):
            if aug[r, n + j]:
                rm |= (1 << j)
        pinv_rows[pc] = rm
    return pinv_rows, k_vec


def mat_mul_int64(row_masks, x):
    out = 0
    for i, rm in enumerate(row_masks):
        if (rm & x).bit_count() & 1:
            out |= (1 << i)
    return out


def compute_Cp_from_kout_code(C_in, hi_last, lo_last_eff, lo_hi_eff, dL_out, dR_out, R_tot=10):
    """2-round outer decryption/re-encryption check in code order (ML=S1(L<<<5), MR=S2(T<<<19))."""
    LR, RR = C_in
    L_m1, R_m1_nokey = round_dec(LR, RR, 0, hi_last, round_constant(RC256, R_tot - 1), B1, B2, "code")
    T_m2 = R_m1_nokey ^ lo_last_eff
    L_m2 = R_m1_nokey ^ lo_hi_eff ^ round_constant(RC256, R_tot - 2)
    T_m2p = T_m2 ^ dL_out
    L_m2p = L_m2 ^ dL_out
    dmw_m2 = (
        mixword(apply_sbox64(rotl64(L_m2, B1), S1), apply_sbox64(rotl64(T_m2, B2), S2), B1, B2)
        ^ mixword(apply_sbox64(rotl64(L_m2p, B1), S1), apply_sbox64(rotl64(T_m2p, B2), S2), B1, B2)
    )
    dL_m1 = dR_out ^ dmw_m2
    dR_m1 = dL_out
    L_m1p = L_m1 ^ dL_m1
    T_m1 = RR
    T_m1p = RR ^ dL_m1
    dmw_m1 = (
        mixword(apply_sbox64(rotl64(L_m1, B1), S1), apply_sbox64(rotl64(T_m1, B2), S2), B1, B2)
        ^ mixword(apply_sbox64(rotl64(L_m1p, B1), S1), apply_sbox64(rotl64(T_m1p, B2), S2), B1, B2)
    )
    return (LR ^ dR_m1 ^ dmw_m1, RR ^ dL_m1)


def main():
    t0 = time.time()
    with open(str(_REPO_ROOT / "specs" / "best_dmitm_256.json")) as f:
        specs = json.load(f)
    atk10 = specs["code"]["10"]
    states, _, rws = reconstruct_and_verify_core(atk10, "code")
    dL_in, dR_in = states[0]
    dL_out, dR_out = states[-1]
    R_tot = atk10["R"]
    assert R_tot == 10 and atk10["p"] == sum(rws) == 106

    # Active masks for r_out = 2
    n5_mask_rot = sum(0xF << (4 * n) for n in range(16) if (rotl64(dL_out, B1) >> (4 * n)) & 0xF)
    n19_mask_rot = sum(0xF << (4 * n) for n in range(16) if (rotl64(dL_out, B2) >> (4 * n)) & 0xF)
    mask_lo_hi = rotl64(n5_mask_rot, 64 - B1)
    mask_lo = rotl64(n19_mask_rot, 64 - B2)
    assert bin(mask_lo_hi).count("1") == 4 * atk10["n5"] and bin(mask_lo).count("1") == 4 * atk10["n19"]

    # Pick 4 active bit positions from each of the 3 k_out components (total 12 unknown bits)
    bits_hi_last = [0, 1, 2, 3]
    bits_lo_last = [i for i in range(64) if (mask_lo >> i) & 1][:4]
    bits_lohi = [i for i in range(64) if (mask_lo_hi >> i) & 1][:4]

    def bits_to_mask(blist):
        return sum(1 << b for b in blist)

    def scatter(val4, blist):
        out = 0
        for j, b in enumerate(blist):
            if (val4 >> j) & 1:
                out |= (1 << b)
        return out

    m_hi_unk = bits_to_mask(bits_hi_last)
    m_lo_unk = bits_to_mask(bits_lo_last)
    m_lohi_unk = bits_to_mask(bits_lohi)

    # Precompute B pseudoinverse (rank 63) + kernel vector for r_in = 1 hi_0 recovery in code order
    MB = build_mat64(lambda x: x ^ rotl64(x, B1 + B2) ^ rotl64(x, 2 * B1 + B2) ^ rotl64(x, 2 * B1 + 2 * B2))
    MB_pinv_rows, MB_ker = build_gf2_pseudoinv_rank63(MB)
    SOL2 = build_sbox_sols(S2)

    dR_in_rot19 = rotl64(dR_in, B2)
    active_hi0_nibs = [n for n in range(16) if (dR_in_rot19 >> (4 * n)) & 0xF]

    H_list = make_H_completions()
    rng = random.Random(2026121504)
    trials_per_H = 20
    total_trials = len(H_list) * trials_per_H

    pp_coset_ok = 0
    rin_hi0_true_retained = 0
    rin_log2_cands_list = []

    rout_true_retained = 0
    rout_wrong_hi_surv = 0
    rout_ddt_equiv_surv = 0
    rout_wrong_8_surv = 0
    rout_wrong_tested = 0

    null_true_matched = 0
    null_128_surv = 0
    null_tested = 0
    per_H_stats = {}

    print("=== WITNESS 4: LLBC-128-256 (code) 10R Collapse-Free Diff-MITM Across 5 H Completions ===")
    for name, H_func, _ in H_list:
        h_rin_ok = 0
        h_rout_ok = 0
        h_wrong_hi = 0
        h_ddt_equiv = 0
        h_null_128 = 0
        for _ in range(trials_per_H):
            kp0, kp1 = rng.getrandbits(128), rng.getrandbits(128)
            sk, _ = key_schedule_256(kp0, kp1, R_tot, H_func, rc0=RC256)

            # Plant right pair at input of Round 1
            L1, R1 = rng.getrandbits(64), rng.getrandbits(64)
            L0, R0 = round_dec(L1, R1, sk[0][0], sk[0][1], RC256, B1, B2, "code")
            L0p, R0p = round_dec(L1 ^ dL_in, R1 ^ dR_in, sk[0][0], sk[0][1], RC256, B1, B2, "code")

            # Phase A: r_in = 1 Parallel Partitioning + hi_0 DDT recovery (code order: B(dS2) = rhs)
            if (L0 ^ L0p) == dR_in:
                pp_coset_ok += 1
            s1_0 = apply_sbox64(rotl64(L0, B1), S1)
            s1_0p = apply_sbox64(rotl64(L0p, B1), S1)
            rhs = (R0 ^ R0p) ^ dL_in ^ mixword(s1_0 ^ s1_0p, 0, B1, B2)
            dS2_0 = mat_mul_int64(MB_pinv_rows, rhs)
            T0_true_rot = rotl64(L0 ^ sk[0][1] ^ RC256, B2)

            # Test the two rank-63 preimages dS2_0 and dS2_0 ^ MB_ker
            matched_branch = False
            branch_cands = []
            for dS2 in (dS2_0, dS2_0 ^ MB_ker):
                valid_branch = True
                true_in_branch = True
                log2_cands = 0.0
                for n in range(16):
                    dx = (dR_in_rot19 >> (4 * n)) & 0xF
                    dy = (dS2 >> (4 * n)) & 0xF
                    if dx == 0:
                        if dy != 0:
                            valid_branch = False
                            break
                    else:
                        xs = SOL2.get((dx, dy), [])
                        if not xs:
                            valid_branch = False
                            break
                        if ((T0_true_rot >> (4 * n)) & 0xF) not in xs:
                            true_in_branch = False
                        log2_cands += np.log2(len(xs))
                if valid_branch:
                    branch_cands.append(log2_cands)
                    if true_in_branch:
                        matched_branch = True

            if matched_branch:
                rin_hi0_true_retained += 1
                h_rin_ok += 1
            if branch_cands:
                # Total candidates across valid rank-63 branches
                tot_c = sum(2.0 ** c for c in branch_cands)
                rin_log2_cands_list.append(float(np.log2(tot_c)))

            # Plant right pair at Round 8 -> encrypt 2 outer rounds (8, 9) to (C, C')
            L8, R8 = rng.getrandbits(64), rng.getrandbits(64)
            C = enc_256_subkeys(L8, R8, sk[R_tot - 2:], "code", rc0=round_constant(RC256, R_tot - 2))
            Cp = enc_256_subkeys(L8 ^ dL_out, R8 ^ dR_out, sk[R_tot - 2:], "code", rc0=round_constant(RC256, R_tot - 2))

            # Null wrong pair (random difference at Round 8)
            d_rand_L = rng.getrandbits(64) ^ 1
            d_rand_R = rng.getrandbits(64)
            Cp_null = enc_256_subkeys(L8 ^ d_rand_L, R8 ^ d_rand_R, sk[R_tot - 2:], "code", rc0=round_constant(RC256, R_tot - 2))

            # Randomize all inactive bits of lo_9 and lo_9^hi_8 to prove invariance
            r_a, r_b = rng.getrandbits(64), rng.getrandbits(64)
            hi_last_true = sk[R_tot - 1][1]
            lo_last_true_eff = (sk[R_tot - 1][0] & mask_lo) | (r_a & ~mask_lo)
            lohi_true_eff = ((sk[R_tot - 1][0] ^ sk[R_tot - 2][1]) & mask_lo_hi) | (r_b & ~mask_lo_hi)

            hi_base = hi_last_true & ~m_hi_unk
            lo_base = lo_last_true_eff & ~m_lo_unk
            lohi_base = lohi_true_eff & ~m_lohi_unk

            t_a = sum(((hi_last_true >> b) & 1) << j for j, b in enumerate(bits_hi_last))
            t_b = sum(((lo_last_true_eff >> b) & 1) << j for j, b in enumerate(bits_lo_last))
            t_c = sum(((lohi_true_eff >> b) & 1) << j for j, b in enumerate(bits_lohi))

            # Phase B: Enumerate all 2^12 = 4,096 candidates of (hi_9[4b], lo_9[4b], (lo_9^hi_8)[4b])
            for a in range(16):
                hi_c = hi_base | scatter(a, bits_hi_last)
                for b in range(16):
                    lo_c = lo_base | scatter(b, bits_lo_last)
                    for c in range(16):
                        lohi_c = lohi_base | scatter(c, bits_lohi)
                        Cp_calc = compute_Cp_from_kout_code(C, hi_c, lo_c, lohi_c, dL_out, dR_out, R_tot)
                        is_true = (a == t_a and b == t_b and c == t_c)
                        if is_true:
                            if Cp_calc == Cp:
                                rout_true_retained += 1
                                h_rout_ok += 1
                            if Cp_calc == Cp_null:
                                null_true_matched += 1
                        else:
                            rout_wrong_tested += 1
                            if Cp_calc == Cp:
                                if a != t_a:
                                    rout_wrong_hi_surv += 1
                                    h_wrong_hi += 1
                                else:
                                    rout_ddt_equiv_surv += 1
                                    h_ddt_equiv += 1
                            if ((Cp_calc[0] ^ Cp[0]) & 0xFF) == 0:
                                rout_wrong_8_surv += 1
                        null_tested += 1
                        if Cp_calc == Cp_null:
                            null_128_surv += 1
                            h_null_128 += 1

        per_H_stats[name] = {
            "trials": trials_per_H,
            "rin_hi0_retained": h_rin_ok,
            "rout_kout_retained": h_rout_ok,
            "rout_wrong_hi9_surv": h_wrong_hi,
            "rout_ddt_equiv_1pair_surv": h_ddt_equiv,
            "null_128_surv": h_null_128,
        }
        print(f"  {name:8s}: r_in hi_0={h_rin_ok}/{trials_per_H}, r_out k_out={h_rout_ok}/{trials_per_H}, "
              f"wrong_hi9={h_wrong_hi}/{trials_per_H*3840}, ddt_equiv_1pair={h_ddt_equiv}/{trials_per_H*255}, "
              f"null={h_null_128}/{trials_per_H*4096}")

    elapsed = time.time() - t0
    tot_wrong_128 = rout_wrong_hi_surv + rout_ddt_equiv_surv
    wrong_128_filter = 1.0 - (tot_wrong_128 / rout_wrong_tested)
    wrong_hi_filter = 1.0 - (rout_wrong_hi_surv / (total_trials * 15 * 256))
    wrong_8_filter = 1.0 - (rout_wrong_8_surv / rout_wrong_tested)
    avg_hi0_log2 = float(np.mean(rin_log2_cands_list))
    active_hi0_bits = 4 * len(active_hi0_nibs)

    summary = {
        "witness": "Witness 4 (System B): LLBC-128-256 (code) 10R Collapse-Free Diff-MITM Outer-Round Recovery",
        "cipher": "LLBC-128-256 (5,19) code (FULL 128-bit block, FULL 256-bit key, Proposal Paper KS)",
        "rounds": 10,
        "config": "1_PP + 7 + 2 (delta=0x4, p=106, weights=[18,31,4,0,4,31,18], collapse-free 0/100 dead keys)",
        "core_weight": atk10["p"],
        "fits_codebook": atk10["p"] + 1 <= 128,
        "H_completions_tested": [name for name, _, _ in H_list],
        "reduced_key_space_disclosure": {
            "scope_note": "7R middle differential core is planted at boundaries (X_1,X_1') and (X_8,X_8'); outer r_in=1 and r_out=2 key recovery executed live.",
            "r_in_active_hi0_nibbles": len(active_hi0_nibs),
            "r_in_active_hi0_bits": active_hi0_bits,
            "r_out_full_k_out_bits": atk10["k_out"],
            "r_out_fixed_bits": atk10["k_out"] - 12,
            "r_out_guessed_bits": 12,
            "r_out_guessed_split": {"hi_9": 4, "lo_9_mask": 4, "lo9_xor_hi8_mask": 4},
            "r_out_search_space_size": 4096,
        },
        "extra_oracle_queries": 0,
        "total_trials": total_trials,
        "r_in_1_results": {
            "pp_coset_invariant_ok": f"{pp_coset_ok}/{total_trials}",
            "true_hi0_retained": f"{rin_hi0_true_retained}/{total_trials}",
            "avg_log2_hi0_ddt_candidates": round(avg_hi0_log2, 2),
            "avg_hi0_bits_filtered_from_1_pair": round(active_hi0_bits - avg_hi0_log2, 2),
        },
        "r_out_2_results": {
            "true_kout_retained": f"{rout_true_retained}/{total_trials}",
            "wrong_keys_tested": rout_wrong_tested,
            "wrong_hi9_surviving_128b": rout_wrong_hi_surv,
            "wrong_hi9_filter_rate": round(wrong_hi_filter, 6),
            "ddt_equiv_same_hi9_surviving_1pair": rout_ddt_equiv_surv,
            "avg_ddt_equiv_per_trial": round(rout_ddt_equiv_surv / total_trials, 2),
            "overall_128b_wrong_key_filter_rate_1pair": round(wrong_128_filter, 6),
            "wrong_keys_surviving_8b_partial": rout_wrong_8_surv,
            "empirical_8b_wrong_key_filter_rate": round(wrong_8_filter, 6),
            "theoretical_8b_wrong_key_filter_rate": round(1.0 - 1.0 / 256.0, 6),
        },
        "null_control_wrong_pair": {
            "true_key_matches": null_true_matched,
            "total_128b_survivors": null_128_surv,
            "total_candidates_tested": null_tested,
        },
        "per_H_stats": per_H_stats,
        "elapsed_sec": round(elapsed, 2),
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "witness_4_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[SUMMARY] r_in PP coset={pp_coset_ok}/{total_trials}, hi_0 retained={rin_hi0_true_retained}/{total_trials} "
          f"(avg {avg_hi0_log2:.2f}b / {active_hi0_bits}b active -> {active_hi0_bits - avg_hi0_log2:.2f}b filtered per pair)")
    print(f"          r_out k_out retained={rout_true_retained}/{total_trials} ({100*rout_true_retained/total_trials:.1f}%) | "
          f"wrong_hi9_surv={rout_wrong_hi_surv}/{total_trials*3840} ({100*wrong_hi_filter:.4f}% filtered) | "
          f"DDT-equiv 1-pair surv={rout_ddt_equiv_surv}/{total_trials*255} (avg {rout_ddt_equiv_surv/total_trials:.2f}/trial) | "
          f"overall 128b filter={100*wrong_128_filter:.4f}% | Null={null_128_surv}/{null_tested} | Time: {elapsed:.2f}s")
    assert pp_coset_ok == total_trials and rin_hi0_true_retained == total_trials
    assert rout_true_retained == total_trials and null_128_surv == 0
    assert wrong_128_filter >= 0.99, f"Expected >= 99% wrong-key filtering, got {100*wrong_128_filter:.4f}%"


if __name__ == "__main__":
    main()
