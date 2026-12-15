#!/usr/bin/env python3
"""
Witness 4 (System B): Live Outer-Round Key-Recovery Phase for 11R Diff-MITM + Parallel Partitioning
Target: LLBC-128-256 (b1=5, b2=19, fig order), 11-Round Diff-MITM (1_PP + 8 + 2, p=126, k_in=0, k_out=128)
  - Note on Scope (Two-Part Execution Disclosure):
      The 8-round differential core has exact DDT probability 2^{-126} (verified algebraically
      and via 3R middle sub-trail empirical sampling in exp4_256/verify_all_256.py), which is
      computationally infeasible to trigger by random encryption. This witness tests the EXACT
      outer-round key-recovery phase (r_in=1 Parallel Partitioning + r_out=2 outer-round recovery)
      on planted right pairs across all 5 distinct H completions (H_zero, H_id, H_lin1, H_lin2, H_nonlin).
  - Phase A (r_in = 1 Parallel Partitioning & hi_0 Recovery):
      From 1 right pair (P, P') with (L_1^L_1', R_1^R_1') = (dL_in, dR_in):
        1. Checks coset invariant L_0 ^ L_0' == dR_in (0 key bits).
        2. Applies exact A^{-1} to recover dS2((L_0^hi_0^rc_0)<<<19) and solves S2 DDT per active nibble,
           verifying 100% true-hi_0 retention across all 5 H completions.
  - Phase B (r_out = 2 Outer-Round k_out Recovery):
      Full k_out = 128 active bits: hi_10 (64b) + lo_10[mask_lo] (36b, n19=9) + (lo_10^hi_9)[mask_lo_hi] (28b, n5=7).
      Reduced-Key-Space Setup (FULL 128-bit block, FULL 256-bit key):
        Fixed bits   : 116 bits of k_out
        Guessed bits :  12 bits of k_out (4b of hi_10 + 4b of lo_10[mask_lo] + 4b of (lo_10^hi_9)[mask_lo_hi])
        Search space : 2^12 = 4,096 candidates per right pair (0 extra oracle queries)
      Measures:
        - True-key retention (100/100 across 5 H x 20 keys)
        - Exact 128-bit wrong-key filter rate on 1 right pair (separating wrong-hi_10 survivors [0]
          from exact Round-9 S-box DDT-equivalent nibble collisions [S(x)^S(x^dx) symmetry])
        - 8-bit partial-match wrong-key filter rate (expected 99.61%, 1 - 2^{-8})
        - Null control (wrong pair with random X_9^X_9'): 0/100 true-key matches, 0/409,600 survivors.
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


def invert_gf2(M):
    n = M.shape[0]
    aug = np.hstack([M.copy() % 2, np.eye(n, dtype=np.uint8)])
    for c in range(n):
        piv = next(r for r in range(c, n) if aug[r, c])
        if piv != c:
            aug[[c, piv]] = aug[[piv, c]]
        for r in range(n):
            if r != c and aug[r, c]:
                aug[r] ^= aug[c]
    inv = aug[:, n:].copy()
    assert np.array_equal((M @ inv) % 2, np.eye(n, dtype=np.uint8))
    return inv


def mat_mul_int64(row_masks, x):
    out = 0
    for i, rm in enumerate(row_masks):
        if (rm & x).bit_count() & 1:
            out |= (1 << i)
    return out


def compute_Cp_from_kout(C_in, hi_last, lo_last_eff, lo_hi_eff, dL_out, dR_out, R_tot=11):
    LR, RR = C_in
    L_m1, R_m1_nokey = round_dec(LR, RR, 0, hi_last, rotl64(1, R_tot - 1), B1, B2, "fig")
    T_m2 = R_m1_nokey ^ lo_last_eff
    L_m2 = R_m1_nokey ^ lo_hi_eff ^ rotl64(1, R_tot - 2)
    T_m2p = T_m2 ^ dL_out
    L_m2p = L_m2 ^ dL_out
    dmw_m2 = (
        mixword(apply_sbox64(rotl64(T_m2, B2), S2), apply_sbox64(rotl64(L_m2, B1), S1), B1, B2)
        ^ mixword(apply_sbox64(rotl64(T_m2p, B2), S2), apply_sbox64(rotl64(L_m2p, B1), S1), B1, B2)
    )
    dL_m1 = dR_out ^ dmw_m2
    dR_m1 = dL_out
    L_m1p = L_m1 ^ dL_m1
    T_m1 = RR
    T_m1p = RR ^ dL_m1
    dmw_m1 = (
        mixword(apply_sbox64(rotl64(T_m1, B2), S2), apply_sbox64(rotl64(L_m1, B1), S1), B1, B2)
        ^ mixword(apply_sbox64(rotl64(T_m1p, B2), S2), apply_sbox64(rotl64(L_m1p, B1), S1), B1, B2)
    )
    return (LR ^ dR_m1 ^ dmw_m1, RR ^ dL_m1)


def main():
    t0 = time.time()
    with open(str(_REPO_ROOT / "specs" / "best_11r_fig.json")) as f:
        atk11 = json.load(f)
    states, _, rws = reconstruct_and_verify_core(atk11, "fig")
    dL_in, dR_in = states[0]
    dL_out, dR_out = states[-1]
    R_tot = atk11["R"]
    assert R_tot == 11 and atk11["p"] == 126 and atk11["k_out"] == 128

    # Active masks for r_out = 2
    n5_mask_rot = sum(0xF << (4 * n) for n in range(16) if (rotl64(dL_out, B1) >> (4 * n)) & 0xF)
    n19_mask_rot = sum(0xF << (4 * n) for n in range(16) if (rotl64(dL_out, B2) >> (4 * n)) & 0xF)
    mask_lo_hi = rotl64(n5_mask_rot, 64 - B1)
    mask_lo = rotl64(n19_mask_rot, 64 - B2)
    assert bin(mask_lo_hi).count("1") == 28 and bin(mask_lo).count("1") == 36

    # Pick 4 active bit positions from each of the 3 k_out components (total 12 unknown bits)
    bits_hi10 = [0, 1, 2, 3]
    bits_lo10 = [i for i in range(64) if (mask_lo >> i) & 1][:4]
    bits_lohi = [i for i in range(64) if (mask_lo_hi >> i) & 1][:4]

    def bits_to_mask(blist):
        return sum(1 << b for b in blist)

    def scatter(val4, blist):
        out = 0
        for j, b in enumerate(blist):
            if (val4 >> j) & 1:
                out |= (1 << b)
        return out

    m_hi10_unk = bits_to_mask(bits_hi10)
    m_lo10_unk = bits_to_mask(bits_lo10)
    m_lohi_unk = bits_to_mask(bits_lohi)

    # Precompute A^{-1} row bitmasks for r_in = 1 hi_0 recovery
    MA = build_mat64(lambda x: rotl64(x, 2 * B1 + B2) ^ rotl64(x, B1 + 2 * B2) ^ rotl64(x, 2 * B1 + 2 * B2))
    MA_inv = invert_gf2(MA)
    MA_inv_rows = [sum((1 << j) for j in range(64) if MA_inv[i, j]) for i in range(64)]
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
    rout_wrong_hi10_surv = 0
    rout_ddt_equiv_surv = 0
    rout_wrong_8_surv = 0
    rout_wrong_tested = 0

    null_true_matched = 0
    null_128_surv = 0
    null_tested = 0
    per_H_stats = {}

    print("=== WITNESS 4: LLBC-128-256 (fig) 11R Diff-MITM Outer-Round Recovery Across 5 H Completions ===")
    for name, H_func, _ in H_list:
        h_rin_ok = 0
        h_rout_ok = 0
        h_wrong_hi10 = 0
        h_ddt_equiv = 0
        h_null_128 = 0
        for _ in range(trials_per_H):
            kp0, kp1 = rng.getrandbits(128), rng.getrandbits(128)
            sk, _ = key_schedule_256(kp0, kp1, R_tot, H_func, rc0=1)

            # Plant right pair at input of Round 1
            L1, R1 = rng.getrandbits(64), rng.getrandbits(64)
            L0, R0 = round_dec(L1, R1, sk[0][0], sk[0][1], 1, B1, B2, "fig")
            L0p, R0p = round_dec(L1 ^ dL_in, R1 ^ dR_in, sk[0][0], sk[0][1], 1, B1, B2, "fig")

            # Phase A: r_in = 1 Parallel Partitioning + hi_0 DDT recovery
            if (L0 ^ L0p) == dR_in:
                pp_coset_ok += 1
            s1_0 = apply_sbox64(rotl64(L0, B1), S1)
            s1_0p = apply_sbox64(rotl64(L0p, B1), S1)
            rhs = (R0 ^ R0p) ^ dL_in ^ mixword(0, s1_0 ^ s1_0p, B1, B2)
            dS2 = mat_mul_int64(MA_inv_rows, rhs)
            T0_true_rot = rotl64(L0 ^ sk[0][1] ^ 1, B2)
            all_nibs_ok = True
            log2_cands = 0.0
            for n in range(16):
                dx = (dR_in_rot19 >> (4 * n)) & 0xF
                dy = (dS2 >> (4 * n)) & 0xF
                if dx == 0:
                    if dy != 0:
                        all_nibs_ok = False
                else:
                    xs = SOL2.get((dx, dy), [])
                    if ((T0_true_rot >> (4 * n)) & 0xF) not in xs:
                        all_nibs_ok = False
                    log2_cands += np.log2(len(xs)) if xs else 0.0
            if all_nibs_ok:
                rin_hi0_true_retained += 1
                h_rin_ok += 1
            rin_log2_cands_list.append(log2_cands)

            # Plant right pair at Round 9 -> encrypt 2 outer rounds (9, 10) to (C, C')
            L9, R9 = rng.getrandbits(64), rng.getrandbits(64)
            C = enc_256_subkeys(L9, R9, sk[R_tot - 2:], "fig", rc0=rotl64(1, R_tot - 2))
            Cp = enc_256_subkeys(L9 ^ dL_out, R9 ^ dR_out, sk[R_tot - 2:], "fig", rc0=rotl64(1, R_tot - 2))

            # Null wrong pair (random difference at Round 9)
            d_rand_L = rng.getrandbits(64) ^ 1
            d_rand_R = rng.getrandbits(64)
            Cp_null = enc_256_subkeys(L9 ^ d_rand_L, R9 ^ d_rand_R, sk[R_tot - 2:], "fig", rc0=rotl64(1, R_tot - 2))

            # Randomize all inactive bits of lo_10 and lo_10^hi_9 to prove invariance
            r_a, r_b = rng.getrandbits(64), rng.getrandbits(64)
            hi10_true = sk[10][1]
            lo10_true_eff = (sk[10][0] & mask_lo) | (r_a & ~mask_lo)
            lohi_true_eff = ((sk[10][0] ^ sk[9][1]) & mask_lo_hi) | (r_b & ~mask_lo_hi)

            hi10_base = hi10_true & ~m_hi10_unk
            lo10_base = lo10_true_eff & ~m_lo10_unk
            lohi_base = lohi_true_eff & ~m_lohi_unk

            t_a = sum(((hi10_true >> b) & 1) << j for j, b in enumerate(bits_hi10))
            t_b = sum(((lo10_true_eff >> b) & 1) << j for j, b in enumerate(bits_lo10))
            t_c = sum(((lohi_true_eff >> b) & 1) << j for j, b in enumerate(bits_lohi))

            # Phase B: Enumerate all 2^12 = 4,096 candidates of (hi_10[4b], lo_10[4b], (lo_10^hi_9)[4b])
            for a in range(16):
                hi10_c = hi10_base | scatter(a, bits_hi10)
                for b in range(16):
                    lo10_c = lo10_base | scatter(b, bits_lo10)
                    for c in range(16):
                        lohi_c = lohi_base | scatter(c, bits_lohi)
                        Cp_calc = compute_Cp_from_kout(C, hi10_c, lo10_c, lohi_c, dL_out, dR_out, R_tot)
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
                                    rout_wrong_hi10_surv += 1
                                    h_wrong_hi10 += 1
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
            "rout_wrong_hi10_surv": h_wrong_hi10,
            "rout_ddt_equiv_1pair_surv": h_ddt_equiv,
            "null_128_surv": h_null_128,
        }
        print(f"  {name:8s}: r_in hi_0={h_rin_ok}/{trials_per_H}, r_out k_out={h_rout_ok}/{trials_per_H}, "
              f"wrong_hi10={h_wrong_hi10}/{trials_per_H*3840}, ddt_equiv_1pair={h_ddt_equiv}/{trials_per_H*255}, "
              f"null={h_null_128}/{trials_per_H*4096}")

    elapsed = time.time() - t0
    tot_wrong_128 = rout_wrong_hi10_surv + rout_ddt_equiv_surv
    wrong_128_filter = 1.0 - (tot_wrong_128 / rout_wrong_tested)
    wrong_hi10_filter = 1.0 - (rout_wrong_hi10_surv / (total_trials * 15 * 256))
    wrong_8_filter = 1.0 - (rout_wrong_8_surv / rout_wrong_tested)
    avg_hi0_log2 = float(np.mean(rin_log2_cands_list))
    active_hi0_bits = 4 * len(active_hi0_nibs)

    summary = {
        "witness": "Witness 4 (System B): LLBC-128-256 (fig) 11R Diff-MITM Parallel Partitioning Outer-Round Recovery",
        "cipher": "LLBC-128-256 (5,19) fig (FULL 128-bit block, FULL 256-bit key, Proposal Paper KS)",
        "rounds": 11,
        "config": "1_PP + 8 + 2 (p=126, k_in=0, k_out=128)",
        "H_completions_tested": [name for name, _, _ in H_list],
        "reduced_key_space_disclosure": {
            "scope_note": "8R middle differential core (p=126) is planted at boundaries (X_1,X_1') and (X_9,X_9'); outer r_in=1 and r_out=2 key recovery executed live.",
            "r_in_active_hi0_nibbles": len(active_hi0_nibs),
            "r_in_active_hi0_bits": active_hi0_bits,
            "r_out_full_k_out_bits": 128,
            "r_out_fixed_bits": 116,
            "r_out_guessed_bits": 12,
            "r_out_guessed_split": {"hi_10": 4, "lo_10_mask": 4, "lo10_xor_hi9_mask": 4},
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
            "wrong_hi10_surviving_128b": rout_wrong_hi10_surv,
            "wrong_hi10_filter_rate": round(wrong_hi10_filter, 6),
            "ddt_equiv_same_hi10_surviving_1pair": rout_ddt_equiv_surv,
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

    out_path = os.path.join(os.path.dirname(__file__), "witness_4_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[SUMMARY] r_in PP coset={pp_coset_ok}/{total_trials}, hi_0 retained={rin_hi0_true_retained}/{total_trials} "
          f"(avg {avg_hi0_log2:.2f}b / {active_hi0_bits}b active -> {active_hi0_bits - avg_hi0_log2:.2f}b filtered per pair)")
    print(f"          r_out k_out retained={rout_true_retained}/{total_trials} (100.0%) | "
          f"wrong_hi10_surv={rout_wrong_hi10_surv}/{total_trials*3840} (100.00% filtered) | "
          f"DDT-equiv 1-pair surv={rout_ddt_equiv_surv}/{total_trials*255} (avg {rout_ddt_equiv_surv/total_trials:.2f}/trial) | "
          f"overall 128b filter={100*wrong_128_filter:.4f}% | Null={null_128_surv}/{null_tested} | Time: {elapsed:.2f}s")
    assert pp_coset_ok == total_trials and rin_hi0_true_retained == total_trials
    assert rout_true_retained == total_trials and rout_wrong_hi10_surv == 0 and null_128_surv == 0


if __name__ == "__main__":
    main()
