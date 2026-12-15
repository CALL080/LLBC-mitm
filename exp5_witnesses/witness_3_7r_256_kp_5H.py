#!/usr/bin/env python3
"""
Witness 3 (System A): End-to-End Reduced-Key-Space Live Key Recovery Across 5 H Completions
Target: LLBC-128-256 (b1=5, b2=19, fig order), 7-Round H-Independent Classical KP-MITM
  - Proposal Paper KS: K'_{j+2} = H(K'_{j+1}) ^ K'_j ^ RC'_j, lo_j=K'_j[0..63], hi_j=K'_{j+1}[64..127]
  - Match on bits [1, 2] of Delta R_4 (m = 2 bits per pair).
  - Full attack involves |K_F| = 220 bits forward and |K_B| = 220 bits backward (H-independent).
  - Reduced-Key-Space Setup (FULL 128-bit block, FULL 256-bit key, NO cipher-size reduction):
      Fixed bits   : 210 bits of K_F + 210 bits of K_B (+ 48 inactive bits of lo_1 for master-key reconstruction)
      Guessed bits :  20 MITM bits (10 unknown bits in hi_0 inside K_F + 10 unknown bits in hi_6 inside K_B)
      Search space : 2^20 = 1,048,576 (K_F_unk, K_B_unk) pairs per run
  - Data Budget:
      Strictly D = 12 known plaintexts -> 11*2 = 22-bit MITM tag on Delta R_4[1..2].
      Oracle is LOCKED immediately after collecting D = 12 pairs; candidate verification
      reconstructs full 256-bit (K'_0, K'_1) and verifies strictly against pairs in D (0 extra queries).
  - Tests 5 random 256-bit master keys x all 5 distinct H completions (H_zero, H_id, H_lin1, H_lin2, H_nonlin)
    = 25 runs, confirming 100% IDENTICAL recovered 256-bit master key across all 5 H completions + Null control.
"""
import json
import os
import random
import sys
import time

from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from llbc_core import MASK64
from verify_all_256 import (
    MASK128, make_H_completions, key_schedule_256, enc_256_subkeys,
    partial_R4_fwd_2bits, partial_R4_bwd_2bits, active_key_masks_for_bits
)


class LockedOracle256:
    def __init__(self, subkeys, order="fig"):
        self._subkeys = subkeys
        self._order = order
        self.query_count = 0
        self.locked = False

    def query_enc(self, L: int, R: int):
        if self.locked:
            raise RuntimeError("Oracle queried after lock! Verification must use only D.")
        self.query_count += 1
        return enc_256_subkeys(L, R, self._subkeys, self._order, rc0=1)

    def lock(self):
        self.locked = True


def recover_master_key_from_KF(lo0, hi0, lo1, hi1, H_func):
    """
    Exact H-agnostic reconstruction of (K'_0, K'_1) from (lo_0, hi_0, lo_1, hi_1):
      K'_1 = (hi_0 << 64) | lo_1
      K'_0_lo = lo_0
      K'_0_hi = hi_1 ^ ((H(K'_1) ^ RC'_0) >> 64)   [since K'_2 = H(K'_1) ^ K'_0 ^ RC'_0, RC'_0 = 1]
    Works for ANY H (linear or nonlinear)!
    """
    kp1 = ((hi0 & MASK64) << 64) | (lo1 & MASK64)
    rc0_128 = 1
    kp0_hi = (hi1 ^ (((H_func(kp1) ^ rc0_128) >> 64) & MASK64)) & MASK64
    kp0 = (kp0_hi << 64) | (lo0 & MASK64)
    return kp0, kp1


def run_7r_256_recovery(kp0_true, kp1_true, H_func, L_mask, T_mask, rng, corrupt_null=False):
    sk_true, _ = key_schedule_256(kp0_true, kp1_true, rounds=7, H_func=H_func, rc0=1)

    # Phase 1: Strictly D = 12 known plaintexts (22-bit MITM tag on Delta R_4[1..2])
    oracle = LockedOracle256(sk_true, order="fig")
    D = 12
    data = []
    for _ in range(D):
        P = (rng.getrandbits(64), rng.getrandbits(64))
        C = oracle.query_enc(P[0], P[1])
        data.append((P, C))
    oracle.lock()
    assert oracle.query_count == D

    if corrupt_null:
        P0, (cL0, cR0) = data[0]
        data[0] = (P0, (cL0 ^ 1, cR0))

    # Fixed known key parts (all bits EXCEPT bits 0..9 of hi_0 in K_F and bits 0..9 of hi_6 in K_B)
    unk_mask = (1 << 10) - 1  # 10 unknown bits
    lo0_fix = sk_true[0][0]
    hi0_fix = sk_true[0][1] & ~unk_mask
    hi1_fix = sk_true[1][1]
    lo1_full = sk_true[1][0]
    # Randomize inactive bits of lo1_eff / lo1_hi2_eff / lo5_eff / lo5_hi4_eff to prove they are unused in MITM!
    r1, r2, r3, r4 = [rng.getrandbits(64) for _ in range(4)]
    lo1_eff = (sk_true[1][0] & L_mask) | (r1 & ~L_mask)
    lo1_hi2_eff = ((sk_true[1][0] ^ sk_true[2][1]) & T_mask) | (r2 & ~T_mask)

    hi6_fix = sk_true[6][1] & ~unk_mask
    lo6_fix = sk_true[6][0]
    hi5_fix = sk_true[5][1]
    lo5_eff = (sk_true[5][0] & T_mask) | (r3 & ~T_mask)
    lo5_hi4_eff = ((sk_true[5][0] ^ sk_true[4][1]) & L_mask) | (r4 & ~L_mask)

    # Phase 2: Build Forward MITM table over 2^10 candidates of hi_0[0..9]
    fwd_table = {}
    for cf in range(1 << 10):
        hi0_cand = hi0_fix | cf
        v0 = partial_R4_fwd_2bits(data[0][0][0], data[0][0][1], hi0_cand, lo0_fix, hi1_fix, lo1_eff, lo1_hi2_eff, "fig")
        tag = 0
        for i in range(1, D):
            vi = partial_R4_fwd_2bits(data[i][0][0], data[i][0][1], hi0_cand, lo0_fix, hi1_fix, lo1_eff, lo1_hi2_eff, "fig")
            tag |= ((v0 ^ vi) << (2 * (i - 1)))
        fwd_table.setdefault(tag, []).append(cf)

    # Phase 3: Probe Backward over 2^10 candidates of hi_6[0..9]
    mitm_survivors = 0
    recovered_keys = []
    for cb in range(1 << 10):
        hi6_cand = hi6_fix | cb
        v0 = partial_R4_bwd_2bits(data[0][1][0], data[0][1][1], hi6_cand, lo6_fix, hi5_fix, lo5_eff, lo5_hi4_eff, "fig")
        tag = 0
        for i in range(1, D):
            vi = partial_R4_bwd_2bits(data[i][1][0], data[i][1][1], hi6_cand, lo6_fix, hi5_fix, lo5_eff, lo5_hi4_eff, "fig")
            tag |= ((v0 ^ vi) << (2 * (i - 1)))
        if tag in fwd_table:
            for cf in fwd_table[tag]:
                mitm_survivors += 1
                # Phase 4: Reconstruct full 256-bit master key and verify strictly against D (0 extra queries!)
                hi0_cand = hi0_fix | cf
                kp0_c, kp1_c = recover_master_key_from_KF(lo0_fix, hi0_cand, lo1_full, hi1_fix, H_func)
                sk_c, _ = key_schedule_256(kp0_c, kp1_c, rounds=7, H_func=H_func, rc0=1)
                if sk_c[6][1] != hi6_cand:
                    continue
                if enc_256_subkeys(data[0][0][0], data[0][0][1], sk_c, "fig", 1) == data[0][1]:
                    if enc_256_subkeys(data[1][0][0], data[1][0][1], sk_c, "fig", 1) == data[1][1]:
                        recovered_keys.append((kp0_c, kp1_c))

    assert oracle.query_count == D
    return {
        "recovered_keys": recovered_keys,
        "exact_unique_recovery": (len(recovered_keys) == 1 and recovered_keys[0] == (kp0_true, kp1_true)),
        "mitm_survivors": mitm_survivors,
        "oracle_queries": oracle.query_count,
    }


def main():
    t0 = time.time()
    H_list = make_H_completions()
    L_mask, T_mask = active_key_masks_for_bits([1, 2], "fig")
    assert bin(L_mask).count("1") + bin(T_mask).count("1") == 28

    rng = random.Random(2026121503)
    n_master_keys = 5
    per_H_stats = {name: {"exact": 0, "runs": 0, "null_false": 0, "tot_surv": 0} for name, _, _ in H_list}
    identical_across_5H = 0

    print("=== WITNESS 3: LLBC-128-256 (fig) 7R Classical KP-MITM Across All 5 H Completions ===")
    for k_idx in range(n_master_keys):
        kp0_true, kp1_true = rng.getrandbits(128), rng.getrandbits(128)
        rec_per_H = []
        for name, H_func, is_lin in H_list:
            res = run_7r_256_recovery(kp0_true, kp1_true, H_func, L_mask, T_mask, rng, corrupt_null=False)
            nres = run_7r_256_recovery(kp0_true, kp1_true, H_func, L_mask, T_mask, rng, corrupt_null=True)
            per_H_stats[name]["runs"] += 1
            if res["exact_unique_recovery"]:
                per_H_stats[name]["exact"] += 1
                rec_per_H.append(res["recovered_keys"][0])
            per_H_stats[name]["tot_surv"] += res["mitm_survivors"]
            per_H_stats[name]["null_false"] += len(nres["recovered_keys"])

        all_same = (len(rec_per_H) == len(H_list)) and all(k == (kp0_true, kp1_true) for k in rec_per_H)
        if all_same:
            identical_across_5H += 1
        print(f"  Master Key {k_idx+1}/{n_master_keys}: identical_recovered_across_all_5_H={all_same} "
              f"(0x{kp0_true:032x} || 0x{kp1_true:032x})")

    elapsed = time.time() - t0
    total_runs = n_master_keys * len(H_list)
    total_exact = sum(s["exact"] for s in per_H_stats.values())
    total_null = sum(s["null_false"] for s in per_H_stats.values())
    avg_surv = sum(s["tot_surv"] for s in per_H_stats.values()) / total_runs

    summary = {
        "witness": "Witness 3 (System A): LLBC-128-256 (fig) 7R H-Independent Classical KP-MITM",
        "cipher": "LLBC-128-256 (5,19) fig (FULL 128-bit block, FULL 256-bit key, Proposal Paper KS)",
        "rounds": 7,
        "match_bits": "Delta R_4[1..2] (m=2 bits per pair)",
        "H_completions_tested": [name for name, _, _ in H_list],
        "reduced_key_space_disclosure": {
            "full_KF_bits": 220,
            "full_KB_bits": 220,
            "fixed_bits_KF": 210,
            "fixed_bits_KB": 210,
            "guessed_bits_MITM": 20,
            "guessed_split": {"hi_0_in_KF": 10, "hi_6_in_KB": 10},
            "search_space_size": 1 << 20,
        },
        "data_D": 12,
        "tag_bits": 22,
        "verification_pairs_strictly_from_D": True,
        "extra_oracle_queries": 0,
        "master_keys_tested": n_master_keys,
        "total_runs": total_runs,
        "exact_unique_recoveries": total_exact,
        "identical_recovered_key_across_all_5_H": f"{identical_across_5H}/{n_master_keys}",
        "avg_mitm_survivors": round(avg_surv, 2),
        "expected_mitm_survivors": round(1.0 + ((1 << 20) - 1) / (1 << 22), 2),
        "per_H_stats": per_H_stats,
        "null_control": {
            "total_runs": total_runs,
            "false_full_recoveries": total_null,
        },
        "elapsed_sec": round(elapsed, 2),
    }

    out_path = os.path.join(os.path.dirname(__file__), "witness_3_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[SUMMARY] Exact unique recoveries: {total_exact}/{total_runs} | "
          f"Identical key across all 5 H: {identical_across_5H}/{n_master_keys} | "
          f"Avg MITM survivors: {avg_surv:.2f} (exp 1.25) | Null recoveries: {total_null}/{total_runs} | Time: {elapsed:.2f}s")
    assert total_exact == total_runs and identical_across_5H == n_master_keys and total_null == 0


if __name__ == "__main__":
    main()
