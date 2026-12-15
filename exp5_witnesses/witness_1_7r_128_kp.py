#!/usr/bin/env python3
"""Witness W1 (7R LLBC-128-128 KP-MITM). The Eq. (5) rank split is 19 + 7. Use 13 + 7 unknown coordinates."""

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

from llbc_core import RC128, RC256, round_constant
from llbc_core import MASK64, rotl64, key_schedule_128, round_enc, round_dec, encrypt_128
from audit_exp5 import prop_fwd_pairs, prop_bwd_pairs, s_nullspace, s_inter_dim
from referee_llbc import build_ks128_matrices, gf2_rank


class LockedOracle128:
    """Strict oracle wrapper guaranteeing ZERO extra queries after data collection."""
    def __init__(self, k0: int, k1: int, rounds: int, order: str):
        self._k0 = k0
        self._k1 = k1
        self._rounds = rounds
        self._order = order
        self.query_count = 0
        self.locked = False

    def query_enc(self, L: int, R: int):
        if self.locked:
            raise RuntimeError("Oracle queried after lock! Verification must use only D.")
        self.query_count += 1
        return encrypt_128(L, R, self._k0, self._k1, self._rounds, self._order, rc0=RC128)

    def lock(self):
        self.locked = True


def int128_to_k0k1(x: int):
    return x & MASK64, (x >> 64) & MASK64


def span_vec(basis, coeff: int) -> int:
    v = 0
    for j, b in enumerate(basis):
        if (coeff >> j) & 1:
            v ^= b
    return v


def build_7r_fig_subspaces():
    R, m = 7, 3
    P128, _, _ = build_ks128_matrices(R + 1)
    P_ints = {
        t: [sum((1 << c) for c in range(128) if P128[t][r, c]) for r in range(64)]
        for t in range(R + 1)
    }
    lo_r = {t: P_ints[t] for t in range(R)}
    hi_r = {t: P_ints[t + 1] for t in range(R)}
    fwd = prop_fwd_pairs(lo_r, hi_r, 3, 19, "fig", m)
    bwd = prop_bwd_pairs(lo_r, hi_r, R, 3, 19, "fig", R - m)
    fsub = fwd[m][0][0]  # L_3[0]
    bsub = bwd[m][0][0]
    df, db, dc = len(fsub), len(bsub), s_inter_dim(fsub, bsub)
    assert (df, db, dc) == (121, 109, 102), f"Unexpected dims: {(df, db, dc)}"

    # null_b: affects forward ONLY (invariant backward), dim = 128 - 109 = 19
    # null_f: affects backward ONLY (invariant forward), dim = 128 - 121 = 7
    null_b = s_nullspace(bsub, 128)
    null_f = s_nullspace(fsub, 128)
    assert len(null_b) == 19 and len(null_f) == 7

    # Verify direct sum: rank([null_b, null_f]) == 26
    M26 = np.zeros((128, 26), dtype=np.uint8)
    for col, vec in enumerate(null_b + null_f):
        for r in range(128):
            M26[r, col] = (vec >> r) & 1
    assert gf2_rank(M26) == 26
    return null_b, null_f, (df, db, dc)


def enc_3r_L3bit0(L: int, R: int, K_sched):
    for t in range(3):
        L, R = round_enc(L, R, K_sched[t], K_sched[t + 1], round_constant(RC128, t), 3, 19, "fig")
    return L & 1


def dec_4r_L3bit0(L: int, R: int, K_sched):
    for t in range(6, 2, -1):
        L, R = round_dec(L, R, K_sched[t], K_sched[t + 1], round_constant(RC128, t), 3, 19, "fig")
    return L & 1


def run_single_key_recovery(k_true_int, basis_fwd, basis_bwd, rng, corrupt_null=False):
    k0_t, k1_t = int128_to_k0k1(k_true_int)

    # True unknown coordinates (secret to attacker)
    c_fwd_true = rng.randrange(1 << len(basis_fwd))
    c_bwd_true = rng.randrange(1 << len(basis_bwd))
    k_unk_true = span_vec(basis_fwd, c_fwd_true) ^ span_vec(basis_bwd, c_bwd_true)
    # Known fixed 108-bit base component: k_fixed = k_true ^ k_unk_true
    k_fixed = k_true_int ^ k_unk_true

    # Phase 1: Data collection (strictly D = 17 known plaintexts)
    oracle = LockedOracle128(k0_t, k1_t, rounds=7, order="fig")
    D = 17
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

    # Phase 2: Build Forward MITM table over the candidates of basis_fwd
    fwd_table = {}
    for cf in range(1 << len(basis_fwd)):
        k_cand = k_fixed ^ span_vec(basis_fwd, cf)
        K_sc = key_schedule_128(*int128_to_k0k1(k_cand), rounds=7, rc0=RC128)
        b0 = enc_3r_L3bit0(data[0][0][0], data[0][0][1], K_sc)
        tag = 0
        for i in range(1, D):
            bi = enc_3r_L3bit0(data[i][0][0], data[i][0][1], K_sc)
            tag |= ((b0 ^ bi) << (i - 1))
        fwd_table.setdefault(tag, []).append(cf)

    # Phase 3: Probe Backward over the candidates of basis_bwd
    mitm_survivors = 0
    recovered_keys = []
    for cb in range(1 << len(basis_bwd)):
        k_b_part = k_fixed ^ span_vec(basis_bwd, cb)
        K_sc = key_schedule_128(*int128_to_k0k1(k_b_part), rounds=7, rc0=RC128)
        b0 = dec_4r_L3bit0(data[0][1][0], data[0][1][1], K_sc)
        tag = 0
        for i in range(1, D):
            bi = dec_4r_L3bit0(data[i][1][0], data[i][1][1], K_sc)
            tag |= ((b0 ^ bi) << (i - 1))
        if tag in fwd_table:
            for cf in fwd_table[tag]:
                mitm_survivors += 1
                k_full = k_fixed ^ span_vec(basis_fwd, cf) ^ span_vec(basis_bwd, cb)
                # Phase 4: Verify strictly against ALREADY-COLLECTED pairs in D (0 extra oracle calls!)
                fk0, fk1 = int128_to_k0k1(k_full)
                if encrypt_128(data[0][0][0], data[0][0][1], fk0, fk1, 7, "fig", RC128) == data[0][1]:
                    if encrypt_128(data[1][0][0], data[1][0][1], fk0, fk1, 7, "fig", RC128) == data[1][1]:
                        recovered_keys.append(k_full)

    assert oracle.query_count == D
    return {
        "exact_unique_recovery": (len(recovered_keys) == 1 and recovered_keys[0] == k_true_int),
        "num_recovered": len(recovered_keys),
        "mitm_survivors": mitm_survivors,
        "false_mitm_survivors": mitm_survivors - (1 if (not corrupt_null and len(recovered_keys) == 1) else 0),
        "oracle_queries": oracle.query_count,
    }


def main():
    t0 = time.time()
    null_b, null_f, (df, db, dc) = build_7r_fig_subspaces()
    basis_fwd = null_b[:13]
    basis_bwd = null_f[:7]

    rng = random.Random(2026121501)
    n_keys = 10
    results = []
    null_results = []

    print("=== WITNESS 1: LLBC-128-128 (fig) 7R Low-Data KP-MITM (D=17 KP, 108 fixed + 20 unknown bits) ===")
    for idx in range(n_keys):
        k_true = rng.getrandbits(128)
        res = run_single_key_recovery(k_true, basis_fwd, basis_bwd, rng, corrupt_null=False)
        results.append(res)
        print(f"  Key {idx+1:2d}/{n_keys}: unique_exact={res['exact_unique_recovery']} | "
              f"MITM_survivors={res['mitm_survivors']:2d} (exp ~17.0) | oracle_queries={res['oracle_queries']}")

    for idx in range(n_keys):
        k_true = rng.getrandbits(128)
        nres = run_single_key_recovery(k_true, basis_fwd, basis_bwd, rng, corrupt_null=True)
        null_results.append(nres)

    elapsed = time.time() - t0
    exact_count = sum(1 for r in results if r["exact_unique_recovery"])
    avg_surv = sum(r["mitm_survivors"] for r in results) / n_keys
    avg_false = sum(r["false_mitm_survivors"] for r in results) / n_keys
    null_rec = sum(r["num_recovered"] for r in null_results)
    null_avg_surv = sum(r["mitm_survivors"] for r in null_results) / n_keys

    summary = {
        "witness": "Witness 1 (System A): LLBC-128-128 (fig) 7R Low-Data KP-MITM",
        "cipher": "LLBC-128-128 (3,19) fig (FULL 128-bit block, 128-bit key)",
        "rounds": 7,
        "match_bit": "L_3[0]",
        "subspace_dims": {"Kf": df, "Kb": db, "Kc": dc, "dim_Vb": 19, "dim_Vf": 7},
        "reduced_key_space_disclosure": {
            "fixed_bits": 108,
            "guessed_bits": 20,
            "guessed_split": {"fwd_only_Vb": 13, "bwd_only_Vf": 7},
            "search_space_size": 1 << 20,
        },
        "data_D": 17,
        "verification_pairs_strictly_from_D": True,
        "extra_oracle_queries": 0,
        "trials": n_keys,
        "exact_unique_recoveries": exact_count,
        "avg_mitm_survivors": round(avg_surv, 2),
        "avg_false_mitm_survivors": round(avg_false, 2),
        "expected_false_mitm_survivors": round(((1 << 20) - 1) / (1 << 16), 2),
        "null_control": {
            "trials": n_keys,
            "false_full_recoveries": null_rec,
            "avg_mitm_survivors": round(null_avg_surv, 2),
            "expected_null_mitm_survivors": round((1 << 20) / (1 << 16), 2),
        },
        "elapsed_sec": round(elapsed, 2),
    }

    out_path = os.path.join(os.path.dirname(__file__), "witness_1_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[SUMMARY] Exact unique recovery: {exact_count}/{n_keys} | "
          f"Avg MITM survivors: {avg_surv:.2f} (false {avg_false:.2f}, exp 16.00) | "
          f"Null recoveries: {null_rec}/{n_keys} (avg surv {null_avg_surv:.2f}) | Time: {elapsed:.2f}s")
    assert exact_count == n_keys and null_rec == 0


if __name__ == "__main__":
    main()
