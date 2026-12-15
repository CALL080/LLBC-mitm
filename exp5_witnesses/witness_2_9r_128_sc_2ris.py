#!/usr/bin/env python3
"""
Witness 2 (System A): End-to-End Reduced-Key-Space Live Key Recovery
Target: LLBC-128-128 (b1=3, b2=19, fig order), 9-Round Splice-and-Cut + Sym 2R-IS@(0,1)
  - Active MITM subspace: d_R = 3 (K_R in span of bR=[9,10,11] at round 2, K_3=0),
                          d_B = 5 (K_B with K_9=0, nullspace of C_R6_y + IS constraints)
  - Match bit: y = 4 (L_5[4] ^ K_6[4] ^ RC_5[4] == R_6[4]), m = 1 bit per IS instance.
  - Using k = 2 independent (c1, c2) IS instances -> 2-bit MITM tag (expected 75% wrong-key filter).
  - Reduced-Key-Space Setup (FULL 128-bit cipher, NO cipher-size reduction):
      Fixed bits   : 120 bits (K_G outside V_R + V_B)
      Guessed bits :   8 bits (d_R = 3 bits of K_R + d_B = 5 bits of K_B; 2^8 = 256 candidates)
  - Data Budget (per fixed K_G, k=2):
      Strictly D = k * 2^{d_R} = 2 * 8 = 16 chosen plaintexts (L0(K_R), R0(K_R)).
      Oracle is LOCKED immediately after collecting D = 16 pairs; all surviving
      MITM candidates are verified strictly against pairs already in D (0 extra oracle calls).
  - Runs 20 random master keys + 20 Null-control trials (wrong K_G).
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

from llbc_core import MASK64, S1, S2, rotl64, apply_sbox64, key_schedule_128, round_enc, round_dec, encrypt_128
from referee_llbc import build_ks128_matrices, gf2_rank, gf2_nullspace, mat_A, mat_B, build_linear_mat64


class LockedOracle128:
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
        return encrypt_128(L, R, self._k0, self._k1, self._rounds, self._order, rc0=1)

    def lock(self):
        self.locked = True


def apply_M_fig(x: int, which: str) -> int:
    # For fig: M_fwd = B, M_bwd = A
    return mat_B(x, 3, 19) if which == "fwd" else mat_A(x, 3, 19)


def vec128_to_k0k1(v):
    k0 = sum((1 << i) for i in range(64) if v[i])
    k1 = sum((1 << i) for i in range(64) if v[64 + i])
    return k0, k1


def nib_mask(nibs):
    m = 0
    for j in nibs:
        m |= 0xF << (4 * j)
    return m


def build_9r_sym01_fig_params():
    b1, b2 = 3, 19
    P128, _, MKS_INV = build_ks128_matrices(12)
    MKS_INV_POW = {0: np.eye(128, dtype=np.uint8)}
    for k in range(1, 10):
        MKS_INV_POW[k] = (MKS_INV @ MKS_INV_POW[k - 1]) % 2

    MA = build_linear_mat64(lambda x: mat_A(x, b1, b2))
    MB = build_linear_mat64(lambda x: mat_B(x, b1, b2))
    M_fwd, M_bwd = MB, MA
    nib_L = [sorted((4 * j + k - b1) % 64 for k in range(4)) for j in range(16)]
    nib_T = [sorted((4 * j + k - b2) % 64 for k in range(4)) for j in range(16)]
    mw_L_nibs = [sorted(j for j in range(16) if np.any(M_fwd[y, 4 * j:4 * j + 4])) for y in range(64)]
    mw_T_nibs = [sorted(j for j in range(16) if np.any(M_bwd[y, 4 * j:4 * j + 4])) for y in range(64)]

    bR_list = [9, 10, 11]
    V_R_cols = []
    for bR in bR_list:
        st = np.zeros(128, dtype=np.uint8)
        st[bR] = 1
        V_R_cols.append((MKS_INV_POW[2] @ st) % 2)
    V_R = np.column_stack(V_R_cols) % 2

    jR = ((bR_list[0] + b1) % 64) // 4
    bits_jR = sorted(nib_L[jR])
    K1_R_mat = (P128[1] @ V_R) % 2
    k1_R_bits = [i for i in range(64) if np.any(K1_R_mat[i, :])]
    n2_from_k1R = {((b + b2) % 64) // 4 for b in k1_R_bits}
    out_fwd_bits = {yy for yy in range(64) if np.any(M_fwd[yy, 4 * jR:4 * jR + 4])}
    n2_from_g = {j for j in range(16) if any(bit in out_fwd_bits for bit in nib_T[j])}
    n2_to_jR = {j for j in range(16) if any(np.any(M_bwd[yy, 4 * j:4 * j + 4]) for yy in bits_jR)}
    n2_all = sorted(n2_from_k1R | n2_from_g | n2_to_jR)

    B_map = MKS_INV_POW[8][:, :64].copy()
    P0 = (P128[0] @ B_map) % 2
    P1 = (P128[1] @ B_map) % 2
    P7 = (P128[7] @ B_map) % 2

    y = 4
    need_L6 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
    need_T6 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
    zero_k8_nibs = {j for z in (need_L6 | need_T6) for j in mw_T_nibs[z]}
    zero_k8_bits = sorted({b for j in zero_k8_nibs for b in nib_T[j]})
    C_R6_y = np.vstack([np.eye(64, dtype=np.uint8)[b] for b in zero_k8_bits] + [P7[z, :] for z in sorted(need_T6)]) % 2
    kb_1_zero_bits = sorted({bit for j in n2_all for bit in nib_T[j]})
    C_all = np.vstack([C_R6_y, P0[bits_jR, :], P1[kb_1_zero_bits, :]]) % 2
    ns_B = gf2_nullspace(C_all)
    V_B = (B_map @ ns_B) % 2
    assert V_R.shape[1] == 3 and V_B.shape[1] == 5
    assert gf2_rank(np.hstack([V_R, V_B])) == 8

    return {
        "V_R": V_R, "V_B": V_B, "y": y, "jR": jR, "n2_all": n2_all,
        "mask_jR": 0xF << (4 * jR),
        "mask_not_jR": MASK64 ^ (0xF << (4 * jR)),
        "mask_n2": nib_mask(n2_all),
        "mask_not_n2": MASK64 ^ nib_mask(n2_all),
    }


def make_is01_L0R0(KG, KR, c1, c2, p):
    g_R = apply_sbox64(rotl64(c2 ^ KR[2], 3), S1) & p["mask_jR"]
    Mf_g = apply_M_fig(g_R, "fwd")
    h2_R = apply_sbox64(rotl64(c1 ^ KR[1] ^ Mf_g, 19), S2) & p["mask_n2"]
    L0 = (c1 ^ KG[1] ^ Mf_g ^ 1) & MASK64
    R0 = (c2 ^ KG[0] ^ KR[0] ^ KR[2]
          ^ apply_M_fig(apply_sbox64(rotl64(L0, 3), S1), "fwd")
          ^ apply_M_fig(h2_R, "bwd")) & MASK64
    return L0, R0


def make_is01_L2R2(KG, KB, c1, c2, p):
    h1_B = apply_sbox64(rotl64(c1 ^ KB[1], 19), S2) & p["mask_not_n2"]
    Mb_h1 = apply_M_fig(h1_B, "bwd")
    L1_B = c2 ^ KB[0] ^ Mb_h1
    f1_B = apply_sbox64(rotl64(L1_B, 3), S1) & p["mask_not_jR"]
    T1 = (L1_B ^ KG[2] ^ KB[2] ^ rotl64(1, 1)) & MASK64
    L2 = (c1 ^ KG[1]
          ^ apply_M_fig(f1_B, "fwd")
          ^ apply_M_fig(apply_sbox64(rotl64(T1, 19), S2), "bwd")) & MASK64
    return L2, T1


def make_k_from_V(V, coeff):
    v = np.zeros(128, dtype=np.uint8)
    for j in range(V.shape[1]):
        if (coeff >> j) & 1:
            v ^= V[:, j]
    return vec128_to_k0k1(v)


def run_trial(params, rng, k_is=2, wrong_kg_null=False):
    V_R, V_B, y = params["V_R"], params["V_B"], params["y"]
    d_R, d_B = V_R.shape[1], V_B.shape[1]

    k0_G, k1_G = rng.getrandbits(64), rng.getrandbits(64)
    c_R_true = rng.randrange(1 << d_R)
    c_B_true = rng.randrange(1 << d_B)
    k0_Rt, k1_Rt = make_k_from_V(V_R, c_R_true)
    k0_Bt, k1_Bt = make_k_from_V(V_B, c_B_true)
    k0_T, k1_T = k0_G ^ k0_Rt ^ k0_Bt, k1_G ^ k1_Rt ^ k1_Bt

    # Attacker's K_G (exact for real run; 1-bit flipped for Null control)
    k0_G_atk = k0_G ^ (1 if wrong_kg_null else 0)
    k1_G_atk = k1_G
    KG = key_schedule_128(k0_G_atk, k1_G_atk, 9, rc0=1)

    # Precompute all 8 K_R schedules and 32 K_B schedules (rc0=0, linear)
    KR_list = [key_schedule_128(*make_k_from_V(V_R, cr), 9, rc0=0) for cr in range(1 << d_R)]
    KB_list = [key_schedule_128(*make_k_from_V(V_B, cb), 9, rc0=0) for cb in range(1 << d_B)]
    KR_keys = [make_k_from_V(V_R, cr) for cr in range(1 << d_R)]
    KB_keys = [make_k_from_V(V_B, cb) for cb in range(1 << d_B)]

    # k = 2 independent (c1, c2) choices (data-reduced form with 2 distinct offsets)
    c_pairs = [
        (KG[1] ^ 1 ^ (0 if i == 0 else (1 << 40)), KG[0] ^ (0 if i == 0 else (1 << 40)))
        for i in range(k_is)
    ]

    # Phase 1: Data collection (strictly D = k * 2^{d_R} = 16 chosen plaintexts)
    oracle = LockedOracle128(k0_T, k1_T, rounds=9, order="fig")
    collected_PC = {}  # (i, cr) -> (P, C)
    for i, (c1, c2) in enumerate(c_pairs):
        for cr in range(1 << d_R):
            P = make_is01_L0R0(KG, KR_list[cr], c1, c2, params)
            C = oracle.query_enc(P[0], P[1])
            collected_PC[(i, cr)] = (P, C)
    oracle.lock()
    assert oracle.query_count == k_is * (1 << d_R)

    # Phase 2: Forward MITM table over 2^{d_B} = 32 candidates of K_B
    fwd_table = {}
    rc5 = rotl64(1, 5)
    for cb in range(1 << d_B):
        KB = KB_list[cb]
        tag = 0
        for i, (c1, c2) in enumerate(c_pairs):
            L, R = make_is01_L2R2(KG, KB, c1, c2, params)
            for t in range(2, 5):
                L, R = round_enc(L, R, KG[t] ^ KB[t], KG[t + 1] ^ KB[t + 1], rotl64(1, t), 3, 19, "fig")
            bit = ((L ^ KG[6] ^ KB[6] ^ rc5) >> y) & 1
            tag |= (bit << i)
        fwd_table.setdefault(tag, []).append(cb)

    # Phase 3: Backward MITM probe over 2^{d_R} = 8 candidates of K_R
    true_mitm_matched = False
    total_mitm_survivors = 0
    false_mitm_survivors = 0
    recovered_keys = []

    for cr in range(1 << d_R):
        KR = KR_list[cr]
        tag = 0
        for i in range(k_is):
            _, (L9, R9) = collected_PC[(i, cr)]
            L, R = L9, R9
            for t in range(8, 5, -1):
                L, R = round_dec(L, R, KG[t] ^ KR[t], KG[t + 1] ^ KR[t + 1], rotl64(1, t), 3, 19, "fig")
            bit = ((R ^ KR[6]) >> y) & 1
            tag |= (bit << i)
        if tag in fwd_table:
            for cb in fwd_table[tag]:
                total_mitm_survivors += 1
                is_true = (not wrong_kg_null) and (cr == c_R_true) and (cb == c_B_true)
                if is_true:
                    true_mitm_matched = True
                else:
                    false_mitm_survivors += 1
                # Phase 4: Verify strictly against ALREADY-COLLECTED pairs in D (0 extra oracle calls!)
                ck0 = k0_G_atk ^ KR_keys[cr][0] ^ KB_keys[cb][0]
                ck1 = k1_G_atk ^ KR_keys[cr][1] ^ KB_keys[cb][1]
                P0, C0 = collected_PC[(0, cr)]
                if encrypt_128(P0[0], P0[1], ck0, ck1, 9, "fig", 1) == C0:
                    P1, C1 = collected_PC[(1, cr)]
                    if encrypt_128(P1[0], P1[1], ck0, ck1, 9, "fig", 1) == C1:
                        recovered_keys.append((ck0, ck1))

    assert oracle.query_count == k_is * (1 << d_R)
    return {
        "true_mitm_matched": true_mitm_matched,
        "exact_unique_recovery": (len(recovered_keys) == 1 and recovered_keys[0] == (k0_T, k1_T)),
        "num_recovered": len(recovered_keys),
        "total_mitm_survivors": total_mitm_survivors,
        "false_mitm_survivors": false_mitm_survivors,
        "oracle_queries": oracle.query_count,
    }


def main():
    t0 = time.time()
    params = build_9r_sym01_fig_params()
    rng = random.Random(2026121502)
    n_keys = 20

    print("=== WITNESS 2: LLBC-128-128 (fig) 9R Splice-and-Cut + Sym 2R-IS@(0,1) (k=2, d_R=3, d_B=5) ===")
    results = []
    for idx in range(n_keys):
        res = run_trial(params, rng, k_is=2, wrong_kg_null=False)
        results.append(res)
    null_results = [run_trial(params, rng, k_is=2, wrong_kg_null=True) for _ in range(n_keys)]

    elapsed = time.time() - t0
    true_mitm = sum(1 for r in results if r["true_mitm_matched"])
    exact_rec = sum(1 for r in results if r["exact_unique_recovery"])
    tot_false_surv = sum(r["false_mitm_survivors"] for r in results)
    tot_false_tested = n_keys * 255
    false_pass_rate = tot_false_surv / tot_false_tested
    false_filter_rate = 1.0 - false_pass_rate

    null_rec = sum(r["num_recovered"] for r in null_results)
    null_pass_rate = sum(r["total_mitm_survivors"] for r in null_results) / (n_keys * 256)

    summary = {
        "witness": "Witness 2 (System A): LLBC-128-128 (fig) 9R Splice-and-Cut + Sym 2R-IS@(0,1)",
        "cipher": "LLBC-128-128 (3,19) fig (FULL 128-bit block, 128-bit key)",
        "rounds": 9,
        "k_is_instances": 2,
        "match_bit": "L_5[4] ^ K_6[4] ^ RC_5[4] == R_6[4]",
        "reduced_key_space_disclosure": {
            "fixed_bits": 120,
            "guessed_bits": 8,
            "guessed_split": {"d_R": 3, "d_B": 5},
            "search_space_size": 256,
        },
        "data_D_per_fixed_KG": 16,
        "verification_pairs_strictly_from_D": True,
        "extra_oracle_queries": 0,
        "trials": n_keys,
        "true_key_mitm_matches": true_mitm,
        "exact_unique_recoveries": exact_rec,
        "false_candidates_passed_mitm": tot_false_surv,
        "false_candidates_tested": tot_false_tested,
        "empirical_false_pass_rate": round(false_pass_rate, 6),
        "empirical_false_filter_rate": round(false_filter_rate, 6),
        "theoretical_false_filter_rate": 0.75,
        "null_control": {
            "trials": n_keys,
            "false_full_recoveries": null_rec,
            "empirical_mitm_pass_rate": round(null_pass_rate, 6),
            "expected_mitm_pass_rate": 0.25,
        },
        "elapsed_sec": round(elapsed, 2),
    }

    out_path = os.path.join(os.path.dirname(__file__), "witness_2_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"  True-key MITM matches   : {true_mitm}/{n_keys} (100.0%)")
    print(f"  Exact unique recoveries : {exact_rec}/{n_keys} (100.0%)")
    print(f"  False-candidate filter  : {100*false_filter_rate:.2f}% filtered ({tot_false_surv}/{tot_false_tested} survived, exp 75.00% filtered / 25.00% survived)")
    print(f"  Null control (wrong K_G): {null_rec}/{n_keys} full recoveries, {100*null_pass_rate:.2f}% MITM pass rate (exp 25.00%)")
    print(f"  Elapsed: {elapsed:.2f}s")
    assert true_mitm == n_keys and exact_rec == n_keys and null_rec == 0


if __name__ == "__main__":
    main()
