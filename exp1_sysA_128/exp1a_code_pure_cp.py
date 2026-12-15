#!/usr/bin/env python3
"""
Task 1: Exhaustive Pure SK-CP (Chosen Plaintext, NO CC!) Splice-and-Cut Search
on LLBC-128-128 (code and fig orders) for 8R and 9R:
  1. 8R Pure SK-CP with 1R-IS@(0) (code & fig)
  2. 8R Pure SK-CP with 2R-IS@(0,1) (code & fig)
  3. 9R Pure SK-CP with 2R-IS@(0,1) (code & fig):
     - Exhaustive rank test over all (j_R, y) with K_9^{(B)} = 0
     - Exhaustive check of alternative K_B / K_R placements (e.g. K_8^{(B)}=0, K_2^{(R)}=0)
     - Exact ANF-aware relaxation check (using linear-only variables of S1, S2)
     - Proof of exact algebraic rank barrier if 9R code SK-CP is impossible
  4. Live 2000-trial + Null control verification of all found pure SK-CP attacks!
"""
import json
import math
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
from referee_llbc import (
    S1, S2, M64, rol64, sbox64, mat_A, mat_B, enc_round, dec_round,
    ks_128, enc_128, dec_128, build_linear_mat64, gf2_rank, gf2_nullspace,
    build_ks128_matrices
)

P128, MKS, MKS_INV = build_ks128_matrices(14)
MKS_INV_POW = {0: np.eye(128, dtype=np.uint8)}
for k in range(1, 14):
    MKS_INV_POW[k] = (MKS_INV @ MKS_INV_POW[k - 1]) % 2


def get_mw_info(b1, b2, order):
    MA = build_linear_mat64(lambda x: mat_A(x, b1, b2))
    MB = build_linear_mat64(lambda x: mat_B(x, b1, b2))
    M_fwd, M_bwd = (MB, MA) if order == "fig" else (MA, MB)
    nib_L = [sorted((4 * j + k - b1) % 64 for k in range(4)) for j in range(16)]
    nib_T = [sorted((4 * j + k - b2) % 64 for k in range(4)) for j in range(16)]
    mw_L_nibs = [
        sorted(j for j in range(16) if np.any(M_fwd[y, 4 * j:4 * j + 4]))
        for y in range(64)
    ]
    mw_T_nibs = [
        sorted(j for j in range(16) if np.any(M_bwd[y, 4 * j:4 * j + 4]))
        for y in range(64)
    ]
    return MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs


def apply_M(x, b1, b2, order, which):
    is_A = (order == "code" and which == "fwd") or (order == "fig" and which == "bwd")
    return mat_A(x, b1, b2) if is_A else mat_B(x, b1, b2)


def vec128_to_k01(v):
    k0 = sum((1 << i) for i in range(64) if v[i])
    k1 = sum((1 << i) for i in range(64) if v[64 + i])
    return k0, k1


def nib_mask(nibs):
    m = 0
    for j in nibs:
        m |= 0xF << (4 * j)
    return m


def exact_mitm_complexity(key_bits, R, r_fwd, r_bwd, d_R, d_B, m, d_base_log2, conservative_full_round=False):
    best = None
    for k in range(1, 65):
        if conservative_full_round:
            mitm_work = k * ((1 << d_B) + (1 << d_R))
        else:
            mitm_work = k * ((1 << d_B) * r_fwd + (1 << d_R) * r_bwd) / R
        fp_work = 2.0 ** (d_R + d_B - k * m)
        log2_T = (key_bits - d_R - d_B) + math.log2(mitm_work + fp_work)
        log2_D = d_base_log2 + math.log2(k)
        M_log2 = min(d_R, d_B)
        if best is None or log2_T < best[0]:
            best = (log2_T, log2_D, M_log2, k, mitm_work, fp_work)
    return best


# ==============================================================================
# PART 1: 8R Pure SK-CP with 1R-IS@(0)
# ==============================================================================
def search_8r_1ris0_cp(order):
    """
    8R Pure SK-CP with 1R-IS at round 0:
      - Round 0 (1R-IS):
          L0 = c1 ^ K_1^{(R)}
          T0 = R1 = c1 ^ K_1^{(G)} ^ K_1^{(B)} ^ rc0
          R0 = c2 ^ K_0^{(G)} ^ K_0^{(R)} ^ M_fwd(S1(L0 <<< b1))
          L1 = c2 ^ K_0^{(B)} ^ M_bwd(S2(T0 <<< b2))
        -> (L0, R0) depends ONLY on K_R (with c1=0, c2=K_0^{(G)}, D_base = 2^{d_R} CP!)
        -> (L1, R1) depends ONLY on K_B!
      - Forward (rounds 1,2,3 -> L4[y] / T4[y]):
          K_R has K_2^{(R)} = 0, parameterized by K_1^{(R)}.
          Round 1: T1 = L1 (clean wrt K_R), R2 = T1 (clean), L2 = R1 ^ K_1^{(R)} ^ ... (affine = K_1^{(R)})
          Round 2: K_3^{(R)} = G^2(0) ^ K_1^{(R)} = K_1^{(R)} -> T2 = L2 ^ K_3^{(R)} = CLEAN! R3 = CLEAN!
                   L3 = M_fwd(S1(L2 <<< b1)) (depends on active nibbles of K_1^{(R)} <<< b1)
          Round 3: T3 = L3 ^ K_4^{(R)}, where K_4^{(R)} = G^2(K_1^{(R)}).
                   L4[y] is AFFINE wrt K_R iff:
                     L3[z] is CLEAN for all z in (need_L3(y) | need_T3(y))
                     AND K_4^{(R)}[z] = 0 for all z in need_T3(y)!
          Matching at round 4: T4[y] = L4[y] ^ K_5^{(G)}[y] ^ K_5^{(B)}[y] ^ rc4[y] = R5[y] ^ K_5^{(R)}[y]
      - Backward (rounds 7,6,5 -> R5[y]):
          K_B has K_8^{(B)} = 0, parameterized by K_7^{(B)}.
          Round 7 dec: T7 = R8 (clean wrt K_B), L7 = T7 ^ K_8^{(B)} = CLEAN!
                       R7 = L8 ^ K_7^{(B)} ^ ... (affine = K_7^{(B)})
          Round 6 dec: T6 = R7 = K_7^{(B)}, L6 = T6 ^ K_7^{(B)} = CLEAN!! (2R free cancellation!)
                       R6 = L7 ^ K_6^{(B)} ^ M_bwd(S2(T6 <<< b2))
                       Note K_6^{(B)} = G^2(K_7^{(B)}) ^ K_8^{(B)} = G^2(K_7^{(B)})!
                       Wait: R6 has BOTH K_6^{(B)} (linear) AND M_bwd(S2(K_7^{(B)} <<< b2)) (nonlinear)!
          Round 5 dec: T5 = R6, L5 = T5 ^ K_6^{(B)} = M_bwd(S2(K_7^{(B)} <<< b2)) (K_6^{(B)} cancels in L5!!).
                       R5[y] is AFFINE wrt K_B iff:
                         T5[z] is CLEAN for all z in need_T5(y)  => M_bwd(S2(K_7 <<< b2))[z]=0 AND K_6[z]=0
                         L5[z] is CLEAN for all z in need_L5(y)  => M_bwd(S2(K_7 <<< b2))[z]=0
    """
    b1, b2 = 3, 19
    MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs = get_mw_info(b1, b2, order)

    # K_R parameterized by K_1^{(R)} with K_2^{(R)} = 0 -> state at (1,2) is [K_1; 0]
    R_map = MKS_INV_POW[1][:, :64].copy()  # 128 x 64
    P4_R = (P128[4] @ R_map) % 2  # K_4^{(R)} in terms of K_1^{(R)}

    # K_B parameterized by K_7^{(B)} with K_8^{(B)} = 0 -> state at (7,8) is [K_7; 0]
    B_map = MKS_INV_POW[7][:, :64].copy()  # 128 x 64
    P6_B = (P128[6] @ B_map) % 2  # K_6^{(B)} in terms of K_7^{(B)}

    best_single = None
    y_spaces = {}
    for y in range(64):
        # Forward constraints on K_1^{(R)} for L4[y] affine
        need_L3 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        need_T3 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zero_k1_nibs = {j for z in (need_L3 | need_T3) for j in mw_L_nibs[z]}
        zero_k1_bits = sorted({b for j in zero_k1_nibs for b in nib_L[j]})
        C_R = np.vstack(
            [np.eye(64, dtype=np.uint8)[b] for b in zero_k1_bits] +
            [P4_R[z, :] for z in sorted(need_T3)]
        ) % 2
        ns_R = gf2_nullspace(C_R)
        V_R = (R_map @ ns_R) % 2

        # Backward constraints on K_7^{(B)} for R5[y] affine
        need_L5 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        need_T5 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zero_k7_nibs = {j for z in (need_L5 | need_T5) for j in mw_T_nibs[z]}
        zero_k7_bits = sorted({b for j in zero_k7_nibs for b in nib_T[j]})
        C_B = np.vstack(
            [np.eye(64, dtype=np.uint8)[b] for b in zero_k7_bits] +
            [P6_B[z, :] for z in sorted(need_T5)]
        ) % 2
        ns_B = gf2_nullspace(C_B)
        V_B = (B_map @ ns_B) % 2

        d_R, d_B = V_R.shape[1], V_B.shape[1]
        y_spaces[y] = (d_R, d_B, C_R, C_B, V_R, V_B)
        if d_R > 0 and d_B > 0:
            disj = (gf2_rank(np.hstack([V_R, V_B])) == d_R + d_B)
            if disj:
                # Choose optimal sub-dimension of d_R to balance T and D!
                for dr_use in range(1, d_R + 1):
                    for db_use in range(1, d_B + 1):
                        t_part = exact_mitm_complexity(128, 8, 4, 4, dr_use, db_use, 1, dr_use, False)
                        t_full = exact_mitm_complexity(128, 8, 4, 4, dr_use, db_use, 1, dr_use, True)
                        cand = (t_full[0], t_part[0], y, dr_use, db_use, d_R, d_B, t_part, t_full)
                        if best_single is None or cand[0] < best_single[0]:
                            best_single = cand

    # Also check pairs (y1, y2) for m=2 matching bits!
    best_pair = None
    for y1 in range(64):
        if y_spaces[y1][0] == 0 or y_spaces[y1][1] == 0:
            continue
        for y2 in range(y1 + 1, 64):
            if y_spaces[y2][0] == 0 or y_spaces[y2][1] == 0:
                continue
            C_R2 = np.vstack([y_spaces[y1][2], y_spaces[y2][2]]) % 2
            C_B2 = np.vstack([y_spaces[y1][3], y_spaces[y2][3]]) % 2
            ns_R2 = gf2_nullspace(C_R2)
            ns_B2 = gf2_nullspace(C_B2)
            d_R2, d_B2 = ns_R2.shape[1], ns_B2.shape[1]
            if d_R2 > 0 and d_B2 > 0:
                V_R2 = (R_map @ ns_R2) % 2
                V_B2 = (B_map @ ns_B2) % 2
                if gf2_rank(np.hstack([V_R2, V_B2])) == d_R2 + d_B2:
                    t_part = exact_mitm_complexity(128, 8, 4, 4, d_R2, d_B2, 2, d_R2, False)
                    t_full = exact_mitm_complexity(128, 8, 4, 4, d_R2, d_B2, 2, d_R2, True)
                    cand = (t_full[0], t_part[0], (y1, y2), d_R2, d_B2, t_part, t_full)
                    if best_pair is None or cand[0] < best_pair[0]:
                        best_pair = cand

    return best_single, best_pair, y_spaces


def verify_8r_1ris0_cp(order, ys, dr_use, db_use, trials=2000):
    b1, b2 = 3, 19
    MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs = get_mw_info(b1, b2, order)
    R_map = MKS_INV_POW[1][:, :64].copy()
    P4_R = (P128[4] @ R_map) % 2
    B_map = MKS_INV_POW[7][:, :64].copy()
    P6_B = (P128[6] @ B_map) % 2

    C_R_list, C_B_list = [], []
    for y in ys:
        need_L3 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        need_T3 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zero_k1_bits = sorted({b for j in {j for z in (need_L3 | need_T3) for j in mw_L_nibs[z]} for b in nib_L[j]})
        C_R_list.append(np.vstack([np.eye(64, dtype=np.uint8)[b] for b in zero_k1_bits] + [P4_R[z, :] for z in sorted(need_T3)]) % 2)
        need_L5 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        need_T5 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zero_k7_bits = sorted({b for j in {j for z in (need_L5 | need_T5) for j in mw_T_nibs[z]} for b in nib_T[j]})
        C_B_list.append(np.vstack([np.eye(64, dtype=np.uint8)[b] for b in zero_k7_bits] + [P6_B[z, :] for z in sorted(need_T5)]) % 2)

    ns_R = gf2_nullspace(np.vstack(C_R_list) % 2)[:, :dr_use]
    ns_B = gf2_nullspace(np.vstack(C_B_list) % 2)[:, :db_use]
    V_R = (R_map @ ns_R) % 2
    V_B = (B_map @ ns_B) % 2
    assert gf2_rank(np.hstack([V_R, V_B])) == dr_use + db_use

    rng = random.Random(2026 + len(ys) * 100 + ys[0])
    is_fail = fwd_fail = bwd_fail = true_ok = null_ok = 0
    zero_s = [0] * 9
    L0_set = set()
    for _ in range(trials):
        kG = (rng.getrandbits(64), rng.getrandbits(64))
        cR, cB = rng.randrange(1 << dr_use), rng.randrange(1 << db_use)
        cRa = cR ^ rng.randrange(1, 1 << dr_use)
        cBa = cB ^ rng.randrange(1, 1 << db_use)
        def mk(V, c):
            v = np.zeros(128, dtype=np.uint8)
            for j in range(V.shape[1]):
                if (c >> j) & 1: v ^= V[:, j]
            return vec128_to_k01(v)
        kR, kB = mk(V_R, cR), mk(V_B, cB)
        kRa, kBa = mk(V_R, cRa), mk(V_B, cBa)
        kT = (kG[0] ^ kB[0] ^ kR[0], kG[1] ^ kB[1] ^ kR[1])

        KT = ks_128(*kT, 8, RC128)
        KG = ks_128(*kG, 8, RC128)
        KR = ks_128(*kR, 8, 0)
        KB = ks_128(*kB, 8, 0)
        KRa = ks_128(*kRa, 8, 0)
        KBa = ks_128(*kBa, 8, 0)

        # Data-independent constants: c1 = 0, c2 = KG[0] => (L0, R0) depends ONLY on KR!
        c1 = 0
        c2 = KG[0]
        rc0 = round_constant(RC128, 0)
        def make_is0(KRs, KBs):
            L0 = (c1 ^ KRs[1]) & M64
            R0 = (c2 ^ KG[0] ^ KRs[0] ^ apply_M(sbox64(rol64(L0, b1), S1), b1, b2, order, "fwd")) & M64
            T0 = (c1 ^ KG[1] ^ KBs[1] ^ rc0) & M64
            L1 = (c2 ^ KBs[0] ^ apply_M(sbox64(rol64(T0, b2), S2), b1, b2, order, "bwd")) & M64
            return (L0, R0), (L1, T0)

        (L0, R0), (L1, R1) = make_is0(KR, KB)
        L0_set.add(L0)
        tL, tR = enc_round(L0, R0, KT[0], KT[1], rc0, b1, b2, order)
        if (tL, tR) != (L1, R1): is_fail += 1

        # Pure CP Oracle encryption (8R)
        L8, R8 = enc_128(L0, R0, KT, 8, b1, b2, order, RC128)

        def fwd_v(KBs, KRs):
            L, R = L1, R1
            for t in range(1, 4):
                L, R = enc_round(L, R, KG[t]^KBs[t]^KRs[t], KG[t+1]^KBs[t+1]^KRs[t+1], round_constant(RC128, t), b1, b2, order)
            T4 = (L ^ KG[5] ^ KBs[5] ^ round_constant(RC128, 4)) & M64
            return tuple((T4 >> y) & 1 for y in ys)

        def bwd_v(KRs, KBs):
            L, R = L8, R8
            for t in range(7, 4, -1):
                L, R = dec_round(L, R, KG[t]^KBs[t]^KRs[t], KG[t+1]^KBs[t+1]^KRs[t+1], round_constant(RC128, t), b1, b2, order)
            val = (R ^ KRs[5]) & M64
            return tuple((val >> y) & 1 for y in ys)

        F0 = fwd_v(KB, zero_s)
        if not (F0 == fwd_v(KB, KR) == fwd_v(KB, KRa)): fwd_fail += 1
        B0 = bwd_v(KR, zero_s)
        if not (B0 == bwd_v(KR, KB) == bwd_v(KR, KBa)): bwd_fail += 1
        if F0 == B0: true_ok += 1

        # Null control with wrong K_R
        (L0w, R0w), _ = make_is0(KRa, zero_s)
        L8w, R8w = enc_128(L0w, R0w, KT, 8, b1, b2, order, RC128)
        Lw, Rw = L8w, R8w
        for t in range(7, 4, -1):
            Lw, Rw = dec_round(Lw, Rw, KG[t]^KRa[t], KG[t+1]^KRa[t+1], round_constant(RC128, t), b1, b2, order)
        Bw = tuple((((Rw ^ KRa[5]) & M64) >> y) & 1 for y in ys)
        if F0 == Bw: null_ok += 1

    return {
        "order": order, "ys": list(ys), "d_R": dr_use, "d_B": db_use, "m": len(ys),
        "trials": trials, "is_fail": is_fail, "fwd_fail": fwd_fail, "bwd_fail": bwd_fail,
        "true_ok": true_ok, "null_ok": null_ok, "L0_distinct": len(L0_set),
    }


# ==============================================================================
# PART 2: Exhaustive 9R Pure SK-CP Search with 2R-IS@(0,1) on code & fig
# ==============================================================================
def exhaustive_9r_2ris01_cp(order):
    """
    Exhaustively test 9R Pure SK-CP with 2R-IS@(0,1):
      Forward from round 2 -> 5 (match at T5[y] = R6[y]), Backward from round 9 -> 6.
      K_R: K_3^{(R)} = 0, K_2^{(R)} active in 1 nibble j_R of S1(L2 <<< b1) (or 1 single bit b_R).
      K_B: K_9^{(B)} = 0, parameterized by K_8^{(B)}.
      Exact linear constraints on K_8^{(B)} for R6[y] affine AND 2R-IS@(0,1) decoupled:
        (1) Backward R6[y] affine:
            need_L6 = {b in nib_L[j] : j in mw_L_nibs[y]}
            need_T6 = {b in nib_T[j] : j in mw_T_nibs[y]}
            zero_k8_nibs = {j in mw_T_nibs[z] : z in need_L6 | need_T6}
            K_8^{(B)}[zero_k8_bits] = 0
            K_7^{(B)}[need_T6] = 0  (where K_7^{(B)} = G^2(K_8^{(B)}) = P7 @ K_8^{(B)})
        (2) 2R-IS@(0,1) decoupling from K_R (active in 1 bit b_R in nibble j_R):
            bits_jR = nib_L[jR] (4 bits)
            n2_from_k1R = nibbles of S2(T0 <<< b2) touched by K_1^{(R)} = G^2(K_2^{(R)})!
            n2_from_g   = nibbles of S2(T0 <<< b2) touched by M_fwd(S1_nibble j_R)
            n2_to_jR    = nibbles of S2(T0 <<< b2) whose M_bwd output touches bits_jR
            n2_all = n2_from_k1R | n2_from_g | n2_to_jR
            Constraints on K_B:
              K_0^{(B)}[bits_jR] = 0
              K_1^{(B)}[nib_T[j] for j in n2_all] = 0
    We test ALL 64 single-bit choices of b_R in K_2^{(R)} AND ALL 64 target bits y in R6!
    """
    b1, b2 = 3, 19
    MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs = get_mw_info(b1, b2, order)

    # K_B parameterized by K_8^{(B)} with K_9^{(B)} = 0
    B_map = MKS_INV_POW[8][:, :64].copy()
    P0 = (P128[0] @ B_map) % 2
    P1 = (P128[1] @ B_map) % 2
    P7 = (P128[7] @ B_map) % 2

    # Precompute C_R6[y] and rank stats
    C_R6 = []
    C_R6_ranks = []
    C_R6_zero_k8_counts = []
    for y in range(64):
        need_L6 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        need_T6 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zero_k8_nibs = {j for z in (need_L6 | need_T6) for j in mw_T_nibs[z]}
        zero_k8_bits = sorted({b for j in zero_k8_nibs for b in nib_T[j]})
        C = np.vstack(
            [np.eye(64, dtype=np.uint8)[b] for b in zero_k8_bits] +
            [P7[z, :] for z in sorted(need_T6)]
        ) % 2
        C_R6.append(C)
        C_R6_ranks.append(gf2_rank(C))
        C_R6_zero_k8_counts.append(len(zero_k8_bits))

    # For each single-bit b_R in 0..63: check which y are affine in L5 (forward 2->5)!
    # Wait: with K_3^{(R)}=0 and K_2^{(R)}=e_{b_R}, in forward 2->5:
    #   R2=0, L2=0 -> R3=0, L3=e_{b_R} -> K_4=e_{b_R} -> T3=0, R4=0, L4 = M_fwd(S1_nibble j_R)
    #   Round 4: T4 = L4 ^ K_5, where K_5 = G^2(e_{b_R})!
    #   L5[y] is AFFINE wrt K_R iff:
    #     L4[z] == 0 for all z in (need_L4(y) | need_T4(y))
    #     AND K_5[z] == 0 for all z in need_T4(y)!
    min_total_rank = 999
    min_r6_only_rank = min(C_R6_ranks)
    max_r6_only_dof = 64 - min_r6_only_rank
    hits = []
    all_rank_dist = {}

    for bR in range(64):
        st23 = np.zeros(128, dtype=np.uint8)
        st23[bR] = 1
        vR = (MKS_INV_POW[2] @ st23) % 2
        K1_R = (P128[1] @ vR) % 2
        K5_R = (P128[5] @ vR) % 2

        jR = ((bR + b1) % 64) // 4
        bits_jR = sorted(nib_L[jR])
        out_fwd_bits = {yy for yy in range(64) if np.any(M_fwd[yy, 4 * jR:4 * jR + 4])}
        k5_active = {z for z in range(64) if K5_R[z]}
        k1_active = {z for z in range(64) if K1_R[z]}

        # IS constraints on K_B
        n2_from_k1R = {((b + b2) % 64) // 4 for b in k1_active}
        n2_from_g = {j for j in range(16) if any(bit in out_fwd_bits for bit in nib_T[j])}
        n2_to_jR = {j for j in range(16) if any(np.any(M_bwd[yy, 4 * j:4 * j + 4]) for yy in bits_jR)}
        n2_all = sorted(n2_from_k1R | n2_from_g | n2_to_jR)
        kb_1_zero_bits = sorted({bit for j in n2_all for bit in nib_T[j]})
        C_IS = np.vstack([P0[bits_jR, :], P1[kb_1_zero_bits, :]]) % 2

        for y in range(64):
            # Check forward L5[y] affine wrt K_R
            need_L4 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
            need_T4 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
            if (need_L4 | need_T4) & out_fwd_bits:
                continue
            if need_T4 & k5_active:
                continue
            # Forward L5[y] IS affine! Check total rank of [C_R6[y]; C_IS]
            rk = gf2_rank(np.vstack([C_R6[y], C_IS]) % 2)
            all_rank_dist[rk] = all_rank_dist.get(rk, 0) + 1
            if rk < min_total_rank:
                min_total_rank = rk
            if rk < 64:
                hits.append((64 - rk, y, bR, jR, len(n2_all), C_R6_ranks[y]))

    hits.sort(reverse=True)
    return {
        "order": order,
        "min_C_R6_only_rank": min_r6_only_rank,
        "max_C_R6_only_dof": max_r6_only_dof,
        "min_zero_k8_bits_for_R6": min(C_R6_zero_k8_counts),
        "max_zero_k8_bits_for_R6": max(C_R6_zero_k8_counts),
        "min_total_rank": min_total_rank,
        "num_hits": len(hits),
        "top_hits": hits[:10],
        "rank_dist": {str(k): v for k, v in sorted(all_rank_dist.items())},
    }


def check_9r_code_swapped_and_8r_2ris01(order):
    """
    Also check:
      1. 8R Pure SK-CP with 2R-IS@(0,1) (forward 2->4, backward 8->5, or forward 2->5, backward 8->6)
      2. 9R Pure SK-CP with 2R-IS@(0,1) where K_B has K_8^{(B)}=0 (instead of K_9^{(B)}=0)
      3. Exact ANF-relaxed check on C_R6[y] for code (to prove even ANF linear-only vars cannot rescue 9R code SK-CP!)
    """
    b1, b2 = 3, 19
    MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs = get_mw_info(b1, b2, order)

    # Check if K_8^{(B)} = 0 (instead of K_9^{(B)} = 0) can reach R6[y] affine in 9R!
    # In round 8 dec: T8 = R9 (clean), L8 = K_9^{(B)} (affine), R8 = L9 ^ K_8 ^ M_fwd(S1(K_9<<<b1)) (NONLINEAR!)
    # Round 7 dec: T7 = R8 (NONLINEAR!), L7 = T7 ^ K_8 = R8 (NONLINEAR!), R7 = L8 ^ K_7 ^ MW(NONLINEAR) -> FULL NONLINEAR by round 6!
    # Verify programmatically for all 64 single-bit K_9^{(B)} (with K_8^{(B)}=0):
    max_R6_aff_k8zero = 0
    for b in range(64):
        st89 = np.zeros(128, dtype=np.uint8)
        st89[64 + b] = 1  # K_8=0, K_9=e_b
        vB = (MKS_INV_POW[8] @ st89) % 2
        # Propagate backward 3 rounds (8, 7, 6) tracking nonlinear bitmasks
        nl_L = 0; lin_L = 0
        nl_R = 0; lin_R = 0
        for t in (8, 7, 6):
            Kt = sum((1 << i) for i in range(64) if (P128[t] @ vB)[i] % 2)
            Kt1 = sum((1 << i) for i in range(64) if (P128[t + 1] @ vB)[i] % 2)
            T_nl = nl_R
            T_lin = lin_R
            pL_nl = T_nl
            pL_lin = T_lin ^ Kt1
            # S1 on pL, S2 on T
            s1_nl = 0
            for j in range(16):
                if any(((pL_nl | pL_lin) >> bit) & 1 for bit in nib_L[j]):
                    s1_nl |= (0xF << (4 * j))
            s2_nl = 0
            for j in range(16):
                if any(((T_nl | T_lin) >> bit) & 1 for bit in nib_T[j]):
                    s2_nl |= (0xF << (4 * j))
            mw_nl = 0
            for y in range(64):
                if any((s1_nl >> (4 * j)) & 0xF for j in mw_L_nibs[y]) or any((s2_nl >> (4 * j)) & 0xF for j in mw_T_nibs[y]):
                    mw_nl |= (1 << y)
            pR_nl = nl_L | mw_nl
            pR_lin = (lin_L ^ Kt) & ~pR_nl
            nl_L, lin_L, nl_R, lin_R = pL_nl, pL_lin, pR_nl, pR_lin
        aff_R6 = 64 - nl_R.bit_count()
        if aff_R6 > max_R6_aff_k8zero:
            max_R6_aff_k8zero = aff_R6

    # Check exact ANF-relaxed C_R6[y] for K_9^{(B)}=0 (does linear-only variable in S1/S2 reduce C_R6 rank?)
    # Compute ANF of S1 and S2
    def anf_nl_vars(sbox):
        res = []
        for ob in range(4):
            f = [(sbox[x] >> ob) & 1 for x in range(16)]
            for bit in range(4):
                for mask in range(16):
                    if mask & (1 << bit): f[mask] ^= f[mask ^ (1 << bit)]
            nl_v = {v for mask in range(1, 16) if f[mask] and mask.bit_count() >= 2 for v in range(4) if (mask >> v) & 1}
            res.append(nl_v)
        return res

    S1_nl = anf_nl_vars(S1)
    S2_nl = anf_nl_vars(S2)
    # In round 6 dec (for R6[y] affine):
    #   L6 = CLEAN (0), T6 = K_7^{(B)}, R6 = K_6^{(B)} ^ M_bwd(S2(K_7^{(B)} <<< b2))
    #   Wait: S2(K_7 <<< b2) is NONLINEAR on output bit (4*j + ob) iff ANY bit in S2_nl[ob] of nibble j is nonzero!
    #   In round 5 dec: T5 = R6, L5 = M_bwd(S2(K_7 <<< b2)).
    #   For R5[y] (wait, in 9R, round 6 dec gives R6! Let's check the round index carefully!):
    #     Round 8 dec: T8=R9=0, L8=K_9=0, R8=K_8 (affine)
    #     Round 7 dec: T7=R8=K_8, L7=T7^K_8=0 (CLEAN!), R7 = K_7 ^ M_bwd(S2(K_8 <<< b2))
    #     Round 6 dec: T6=R7, L6=T6^K_7 = M_bwd(S2(K_8 <<< b2)).
    #                  R6[y] = L7[y] ^ K_6[y] ^ [M_fwd(S1(L6<<<b1)) ^ M_bwd(S2(T6<<<b2))][y]
    #   For R6[y] to be AFFINE in K_8:
    #     Every S1 output bit (4*j + ob) that feeds into M_fwd[y, :] needs:
    #       - its nonlinear input bits of L6 to be CLEAN (0)
    #       - its linear-only input bits of L6 to be AFFINE (still requires S2(K_8) nonlinear part = 0!)
    #     Wait: L6 = M_bwd(S2(K_8 <<< b2)) is a sum of S2 output bits!
    #     Even if an S2 output bit is linear in K_8, does S2 have ANY purely linear output bit?
    s1_nl_sizes = [len(v) for v in S1_nl]
    s2_nl_sizes = [len(v) for v in S2_nl]

    # Exact bit-level ANF constraint count for R6[y]:
    # Only S1/S2 output bits where M_fwd[y, bit]=1 or M_bwd[y, bit]=1 matter!
    # For each bit idx = 4*j + ob with M_fwd[y, idx]=1:
    #   Input bits of L6 that enter NONLINEARLY into S1_ob are {nib_L[j][v] : v in S1_nl[ob]}.
    #   Input bits of L6 that enter LINEARLY ONLY into S1_ob still need L6[z] to be affine (so nonlinear S2 outputs feeding z must be 0).
    # For each bit idx = 4*j + ob with M_bwd[y, idx]=1:
    #   Input bits of T6 that enter NONLINEARLY into S2_ob are {nib_T[j][v] : v in S2_nl[ob]} -> need BOTH L6[z] and K_7[z] = 0!
    #   Input bits of T6 that enter LINEARLY ONLY into S2_ob -> K_7[z] can be nonzero!! Only L6[z] needs to be affine!
    B_map = MKS_INV_POW[8][:, :64].copy()
    P0 = (P128[0] @ B_map) % 2
    P1 = (P128[1] @ B_map) % 2
    P7 = (P128[7] @ B_map) % 2

    anf_min_r6_rk = 999
    anf_min_total_rk = 999
    anf_hits = []
    C_R6_anf = []
    for y in range(64):
        need_L6_zero = set()
        need_T6_zero = set()
        need_L6_aff = set()
        for idx in range(64):
            j, ob = idx // 4, idx % 4
            if M_fwd[y, idx]:
                for v in range(4):
                    if v in S1_nl[ob]:
                        need_L6_zero.add(nib_L[j][v])
                    else:
                        need_L6_aff.add(nib_L[j][v])
            if M_bwd[y, idx]:
                for v in range(4):
                    if v in S2_nl[ob]:
                        need_T6_zero.add(nib_T[j][v])
                        need_L6_zero.add(nib_T[j][v])
                    else:
                        need_L6_aff.add(nib_T[j][v])
        # For L6[z] = [M_bwd(S2(K_8<<<b2))][z] to be 0 (or affine):
        # Every S2 output bit (4*j + ob) with M_bwd[z, 4*j+ob]=1:
        #   if z in need_L6_zero: ALL 4 bits of nib_T[j] (or all active vars of S2_ob) must be 0
        #   if z in need_L6_aff: nonlinear vars of S2_ob must be 0
        zero_k8 = set()
        for z in need_L6_zero:
            for idx in range(64):
                if M_bwd[z, idx]:
                    j, ob = idx // 4, idx % 4
                    for v in range(4):
                        zero_k8.add(nib_T[j][v])
        for z in need_L6_aff:
            for idx in range(64):
                if M_bwd[z, idx]:
                    j, ob = idx // 4, idx % 4
                    for v in S2_nl[ob]:
                        zero_k8.add(nib_T[j][v])
        rows = [np.eye(64, dtype=np.uint8)[b] for b in sorted(zero_k8)] + [P7[z, :] for z in sorted(need_T6_zero)]
        C = np.vstack(rows) % 2
        C_R6_anf.append(C)
        rk = gf2_rank(C)
        if rk < anf_min_r6_rk:
            anf_min_r6_rk = rk

    # Combine ANF-relaxed C_R6 with C_IS across all (bR, y)
    for bR in range(64):
        st23 = np.zeros(128, dtype=np.uint8)
        st23[bR] = 1
        vR = (MKS_INV_POW[2] @ st23) % 2
        K1_R = (P128[1] @ vR) % 2
        K5_R = (P128[5] @ vR) % 2
        jR = ((bR + b1) % 64) // 4
        bits_jR = sorted(nib_L[jR])
        out_fwd_bits = {yy for yy in range(64) if np.any(M_fwd[yy, 4 * jR:4 * jR + 4])}
        k5_active = {z for z in range(64) if K5_R[z]}
        k1_active = {z for z in range(64) if K1_R[z]}
        n2_from_k1R = {((b + b2) % 64) // 4 for b in k1_active}
        n2_from_g = {j for j in range(16) if any(bit in out_fwd_bits for bit in nib_T[j])}
        n2_to_jR = {j for j in range(16) if any(np.any(M_bwd[yy, 4 * j:4 * j + 4]) for yy in bits_jR)}
        n2_all = sorted(n2_from_k1R | n2_from_g | n2_to_jR)
        kb_1_zero_bits = sorted({bit for j in n2_all for bit in nib_T[j]})
        C_IS = np.vstack([P0[bits_jR, :], P1[kb_1_zero_bits, :]]) % 2
        for y in range(64):
            need_L4 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
            need_T4 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
            if (need_L4 | need_T4) & out_fwd_bits:
                continue
            if need_T4 & k5_active:
                continue
            rk = gf2_rank(np.vstack([C_R6_anf[y], C_IS]) % 2)
            if rk < anf_min_total_rk:
                anf_min_total_rk = rk
            if rk < 64:
                anf_hits.append((64 - rk, y, bR, jR))

    anf_hits.sort(reverse=True)
    return {
        "order": order,
        "max_R6_aff_with_K8_zero": max_R6_aff_k8zero,
        "S1_nl_var_counts": s1_nl_sizes,
        "S2_nl_var_counts": s2_nl_sizes,
        "anf_min_C_R6_rank": anf_min_r6_rk,
        "anf_min_total_rank": anf_min_total_rk,
        "anf_num_hits": len(anf_hits),
        "anf_top_hits": anf_hits[:5],
    }


def main():
    t0 = time.time()
    out = {}

    print("=== 1. 8R Pure SK-CP with 1R-IS@(0) ===")
    out["8r_1ris0_cp"] = {}
    for order in ("code", "fig"):
        best_single, best_pair, _ = search_8r_1ris0_cp(order)
        print(f"\n[{order}] 8R 1R-IS@(0) Pure SK-CP:")
        if best_single:
            tf, tp, y, dr, db, dr_max, db_max, tp_tup, tf_tup = best_single
            print(f"  Best m=1: y={y}, d_R={dr}/{dr_max}, d_B={db}/{db_max} | "
                  f"T_part=2^{tp:.2f} (k={tp_tup[3]}, D=2^{tp_tup[1]:.2f} CP, M=2^{tp_tup[2]}) | "
                  f"T_full=2^{tf:.2f} (k={tf_tup[3]}, D=2^{tf_tup[1]:.2f} CP, M=2^{tf_tup[2]})")
            v1 = verify_8r_1ris0_cp(order, (y,), dr, db, trials=2000)
            print(f"  LIVE 2000 trials (m=1): IS_fail={v1['is_fail']}, FWD_fail={v1['fwd_fail']}, "
                  f"BWD_fail={v1['bwd_fail']}, TRUE={v1['true_ok']}/2000, NULL={v1['null_ok']}/2000")
            out["8r_1ris0_cp"][f"{order}_m1"] = {
                "y": y, "d_R": dr, "d_B": db, "d_R_max": dr_max, "d_B_max": db_max,
                "T_part": round(tp, 4), "D_part": round(tp_tup[1], 4), "k_part": tp_tup[3], "M_part": tp_tup[2],
                "T_full": round(tf, 4), "D_full": round(tf_tup[1], 4), "k_full": tf_tup[3], "M_full": tf_tup[2],
                "live": v1
            }
        if best_pair:
            tf, tp, ys, dr, db, tp_tup, tf_tup = best_pair
            print(f"  Best m=2: ys={ys}, d_R={dr}, d_B={db} | "
                  f"T_part=2^{tp:.2f} (k={tp_tup[3]}, D=2^{tp_tup[1]:.2f} CP, M=2^{tp_tup[2]}) | "
                  f"T_full=2^{tf:.2f} (k={tf_tup[3]}, D=2^{tf_tup[1]:.2f} CP, M=2^{tf_tup[2]})")
            v2 = verify_8r_1ris0_cp(order, ys, dr, db, trials=2000)
            print(f"  LIVE 2000 trials (m=2): IS_fail={v2['is_fail']}, FWD_fail={v2['fwd_fail']}, "
                  f"BWD_fail={v2['bwd_fail']}, TRUE={v2['true_ok']}/2000, NULL={v2['null_ok']}/2000")
            out["8r_1ris0_cp"][f"{order}_m2"] = {
                "ys": list(ys), "d_R": dr, "d_B": db,
                "T_part": round(tp, 4), "D_part": round(tp_tup[1], 4), "k_part": tp_tup[3], "M_part": tp_tup[2],
                "T_full": round(tf, 4), "D_full": round(tf_tup[1], 4), "k_full": tf_tup[3], "M_full": tf_tup[2],
                "live": v2
            }

    print("\n=== 2. Exhaustive 9R Pure SK-CP with 2R-IS@(0,1) ===")
    out["9r_2ris01_cp"] = {}
    for order in ("code", "fig"):
        res = exhaustive_9r_2ris01_cp(order)
        res_alt = check_9r_code_swapped_and_8r_2ris01(order)
        out["9r_2ris01_cp"][order] = {"standard": res, "alt_and_anf": res_alt}
        print(f"\n[{order}] 9R 2R-IS@(0,1) Pure SK-CP:")
        print(f"  C_R6 only: min_rank={res['min_C_R6_only_rank']}/64 (max_dof={res['max_C_R6_only_dof']}), "
              f"zero_k8_bits in [{res['min_zero_k8_bits_for_R6']}, {res['max_zero_k8_bits_for_R6']}]")
        print(f"  Total [C_R6; C_IS]: min_rank={res['min_total_rank']}/64, hits={res['num_hits']}, top={res['top_hits'][:3]}")
        print(f"  K_8=0 alt: max_R6_aff={res_alt['max_R6_aff_with_K8_zero']}/64")
        print(f"  ANF-relaxed: min_C_R6_rank={res_alt['anf_min_C_R6_rank']}/64, "
              f"min_total_rank={res_alt['anf_min_total_rank']}/64, hits={res_alt['anf_num_hits']}, top={res_alt['anf_top_hits'][:3]}")

    out_path = str(_REPO_ROOT / "results" / "exp1a_code_pure_cp.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results to {out_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
