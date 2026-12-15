#!/usr/bin/env python3
"""
Task 2: Push LLBC-128-128 (fig) System A beyond 9R & Globally Optimize 9R Pure SK-CP:
  (a) 3R Initial Structure (3R-IS)@(0,1,2) for 10R fig SK-CP: exact decoupling constraints & rank proof
  (b) Indirect matching via MixWord rank-63 B matrix / 1-bit parity elimination (par(B*x)=0):
      check 10R parity matching (fwd par(L_6), bwd par(R_6), middle-round par(L_6^R_5^K_5))
  (c) Vaziri exact ANF + GF(2) linear-subspace tracking for 10R fig (and 9R tightening)
  (d) Exhaustive global optimization of 9R fig Pure SK-CP (2R-IS@(0,1)) over all 16 nibbles j_R,
      all subsets S <= nib_L[j_R] (|S|=1..4), all y in 0..63, all pairs (y1,y2), and live 2000-trial verification!
"""
import itertools
import json
import math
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
# (a) 3R Initial Structure @(0,1,2) for 10R fig SK-CP
# ==============================================================================
def test_3r_is_10r_fig():
    """
    For 10R fig SK-CP with 3R-IS@(0,1,2):
      Forward from round 3 -> 6 (3 rounds + match at round 6: T_6[y] = R_7[y])
      Backward from round 10 -> 7 (3 rounds: 9, 8, 7)
      K_R: K_4^{(R)} = 0, K_3^{(R)} = e_{b_R} (1 bit in nibble j_R of S1(L_2 <<< b1))
      K_B: K_{10}^{(B)} = 0, parameterized by K_9^{(B)}.
      In 3R-IS@(0,1,2), trace K_R backward through rounds 2, 1, 0:
        - Round 2: T_2 = R_3 (indep of K_R). L_2 = T_2 ^ K_3^{(R)} -> active in nibble j_R of S1(L_2).
                   Output M_fwd(g_R) feeds into R_2 = T_1 (along with K_2^{(R)} = G^2(K_3^{(R)})).
        - Round 1: T_1 = R_2 has K_R active on bits (K_2^{(R)} | out_fwd(j_R)).
                   -> Nibbles N_T1 of S2(T_1 <<< b2) are active in K_R!
                   -> Also L_1 = T_1 ^ K_2^{(R)} has K_R active on out_fwd(j_R) -> nibbles N_L1 of S1(L_1 <<< b1)!
                   -> For S2(T_1) and S1(L_1) to decouple K_B from K_R:
                        K_B must be ZERO on N_T1 (in T_1) AND N_L1 (in L_1),
                        AND T_0 = R_1 gets K_R from K_1^{(R)} | M_bwd(N_T1) | M_fwd(N_L1)!
        - Round 0: T_0 = R_1 has K_R active on bits (K_1^{(R)} | M_bwd(N_T1) | M_fwd(N_L1)).
                   -> Nibbles N_T0 of S2(T_0 <<< b2) are active in K_R!
                   -> For S2(T_0) to decouple K_B from K_R, K_1^{(B)} must be ZERO on all bits in nib_T[N_T0]!
      Check |N_T1|, |N_L1|, |N_T0| and exact rank of [C_R7(y); C_IS_3R(b_R)] for ALL 64 x 64 pairs!
    """
    b1, b2, order = 3, 19, "fig"
    MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs = get_mw_info(b1, b2, order)

    B_map = MKS_INV_POW[9][:, :64].copy()  # K_10=0, K_9 free
    P0 = (P128[0] @ B_map) % 2
    P1 = (P128[1] @ B_map) % 2
    P2 = (P128[2] @ B_map) % 2
    P8 = (P128[8] @ B_map) % 2

    # C_R7[y] on K_9^{(B)} (same structure as C_R6[y] on K_8^{(B)}!)
    C_R7 = []
    for y in range(64):
        need_L7 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        need_T7 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zero_k9_nibs = {j for z in (need_L7 | need_T7) for j in mw_T_nibs[z]}
        zero_k9_bits = sorted({b for j in zero_k9_nibs for b in nib_T[j]})
        C = np.vstack([np.eye(64, dtype=np.uint8)[b] for b in zero_k9_bits] + [P8[z, :] for z in sorted(need_T7)]) % 2
        C_R7.append(C)

    min_nT0 = 99
    min_rk = 999
    hits = 0
    for bR in range(64):
        st34 = np.zeros(128, dtype=np.uint8)
        st34[bR] = 1  # K_3=e_bR, K_4=0
        vR = (MKS_INV_POW[3] @ st34) % 2
        K1_R = {z for z in range(64) if (P128[1] @ vR)[z] % 2}
        K2_R = {z for z in range(64) if (P128[2] @ vR)[z] % 2}
        jR = ((bR + b1) % 64) // 4
        out_fwd_jR = {yy for yy in range(64) if np.any(M_fwd[yy, 4 * jR:4 * jR + 4])}

        # Round 1 active bits of K_R in T_1 and L_1
        T1_KR = K2_R | out_fwd_jR
        L1_KR = out_fwd_jR  # since L_1 = T_1 ^ K_2 = out_fwd_jR!
        N_T1 = {j for j in range(16) if any(b in T1_KR for b in nib_T[j])}
        N_L1 = {j for j in range(16) if any(b in L1_KR for b in nib_L[j])}

        # Round 0 active bits of K_R in T_0 = R_1
        out_T1 = {yy for j in N_T1 for yy in range(64) if np.any(M_bwd[yy, 4 * j:4 * j + 4])}
        out_L1 = {yy for j in N_L1 for yy in range(64) if np.any(M_fwd[yy, 4 * j:4 * j + 4])}
        T0_KR = K1_R | out_T1 | out_L1
        N_T0 = {j for j in range(16) if any(b in T0_KR for b in nib_T[j])}
        if len(N_T0) < min_nT0:
            min_nT0 = len(N_T0)

        # Even just the NECESSARY condition K_1^{(B)}[nib_T[N_T0]] = 0 (subset of full 3R-IS constraints!):
        k1_zero = sorted({b for j in N_T0 for b in nib_T[j]})
        C_IS_nec = P1[k1_zero, :]
        for y in range(64):
            rk = gf2_rank(np.vstack([C_R7[y], C_IS_nec]) % 2)
            if rk < min_rk:
                min_rk = rk
            if rk < 64:
                hits += 1

    return {
        "min_active_nibbles_N_T0": min_nT0,
        "min_necessary_rank": min_rk,
        "hits_under_necessary_only": hits,
    }


# ==============================================================================
# (b) MixWord rank-63 B matrix / 1-bit parity elimination (par(B*x)=0)
# ==============================================================================
def test_parity_elimination_10r():
    """
    Verify:
      1. ker(A^T) = {0} (rank 64), ker(B^T) = {0, 1^64} (rank 63).
      2. In fig order, par(L_{t+1}) = par(R_t) ^ par(K_t) ^ par(S2(T_t <<< b2)) eliminates S1(L_t)!
         Check if par(L_5) (3R fwd from 2) or par(L_6) (4R fwd from 2) or par(R_6) (4R bwd from 10)
         is affine for ANY 1-bit K_R (K_3=0) or 1-bit K_B (K_10=0) via direct random-state linearity test!
      3. Specifically, test exact algebraic degree / independence of par(L_5), par(L_6), par(R_6)
         by evaluating 64 random states with 1-bit key toggle (live empirical test: if a bit is affine
         in K_R, then f(K_R=0) ^ f(K_R=e_b) is CONSTANT across all states!).
    """
    b1, b2, order = 3, 19, "fig"
    MA = build_linear_mat64(lambda x: mat_A(x, b1, b2))
    MB = build_linear_mat64(lambda x: mat_B(x, b1, b2))
    ker_AT = gf2_nullspace(MA.T)
    ker_BT = gf2_nullspace(MB.T)

    # Check forward from round 2 with K_3=0, K_2=e_{bR} for all bR in 0..63:
    # Is par(L_5) affine? Is par(L_6) affine?
    rng = random.Random(777)
    states = [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(32)]
    kG = (rng.getrandbits(64), rng.getrandbits(64))
    KG = ks_128(*kG, 10, RC128)

    par_L4_aff = 0
    par_L5_aff = 0
    par_L6_aff = 0
    for bR in range(64):
        st23 = np.zeros(128, dtype=np.uint8); st23[bR] = 1
        vR = (MKS_INV_POW[2] @ st23) % 2
        kR = vec128_to_k01(vR)
        KR = ks_128(*kR, 10, 0)
        d4, d5, d6 = set(), set(), set()
        for L2, R2 in states:
            L0a, R0a = L2, R2
            L0b, R0b = L2, R2
            for t in range(2, 6):
                L0a, R0a = enc_round(L0a, R0a, KG[t], KG[t+1], round_constant(RC128, t), b1, b2, order)
                L0b, R0b = enc_round(L0b, R0b, KG[t]^KR[t], KG[t+1]^KR[t+1], round_constant(RC128, t), b1, b2, order)
                if t == 3: d4.add((L0a ^ L0b).bit_count() & 1)
                if t == 4: d5.add((L0a ^ L0b).bit_count() & 1)
                if t == 5: d6.add((L0a ^ L0b).bit_count() & 1)
        if len(d4) == 1: par_L4_aff += 1
        if len(d5) == 1: par_L5_aff += 1
        if len(d6) == 1: par_L6_aff += 1

    # Check backward from round 10 with K_10=0, K_9=e_{bB} for all bB in 0..63:
    # Is par(R_8), par(R_7), par(R_6) affine?
    par_R8_aff = 0
    par_R7_aff = 0
    par_R6_aff = 0
    for bB in range(64):
        st910 = np.zeros(128, dtype=np.uint8); st910[bB] = 1
        vB = (MKS_INV_POW[9] @ st910) % 2
        kB = vec128_to_k01(vB)
        KB = ks_128(*kB, 10, 0)
        d8, d7, d6 = set(), set(), set()
        for L10, R10 in states:
            La, Ra = L10, R10
            Lb, Rb = L10, R10
            for t in range(9, 5, -1):
                La, Ra = dec_round(La, Ra, KG[t], KG[t+1], round_constant(RC128, t), b1, b2, order)
                Lb, Rb = dec_round(Lb, Rb, KG[t]^KB[t], KG[t+1]^KB[t+1], round_constant(RC128, t), b1, b2, order)
                if t == 8: d8.add((Ra ^ Rb).bit_count() & 1)
                if t == 7: d7.add((Ra ^ Rb).bit_count() & 1)
                if t == 6: d6.add((Ra ^ Rb).bit_count() & 1)
        if len(d8) == 1: par_R8_aff += 1
        if len(d7) == 1: par_R7_aff += 1
        if len(d6) == 1: par_R6_aff += 1

    # Also check code order backward par(R_8), par(R_7), par(R_6) (where M_bwd = B!)
    par_R8_code = par_R7_code = par_R6_code = 0
    for bB in range(64):
        st910 = np.zeros(128, dtype=np.uint8); st910[bB] = 1
        vB = (MKS_INV_POW[9] @ st910) % 2
        KB = ks_128(*vec128_to_k01(vB), 10, 0)
        d8, d7, d6 = set(), set(), set()
        for L10, R10 in states:
            La, Ra = L10, R10
            Lb, Rb = L10, R10
            for t in range(9, 5, -1):
                La, Ra = dec_round(La, Ra, KG[t], KG[t+1], round_constant(RC128, t), b1, b2, "code")
                Lb, Rb = dec_round(Lb, Rb, KG[t]^KB[t], KG[t+1]^KB[t+1], round_constant(RC128, t), b1, b2, "code")
                if t == 8: d8.add((Ra ^ Rb).bit_count() & 1)
                if t == 7: d7.add((Ra ^ Rb).bit_count() & 1)
                if t == 6: d6.add((Ra ^ Rb).bit_count() & 1)
        if len(d8) == 1: par_R8_code += 1
        if len(d7) == 1: par_R7_code += 1
        if len(d6) == 1: par_R6_code += 1

    return {
        "dim_ker_AT": int(ker_AT.shape[1]),
        "dim_ker_BT": int(ker_BT.shape[1]),
        "ker_BT_is_all_ones": bool(ker_BT.shape[1] == 1 and int(ker_BT[:, 0].sum()) == 64),
        "fig_fwd_from_r2_par_L4_aff": par_L4_aff,
        "fig_fwd_from_r2_par_L5_aff": par_L5_aff,
        "fig_fwd_from_r2_par_L6_aff": par_L6_aff,
        "fig_bwd_from_r10_par_R8_aff": par_R8_aff,
        "fig_bwd_from_r10_par_R7_aff": par_R7_aff,
        "fig_bwd_from_r10_par_R6_aff": par_R6_aff,
        "code_bwd_from_r10_par_R8_aff": par_R8_code,
        "code_bwd_from_r10_par_R7_aff": par_R7_code,
        "code_bwd_from_r10_par_R6_aff": par_R6_code,
    }


# ==============================================================================
# (c) Vaziri exact ANF + GF(2) subspace tracking on 10R (2R-IS@(0,1) -> 8R middle)
# ==============================================================================
def test_vaziri_anf_8r_middle():
    """
    With 2R-IS@(0,1), the remaining cipher is 8 rounds (rounds 2..9).
    Can Vaziri exact ANF + GF(2) subspace basis change achieve a classical/3-subset MITM
    across 8 rounds (rounds 2..9) EVEN WITHOUT the 2R-IS decoupling constraints?
    Test forward 4R (2->6) + backward 4R (10->6), and 3R+5R, using exact ANF subspace dimensions!
    """
    from audit_exp5 import prop_fwd_pairs, prop_bwd_pairs
    P_ints = {t: [sum((1 << c) for c in range(128) if P128[t][r, c]) for r in range(64)] for t in range(11)}
    # Shift to rounds 2..9 (8 rounds)
    lo_r = {t: P_ints[t + 2] for t in range(8)}
    hi_r = {t: P_ints[t + 3] for t in range(8)}

    res = {}
    for order in ("fig", "code"):
        fwd = prop_fwd_pairs(lo_r, hi_r, 3, 19, order, 5)
        bwd = prop_bwd_pairs(lo_r, hi_r, 8, 3, 19, order, 5)
        dims = {}
        for m in (3, 4, 5):
            min_fL = min(len(s) for s in fwd[m][0])
            min_fR = min(len(s) for s in fwd[m][2])
            min_bL = min(len(s) for s in bwd[m][0])
            min_bR = min(len(s) for s in bwd[m][2])
            # Also check any bit y with both fwd[m][0][y] < 128 and bwd[m][0][y] < 128
            hits_L = sum(1 for y in range(64) if len(fwd[m][0][y]) < 128 and len(bwd[m][0][y]) < 128)
            hits_R = sum(1 for y in range(64) if len(fwd[m][2][y]) < 128 and len(bwd[m][2][y]) < 128)
            dims[f"m={m}"] = {
                "min_fwd_L": min_fL, "min_fwd_R": min_fR,
                "min_bwd_L": min_bL, "min_bwd_R": min_bR,
                "hits_L_both_lt_128": hits_L, "hits_R_both_lt_128": hits_R,
            }
        res[order] = dims
    return res


# ==============================================================================
# (d) Exhaustive Global Optimization of 9R fig Pure SK-CP (2R-IS@(0,1))
# ==============================================================================
def optimize_9r_fig_cp():
    """
    Search ALL 16 nibbles j_R in 0..15, ALL non-empty bit-subsets S <= nib_L[j_R] (|S|=1..4),
    ALL target bits y in 0..63 (and ALL pairs (y1, y2) for m=2!), to find the globally best
    9R fig Pure SK-CP (2R-IS@(0,1)) configuration!
    """
    b1, b2, order = 3, 19, "fig"
    MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs = get_mw_info(b1, b2, order)

    B_map = MKS_INV_POW[8][:, :64].copy()
    P0 = (P128[0] @ B_map) % 2
    P1 = (P128[1] @ B_map) % 2
    P7 = (P128[7] @ B_map) % 2

    # Precompute C_R6[y], need_L4[y], need_T4[y]
    C_R6 = []
    need_L4 = []
    need_T4 = []
    for y in range(64):
        nL = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        nT = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        need_L4.append(nL)
        need_T4.append(nT)
        zero_k8_nibs = {j for z in (nL | nT) for j in mw_T_nibs[z]}
        zero_k8_bits = sorted({b for j in zero_k8_nibs for b in nib_T[j]})
        C_R6.append(np.vstack([np.eye(64, dtype=np.uint8)[b] for b in zero_k8_bits] + [P7[z, :] for z in sorted(nT)]) % 2)

    best_full = None
    best_part = None
    best_data = None
    best_m2 = None
    all_configs = []

    for jR in range(16):
        bits_jR = sorted(nib_L[jR])
        out_fwd_bits = {yy for yy in range(64) if np.any(M_fwd[yy, 4 * jR:4 * jR + 4])}
        n2_from_g = {j for j in range(16) if any(bit in out_fwd_bits for bit in nib_T[j])}
        n2_to_jR = {j for j in range(16) if any(np.any(M_bwd[yy, 4 * j:4 * j + 4]) for yy in bits_jR)}

        # Precompute K1_R and K5_R for each bit in bits_jR
        bit_vR, bit_k1, bit_k5 = {}, {}, {}
        for bR in bits_jR:
            st23 = np.zeros(128, dtype=np.uint8); st23[bR] = 1
            vR = (MKS_INV_POW[2] @ st23) % 2
            bit_vR[bR] = vR
            bit_k1[bR] = {z for z in range(64) if (P128[1] @ vR)[z] % 2}
            bit_k5[bR] = {z for z in range(64) if (P128[5] @ vR)[z] % 2}

        for r_sz in range(1, 5):
            for subset in itertools.combinations(bits_jR, r_sz):
                k1_act = set().union(*(bit_k1[b] for b in subset))
                k5_act = set().union(*(bit_k5[b] for b in subset))
                n2_from_k1 = {((b + b2) % 64) // 4 for b in k1_act}
                n2_all = sorted(n2_from_k1 | n2_from_g | n2_to_jR)
                kb_1_zero_bits = sorted({bit for j in n2_all for bit in nib_T[j]})
                C_IS = np.vstack([P0[bits_jR, :], P1[kb_1_zero_bits, :]]) % 2
                V_R = np.column_stack([bit_vR[b] for b in subset]) % 2
                d_R = len(subset)
                d_base = 4 + 4 * len(n2_all) + d_R

                valid_ys = []
                for y in range(64):
                    if (need_L4[y] | need_T4[y]) & out_fwd_bits:
                        continue
                    if need_T4[y] & k5_act:
                        continue
                    C_all = np.vstack([C_R6[y], C_IS]) % 2
                    ns_B = gf2_nullspace(C_all)
                    d_B = ns_B.shape[1]
                    if d_B == 0:
                        continue
                    V_B = (B_map @ ns_B) % 2
                    if gf2_rank(np.hstack([V_R, V_B])) != d_R + d_B:
                        continue
                    valid_ys.append((y, d_B, C_all))
                    t_part = exact_mitm_complexity(128, 9, 4, 4, d_R, d_B, 1, d_base, False)
                    t_full = exact_mitm_complexity(128, 9, 4, 4, d_R, d_B, 1, d_base, True)
                    cfg = {
                        "jR": jR, "bR_list": list(subset), "ys": [y], "m": 1,
                        "d_R": d_R, "d_B": d_B, "n2_len": len(n2_all), "d_base": d_base,
                        "T_part": round(t_part[0], 4), "D_part": round(t_part[1], 4), "k_part": t_part[3], "M_part": t_part[2],
                        "T_full": round(t_full[0], 4), "D_full": round(t_full[1], 4), "k_full": t_full[3], "M_full": t_full[2],
                    }
                    all_configs.append(cfg)
                    if best_full is None or (cfg["T_full"], cfg["D_full"]) < (best_full["T_full"], best_full["D_full"]):
                        best_full = cfg
                    if best_part is None or (cfg["T_part"], cfg["D_part"]) < (best_part["T_part"], best_part["D_part"]):
                        best_part = cfg
                    if best_data is None or (cfg["D_full"], cfg["T_full"]) < (best_data["D_full"], best_data["T_full"]):
                        best_data = cfg

                # Check pairs (y1, y2) for m=2
                for i in range(len(valid_ys)):
                    y1, _, C1 = valid_ys[i]
                    for j in range(i + 1, len(valid_ys)):
                        y2, _, C2 = valid_ys[j]
                        C_pair = np.vstack([C1, C_R6[y2]]) % 2
                        ns_B2 = gf2_nullspace(C_pair)
                        d_B2 = ns_B2.shape[1]
                        if d_B2 == 0:
                            continue
                        V_B2 = (B_map @ ns_B2) % 2
                        if gf2_rank(np.hstack([V_R, V_B2])) != d_R + d_B2:
                            continue
                        t_part = exact_mitm_complexity(128, 9, 4, 4, d_R, d_B2, 2, d_base, False)
                        t_full = exact_mitm_complexity(128, 9, 4, 4, d_R, d_B2, 2, d_base, True)
                        cfg = {
                            "jR": jR, "bR_list": list(subset), "ys": [y1, y2], "m": 2,
                            "d_R": d_R, "d_B": d_B2, "n2_len": len(n2_all), "d_base": d_base,
                            "T_part": round(t_part[0], 4), "D_part": round(t_part[1], 4), "k_part": t_part[3], "M_part": t_part[2],
                            "T_full": round(t_full[0], 4), "D_full": round(t_full[1], 4), "k_full": t_full[3], "M_full": t_full[2],
                        }
                        if best_m2 is None or (cfg["T_full"], cfg["D_full"]) < (best_m2["T_full"], best_m2["D_full"]):
                            best_m2 = cfg

    return {
        "total_valid_m1_configs": len(all_configs),
        "best_T_full": best_full,
        "best_T_part": best_part,
        "best_D_full": best_data,
        "best_m2": best_m2,
    }


def live_verify_9r_fig_cp(cfg, trials=2000):
    b1, b2, order = 3, 19, "fig"
    MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs = get_mw_info(b1, b2, order)
    bR_list = cfg["bR_list"]
    ys = cfg["ys"]

    V_R_cols = []
    for bR in bR_list:
        st23 = np.zeros(128, dtype=np.uint8); st23[bR] = 1
        V_R_cols.append((MKS_INV_POW[2] @ st23) % 2)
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

    C_list = []
    for y in ys:
        need_L6 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        need_T6 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zero_k8_bits = sorted({b for j in {j for z in (need_L6 | need_T6) for j in mw_T_nibs[z]} for b in nib_T[j]})
        C_list.append(np.vstack([np.eye(64, dtype=np.uint8)[b] for b in zero_k8_bits] + [P7[z, :] for z in sorted(need_T6)]) % 2)
    kb_1_zero_bits = sorted({bit for j in n2_all for bit in nib_T[j]})
    C_all = np.vstack(C_list + [P0[bits_jR, :], P1[kb_1_zero_bits, :]]) % 2
    ns_B = gf2_nullspace(C_all)
    V_B = (B_map @ ns_B) % 2
    d_R, d_B = V_R.shape[1], V_B.shape[1]
    assert gf2_rank(np.hstack([V_R, V_B])) == d_R + d_B

    mask_jR = 0xF << (4 * jR)
    mask_not_jR = M64 ^ mask_jR
    mask_n2 = nib_mask(n2_all)
    mask_not_n2 = M64 ^ mask_n2

    def make_is01(KG, KB, KR, c1, c2, rc0=RC128):
        rc_0, rc_1 = round_constant(rc0, 0), round_constant(rc0, 1)
        g_R = sbox64(rol64(c2 ^ KR[2], b1), S1) & mask_jR
        Mf_g = apply_M(g_R, b1, b2, order, "fwd")
        h2_R = sbox64(rol64(c1 ^ KR[1] ^ Mf_g, b2), S2) & mask_n2
        L0 = (c1 ^ KG[1] ^ Mf_g ^ rc_0) & M64
        R0 = (c2 ^ KG[0] ^ KR[0] ^ KR[2] ^ apply_M(sbox64(rol64(L0, b1), S1), b1, b2, order, "fwd") ^ apply_M(h2_R, b1, b2, order, "bwd")) & M64
        h1_B = sbox64(rol64(c1 ^ KB[1], b2), S2) & mask_not_n2
        Mb_h1 = apply_M(h1_B, b1, b2, order, "bwd")
        L1_B = c2 ^ KB[0] ^ Mb_h1
        f1_B = sbox64(rol64(L1_B, b1), S1) & mask_not_jR
        T1 = (L1_B ^ KG[2] ^ KB[2] ^ rc_1) & M64
        L2 = (c1 ^ KG[1] ^ apply_M(f1_B, b1, b2, order, "fwd") ^ apply_M(sbox64(rol64(T1, b2), S2), b1, b2, order, "bwd")) & M64
        return (L0, R0), (L2, T1)

    rng = random.Random(9009 + ys[0] + len(bR_list) * 31)
    is_fail = fwd_fail = bwd_fail = true_ok = null_ok = 0
    zero_s = [0] * 10
    for _ in range(trials):
        kG = (rng.getrandbits(64), rng.getrandbits(64))
        cB, cR = rng.randrange(1 << d_B), rng.randrange(1 << d_R)
        cBa = cB ^ rng.randrange(1, 1 << d_B)
        cRa = cR ^ rng.randrange(1, 1 << d_R)
        def mk(V, c):
            v = np.zeros(128, dtype=np.uint8)
            for j in range(V.shape[1]):
                if (c >> j) & 1: v ^= V[:, j]
            return vec128_to_k01(v)
        kB, kR = mk(V_B, cB), mk(V_R, cR)
        kBa, kRa = mk(V_B, cBa), mk(V_R, cRa)
        kT = (kG[0]^kB[0]^kR[0], kG[1]^kB[1]^kR[1])

        KT = ks_128(*kT, 9, RC128)
        KG = ks_128(*kG, 9, RC128)
        KB = ks_128(*kB, 9, 0)
        KR = ks_128(*kR, 9, 0)
        KBa = ks_128(*kBa, 9, 0)
        KRa = ks_128(*kRa, 9, 0)

        c1 = KG[1] ^ round_constant(RC128, 0)
        c2 = KG[0]
        (L0, R0), (L2, R2) = make_is01(KG, KB, KR, c1, c2, RC128)
        tL, tR = enc_round(L0, R0, KT[0], KT[1], round_constant(RC128, 0), b1, b2, order)
        tL, tR = enc_round(tL, tR, KT[1], KT[2], round_constant(RC128, 1), b1, b2, order)
        if (tL, tR) != (L2, R2): is_fail += 1

        L9, R9 = enc_128(L0, R0, KT, 9, b1, b2, order, RC128)

        def fwd_v(KBs, KRs):
            L, R = L2, R2
            for t in range(2, 5):
                L, R = enc_round(L, R, KG[t]^KBs[t]^KRs[t], KG[t+1]^KBs[t+1]^KRs[t+1], round_constant(RC128, t), b1, b2, order)
            val = (L ^ round_constant(RC128, 5)) & M64
            return tuple((val >> y) & 1 for y in ys)

        def bwd_v(KRs, KBs):
            L, R = L9, R9
            for t in range(8, 5, -1):
                L, R = dec_round(L, R, KG[t]^KBs[t]^KRs[t], KG[t+1]^KBs[t+1]^KRs[t+1], round_constant(RC128, t), b1, b2, order)
            val = (R ^ KG[6] ^ KBs[6] ^ KRs[6]) & M64
            return tuple((val >> y) & 1 for y in ys)

        F0 = fwd_v(KB, zero_s)
        if not (F0 == fwd_v(KB, KR) == fwd_v(KB, KRa)): fwd_fail += 1
        B0 = bwd_v(KR, zero_s)
        if not (B0 == bwd_v(KR, KB) == bwd_v(KR, KBa)): bwd_fail += 1
        if F0 == B0: true_ok += 1

        (L0w, R0w), _ = make_is01(KG, zero_s, KRa, c1, c2, RC128)
        L9w, R9w = enc_128(L0w, R0w, KT, 9, b1, b2, order, RC128)
        Lw, Rw = L9w, R9w
        for t in range(8, 5, -1):
            Lw, Rw = dec_round(Lw, Rw, KG[t]^KRa[t], KG[t+1]^KRa[t+1], round_constant(RC128, t), b1, b2, order)
        Bw = tuple((((Rw ^ KG[6] ^ KRa[6]) & M64) >> y) & 1 for y in ys)
        if F0 == Bw: null_ok += 1

    return {
        "trials": trials, "is_fail": is_fail, "fwd_fail": fwd_fail, "bwd_fail": bwd_fail,
        "true_ok": true_ok, "null_ok": null_ok,
    }


def main():
    t0 = time.time()
    out = {}

    print("=== (a) 3R-IS@(0,1,2) for 10R fig SK-CP ===")
    r_3ris = test_3r_is_10r_fig()
    out["3r_is_10r_fig"] = r_3ris
    print(f"  {r_3ris}")

    print("\n=== (b) MixWord Rank-63 B Matrix / 1-Bit Parity Elimination ===")
    r_par = test_parity_elimination_10r()
    out["parity_elimination_10r"] = r_par
    print(f"  {r_par}")

    print("\n=== (c) Vaziri Exact ANF + GF(2) Subspace on 8R Middle (10R w/ 2R-IS) ===")
    r_vaz = test_vaziri_anf_8r_middle()
    out["vaziri_8r_middle"] = r_vaz
    for o, d in r_vaz.items():
        print(f"  [{o}] {d}")

    print("\n=== (d) Exhaustive Global Optimization of 9R fig Pure SK-CP (2R-IS@(0,1)) ===")
    r_opt = optimize_9r_fig_cp()
    out["opt_9r_fig_cp"] = r_opt
    print(f"  Total valid m=1 configs: {r_opt['total_valid_m1_configs']}")
    print(f"  Best T_full: {r_opt['best_T_full']}")
    print(f"  Best T_part: {r_opt['best_T_part']}")
    print(f"  Best D_full: {r_opt['best_D_full']}")
    print(f"  Best m=2   : {r_opt['best_m2']}")

    # Live-verify the best found 9R fig configs (deduplicated)
    to_verify = []
    seen = set()
    for tag, cfg in [("best_T_full", r_opt["best_T_full"]), ("best_D_full", r_opt["best_D_full"]), ("best_m2", r_opt["best_m2"])]:
        if cfg is None:
            continue
        key = (tuple(cfg["bR_list"]), tuple(cfg["ys"]))
        if key not in seen:
            seen.add(key)
            to_verify.append((tag, cfg))
    out["live_verified_9r_fig"] = {}
    for tag, cfg in to_verify:
        v = live_verify_9r_fig_cp(cfg, trials=2000)
        out["live_verified_9r_fig"][tag] = {"cfg": cfg, "live": v}
        print(f"  LIVE 2000 [{tag}] bR={cfg['bR_list']} ys={cfg['ys']} (dR={cfg['d_R']}, dB={cfg['d_B']}, n2={cfg['n2_len']}): "
              f"FAIL(IS/F/B)={v['is_fail']}/{v['fwd_fail']}/{v['bwd_fail']} TRUE={v['true_ok']}/2000 NULL={v['null_ok']}/2000")

    p = str(_REPO_ROOT / "results" / "exp1b_fig_10r_push.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {p} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
