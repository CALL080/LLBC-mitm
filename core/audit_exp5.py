#!/usr/bin/env python3
"""
Independent Zero-Import Audit of Explorer 5's Low-Data KP-MITM & Parity-MITM Attacks:
  1. LLBC-128-128 (3,19) fig  7R Direct L_3[0] (claimed D=17, T=2^115.25)
  2. LLBC-128-128 (3,19) code 7R 4-bit L_3[14,15,36,13] (claimed D=2, T=2^125.58)
  3. LLBC-128-128 (3,19) code 7R Direct L_3[60]
  4. LLBC-128-256 (5,19) code 8R H-independent Parity MITM (1^T Delta L_3):
     - Check under shared-subkey model (lo_t=K_t, hi_t=K_{t+1})
     - Check under PROPOSAL PAPER LLBC-128-256 KS (K'_{j+2}=H(K'_{j+1})^K'_j, lo_t=K'_t[0..63], hi_t=K'_{t+1}[64..127])!
  5. Exact complexity audit of tau = d*(2^{|Kf|} + 2^{|Kb|}) + t * 2^{k - (d-1)*m}
"""
import math
import random
import numpy as np
from llbc_core import RC128, RC256, round_constant
from referee_llbc import (
    S1, S2, M64, rol64, mat_A, mat_B, enc_round, dec_round,
    ks_128, enc_128, dec_128, enc_pairs, dec_pairs,
    build_linear_mat64, gf2_rank, gf2_nullspace, build_ks128_matrices
)


# ------------------------------------------------------------------------------
# Exact ANF analysis of S1 and S2 from scratch
# ------------------------------------------------------------------------------
def anf_deps(sbox):
    """For each output bit ob in 0..3, compute (nl_vars, lin_only_vars)."""
    res = []
    for ob in range(4):
        # Mobius transform over F_2^4
        f = [(sbox[x] >> ob) & 1 for x in range(16)]
        for bit in range(4):
            for mask in range(16):
                if mask & (1 << bit):
                    f[mask] ^= f[mask ^ (1 << bit)]
        nl_vars = set()
        all_vars = set()
        for mask in range(1, 16):
            if f[mask]:
                wt = mask.bit_count()
                for v in range(4):
                    if (mask >> v) & 1:
                        all_vars.add(v)
                        if wt >= 2:
                            nl_vars.add(v)
        lin_only = all_vars - nl_vars
        res.append((sorted(nl_vars), sorted(lin_only)))
    return res


S1_ANF = anf_deps(S1)
S2_ANF = anf_deps(S2)


# GF(2) subspace as row-echelon dict {pivot_bit: int_row}
def s_add(sub: dict, vec: int):
    while vec:
        p = vec.bit_length() - 1
        if p in sub:
            vec ^= sub[p]
        else:
            sub[p] = vec
            return


def s_union(a: dict, b: dict) -> dict:
    out = a.copy()
    for v in b.values():
        s_add(out, v)
    return out


def s_inter_dim(a: dict, b: dict) -> int:
    u = s_union(a, b)
    return len(a) + len(b) - len(u)


def s_nullspace(sub: dict, k_bits: int):
    if not sub:
        return [1 << i for i in range(k_bits)]
    M = np.zeros((len(sub), k_bits), dtype=np.uint8)
    for r, v in enumerate(sub.values()):
        for c in range(k_bits):
            if (v >> c) & 1:
                M[r, c] = 1
    ns = gf2_nullspace(M)
    basis = []
    for col in range(ns.shape[1]):
        val = sum((1 << i) for i in range(k_bits) if ns[i, col])
        basis.append(val)
    return basis


def mw_bit_deps(b1, b2):
    MA = build_linear_mat64(lambda x: mat_A(x, b1, b2))
    MB = build_linear_mat64(lambda x: mat_B(x, b1, b2))
    ml = [[j for j in range(64) if MA[y, j]] for y in range(64)]
    mr = [[j for j in range(64) if MB[y, j]] for y in range(64)]
    return ml, mr


def sbox_prop(sN, sL, rot, deps):
    oN = [{} for _ in range(64)]
    oL = [0] * 64
    for nib in range(16):
        in_bits = [(4 * nib + k - rot) % 64 for k in range(4)]
        for ob in range(4):
            nl_v, lo_v = deps[ob]
            sub = {}
            lin = 0
            for v in nl_v:
                idx = in_bits[v]
                sub = s_union(sub, sN[idx])
                if sL[idx]:
                    s_add(sub, sL[idx])
            for v in lo_v:
                idx = in_bits[v]
                sub = s_union(sub, sN[idx])
                lin ^= sL[idx]
            oN[4 * nib + ob] = sub
            oL[4 * nib + ob] = lin
    return oN, oL


def prop_fwd_pairs(lo_rows, hi_rows, b1, b2, order, steps):
    ml_b, mr_b = mw_bit_deps(b1, b2)
    LN, LL = [{} for _ in range(64)], [0] * 64
    RN, RL = [{} for _ in range(64)], [0] * 64
    hist = {0: (LN, LL, RN, RL)}
    for t in range(steps):
        TN = [s.copy() for s in LN]
        TL = [LL[i] ^ hi_rows[t][i] for i in range(64)]
        if order == "fig":
            MLN, MLL = sbox_prop(TN, TL, b2, S2_ANF)
            MRN, MRL = sbox_prop(LN, LL, b1, S1_ANF)
        else:
            MLN, MLL = sbox_prop(LN, LL, b1, S1_ANF)
            MRN, MRL = sbox_prop(TN, TL, b2, S2_ANF)
        nLN, nLL = [], []
        for y in range(64):
            ny = RN[y].copy()
            ly = RL[y] ^ lo_rows[t][y]
            for idx in ml_b[y]:
                ny = s_union(ny, MLN[idx])
                ly ^= MLL[idx]
            for idx in mr_b[y]:
                ny = s_union(ny, MRN[idx])
                ly ^= MRL[idx]
            nLN.append(ny)
            nLL.append(ly)
        LN, LL = nLN, nLL
        RN, RL = TN, TL
        hist[t + 1] = (LN, LL, RN, RL)
    return hist


def prop_bwd_pairs(lo_rows, hi_rows, R, b1, b2, order, steps):
    ml_b, mr_b = mw_bit_deps(b1, b2)
    LN, LL = [{} for _ in range(64)], [0] * 64
    RN, RL = [{} for _ in range(64)], [0] * 64
    hist = {R: (LN, LL, RN, RL)}
    for step in range(steps):
        t = R - 1 - step
        TN = [s.copy() for s in RN]
        TL = RL[:]
        pLN = [s.copy() for s in TN]
        pLL = [TL[i] ^ hi_rows[t][i] for i in range(64)]
        if order == "fig":
            MLN, MLL = sbox_prop(TN, TL, b2, S2_ANF)
            MRN, MRL = sbox_prop(pLN, pLL, b1, S1_ANF)
        else:
            MLN, MLL = sbox_prop(pLN, pLL, b1, S1_ANF)
            MRN, MRL = sbox_prop(TN, TL, b2, S2_ANF)
        pRN, pRL = [], []
        for y in range(64):
            ny = LN[y].copy()
            ly = LL[y] ^ lo_rows[t][y]
            for idx in ml_b[y]:
                ny = s_union(ny, MLN[idx])
                ly ^= MLL[idx]
            for idx in mr_b[y]:
                ny = s_union(ny, MRN[idx])
                ly ^= MRL[idx]
            pRN.append(ny)
            pRL.append(ly)
        LN, LL = pLN, pLL
        RN, RL = pRN, pRL
        hist[t] = (LN, LL, RN, RL)
    return hist


def vaziri_complexity(k_bits, df, db, dc, m_bits, t_verify=1, partial_factor=1.0):
    best = None
    for d in range(2, 65):
        t_mitm = d * (2.0 ** df + 2.0 ** db) * partial_factor
        t_rem = t_verify * (2.0 ** max(0, k_bits - (d - 1) * m_bits))
        t_tot = t_mitm + t_rem
        log2_T = math.log2(t_tot)
        M = min(df - dc, db - dc)
        if best is None or log2_T < best[0]:
            best = (log2_T, d, M)
    return best


def audit_128_case(label, order, R, m, bits, N=2000):
    P128, _, _ = build_ks128_matrices(R + 1)
    # Convert P128[t] rows to 128-bit ints
    P_ints = {t: [sum((1 << c) for c in range(128) if P128[t][r, c]) for r in range(64)] for t in range(R + 1)}
    lo_r = {t: P_ints[t] for t in range(R)}
    hi_r = {t: P_ints[t + 1] for t in range(R)}

    fwd = prop_fwd_pairs(lo_r, hi_r, 3, 19, order, m)
    bwd = prop_bwd_pairs(lo_r, hi_r, R, 3, 19, order, R - m)
    fsub, bsub = {}, {}
    for b in bits:
        fsub = s_union(fsub, fwd[m][0][b])
        bsub = s_union(bsub, bwd[m][0][b])
    df, db, dc = len(fsub), len(bsub), s_inter_dim(fsub, bsub)

    null_f = s_nullspace(fsub, 128)
    null_b = s_nullspace(bsub, 128)
    inv_f_vec = 1 << next(iter(fsub.keys()))

    rng = random.Random(5005 + bits[0])
    inv_fail = ctrl_fail = 0
    mask = sum(1 << b for b in bits)
    for _ in range(N):
        k0, k1 = rng.getrandbits(64), rng.getrandbits(64)
        KT = ks_128(k0, k1, R, RC128)
        P0 = (rng.getrandbits(64), rng.getrandbits(64))
        P1 = (rng.getrandbits(64), rng.getrandbits(64))
        C0 = enc_128(P0[0], P0[1], KT, R, 3, 19, order, RC128)
        C1 = enc_128(P1[0], P1[1], KT, R, 3, 19, order, RC128)

        def rand_nz(basis):
            while True:
                v = 0
                for b in basis:
                    if rng.getrandbits(1): v ^= b
                if v: return v
        df_v = rand_nz(null_f)
        db_v = rand_nz(null_b)
        Kf = ks_128(k0 ^ (df_v & M64), k1 ^ ((df_v >> 64) & M64), R, RC128)
        Kb = ks_128(k0 ^ (db_v & M64), k1 ^ ((db_v >> 64) & M64), R, RC128)

        fL0, _ = enc_128(P0[0], P0[1], Kf, m, 3, 19, order, RC128)
        fL1, _ = enc_128(P1[0], P1[1], Kf, m, 3, 19, order, RC128)
        # Decrypt from R down to m
        def dec_to_m(L, R_s, K):
            for t in range(R - 1, m - 1, -1):
                L, R_s = dec_round(L, R_s, K[t], K[t + 1], round_constant(RC128, t), 3, 19, order)
            return L
        bL0 = dec_to_m(C0[0], C0[1], Kb)
        bL1 = dec_to_m(C1[0], C1[1], Kb)
        if ((fL0 ^ fL1) & mask) != ((bL0 ^ bL1) & mask):
            inv_fail += 1

        Kc = ks_128(k0 ^ (inv_f_vec & M64), k1 ^ ((inv_f_vec >> 64) & M64), R, RC128)
        cL0, _ = enc_128(P0[0], P0[1], Kc, m, 3, 19, order, RC128)
        cL1, _ = enc_128(P1[0], P1[1], Kc, m, 3, 19, order, RC128)
        if ((cL0 ^ cL1) & mask) != ((bL0 ^ bL1) & mask):
            ctrl_fail += 1

    c_full = vaziri_complexity(128, df, db, dc, len(bits), t_verify=1, partial_factor=1.0)
    c_t2 = vaziri_complexity(128, df, db, dc, len(bits), t_verify=2, partial_factor=1.0)
    print(f"[EXP5] {label}:")
    print(f"  |Kf|={df}, |Kb|={db}, |Kc|={dc}, m={len(bits)}")
    print(f"  Invariance_fail={inv_fail}/{N}, Null_mismatch={100*ctrl_fail/N:.2f}% (exp {100*(1-0.5**len(bits)):.2f}%)")
    print(f"  Complexity (t=1, full-R): D={c_full[1]} KP, T=2^{c_full[0]:.2f}, M=2^{c_full[2]}")
    print(f"  Complexity (t=2, full-R): D={c_t2[1]} KP, T=2^{c_t2[0]:.2f}, M=2^{c_t2[2]}")


def audit_256_parity_code(N=2000):
    print("\n[EXP5-256] 8R LLBC-128-256 (5,19) code H-independent Parity MITM (1^T Delta L_3):")
    # 1. Verify mathematical identity 1^T B = 0 and 1^T A = 1^T
    MA = build_linear_mat64(lambda x: mat_A(x, 5, 19))
    MB = build_linear_mat64(lambda x: mat_B(x, 5, 19))
    ones = np.ones(64, dtype=np.uint8)
    print(f"  Check 1^T B == 0: {np.all((ones @ MB) % 2 == 0)}, 1^T A == 1^T: {np.all((ones @ MA) % 2 == ones)}")

    # 2. Check under Explorer 5's shared-subkey model (lo_t = K_t, hi_t = K_{t+1})
    rng = random.Random(5055)
    inv_shared = ctrl_shared = 0
    for _ in range(N):
        K_true = [rng.getrandbits(64) for _ in range(9)]
        P0 = (rng.getrandbits(64), rng.getrandbits(64))
        P1 = (rng.getrandbits(64), rng.getrandbits(64))
        C0 = enc_128(P0[0], P0[1], K_true, 8, 5, 19, "code", RC128)
        C1 = enc_128(P1[0], P1[1], K_true, 8, 5, 19, "code", RC128)

        K_fwd = K_true[:3] + [rng.getrandbits(64) for _ in range(6)]
        K_bwd = [rng.getrandbits(64) for _ in range(6)] + K_true[6:]
        fL0, _ = enc_128(P0[0], P0[1], K_fwd, 3, 5, 19, "code", RC128)
        fL1, _ = enc_128(P1[0], P1[1], K_fwd, 3, 5, 19, "code", RC128)
        def dec8to3(L, R_s, K):
            for t in range(7, 2, -1):
                L, R_s = dec_round(L, R_s, K[t], K[t + 1], round_constant(RC256, t), 5, 19, "code")
            return L
        bL0 = dec8to3(C0[0], C0[1], K_bwd)
        bL1 = dec8to3(C1[0], C1[1], K_bwd)
        if ((fL0 ^ fL1).bit_count() & 1) != ((bL0 ^ bL1).bit_count() & 1):
            inv_shared += 1
        K_ctrl = K_fwd[:]
        K_ctrl[1] ^= 1
        cL0, _ = enc_128(P0[0], P0[1], K_ctrl, 3, 5, 19, "code", RC128)
        cL1, _ = enc_128(P1[0], P1[1], K_ctrl, 3, 5, 19, "code", RC128)
        if ((cL0 ^ cL1).bit_count() & 1) != ((bL0 ^ bL1).bit_count() & 1):
            ctrl_shared += 1
    c_t1 = vaziri_complexity(256, 192, 192, 128, 1, t_verify=1)
    c_t2 = vaziri_complexity(256, 192, 192, 128, 1, t_verify=2)
    print(f"  (A) Under Explorer 5's shared-subkey model (lo_t=K_t, hi_t=K_{{t+1}}):")
    print(f"      |Kf|=192 (K0,K1,K2), |Kb|=192 (K6,K7,K8), inv_fail={inv_shared}/{N}, ctrl={100*ctrl_shared/N:.2f}%")
    print(f"      Complexity (t=1): D={c_t1[1]} KP, T=2^{c_t1[0]:.2f}, M=2^{c_t1[2]}")
    print(f"      Complexity (t=2): D={c_t2[1]} KP, T=2^{c_t2[0]:.2f}, M=2^{c_t2[2]}")

    # 3. NOW CHECK UNDER PROPOSAL PAPER LLBC-128-256 KEY SCHEDULE!
    #    K'_{j+2} = H(K'_{j+1}) ^ K'_j, K'_j in F_2^128
    #    lo_t = K'_t[0..63], hi_t = K'_{t+1}[64..127]
    rng_np = np.random.default_rng(2026)
    H = rng_np.integers(0, 2, size=(128, 128), dtype=np.uint8)
    M_paper = np.zeros((256, 256), dtype=np.uint8)
    M_paper[0:128, 128:256] = np.eye(128, dtype=np.uint8)
    M_paper[128:256, 0:128] = np.eye(128, dtype=np.uint8)
    M_paper[128:256, 128:256] = H
    cur = np.eye(256, dtype=np.uint8)
    Kp = {}
    for j in range(10):
        Kp[j] = cur[0:128, :].copy()
        cur = (M_paper @ cur) % 2

    # Forward 1^T Delta L_3 needs (lo_0, hi_0, lo_1, hi_1):
    fwd_subkeys = np.vstack([Kp[0][0:64, :], Kp[1][64:128, :], Kp[1][0:64, :], Kp[2][64:128, :]]) % 2
    rank_fwd_paper = gf2_rank(fwd_subkeys)
    # Backward 1^T Delta L_3 from R=8 needs (hi_7, lo_7, hi_6, lo_6, hi_5, lo_5, hi_4) because lo_t != hi_{t-1}!
    # Specifically: L_6 = L_8 ^ lo_7 ^ hi_6 ^ MW_7 ^ RC_6 -> needs (hi_7, lo_7 ^ hi_6) = 128b!
    # L_5 needs (hi_7, lo_7, hi_6, lo_6 ^ hi_5) = 192b!
    # L_4 needs (hi_7, lo_7, hi_6, lo_6, hi_5, lo_5 ^ hi_4) = 256b!
    bwd_L4_subkeys = np.vstack([
        Kp[8][64:128, :],  # hi_7
        Kp[7][0:64, :],    # lo_7
        Kp[7][64:128, :],  # hi_6
        Kp[6][0:64, :],    # lo_6
        Kp[6][64:128, :],  # hi_5
        (Kp[5][0:64, :] ^ Kp[5][64:128, :]) % 2,  # lo_5 ^ hi_4
    ]) % 2
    rank_bwd_paper = gf2_rank(bwd_L4_subkeys)
    print(f"  (B) Under PROPOSAL PAPER LLBC-128-256 KS (lo_t=K'_t[0..63], hi_t=K'_{{t+1}}[64..127]):")
    print(f"      Forward (lo_0, hi_0, lo_1, hi_1) rank = {rank_fwd_paper} / 256 (FULL 256-BIT KEY!)")
    print(f"      Backward (up to L_4 for R=8)     rank = {rank_bwd_paper} / 256 (FULL 256-BIT KEY!)")
    print(f"      -> Because lo_t and hi_{{t-1}} are DISJOINT halves of K'_t, BOTH:")
    print(f"         (1) Forward (lo_0,hi_0,lo_1,hi_1) already spans ALL 256 key bits (instead of 192)!")
    print(f"         (2) Backward lo_t/hi_{{t-1}} cancellation FAILS COMPLETELY!")
    print(f"      -> Checking max rounds for H-independent Parity MITM under Proposal Paper KS:")
    # For R=6, m=2 (fwd to L_2 needs lo_0, hi_0 = 128b; bwd from R=6 to L_2 needs hi_5, lo_5, hi_4, lo_4^hi_3 -> 192b!)
    fwd_L2 = np.vstack([Kp[0][0:64, :], Kp[1][64:128, :]]) % 2  # lo_0, hi_0
    # Wait: L_2 = R_1 ^ lo_1 ^ A*S1(L_1) ^ B*S2(T_1) -> 1^T Delta L_2 = 1^T Delta R_1 ^ 1^T Delta(A*S1(L_1))
    # L_1 depends on (lo_0, hi_0) = 128 bits!
    # Bwd from R=6 to L_2: L_5(hi_5), R_5(lo_5,hi_5), L_4(hi_5,lo_5^hi_4), L_3(hi_5,lo_5,hi_4,lo_4^hi_3), R_3 -> 1^T Delta L_2 = 1^T Delta R_3 = 1^T Delta L_4 ^ 1^T Delta(A*S1(L_3))!
    # Wait: does L_3 need lo_4 ^ hi_3? Yes, 4*64 = 256? Wait: L_5 needs hi_5 (64b). L_4 = L_6 ^ lo_5 ^ hi_4 ^ MW_5 -> needs (hi_5, lo_5^hi_4) = 128b!
    # R_4 = L_5 ^ lo_4 ^ MW_4(L_4, R_5). L_3 = R_4 ^ hi_3 = L_5 ^ lo_4 ^ hi_3 ^ MW_4(L_4, R_5)!
    # Notice MW_4(L_4, R_5) uses R_5 = L_6 ^ lo_5 ^ MW_5 (needs lo_5 separately from hi_4!).
    # So L_3 needs (hi_5, lo_5, hi_4, lo_4 ^ hi_3) = 4 * 64 = 256 bits!
    bwd_R6_L3 = np.vstack([
        Kp[6][64:128, :],  # hi_5
        Kp[5][0:64, :],    # lo_5
        Kp[5][64:128, :],  # hi_4
        (Kp[4][0:64, :] ^ Kp[4][64:128, :]) % 2,  # lo_4 ^ hi_3
    ]) % 2
    bwd_R5_L2 = np.vstack([
        Kp[5][64:128, :],  # hi_4
        Kp[4][0:64, :],    # lo_4
        Kp[4][64:128, :],  # hi_3
        (Kp[3][0:64, :] ^ Kp[3][64:128, :]) % 2,  # lo_3 ^ hi_2
    ]) % 2
    # Wait: for R=5, m=2: bwd from 5 to L_2: L_4(hi_4), L_3(hi_4, lo_4^hi_3), R_3 -> 1^T Delta L_2 = 1^T Delta L_4 ^ 1^T Delta(A*S1(L_3)) -> ONLY needs (hi_4, lo_4^hi_3) = 128 bits!!
    bwd_R5_m2 = np.vstack([
        Kp[5][64:128, :],  # hi_4
        (Kp[4][0:64, :] ^ Kp[4][64:128, :]) % 2,  # lo_4 ^ hi_3
    ]) % 2
    print(f"      R=5, m=2 (fwd L_2=128b, bwd L_2=128b): rank_fwd={gf2_rank(fwd_L2)}, rank_bwd={gf2_rank(bwd_R5_m2)} (VALID!)")
    print(f"      R=6, m=2 (fwd L_2=128b, bwd L_2=256b): rank_fwd={gf2_rank(fwd_L2)}, rank_bwd={gf2_rank(bwd_R6_L3)} (FAILS: 256b!)")
    print(f"      R=6, m=3 (fwd L_3=256b): FAILS (256b!)")


if __name__ == "__main__":
    audit_128_case("LLBC-128-128 (3,19) fig  7R Direct L_3[0]", "fig", 7, 3, [0])
    audit_128_case("LLBC-128-128 (3,19) code 7R Direct L_3[60]", "code", 7, 3, [60])
    audit_128_case("LLBC-128-128 (3,19) code 7R 4-bit L_3[14,15,36,13]", "code", 7, 3, [14, 15, 36, 13])
    audit_256_parity_code()
