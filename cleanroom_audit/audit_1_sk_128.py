"""
Blinded Zero-Import Referee Audit #1: System A (LLBC-128-128, published MixWord)
- 8R code Pure SK-CP (2-bit match ys=[9,10], 1R-IS@(0), d_R=12, d_B=7, k=4, D=2^14, T_full=2^123.21)
- 9R fig  Pure SK-CP (2-bit match ys=[45,46], 2R-IS@(0,1), d_R=3, d_B=1, k=1, D=2^39, T_full=2^127.81)
Strictly imports ONLY cleanroom_llbc.py (zero explorer imports).
"""

import json
import math
import os
import random
import cleanroom_llbc as cl

GE_PER_ROUND = 1760.0
SBOXES_PER_ROUND = 32.0


def build_key_rows_128(num_ks=11):
    basis_Ks = [[] for _ in range(num_ks)]
    for m_bit in range(128):
        K0 = (1 << m_bit) if m_bit < 64 else 0
        K1 = (1 << (m_bit - 64)) if m_bit >= 64 else 0
        Ks = [K0, K1]
        for j in range(num_ks - 2):
            Ks.append(cl.G_func(cl.G_func(Ks[j + 1])) ^ Ks[j])
        for j in range(num_ks):
            basis_Ks[j].append(Ks[j])
    K_row = [[0] * 64 for _ in range(num_ks)]
    for j in range(num_ks):
        for b in range(64):
            mask = 0
            for m_bit in range(128):
                if (basis_Ks[j][m_bit] >> b) & 1:
                    mask |= 1 << m_bit
            K_row[j][b] = mask
    return K_row


def gf2_nullspace(rows, n_bits=128):
    pivots = {}
    for v in rows:
        x = v
        while x:
            msb = x.bit_length() - 1
            if msb in pivots:
                x ^= pivots[msb]
            else:
                pivots[msb] = x
                break
    piv_cols = sorted(pivots.keys())
    for c in piv_cols:
        for c2 in piv_cols:
            if c2 != c and ((pivots[c2] >> c) & 1):
                pivots[c2] ^= pivots[c]
    free_cols = [c for c in range(n_bits) if c not in pivots]
    basis = []
    for fc in free_cols:
        vec = 1 << fc
        for pc, prow in pivots.items():
            if (prow >> fc) & 1:
                vec |= 1 << pc
        basis.append(vec)
    return basis


def get_mw_nibble_info(b1, b2, order):
    """Build exact nibble-to-bit dependency tables using cleanroom_llbc.mixword."""
    nib_L = [sorted((4 * j + k - b1) % 64 for k in range(4)) for j in range(16)]
    nib_T = [sorted((4 * j + k - b2) % 64 for k in range(4)) for j in range(16)]

    # M_fwd acts on S1(L<<<b1) (i.e., B in fig, A in code); M_bwd acts on S2(T<<<b2) (A in fig, B in code)
    fwd_cols = [
        cl.mixword(0, 1 << j, b1, b2) if order == "fig" else cl.mixword(1 << j, 0, b1, b2)
        for j in range(64)
    ]
    bwd_cols = [
        cl.mixword(1 << j, 0, b1, b2) if order == "fig" else cl.mixword(0, 1 << j, b1, b2)
        for j in range(64)
    ]
    mw_L_nibs = [
        sorted(n for n in range(16) if any((fwd_cols[4 * n + k] >> y) & 1 for k in range(4)))
        for y in range(64)
    ]
    mw_T_nibs = [
        sorted(n for n in range(16) if any((bwd_cols[4 * n + k] >> y) & 1 for k in range(4)))
        for y in range(64)
    ]
    return nib_L, nib_T, mw_L_nibs, mw_T_nibs, fwd_cols, bwd_cols


def vec128_to_k0k1(v):
    return v & cl.MASK64, (v >> 64) & cl.MASK64


def linear_comb(basis, mask):
    v = 0
    for i, b in enumerate(basis):
        if (mask >> i) & 1:
            v ^= b
    return v


def nib_mask(nibs):
    m = 0
    for j in nibs:
        m |= 0xF << (4 * j)
    return m


def compute_sk_mitm_costs(R, d_R, d_B, m, d_base, part_fwd_rounds, part_bwd_rounds, sbox_frac_fwd=None, sbox_frac_bwd=None):
    """
    Exact System A Pure SK-CP complexities in Full-round, Partial-round, S-box-normalized, and GE-normalized R-round equivalents.
    False-positive verification uses ONLY collected data (2^d_base * k CP):
    each surviving candidate key is tested against 1 collected (P, C) pair (1 full R-round enc, filter prob 2^-128).
    """
    if sbox_frac_fwd is None:
        sbox_frac_fwd = part_fwd_rounds / R
    if sbox_frac_bwd is None:
        sbox_frac_bwd = part_bwd_rounds / R
    out = {}
    for k in range(1, 7):
        outer = 128 - d_R - d_B
        c_full = k * (2**d_B + 2**d_R) + 2**(d_R + d_B - m * k)
        T_full = outer + math.log2(c_full)

        c_part = k * ((part_fwd_rounds / R) * (2**d_B) + (part_bwd_rounds / R) * (2**d_R)) + 2**(d_R + d_B - m * k)
        T_part = outer + math.log2(c_part)

        c_sbox = k * (sbox_frac_fwd * (2**d_B) + sbox_frac_bwd * (2**d_R)) + 2**(d_R + d_B - m * k)
        T_sbox = outer + math.log2(c_sbox)
        T_GE = T_part

        D = d_base + math.log2(k)
        out[k] = {
            "k": k,
            "log2_D": round(D, 4),
            "log2_T_full": round(T_full, 4),
            "log2_T_part": round(T_part, 4),
            "log2_T_GE": round(T_GE, 4),
            "log2_T_Sbox": round(T_sbox, 4),
            "log2_T_fp_only": round(128 - m * k, 4),
            "log2_M_table": min(d_R, d_B),
            "log2_M_data": round(D, 4),
        }
    return out


def audit_8r_code(K_row, trials=500):
    print("=== Auditing System A (published MixWord): 8R code Pure SK-CP (1R-IS@(0), ys=[9,10]) ===")
    nib_L, nib_T, mw_L_nibs, mw_T_nibs, _, _ = get_mw_nibble_info(3, 19, "code")
    ys = [9, 10]

    # Red subspace V_R: K_2 = 0, K_1 = 0 on zero_k1_bits, K_4 = 0 on need_T3
    red_eqs = list(K_row[2])
    bwd_eqs = list(K_row[8])
    for y in ys:
        need_L3 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        need_T3 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zero_k1_bits = sorted({b for z in (need_L3 | need_T3) for j in mw_L_nibs[z] for b in nib_L[j]})
        red_eqs += [K_row[1][b] for b in zero_k1_bits] + [K_row[4][z] for z in sorted(need_T3)]

        need_L5 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        need_T5 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zero_k7_bits = sorted({b for z in (need_L5 | need_T5) for j in mw_T_nibs[z] for b in nib_T[j]})
        bwd_eqs += [K_row[7][b] for b in zero_k7_bits] + [K_row[6][z] for z in sorted(need_T5)]

    V_R = gf2_nullspace(red_eqs, 128)
    V_B = gf2_nullspace(bwd_eqs, 128)
    d_R, d_B = len(V_R), len(V_B)
    assert d_R == 12 and d_B == 7, f"Expected (d_R, d_B) = (12, 7), got ({d_R}, {d_B})"
    assert cl.gf2_rank(V_R + V_B) == d_R + d_B, "V_R and V_B must be linearly independent"

    rng = random.Random(20260101)
    is_fail = fwd_fail = bwd_fail = true_ok = null_ok = 0
    rcs = [cl.rotl32(cl.RC0_128, j) for j in range(8)]

    for _ in range(trials):
        K_base_vec = rng.getrandbits(128)
        dK_R = linear_comb(V_R, rng.getrandbits(d_R))
        dK_B = linear_comb(V_B, rng.getrandbits(d_B))
        K_true_vec = K_base_vec ^ dK_R ^ dK_B

        _, _, Ks_base = cl.key_schedule_128(*vec128_to_k0k1(K_base_vec), 8)
        rks_R, _, Ks_R = cl.key_schedule_128(*vec128_to_k0k1(K_base_vec ^ dK_R), 8)
        rks_B, _, Ks_B = cl.key_schedule_128(*vec128_to_k0k1(K_base_vec ^ dK_B), 8)
        rks_T, _, Ks_T = cl.key_schedule_128(*vec128_to_k0k1(K_true_vec), 8)

        L1_fix, R1_fix = rng.getrandbits(64), rng.getrandbits(64)

        # 1R-IS@(0) construction (code order: ML = S1(L<<<3) via A, MR = S2(T<<<19) via B)
        L0 = (R1_fix ^ Ks_R[1] ^ rcs[0]) & cl.MASK64
        part_L0 = cl.mixword(cl.subcell(cl.rotl64(L0, 3), cl.S1), 0, 3, 19)
        R0 = (L1_fix ^ part_L0 ^ Ks_R[0]) & cl.MASK64

        dK1_B = (Ks_B[1] ^ Ks_base[1]) & cl.MASK64
        dK0_B = (Ks_B[0] ^ Ks_base[0]) & cl.MASK64
        R1_B = (R1_fix ^ dK1_B) & cl.MASK64
        part_R1_B = cl.mixword(0, cl.subcell(cl.rotl64(R1_B, 19), cl.S2), 3, 19)
        L1_B = (L1_fix ^ part_R1_B ^ dK0_B) & cl.MASK64

        L1_true, R1_true = cl.enc_round(L0, R0, Ks_T[0], Ks_T[1], rcs[0], 3, 19, "code")
        if (L1_true, R1_true) != (L1_B, R1_B):
            is_fail += 1

        L8, R8 = cl.encrypt_r(L0, R0, rks_T, rcs, 3, 19, "code")
        L4_t, R4_t = cl.encrypt_r(L0, R0, rks_T[:4], rcs[:4], 3, 19, "code")
        _, R5_t = cl.enc_round(L4_t, R4_t, Ks_T[4], Ks_T[5], rcs[4], 3, 19, "code")

        # Forward match from (L1_B, R1_B) through r=1,2,3 using ONLY K_base ^ dK_B
        # Match on L_4[ys] ^ K_5[ys] ^ rc_4[ys] == R_5[ys] (with K_5^(R) = K_5^(B)? Note K_5^(B) is in fwd, K_5^(R) in bwd!)
        L4_f, _ = cl.encrypt_r(L1_B, R1_B, rks_B[1:4], rcs[1:4], 3, 19, "code")
        dK5_R = (Ks_R[5] ^ Ks_base[5]) & cl.MASK64
        fwd_bits = tuple(((L4_f ^ Ks_B[5] ^ rcs[4]) >> y) & 1 for y in ys)
        if fwd_bits != tuple(((L4_t ^ Ks_T[5] ^ dK5_R ^ rcs[4]) >> y) & 1 for y in ys):
            fwd_fail += 1

        _, R5_b = cl.decrypt_r(L8, R8, rks_R[5:8], rcs[5:8], 3, 19, "code")
        bwd_bits = tuple(((R5_b ^ dK5_R) >> y) & 1 for y in ys)
        if bwd_bits != tuple(((R5_t ^ dK5_R) >> y) & 1 for y in ys):
            bwd_fail += 1

        if fwd_bits == bwd_bits:
            true_ok += 1

        rks_W, _, Ks_W = cl.key_schedule_128(*vec128_to_k0k1(rng.getrandbits(128)), 8)
        dK5_W = (Ks_W[5] ^ Ks_base[5]) & cl.MASK64
        _, R5_w = cl.decrypt_r(L8, R8, rks_W[5:8], rcs[5:8], 3, 19, "code")
        if fwd_bits == tuple(((R5_w ^ dK5_W) >> y) & 1 for y in ys):
            null_ok += 1

    costs_cons = compute_sk_mitm_costs(8, d_R, d_B, 2, d_R, part_fwd_rounds=4.0, part_bwd_rounds=4.0)
    costs_exact = compute_sk_mitm_costs(8, d_R, d_B, 2, d_R, part_fwd_rounds=3.5, part_bwd_rounds=3.0)
    print(f"  Clean-room dims: d_R={d_R}, d_B={d_B}")
    print(f"  Live {trials} trials: is_fail={is_fail}, fwd_fail={fwd_fail}, bwd_fail={bwd_fail}, true_ok={true_ok}/{trials}, null_ok={null_ok}/{trials}")
    print(f"  k=4: D=2^{costs_cons[4]['log2_D']}, T_full=2^{costs_cons[4]['log2_T_full']}, T_part(4/8)=2^{costs_cons[4]['log2_T_part']}, T_part(3.5+3/8)=2^{costs_exact[4]['log2_T_part']}")
    assert is_fail == 0 and fwd_fail == 0 and bwd_fail == 0 and true_ok == trials
    return {
        "attack": "8R_code_Pure_SK_CP",
        "ys": ys,
        "d_R": d_R,
        "d_B": d_B,
        "d_base": d_R,
        "trials": trials,
        "is_fail": is_fail,
        "fwd_fail": fwd_fail,
        "bwd_fail": bwd_fail,
        "true_ok": true_ok,
        "null_ok": null_ok,
        "costs_conservative_4_8": {str(k): costs_cons[k] for k in [3, 4]},
        "costs_exact_part": {str(k): costs_exact[k] for k in [3, 4]},
    }


def audit_9r_fig(K_row, trials=500):
    print("\n=== Auditing System A (published MixWord): 9R fig Pure SK-CP (2R-IS@(0,1), ys=[45,46]) ===")
    nib_L, nib_T, mw_L_nibs, mw_T_nibs, fwd_cols, bwd_cols = get_mw_nibble_info(3, 19, "fig")
    ys = [45, 46]

    # Red subspace V_R: K_3 = 0 and K_2 restricted to single S1 nibble bits [9, 10, 11] (jR = 3)
    bR_list = [9, 10, 11]
    red_eqs = list(K_row[3]) + [K_row[2][b] for b in range(64) if b not in bR_list]
    V_R = gf2_nullspace(red_eqs, 128)
    d_R = len(V_R)
    assert d_R == 3, f"Expected d_R=3, got {d_R}"

    jR = ((bR_list[0] + 3) % 64) // 4
    bits_jR = sorted(nib_L[jR])

    # Compute exact support of K_1(V_R) and B(S1(nibble jR))
    _, _, Ks0 = cl.key_schedule_128(0, 0, 5)
    k1_R_bits = set()
    for v in V_R:
        _, _, Ks = cl.key_schedule_128(*vec128_to_k0k1(v), 5)
        k1v = Ks[1] ^ Ks0[1]
        for b in range(64):
            if (k1v >> b) & 1:
                k1_R_bits.add(b)
    n2_from_k1R = {((b + 19) % 64) // 4 for b in k1_R_bits}
    out_fwd_bits = {yy for yy in range(64) if any((fwd_cols[4 * jR + k] >> yy) & 1 for k in range(4))}
    n2_from_g = {j for j in range(16) if any(bit in out_fwd_bits for bit in nib_T[j])}
    n2_to_jR = {j for j in range(16) if any(any((bwd_cols[4 * j + k] >> yy) & 1 for k in range(4)) for yy in bits_jR)}
    n2_all = sorted(n2_from_k1R | n2_from_g | n2_to_jR)

    # Blue subspace V_B_cand: STRICTLY constrained (zero fallback to unconstrained nullspace!)
    # K_9 = 0, K_8 = 0 on zero_k8_bits, K_7 = 0 on need_T6, K_0 = 0 on bits_jR, K_1 = 0 on kb_1_zero_bits
    bwd_eqs = list(K_row[9])
    for y in ys:
        need_L6 = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        need_T6 = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zero_k8_bits = sorted({b for z in (need_L6 | need_T6) for j in mw_T_nibs[z] for b in nib_T[j]})
        bwd_eqs += [K_row[8][b] for b in zero_k8_bits] + [K_row[7][z] for z in sorted(need_T6)]
    kb_1_zero_bits = sorted({bit for j in n2_all for bit in nib_T[j]})
    bwd_eqs += [K_row[0][b] for b in bits_jR] + [K_row[1][b] for b in kb_1_zero_bits]

    V_B_cand = gf2_nullspace(bwd_eqs, 128)
    d_B = len(V_B_cand)
    print(f"  V_R (K2 on {bR_list}, jR={jR}): d_R={d_R}, |n2_all|={len(n2_all)}, dim(V_B_cand)={d_B}")
    assert d_B >= 1, f"STRICT CHECK FAILED: dim(V_B_cand)={d_B} < 1 (no unconstrained fallback allowed!)"
    assert d_B == 1, f"Expected exact published MixWord dim(V_B_cand)=1, got {d_B}"
    assert cl.gf2_rank(V_R + V_B_cand) == d_R + d_B, "V_R and V_B_cand must be linearly independent"
    V_B = V_B_cand

    mask_jR = 0xF << (4 * jR)
    mask_not_jR = cl.MASK64 ^ mask_jR
    mask_n2 = nib_mask(n2_all)
    mask_not_n2 = cl.MASK64 ^ mask_n2

    def apply_M_fig(x, which):
        return cl.mixword(0, x, 3, 19) if which == "fwd" else cl.mixword(x, 0, 3, 19)

    rng = random.Random(20260102)
    rcs = [cl.rotl32(cl.RC0_128, j) for j in range(9)]
    is_fail = fwd_fail = bwd_fail = true_ok = null_ok = 0

    for _ in range(trials):
        K_base_vec = rng.getrandbits(128)
        dK_R = linear_comb(V_R, rng.getrandbits(d_R))
        dK_B = linear_comb(V_B, rng.getrandbits(d_B))
        K_true_vec = K_base_vec ^ dK_R ^ dK_B

        _, _, Ks_base = cl.key_schedule_128(*vec128_to_k0k1(K_base_vec), 9)
        rks_R, _, Ks_R = cl.key_schedule_128(*vec128_to_k0k1(K_base_vec ^ dK_R), 9)
        rks_B, _, Ks_B = cl.key_schedule_128(*vec128_to_k0k1(K_base_vec ^ dK_B), 9)
        rks_T, _, Ks_T = cl.key_schedule_128(*vec128_to_k0k1(K_true_vec), 9)

        # Linear key deltas (independent of K_base)
        KR = [(Ks_R[t] ^ Ks_base[t]) & cl.MASK64 for t in range(10)]
        KB = [(Ks_B[t] ^ Ks_base[t]) & cl.MASK64 for t in range(10)]

        c1 = rng.getrandbits(64)
        c2 = rng.getrandbits(64)

        # 2R-IS@(0,1) plaintext (depends ONLY on K_base and dK_R; ZERO dependence on dK_B!)
        g_R = cl.subcell(cl.rotl64((c2 ^ KR[2]) & cl.MASK64, 3), cl.S1) & mask_jR
        Mf_g = apply_M_fig(g_R, "fwd")
        h2_R = cl.subcell(cl.rotl64((c1 ^ KR[1] ^ Mf_g) & cl.MASK64, 19), cl.S2) & mask_n2
        L0 = (c1 ^ Ks_base[1] ^ Mf_g ^ rcs[0]) & cl.MASK64
        R0 = (
            c2 ^ Ks_base[0] ^ KR[0] ^ KR[2]
            ^ apply_M_fig(cl.subcell(cl.rotl64(L0, 3), cl.S1), "fwd")
            ^ apply_M_fig(h2_R, "bwd")
        ) & cl.MASK64

        # 2R-IS@(0,1) state (L2_B, R2_B) (depends ONLY on K_base and dK_B; ZERO dependence on dK_R!)
        h1_B = cl.subcell(cl.rotl64((c1 ^ KB[1]) & cl.MASK64, 19), cl.S2) & mask_not_n2
        Mb_h1 = apply_M_fig(h1_B, "bwd")
        L1_B = (c2 ^ KB[0] ^ Mb_h1) & cl.MASK64
        f1_B = cl.subcell(cl.rotl64(L1_B, 3), cl.S1) & mask_not_jR
        R2_B = (L1_B ^ Ks_base[2] ^ KB[2] ^ rcs[1]) & cl.MASK64
        L2_B = (
            c1 ^ Ks_base[1]
            ^ apply_M_fig(f1_B, "fwd")
            ^ apply_M_fig(cl.subcell(cl.rotl64(R2_B, 19), cl.S2), "bwd")
        ) & cl.MASK64

        L2_true, R2_true = cl.encrypt_r(L0, R0, rks_T[:2], rcs[:2], 3, 19, "fig")
        if (L2_true, R2_true) != (L2_B, R2_B):
            is_fail += 1

        L9, R9 = cl.encrypt_r(L0, R0, rks_T, rcs, 3, 19, "fig")
        L5_t, R5_t = cl.encrypt_r(L0, R0, rks_T[:5], rcs[:5], 3, 19, "fig")
        _, R6_t = cl.enc_round(L5_t, R5_t, Ks_T[5], Ks_T[6], rcs[5], 3, 19, "fig")

        # Forward from (L2_B, R2_B) through r=2,3,4 using ONLY K_base ^ dK_B
        L5_f, _ = cl.encrypt_r(L2_B, R2_B, rks_B[2:5], rcs[2:5], 3, 19, "fig")
        fwd_bits = tuple(((L5_f ^ Ks_B[6] ^ rcs[5]) >> y) & 1 for y in ys)
        if fwd_bits != tuple(((L5_t ^ Ks_T[6] ^ KR[6] ^ rcs[5]) >> y) & 1 for y in ys):
            fwd_fail += 1

        # Backward from (L9, R9) through r=8,7,6 using ONLY K_base ^ dK_R
        _, R6_b = cl.decrypt_r(L9, R9, rks_R[6:9], rcs[6:9], 3, 19, "fig")
        bwd_bits = tuple(((R6_b ^ KR[6]) >> y) & 1 for y in ys)
        if bwd_bits != tuple(((R6_t ^ KR[6]) >> y) & 1 for y in ys):
            bwd_fail += 1

        if fwd_bits == bwd_bits:
            true_ok += 1

        rks_W, _, Ks_W = cl.key_schedule_128(*vec128_to_k0k1(rng.getrandbits(128)), 9)
        KR_W6 = (Ks_W[6] ^ Ks_base[6]) & cl.MASK64
        _, R6_w = cl.decrypt_r(L9, R9, rks_W[6:9], rcs[6:9], 3, 19, "fig")
        if fwd_bits == tuple(((R6_w ^ KR_W6) >> y) & 1 for y in ys):
            null_ok += 1

    d_base = 4 + 4 * len(n2_all) + d_R  # 4 (jR) + 4*8 (n2_all) + 3 (d_R) = 39
    assert d_base == 39, f"Expected d_base=39, got {d_base}"
    costs_9r_cons = compute_sk_mitm_costs(9, d_R, d_B, 2, d_base, part_fwd_rounds=4.0, part_bwd_rounds=4.0)
    costs_9r_exact = compute_sk_mitm_costs(9, d_R, d_B, 2, d_base, part_fwd_rounds=3.5, part_bwd_rounds=3.0)
    print(f"  Live {trials} trials: is_fail={is_fail}, fwd_fail={fwd_fail}, bwd_fail={bwd_fail}, true_ok={true_ok}/{trials}, null_ok={null_ok}/{trials} (expected ~{trials/4:.1f})")
    print(f"  9R fig (d_R={d_R}, d_B={d_B}, m=2, d_base={d_base}):")
    print(f"    k=1 (Full-R opt): D=2^{costs_9r_cons[1]['log2_D']}, T_full=2^{costs_9r_cons[1]['log2_T_full']}, T_part(4/9)=2^{costs_9r_cons[1]['log2_T_part']}, T_part(3.5+3/9)=2^{costs_9r_exact[1]['log2_T_part']}, T_fp=2^{costs_9r_cons[1]['log2_T_fp_only']}")
    print(f"    k=2 (Part-R opt): D=2^{costs_9r_cons[2]['log2_D']}, T_full=2^{costs_9r_cons[2]['log2_T_full']}, T_part(4/9)=2^{costs_9r_cons[2]['log2_T_part']}, T_part(3.5+3/9)=2^{costs_9r_exact[2]['log2_T_part']}, T_fp=2^{costs_9r_cons[2]['log2_T_fp_only']}")
    assert is_fail == 0 and fwd_fail == 0 and bwd_fail == 0 and true_ok == trials
    return {
        "attack": "9R_fig_Pure_SK_CP",
        "ys": ys,
        "bR_list": bR_list,
        "jR": jR,
        "n2_all_count": len(n2_all),
        "d_R": d_R,
        "d_B": d_B,
        "d_base": d_base,
        "trials": trials,
        "is_fail": is_fail,
        "fwd_fail": fwd_fail,
        "bwd_fail": bwd_fail,
        "true_ok": true_ok,
        "null_ok": null_ok,
        "costs_conservative_4_9": {str(k): costs_9r_cons[k] for k in [1, 2]},
        "costs_exact_part": {str(k): costs_9r_exact[k] for k in [1, 2]},
    }




def _anf_deps_lsb(sbox):
    out = []
    for ob in range(4):
        f = [(sbox[x] >> ob) & 1 for x in range(16)]
        for i in range(4):
            for m in range(16):
                if m & (1 << i): f[m] ^= f[m ^ (1 << i)]
        nl, lo = set(), set()
        for m in range(1, 16):
            if not f[m]: continue
            bits = [b for b in range(4) if (m >> b) & 1]
            if len(bits) >= 2: nl.update(bits)
            else: lo.add(bits[0])
        lo -= nl
        out.append((sorted(nl), sorted(lo)))
    return out

def _s_add(basis, v):
    while v:
        p = v.bit_length() - 1
        if p in basis: v ^= basis[p]
        else: basis[p] = v; return

def _s_union(b1, b2):
    out = b1.copy()
    for v in b2.values(): _s_add(out, v)
    return out

def audit_7r_code_minD(K_row, trials=500):
    print("=== Auditing System A: 7R code min-D SK-KP (A1-0c, L3[37,57,58,59], D=3) ===")
    s1_anf = _anf_deps_lsb(cl.S1)
    s2_anf = _anf_deps_lsb(cl.S2)
    _, _, _, _, fwd_cols, bwd_cols = get_mw_nibble_info(3, 19, "code")
    ml_b = [[j for j in range(64) if (fwd_cols[j] >> y) & 1] for y in range(64)]
    mr_b = [[j for j in range(64) if (bwd_cols[j] >> y) & 1] for y in range(64)]

    def sbox_prop(sN, sL, rot, deps):
        oN, oL = [{} for _ in range(64)], [0] * 64
        for nib in range(16):
            in_bits = [(4 * nib + k - rot) % 64 for k in range(4)]
            for ob in range(4):
                nl_v, lo_v = deps[ob]
                sub, lin = {}, 0
                for v in nl_v:
                    idx = in_bits[v]
                    sub = _s_union(sub, sN[idx])
                    if sL[idx]:
                        _s_add(sub, sL[idx])
                for v in lo_v:
                    idx = in_bits[v]
                    sub = _s_union(sub, sN[idx])
                    lin ^= sL[idx]
                oN[4 * nib + ob], oL[4 * nib + ob] = sub, lin
        return oN, oL

    fLN, fLL = [{} for _ in range(64)], [0] * 64
    fRN, fRL = [{} for _ in range(64)], [0] * 64
    for t in range(3):
        TN = [s.copy() for s in fLN]
        TL = [fLL[i] ^ K_row[t + 1][i] for i in range(64)]
        MLN, MLL = sbox_prop(fLN, fLL, 3, s1_anf)
        MRN, MRL = sbox_prop(TN, TL, 19, s2_anf)
        nLN, nLL = [], []
        for y in range(64):
            ny = fRN[y].copy()
            ly = fRL[y] ^ K_row[t][y]
            for idx in ml_b[y]:
                ny = _s_union(ny, MLN[idx]); ly ^= MLL[idx]
            for idx in mr_b[y]:
                ny = _s_union(ny, MRN[idx]); ly ^= MRL[idx]
            nLN.append(ny); nLL.append(ly)
        fLN, fLL, fRN, fRL = nLN, nLL, TN, TL

    bLN, bLL = [{} for _ in range(64)], [0] * 64
    bRN, bRL = [{} for _ in range(64)], [0] * 64
    for t in range(6, 2, -1):
        TN = [s.copy() for s in bRN]
        TL = bRL[:]
        pLN = [s.copy() for s in TN]
        pLL = [TL[i] ^ K_row[t + 1][i] for i in range(64)]
        MLN, MLL = sbox_prop(pLN, pLL, 3, s1_anf)
        MRN, MRL = sbox_prop(TN, TL, 19, s2_anf)
        pRN, pRL = [], []
        for y in range(64):
            ny = bLN[y].copy()
            ly = bLL[y] ^ K_row[t][y]
            for idx in ml_b[y]:
                ny = _s_union(ny, MLN[idx]); ly ^= MLL[idx]
            for idx in mr_b[y]:
                ny = _s_union(ny, MRN[idx]); ly ^= MRL[idx]
            pRN.append(ny); pRL.append(ly)
        bLN, bLL, bRN, bRL = pLN, pLL, pRN, pRL

    ys = [37, 57, 58, 59]
    fsub, bsub = {}, {}
    for y in ys:
        fsub = _s_union(fsub, fLN[y])
        bsub = _s_union(bsub, bLN[y])
    df, db = len(fsub), len(bsub)
    dc = df + db - len(_s_union(fsub, bsub))
    assert (df, db, dc) == (119, 119, 110)

    V_fwd_only = gf2_nullspace(list(bsub.values()), 128)
    V_bwd_only = gf2_nullspace(list(fsub.values()), 128)
    assert len(V_fwd_only) == 9 and len(V_bwd_only) == 9
    assert cl.gf2_rank(V_fwd_only + V_bwd_only) == 18

    rng = random.Random(20260103)
    rcs = [cl.rotl32(cl.RC0_128, j) for j in range(7)]
    fwd_fail = bwd_fail = true_ok = null_ok = 0
    for _ in range(trials):
        K_true = rng.getrandbits(128)
        d_fwd = linear_comb(V_fwd_only, rng.getrandbits(9))
        d_bwd = linear_comb(V_bwd_only, rng.getrandbits(9))
        rks_T, _, _ = cl.key_schedule_128(*vec128_to_k0k1(K_true), 7)
        rks_F, _, _ = cl.key_schedule_128(*vec128_to_k0k1(K_true ^ d_bwd), 7)
        rks_B, _, _ = cl.key_schedule_128(*vec128_to_k0k1(K_true ^ d_fwd), 7)
        pts = [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(3)]
        cts = [cl.encrypt_r(P[0], P[1], rks_T, rcs, 3, 19, "code") for P in pts]
        L3_T = [cl.encrypt_r(P[0], P[1], rks_T[:3], rcs[:3], 3, 19, "code")[0] for P in pts]
        L3_F = [cl.encrypt_r(P[0], P[1], rks_F[:3], rcs[:3], 3, 19, "code")[0] for P in pts]
        L3_B = [cl.decrypt_r(C[0], C[1], rks_B[3:7], rcs[3:7], 3, 19, "code")[0] for C in cts]
        sig_T = tuple(((L3_T[i] ^ L3_T[0]) >> y) & 1 for i in (1, 2) for y in ys)
        sig_F = tuple(((L3_F[i] ^ L3_F[0]) >> y) & 1 for i in (1, 2) for y in ys)
        sig_B = tuple(((L3_B[i] ^ L3_B[0]) >> y) & 1 for i in (1, 2) for y in ys)
        if sig_F != sig_T: fwd_fail += 1
        if sig_B != sig_T: bwd_fail += 1
        if sig_F == sig_B == sig_T: true_ok += 1
        rks_W, _, _ = cl.key_schedule_128(*vec128_to_k0k1(rng.getrandbits(128)), 7)
        L3_W = [cl.decrypt_r(C[0], C[1], rks_W[3:7], rcs[3:7], 3, 19, "code")[0] for C in cts]
        sig_W = tuple(((L3_W[i] ^ L3_W[0]) >> y) & 1 for i in (1, 2) for y in ys)
        if sig_F == sig_W: null_ok += 1
    T_full = math.log2(3 * ((3/7)*(2**df) + (4/7)*(2**db)) + (2**(128 - 8)))
    print(f"  Live {trials} trials: fwd_fail={fwd_fail}, bwd_fail={bwd_fail}, true_ok={true_ok}/{trials}, null_ok={null_ok}/{trials} (exp ~{trials/256:.2f}), log2_T_full={T_full:.4f}")
    assert fwd_fail == 0 and bwd_fail == 0 and true_ok == trials
    return {"attack": "7R_code_minD_SK_KP", "ys_lsb": ys, "df": df, "db": db, "dc": dc,
            "D": 3, "m": 4, "log2_T_full": round(T_full, 4),
            "trials": trials, "true_ok": true_ok, "null_ok": null_ok}

if __name__ == "__main__":
    K_row = build_key_rows_128(11)
    r7 = audit_7r_code_minD(K_row, trials=500)
    r8 = audit_8r_code(K_row, trials=500)
    r9 = audit_9r_fig(K_row, trials=500)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_1_results.json")
    with open(out_path, "w") as f:
        json.dump({"7R_code_minD": r7, "8R_code": r8, "9R_fig": r9}, f, indent=2)
    print(f"\nSaved {out_path}")
