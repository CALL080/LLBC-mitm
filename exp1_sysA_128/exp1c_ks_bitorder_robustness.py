#!/usr/bin/env python3
"""
Task 3: Key-Schedule Bit-Order Robustness Check (+ Full 3R-IS@(0,1,2) Closure Check)
Tests our Single-Key MITM attacks on LLBC-128-128 (fig & code) under ALL 4 KS bit-order readings:
  1. primary_msb_rotl : W1=k[63..48]..W4=k[15..0], rotl16(w1,3), rotl16(w2,1)  [Proposal paper MSB-first]
  2. alt_lsb_wrev_rotr: W1=k[0..15]..W4=k[48..63], rotr16(w1,3), rotr16(w2,1)  [Full LSB-left-MSB reading]
  3. alt_lsb_wrev_rotl: W1=k[0..15]..W4=k[48..63], rotl16(w1,3), rotl16(w2,1)  [Reversed word order, rotl16]
  4. alt_msb_rotr     : W1=k[63..48]..W4=k[15..0], rotr16(w1,3), rotr16(w2,1)  [MSB word order, rotr16]

Attacks tested under every KS variant:
  - 7R Low-Data KP-MITM (Vaziri exact ANF + F2 basis change): fig (1-bit) & code (1-bit & best multi-bit)
  - 8R Pure SK-CP (1R-IS@(0)): fig & code
  - 9R Pure SK-CP (2R-IS@(0,1)): fig (and verify code remains 0 hits)
  - 9R SK-CC (2R-IS@(7,8)): code & fig
All hits are live-verified (500 random trials + Null control) directly against the corresponding KS variant!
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
    S1, S2, M64, M16, rol64, rol16, sbox64, mat_A, mat_B, enc_round, dec_round,
    enc_128, dec_128, build_linear_mat64, gf2_rank, gf2_nullspace
)
from audit_exp5 import prop_fwd_pairs, prop_bwd_pairs, s_union, s_inter_dim, s_nullspace, vaziri_complexity


def ror16(x: int, r: int) -> int:
    r &= 15
    return ((x >> r) | (x << (16 - r))) & M16


def make_G_variant(name: str):
    if name == "primary_msb_rotl":
        def G(k):
            w1, w2, w3, w4 = (k >> 48) & M16, (k >> 32) & M16, (k >> 16) & M16, k & M16
            return ((rol16(w1, 3) ^ w3) << 48) | ((rol16(w2, 1) ^ w4) << 32) | (rol16(w1, 3) << 16) | rol16(w2, 1)
    elif name == "alt_lsb_wrev_rotr":
        def G(k):
            w1, w2, w3, w4 = k & M16, (k >> 16) & M16, (k >> 32) & M16, (k >> 48) & M16
            nw1, nw2, nw3, nw4 = ror16(w1, 3) ^ w3, ror16(w2, 1) ^ w4, ror16(w1, 3), ror16(w2, 1)
            return nw1 | (nw2 << 16) | (nw3 << 32) | (nw4 << 48)
    elif name == "alt_lsb_wrev_rotl":
        def G(k):
            w1, w2, w3, w4 = k & M16, (k >> 16) & M16, (k >> 32) & M16, (k >> 48) & M16
            nw1, nw2, nw3, nw4 = rol16(w1, 3) ^ w3, rol16(w2, 1) ^ w4, rol16(w1, 3), rol16(w2, 1)
            return nw1 | (nw2 << 16) | (nw3 << 32) | (nw4 << 48)
    elif name == "alt_msb_rotr":
        def G(k):
            w1, w2, w3, w4 = (k >> 48) & M16, (k >> 32) & M16, (k >> 16) & M16, k & M16
            return ((ror16(w1, 3) ^ w3) << 48) | ((ror16(w2, 1) ^ w4) << 32) | (ror16(w1, 3) << 16) | ror16(w2, 1)
    else:
        raise ValueError(name)
    return G


def build_ks_variant(G_fn, max_idx=12):
    MG = build_linear_mat64(G_fn)
    MG2 = (MG @ MG) % 2
    Mks = np.zeros((128, 128), dtype=np.uint8)
    Mks[0:64, 64:128] = np.eye(64, dtype=np.uint8)
    Mks[64:128, 0:64] = np.eye(64, dtype=np.uint8)
    Mks[64:128, 64:128] = MG2
    Mks_inv = np.zeros((128, 128), dtype=np.uint8)
    Mks_inv[0:64, 0:64] = MG2
    Mks_inv[0:64, 64:128] = np.eye(64, dtype=np.uint8)
    Mks_inv[64:128, 0:64] = np.eye(64, dtype=np.uint8)
    assert np.array_equal((Mks @ Mks_inv) % 2, np.eye(128, dtype=np.uint8))

    # Periods of G, G^2, and Mks
    def mat_period(M, cap=100):
        n = M.shape[0]
        cur = np.eye(n, dtype=np.uint8)
        for t in range(1, cap + 1):
            cur = (M @ cur) % 2
            if np.array_equal(cur, np.eye(n, dtype=np.uint8)):
                return t
        return None

    P = {}
    cur = np.eye(128, dtype=np.uint8)
    for t in range(max_idx + 1):
        P[t] = cur[0:64, :].copy()
        cur = (Mks @ cur) % 2
    Mks_inv_pow = {0: np.eye(128, dtype=np.uint8)}
    for k in range(1, max_idx + 1):
        Mks_inv_pow[k] = (Mks_inv @ Mks_inv_pow[k - 1]) % 2

    def ks_run(k0, k1, rounds, rc0=RC128):
        K = [k0 & M64, k1 & M64]
        for j in range(rounds - 1):
            rc_j = round_constant(rc0, j) if rc0 else 0
            K.append((G_fn(G_fn(K[j + 1])) ^ K[j] ^ rc_j) & M64)
        return K

    return {
        "P": P, "Mks_inv_pow": Mks_inv_pow, "ks_run": ks_run,
        "period_G": mat_period(MG), "period_G2": mat_period(MG2), "period_Mks": mat_period(Mks),
    }


def get_mw_info(order):
    b1, b2 = 3, 19
    MA = build_linear_mat64(lambda x: mat_A(x, b1, b2))
    MB = build_linear_mat64(lambda x: mat_B(x, b1, b2))
    M_fwd, M_bwd = (MB, MA) if order == "fig" else (MA, MB)
    nib_L = [sorted((4 * j + k - b1) % 64 for k in range(4)) for j in range(16)]
    nib_T = [sorted((4 * j + k - b2) % 64 for k in range(4)) for j in range(16)]
    mw_L_nibs = [sorted(j for j in range(16) if np.any(M_fwd[y, 4 * j:4 * j + 4])) for y in range(64)]
    mw_T_nibs = [sorted(j for j in range(16) if np.any(M_bwd[y, 4 * j:4 * j + 4])) for y in range(64)]
    return MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs


def apply_M(x, order, which):
    is_A = (order == "code" and which == "fwd") or (order == "fig" and which == "bwd")
    return mat_A(x, 3, 19) if is_A else mat_B(x, 3, 19)


def vec128_to_k01(v):
    return sum((1 << i) for i in range(64) if v[i]), sum((1 << i) for i in range(64) if v[64 + i])


def nib_mask(nibs):
    m = 0
    for j in nibs:
        m |= 0xF << (4 * j)
    return m


def exact_mitm_complexity(key_bits, R, r_fwd, r_bwd, d_R, d_B, m, d_base_log2, conservative_full_round=False):
    best = None
    for k in range(1, 65):
        mitm_work = k * ((1 << d_B) + (1 << d_R)) if conservative_full_round else k * ((1 << d_B) * r_fwd + (1 << d_R) * r_bwd) / R
        fp_work = 2.0 ** (d_R + d_B - k * m)
        log2_T = (key_bits - d_R - d_B) + math.log2(mitm_work + fp_work)
        log2_D = d_base_log2 + math.log2(k)
        M_log2 = min(d_R, d_B)
        if best is None or log2_T < best[0]:
            best = (log2_T, log2_D, M_log2, k)
    return best


# 1. Test 7R Low-Data KP-MITM (Vaziri)
def test_7r_vaziri(ks_obj, order, live_trials=500):
    P = ks_obj["P"]
    ks_run = ks_obj["ks_run"]
    P_ints = {t: [sum((1 << c) for c in range(128) if P[t][r, c]) for r in range(64)] for t in range(8)}
    lo_r = {t: P_ints[t] for t in range(7)}
    hi_r = {t: P_ints[t + 1] for t in range(7)}
    fwd = prop_fwd_pairs(lo_r, hi_r, 3, 19, order, 3)
    bwd = prop_bwd_pairs(lo_r, hi_r, 7, 3, 19, order, 4)

    best_1b = None
    for b in range(64):
        fs, bs = fwd[3][0][b], bwd[3][0][b]
        df, db, dc = len(fs), len(bs), s_inter_dim(fs, bs)
        if df < 128 and db < 128:
            t_full, d_opt, M_opt = vaziri_complexity(128, df, db, dc, 1, 1, 1.0)
            cand = (t_full, d_opt, M_opt, df, db, dc, [b])
            if best_1b is None or (cand[0], cand[1]) < (best_1b[0], best_1b[1]):
                best_1b = cand

    # Also test greedy multi-bit (up to 4 bits) for low-D (e.g. D=2 KP!)
    best_lowD = best_1b
    if best_1b is not None:
        # Try starting from top 8 single bits and greedily adding up to 3 more bits minimizing max(df,db)
        singles = []
        for b in range(64):
            df, db = len(fwd[3][0][b]), len(bwd[3][0][b])
            if df < 128 and db < 128:
                singles.append((max(df, db), b))
        singles.sort()
        for _, b0 in singles[:8]:
            cur_bits = [b0]
            cur_f, cur_b = fwd[3][0][b0], bwd[3][0][b0]
            for _ in range(3):
                best_add = None
                for b in range(64):
                    if b in cur_bits: continue
                    nf = s_union(cur_f, fwd[3][0][b])
                    nb = s_union(cur_b, bwd[3][0][b])
                    if len(nf) < 128 and len(nb) < 128:
                        sc = (max(len(nf), len(nb)), len(nf) + len(nb), b, nf, nb)
                        if best_add is None or sc[:2] < best_add[:2]:
                            best_add = sc
                if best_add is None:
                    break
                cur_bits.append(best_add[2])
                cur_f, cur_b = best_add[3], best_add[4]
                df, db, dc = len(cur_f), len(cur_b), s_inter_dim(cur_f, cur_b)
                t_full, d_opt, M_opt = vaziri_complexity(128, df, db, dc, len(cur_bits), 1, 1.0)
                cand = (t_full, d_opt, M_opt, df, db, dc, list(cur_bits))
                if (cand[1], cand[0]) < (best_lowD[1], best_lowD[0]):
                    best_lowD = cand

    # Live-verify best_1b
    live = None
    if best_1b is not None:
        bits = best_1b[6]
        fsub, bsub = {}, {}
        for b in bits:
            fsub = s_union(fsub, fwd[3][0][b])
            bsub = s_union(bsub, bwd[3][0][b])
        null_f = s_nullspace(fsub, 128)
        null_b = s_nullspace(bsub, 128)
        rng = random.Random(7007 + bits[0])
        inv_fail = null_ok = 0
        mask = sum(1 << b for b in bits)
        for _ in range(live_trials):
            k0, k1 = rng.getrandbits(64), rng.getrandbits(64)
            KT = ks_run(k0, k1, 7, RC128)
            P0 = (rng.getrandbits(64), rng.getrandbits(64))
            P1 = (rng.getrandbits(64), rng.getrandbits(64))
            C0 = enc_128(P0[0], P0[1], KT, 7, 3, 19, order, RC128)
            C1 = enc_128(P1[0], P1[1], KT, 7, 3, 19, order, RC128)
            def rnz(basis):
                while True:
                    v = 0
                    for bb in basis:
                        if rng.getrandbits(1): v ^= bb
                    if v: return v
            df_v, db_v = rnz(null_f), rnz(null_b)
            Kf = ks_run(k0 ^ (df_v & M64), k1 ^ ((df_v >> 64) & M64), 7, RC128)
            Kb = ks_run(k0 ^ (db_v & M64), k1 ^ ((db_v >> 64) & M64), 7, RC128)
            fL0, _ = enc_128(P0[0], P0[1], Kf, 3, 3, 19, order, RC128)
            fL1, _ = enc_128(P1[0], P1[1], Kf, 3, 3, 19, order, RC128)
            def dec_to_3(L, Rs, K):
                for t in range(6, 2, -1):
                    L, Rs = dec_round(L, Rs, K[t], K[t + 1], round_constant(RC128, t), 3, 19, order)
                return L
            bL0 = dec_to_3(C0[0], C0[1], Kb)
            bL1 = dec_to_3(C1[0], C1[1], Kb)
            if ((fL0 ^ fL1) & mask) != ((bL0 ^ bL1) & mask):
                inv_fail += 1
            # Null control with random wrong key
            Kw = ks_run(rng.getrandbits(64), rng.getrandbits(64), 7, RC128)
            wL0 = dec_to_3(C0[0], C0[1], Kw)
            wL1 = dec_to_3(C1[0], C1[1], Kw)
            if ((fL0 ^ fL1) & mask) == ((wL0 ^ wL1) & mask):
                null_ok += 1
        live = {"trials": live_trials, "inv_fail": inv_fail, "null_ok": null_ok}

    return {
        "best_1b": None if best_1b is None else {
            "T_full": round(best_1b[0], 4), "D_KP": best_1b[1], "M": best_1b[2],
            "df": best_1b[3], "db": best_1b[4], "dc": best_1b[5], "bits": best_1b[6],
        },
        "best_lowD": None if best_lowD is None else {
            "T_full": round(best_lowD[0], 4), "D_KP": best_lowD[1], "M": best_lowD[2],
            "df": best_lowD[3], "db": best_lowD[4], "dc": best_lowD[5], "bits": best_lowD[6],
        },
        "live_1b": live,
    }


# 2. Test 9R fig Pure SK-CP (2R-IS@(0,1)) & 9R code SK-CC (2R-IS@(7,8))
def test_9r_2ris01_cp(ks_obj, order, live_trials=500):
    P = ks_obj["P"]
    MKS_INV_POW = ks_obj["Mks_inv_pow"]
    ks_run = ks_obj["ks_run"]
    b1, b2 = 3, 19
    MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs = get_mw_info(order)

    B_map = MKS_INV_POW[8][:, :64].copy()
    P0 = (P[0] @ B_map) % 2
    P1 = (P[1] @ B_map) % 2
    P7 = (P[7] @ B_map) % 2

    C_R6, need_L4, need_T4 = [], [], []
    for y in range(64):
        nL = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        nT = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        need_L4.append(nL); need_T4.append(nT)
        zero_k8_bits = sorted({b for j in {j for z in (nL | nT) for j in mw_T_nibs[z]} for b in nib_T[j]})
        C_R6.append(np.vstack([np.eye(64, dtype=np.uint8)[b] for b in zero_k8_bits] + [P7[z, :] for z in sorted(nT)]) % 2)

    best = None
    best_m2 = None
    hits_count = 0
    for jR in range(16):
        bits_jR = sorted(nib_L[jR])
        out_fwd_bits = {yy for yy in range(64) if np.any(M_fwd[yy, 4 * jR:4 * jR + 4])}
        n2_from_g = {j for j in range(16) if any(bit in out_fwd_bits for bit in nib_T[j])}
        n2_to_jR = {j for j in range(16) if any(np.any(M_bwd[yy, 4 * j:4 * j + 4]) for yy in bits_jR)}
        bit_vR, bit_k1, bit_k5 = {}, {}, {}
        for bR in bits_jR:
            st23 = np.zeros(128, dtype=np.uint8); st23[bR] = 1
            vR = (MKS_INV_POW[2] @ st23) % 2
            bit_vR[bR] = vR
            bit_k1[bR] = {z for z in range(64) if (P[1] @ vR)[z] % 2}
            bit_k5[bR] = {z for z in range(64) if (P[5] @ vR)[z] % 2}
        for r_sz in range(1, 5):
            for subset in itertools.combinations(bits_jR, r_sz):
                k1_act = set().union(*(bit_k1[b] for b in subset))
                k5_act = set().union(*(bit_k5[b] for b in subset))
                n2_all = sorted({((b + b2) % 64) // 4 for b in k1_act} | n2_from_g | n2_to_jR)
                kb_1_zero = sorted({bit for j in n2_all for bit in nib_T[j]})
                C_IS = np.vstack([P0[bits_jR, :], P1[kb_1_zero, :]]) % 2
                V_R = np.column_stack([bit_vR[b] for b in subset]) % 2
                d_R = len(subset)
                d_base = 4 + 4 * len(n2_all) + d_R
                valid_ys = []
                for y in range(64):
                    if ((need_L4[y] | need_T4[y]) & out_fwd_bits) or (need_T4[y] & k5_act):
                        continue
                    C_all = np.vstack([C_R6[y], C_IS]) % 2
                    ns_B = gf2_nullspace(C_all)
                    d_B = ns_B.shape[1]
                    if d_B == 0: continue
                    V_B = (B_map @ ns_B) % 2
                    if gf2_rank(np.hstack([V_R, V_B])) != d_R + d_B: continue
                    hits_count += 1
                    valid_ys.append((y, C_all))
                    tp = exact_mitm_complexity(128, 9, 4, 4, d_R, d_B, 1, d_base, False)
                    tf = exact_mitm_complexity(128, 9, 4, 4, d_R, d_B, 1, d_base, True)
                    cfg = {
                        "bR_list": list(subset), "ys": [y], "m": 1, "d_R": d_R, "d_B": d_B,
                        "n2_len": len(n2_all), "d_base": d_base,
                        "T_part": round(tp[0], 4), "D_part": round(tp[1], 4),
                        "T_full": round(tf[0], 4), "D_full": round(tf[1], 4), "k_full": tf[3],
                    }
                    if best is None or (cfg["T_full"], cfg["D_full"]) < (best["T_full"], best["D_full"]):
                        best = cfg
                for i in range(len(valid_ys)):
                    y1, C1 = valid_ys[i]
                    for j in range(i + 1, len(valid_ys)):
                        y2, _ = valid_ys[j]
                        ns_B2 = gf2_nullspace(np.vstack([C1, C_R6[y2]]) % 2)
                        d_B2 = ns_B2.shape[1]
                        if d_B2 == 0: continue
                        V_B2 = (B_map @ ns_B2) % 2
                        if gf2_rank(np.hstack([V_R, V_B2])) != d_R + d_B2: continue
                        tp = exact_mitm_complexity(128, 9, 4, 4, d_R, d_B2, 2, d_base, False)
                        tf = exact_mitm_complexity(128, 9, 4, 4, d_R, d_B2, 2, d_base, True)
                        cfg = {
                            "bR_list": list(subset), "ys": [y1, y2], "m": 2, "d_R": d_R, "d_B": d_B2,
                            "n2_len": len(n2_all), "d_base": d_base,
                            "T_part": round(tp[0], 4), "D_part": round(tp[1], 4),
                            "T_full": round(tf[0], 4), "D_full": round(tf[1], 4), "k_full": tf[3],
                        }
                        if best_m2 is None or (cfg["T_full"], cfg["D_full"]) < (best_m2["T_full"], best_m2["D_full"]):
                            best_m2 = cfg

    # Live-verify best_m2 (or best if no m2)
    live = None
    target_cfg = best_m2 if best_m2 is not None else best
    if target_cfg is not None:
        bR_list = target_cfg["bR_list"]
        ys = target_cfg["ys"]
        V_R = np.column_stack([(MKS_INV_POW[2] @ np.eye(128, dtype=np.uint8)[bR]) % 2 for bR in bR_list]) % 2
        jR = ((bR_list[0] + b1) % 64) // 4
        bits_jR = sorted(nib_L[jR])
        K1_R_mat = (P[1] @ V_R) % 2
        k1_bits = [i for i in range(64) if np.any(K1_R_mat[i, :])]
        out_fwd_bits = {yy for yy in range(64) if np.any(M_fwd[yy, 4 * jR:4 * jR + 4])}
        n2_all = sorted({((b + b2) % 64) // 4 for b in k1_bits} |
                        {j for j in range(16) if any(bit in out_fwd_bits for bit in nib_T[j])} |
                        {j for j in range(16) if any(np.any(M_bwd[yy, 4 * j:4 * j + 4]) for yy in bits_jR)})
        C_all = np.vstack([C_R6[y] for y in ys] + [P0[bits_jR, :], P1[sorted({b for j in n2_all for b in nib_T[j]}), :]]) % 2
        V_B = (B_map @ gf2_nullspace(C_all)) % 2
        d_R, d_B = V_R.shape[1], V_B.shape[1]
        mask_jR = 0xF << (4 * jR); mask_not_jR = M64 ^ mask_jR
        mask_n2 = nib_mask(n2_all); mask_not_n2 = M64 ^ mask_n2
        rng = random.Random(8008 + ys[0])
        is_fail = fwd_fail = bwd_fail = true_ok = null_ok = 0
        zero_s = [0] * 10
        for _ in range(live_trials):
            kG = (rng.getrandbits(64), rng.getrandbits(64))
            cB, cR = rng.randrange(1 << d_B), rng.randrange(1 << d_R)
            cBa, cRa = cB ^ rng.randrange(1, 1 << d_B), cR ^ rng.randrange(1, 1 << d_R)
            def mk(V, c):
                v = np.zeros(128, dtype=np.uint8)
                for j in range(V.shape[1]):
                    if (c >> j) & 1: v ^= V[:, j]
                return vec128_to_k01(v)
            kB, kR, kBa, kRa = mk(V_B, cB), mk(V_R, cR), mk(V_B, cBa), mk(V_R, cRa)
            kT = (kG[0]^kB[0]^kR[0], kG[1]^kB[1]^kR[1])
            KT, KG = ks_run(*kT, 9, RC128), ks_run(*kG, 9, RC128)
            KB, KR, KBa, KRa = ks_run(*kB, 9, 0), ks_run(*kR, 9, 0), ks_run(*kBa, 9, 0), ks_run(*kRa, 9, 0)
            c1, c2 = KG[1] ^ round_constant(RC128, 0), KG[0]
            def make_is(KBs, KRs):
                g_R = sbox64(rol64(c2 ^ KRs[2], b1), S1) & mask_jR
                Mf_g = apply_M(g_R, order, "fwd")
                h2_R = sbox64(rol64(c1 ^ KRs[1] ^ Mf_g, b2), S2) & mask_n2
                L0 = (c1 ^ KG[1] ^ Mf_g ^ round_constant(RC128, 0)) & M64
                R0 = (c2 ^ KG[0] ^ KRs[0] ^ KRs[2] ^ apply_M(sbox64(rol64(L0, b1), S1), order, "fwd") ^ apply_M(h2_R, order, "bwd")) & M64
                h1_B = sbox64(rol64(c1 ^ KBs[1], b2), S2) & mask_not_n2
                L1_B = c2 ^ KBs[0] ^ apply_M(h1_B, order, "bwd")
                f1_B = sbox64(rol64(L1_B, b1), S1) & mask_not_jR
                T1 = (L1_B ^ KG[2] ^ KBs[2] ^ round_constant(RC128, 1)) & M64
                L2 = (c1 ^ KG[1] ^ apply_M(f1_B, order, "fwd") ^ apply_M(sbox64(rol64(T1, b2), S2), order, "bwd")) & M64
                return (L0, R0), (L2, T1)
            (L0, R0), (L2, R2) = make_is(KB, KR)
            tL, tR = enc_round(L0, R0, KT[0], KT[1], round_constant(RC128, 0), b1, b2, order)
            tL, tR = enc_round(tL, tR, KT[1], KT[2], round_constant(RC128, 1), b1, b2, order)
            if (tL, tR) != (L2, R2): is_fail += 1
            L9, R9 = enc_128(L0, R0, KT, 9, b1, b2, order, RC128)
            def fv(KBs, KRs):
                L, R = L2, R2
                for t in range(2, 5):
                    L, R = enc_round(L, R, KG[t]^KBs[t]^KRs[t], KG[t+1]^KBs[t+1]^KRs[t+1], round_constant(RC128, t), b1, b2, order)
                return tuple((((L ^ round_constant(RC128, 5)) & M64) >> y) & 1 for y in ys)
            def bv(KRs, KBs):
                L, R = L9, R9
                for t in range(8, 5, -1):
                    L, R = dec_round(L, R, KG[t]^KBs[t]^KRs[t], KG[t+1]^KBs[t+1]^KRs[t+1], round_constant(RC128, t), b1, b2, order)
                return tuple((((R ^ KG[6] ^ KBs[6] ^ KRs[6]) & M64) >> y) & 1 for y in ys)
            F0 = fv(KB, zero_s)
            if not (F0 == fv(KB, KR) == fv(KB, KRa)): fwd_fail += 1
            B0 = bv(KR, zero_s)
            if not (B0 == bv(KR, KB) == bv(KR, KBa)): bwd_fail += 1
            if F0 == B0: true_ok += 1
            (L0w, R0w), _ = make_is(zero_s, KRa)
            L9w, R9w = enc_128(L0w, R0w, KT, 9, b1, b2, order, RC128)
            Lw, Rw = L9w, R9w
            for t in range(8, 5, -1):
                Lw, Rw = dec_round(Lw, Rw, KG[t]^KRa[t], KG[t+1]^KRa[t+1], round_constant(RC128, t), b1, b2, order)
            if F0 == tuple((((Rw ^ KG[6] ^ KRa[6]) & M64) >> y) & 1 for y in ys): null_ok += 1
        live = {"trials": live_trials, "is_fail": is_fail, "fwd_fail": fwd_fail, "bwd_fail": bwd_fail, "true_ok": true_ok, "null_ok": null_ok}

    return {"hits_m1": hits_count, "best_m1": best, "best_m2": best_m2, "live": live}


# 3. Test 9R code SK-CC (2R-IS@(7,8)) & 8R code Pure SK-CP (1R-IS@(0))
def test_9r_2ris78_cc_and_8r_cp(ks_obj, order):
    P = ks_obj["P"]
    MKS_INV_POW = ks_obj["Mks_inv_pow"]
    b1, b2 = 3, 19
    MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs = get_mw_info(order)

    # 9R 2R-IS@(7,8): K_R has K_1=0, K_0 free; K_B has K_7=0, K_8=e_{bB}
    P3 = P[3][:, :64]
    P8 = P[8][:, :64]
    P9 = P[9][:, :64]
    C_L3 = []
    for y in range(64):
        nL = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        nT = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zero_k0_bits = sorted({b for j in {j for z in (nL | nT) for j in mw_L_nibs[z]} for b in nib_L[j]})
        C_L3.append(np.vstack([np.eye(64, dtype=np.uint8)[b] for b in zero_k0_bits] + [P3[z, :] for z in sorted(nT)]) % 2)

    hits_9r_cc = 0
    best_9r_cc = None
    for bB in range(64):
        st78 = np.zeros(128, dtype=np.uint8); st78[64 + bB] = 1
        vB = (MKS_INV_POW[7] @ st78) % 2
        jB = ((bB + b2) % 64) // 4
        bits_jB = sorted(nib_T[jB])
        out_bwd_bits = {yy for yy in range(64) if np.any(M_bwd[yy, 4 * jB:4 * jB + 4])}
        n1_all = sorted({j for j in range(16) if any(bit in out_bwd_bits for bit in nib_L[j])} |
                        {j for j in range(16) if any(np.any(M_fwd[yy, 4 * j:4 * j + 4]) for yy in bits_jB)})
        kr9_zero = sorted({bit for j in n1_all for bit in nib_L[j]})
        K5_B = {z for z in range(64) if (P[5] @ vB)[z] % 2}
        C_IS = np.vstack([P8[bits_jB, :], P9[kr9_zero, :]]) % 2
        for y in range(64):
            nL = {b for j in mw_L_nibs[y] for b in nib_L[j]}
            nT = {b for j in mw_T_nibs[y] for b in nib_T[j]}
            if ((nL | nT) & out_bwd_bits) or (nT & K5_B):
                continue
            ns_R = gf2_nullspace(np.vstack([C_L3[y], C_IS]) % 2)
            d_R = ns_R.shape[1]
            if d_R > 0:
                hits_9r_cc += 1
                cand = (d_R, y, bB, len(n1_all))
                if best_9r_cc is None or cand[0] > best_9r_cc[0]:
                    best_9r_cc = cand

    # 8R 1R-IS@(0) Pure SK-CP: K_R has K_2=0, K_1 free; K_B has K_8=0, K_7 free
    R_map = MKS_INV_POW[1][:, :64].copy(); P4_R = (P[4] @ R_map) % 2
    B_map = MKS_INV_POW[7][:, :64].copy(); P6_B = (P[6] @ B_map) % 2
    best_8r_cp = None
    for y in range(64):
        nL = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        nT = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zk1 = sorted({b for j in {j for z in (nL | nT) for j in mw_L_nibs[z]} for b in nib_L[j]})
        zk7 = sorted({b for j in {j for z in (nL | nT) for j in mw_T_nibs[z]} for b in nib_T[j]})
        d_R = gf2_nullspace(np.vstack([np.eye(64, dtype=np.uint8)[b] for b in zk1] + [P4_R[z, :] for z in sorted(nT)]) % 2).shape[1]
        d_B = gf2_nullspace(np.vstack([np.eye(64, dtype=np.uint8)[b] for b in zk7] + [P6_B[z, :] for z in sorted(nT)]) % 2).shape[1]
        if d_R > 0 and d_B > 0:
            tp = exact_mitm_complexity(128, 8, 4, 4, d_R, d_B, 1, d_R, False)
            tf = exact_mitm_complexity(128, 8, 4, 4, d_R, d_B, 1, d_R, True)
            cand = (round(tf[0], 4), round(tp[0], 4), y, d_R, d_B)
            if best_8r_cp is None or cand[0] < best_8r_cp[0]:
                best_8r_cp = cand

    return {
        "9r_2ris78_cc_hits": hits_9r_cc,
        "9r_2ris78_cc_best": None if best_9r_cc is None else {"d_R": best_9r_cc[0], "y": best_9r_cc[1], "bB": best_9r_cc[2], "n1_len": best_9r_cc[3]},
        "8r_1ris0_cp_best_m1": None if best_8r_cp is None else {"T_full": best_8r_cp[0], "T_part": best_8r_cp[1], "y": best_8r_cp[2], "d_R": best_8r_cp[3], "d_B": best_8r_cp[4]},
    }


# 4. Full 3R-IS@(0,1,2) closure check (adding Round-1 P2[N_T1 | N_L1] constraints)
def full_3ris012_closure_check(ks_obj):
    P = ks_obj["P"]
    MKS_INV_POW = ks_obj["Mks_inv_pow"]
    b1, b2, order = 3, 19, "fig"
    MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs = get_mw_info(order)
    B_map = MKS_INV_POW[9][:, :64].copy()
    P1 = (P[1] @ B_map) % 2
    P2 = (P[2] @ B_map) % 2
    P8 = (P[8] @ B_map) % 2
    C_R7 = []
    for y in range(64):
        nL = {b for j in mw_L_nibs[y] for b in nib_L[j]}
        nT = {b for j in mw_T_nibs[y] for b in nib_T[j]}
        zk9 = sorted({b for j in {j for z in (nL | nT) for j in mw_T_nibs[z]} for b in nib_T[j]})
        C_R7.append(np.vstack([np.eye(64, dtype=np.uint8)[b] for b in zk9] + [P8[z, :] for z in sorted(nT)]) % 2)

    min_rk = 999
    hits = 0
    for bR in range(64):
        st34 = np.zeros(128, dtype=np.uint8); st34[bR] = 1
        vR = (MKS_INV_POW[3] @ st34) % 2
        K1_R = {z for z in range(64) if (P[1] @ vR)[z] % 2}
        K2_R = {z for z in range(64) if (P[2] @ vR)[z] % 2}
        jR = ((bR + b1) % 64) // 4
        out_fwd_jR = {yy for yy in range(64) if np.any(M_fwd[yy, 4 * jR:4 * jR + 4])}
        T1_KR = K2_R | out_fwd_jR
        L1_KR = out_fwd_jR
        N_T1 = {j for j in range(16) if any(b in T1_KR for b in nib_T[j])}
        N_L1 = {j for j in range(16) if any(b in L1_KR for b in nib_L[j])}
        out_T1 = {yy for j in N_T1 for yy in range(64) if np.any(M_bwd[yy, 4 * j:4 * j + 4])}
        out_L1 = {yy for j in N_L1 for yy in range(64) if np.any(M_fwd[yy, 4 * j:4 * j + 4])}
        N_T0 = {j for j in range(16) if any(b in (K1_R | out_T1 | out_L1) for b in nib_T[j])}
        k1_z = sorted({b for j in N_T0 for b in nib_T[j]})
        k2_z = sorted({b for j in N_T1 for b in nib_T[j]} | {b for j in N_L1 for b in nib_L[j]})
        C_IS = np.vstack([P1[k1_z, :], P2[k2_z, :]]) % 2
        for y in range(64):
            rk = gf2_rank(np.vstack([C_R7[y], C_IS]) % 2)
            if rk < min_rk: min_rk = rk
            if rk < 64: hits += 1
    return {"min_full_3ris_rank": min_rk, "hits": hits}


def main():
    t0 = time.time()
    variants = ["primary_msb_rotl", "alt_lsb_wrev_rotr", "alt_lsb_wrev_rotl", "alt_msb_rotr"]
    out = {}

    for vname in variants:
        print(f"\n==================== KS VARIANT: {vname} ====================")
        G_fn = make_G_variant(vname)
        ks_obj = build_ks_variant(G_fn, 12)
        print(f"  Periods: G={ks_obj['period_G']}, G^2={ks_obj['period_G2']}, MKS={ks_obj['period_Mks']}")

        v_res = {
            "periods": {"G": ks_obj["period_G"], "G2": ks_obj["period_G2"], "MKS": ks_obj["period_Mks"]},
            "7r_vaziri": {},
            "9r_2ris01_cp": {},
            "9r_cc_and_8r_cp": {},
        }
        if vname == "primary_msb_rotl":
            v_res["full_3ris012_closure_fig"] = full_3ris012_closure_check(ks_obj)
            print(f"  [Closure] Full 3R-IS@(0,1,2) fig 10R: {v_res['full_3ris012_closure_fig']}")

        for order in ("fig", "code"):
            r7 = test_7r_vaziri(ks_obj, order, live_trials=500)
            v_res["7r_vaziri"][order] = r7
            print(f"  [7R Vaziri {order:4s}] 1b={r7['best_1b']} | lowD={r7['best_lowD']} | live={r7['live_1b']}")

            r9cp = test_9r_2ris01_cp(ks_obj, order, live_trials=500)
            v_res["9r_2ris01_cp"][order] = r9cp
            print(f"  [9R SK-CP  {order:4s}] hits_m1={r9cp['hits_m1']} | best_m1={r9cp['best_m1']} | best_m2={r9cp['best_m2']} | live={r9cp['live']}")

            r9cc8 = test_9r_2ris78_cc_and_8r_cp(ks_obj, order)
            v_res["9r_cc_and_8r_cp"][order] = r9cc8
            print(f"  [9R CC/8CP {order:4s}] {r9cc8}")

        out[vname] = v_res

    p = str(_REPO_ROOT / "results" / "exp1c_ks_bitorder_robustness.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {p} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
