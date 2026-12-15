#!/usr/bin/env python3
"""
Task 1 (Fixed bwd_v for fig 8R 1R-IS@(0) + Complete Impossibility Proof Checks for 9R code SK-CP):
  1. Re-verify 8R 1R-IS@(0) Pure SK-CP on BOTH code and fig (2000 trials + Null control)
  2. Check 8R 2R-IS@(0,1) Pure SK-CP on code (to see if it beats 1R-IS@(0))
  3. Complete all loophole checks for 9R code Pure SK-CP:
     - 2R-IS@(0,1) standard (fwd 2->5, bwd 9->6)
     - 2R-IS@(0,1) shifted match (fwd 2->6, bwd 9->7): verify max affine bits in L_6 = 0
     - 2R-IS@(0,1) K_8^{(B)}=0 alternative: verify max affine bits in R_6 = 0
     - 2R-IS@(0,1) ANF-relaxed: verify min rank = 64/64
     - 2R-IS@(1,2) algebraic impossibility for pure CP (requires K_0^{(B)}=K_1^{(B)}=0 => K_B=0)
"""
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


def verify_8r_1ris0_cp_fixed(order, ys, dr_use, db_use, trials=2000):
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
    if gf2_rank(np.hstack([V_R, V_B])) != dr_use + db_use:
        return dict(order=order,ys=list(ys),requested=[dr_use,db_use],
                    available=[V_R.shape[1],V_B.shape[1]],status="INCOMPATIBLE_WITH_EQ5")

    rng = random.Random(3026 + len(ys) * 100 + ys[0])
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

        L8, R8 = enc_128(L0, R0, KT, 8, b1, b2, order, RC128)

        # Exact match equation at round 4:
        #   T4 = L4 ^ K5 ^ rc4 = R5 = L6 ^ K5 ^ MW_5
        # K5 = KG[5]^KB[5]^KR[5] cancels identically on BOTH sides!
        # Forward computes: L4[y] ^ rc4[y]  (depends ONLY on KB, independent of KR!)
        # Backward computes: (R5 ^ K5)[y] = (L6 ^ MW_5)[y]  (depends ONLY on KR, independent of KB!)
        def fwd_v(KBs, KRs):
            L, R = L1, R1
            for t in range(1, 4):
                L, R = enc_round(L, R, KG[t]^KBs[t]^KRs[t], KG[t+1]^KBs[t+1]^KRs[t+1], round_constant(RC128, t), b1, b2, order)
            val = (L ^ round_constant(RC128, 4)) & M64
            return tuple((val >> y) & 1 for y in ys)

        def bwd_v(KRs, KBs):
            L, R = L8, R8
            for t in range(7, 4, -1):
                L, R = dec_round(L, R, KG[t]^KBs[t]^KRs[t], KG[t+1]^KBs[t+1]^KRs[t+1], round_constant(RC128, t), b1, b2, order)
            # Remove K5 = KG[5]^KBs[5]^KRs[5] that dec_round(t=5) XORed into R5
            val = (R ^ KG[5] ^ KBs[5] ^ KRs[5]) & M64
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
        Bw = tuple((((Rw ^ KG[5] ^ KRa[5]) & M64) >> y) & 1 for y in ys)
        if F0 == Bw: null_ok += 1

    return {
        "order": order, "ys": list(ys), "d_R": dr_use, "d_B": db_use, "m": len(ys),
        "trials": trials, "is_fail": is_fail, "fwd_fail": fwd_fail, "bwd_fail": bwd_fail,
        "true_ok": true_ok, "null_ok": null_ok, "L0_distinct": len(L0_set),
    }


def check_fwd_4r_reach(order):
    """Check if ANY single-bit K_2^{(R)} (with K_3^{(R)}=0) can leave >=1 affine bit in L_6 (4 rounds forward: 2,3,4,5)."""
    b1, b2 = 3, 19
    MA, MB, M_fwd, M_bwd, nib_L, nib_T, mw_L_nibs, mw_T_nibs = get_mw_info(b1, b2, order)
    max_L6_aff = 0
    max_R6_aff = 0
    for bR in range(64):
        st23 = np.zeros(128, dtype=np.uint8)
        st23[bR] = 1
        vR = (MKS_INV_POW[2] @ st23) % 2
        nl_L = 0; lin_L = 0
        nl_R = 0; lin_R = 0
        for t in (2, 3, 4, 5):
            Kt = sum((1 << i) for i in range(64) if (P128[t] @ vR)[i] % 2)
            Kt1 = sum((1 << i) for i in range(64) if (P128[t + 1] @ vR)[i] % 2)
            T_nl = nl_L
            T_lin = (lin_L ^ Kt1) & ~T_nl
            s1_nl = 0
            for j in range(16):
                if any(((nl_L | lin_L) >> bit) & 1 for bit in nib_L[j]):
                    s1_nl |= (0xF << (4 * j))
            s2_nl = 0
            for j in range(16):
                if any(((T_nl | T_lin) >> bit) & 1 for bit in nib_T[j]):
                    s2_nl |= (0xF << (4 * j))
            mw_nl = 0
            for y in range(64):
                if any((s1_nl >> (4 * j)) & 0xF for j in mw_L_nibs[y]) or any((s2_nl >> (4 * j)) & 0xF for j in mw_T_nibs[y]):
                    mw_nl |= (1 << y)
            nL_nl = nl_R | mw_nl
            nL_lin = (lin_R ^ Kt) & ~nL_nl
            nl_L, lin_L, nl_R, lin_R = nL_nl, nL_lin, T_nl, T_lin
        max_L6_aff = max(max_L6_aff, 64 - nl_L.bit_count())
        max_R6_aff = max(max_R6_aff, 64 - nl_R.bit_count())
    return {"order": order, "max_L6_aff_4r_fwd": max_L6_aff, "max_R6_aff_4r_fwd": max_R6_aff}


def main():
    t0 = time.time()
    out = {}
    print("=== Fixed Live Verification of 8R 1R-IS@(0) Pure SK-CP ===")
    cases = [
        ("code", (9,10), 12,7), ("fig",(17,18),6,11),
        ("code", (14, 15), 11, 6),
        ("code", (14,), 11, 6),
        ("fig", (0,), 16, 25),
        ("fig", (0,), 16, 16),
        ("fig", (18, 19), 10, 15),
    ]
    out["8r_1ris0_cp_verified"] = []
    for order, ys, dr, db in cases:
        v = verify_8r_1ris0_cp_fixed(order, ys, dr, db, trials=2000)
        if 'status' in v:
            print(v)
            out["8r_1ris0_cp_verified"].append(v)
            continue
        tp = exact_mitm_complexity(128, 8, 4, 4, dr, db, len(ys), dr, False)
        tf = exact_mitm_complexity(128, 8, 4, 4, dr, db, len(ys), dr, True)
        v["T_part"] = round(tp[0], 4); v["D_part"] = round(tp[1], 4); v["k_part"] = tp[3]; v["M_part"] = tp[2]
        v["T_full"] = round(tf[0], 4); v["D_full"] = round(tf[1], 4); v["k_full"] = tf[3]; v["M_full"] = tf[2]
        out["8r_1ris0_cp_verified"].append(v)
        print(f"  [{order:4s}] ys={str(ys):8s} d_R={dr:2d} d_B={db:2d} | "
              f"T_part=2^{tp[0]:.2f} (D=2^{tp[1]:.2f} CP, k={tp[3]}) | "
              f"T_full=2^{tf[0]:.2f} (D=2^{tf[1]:.2f} CP, k={tf[3]}) | "
              f"FAIL(IS/F/B)={v['is_fail']}/{v['fwd_fail']}/{v['bwd_fail']} TRUE={v['true_ok']}/2000 NULL={v['null_ok']}/2000")

    print("\n=== 4R Forward Reach Loophole Check (2->6) ===")
    out["fwd_4r_reach"] = {o: check_fwd_4r_reach(o) for o in ("code", "fig")}
    for o, r in out["fwd_4r_reach"].items():
        print(f"  [{o}] max_L6_aff={r['max_L6_aff_4r_fwd']}/64, max_R6_aff={r['max_R6_aff_4r_fwd']}/64")

    p = str(_REPO_ROOT / "results" / "exp1a_code_pure_cp_verified.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {p} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
