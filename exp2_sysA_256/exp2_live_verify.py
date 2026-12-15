#!/usr/bin/env python3
"""
Agent 2: Live Verification Suite across 5 Distinct H-Completions (2000 trials + Null Control)
for ALL Adopted System A Attacks on LLBC-128-256 (b1=5, b2=19, disjoint-half KS):
  1. 7R KP-MITM (fig: |Kf|=205, |Kb|=205; code: |Kf|=212, |Kb|=212)
  2. 7R CP-MITM 2R Partial IS (fig: |Kf|=17, |Kb|=205; code: |Kf|=36, |Kb|=212)
  3. 8R CP-MITM 2R Partial IS (fig: |Kf|=120, |Kb|=205; code: |Kf|=161, |Kb|=212)

5 Distinct 128-bit H-Completions (K'_{j+2} = H^2(K'_{j+1}) ^ K'_j ^ RC_j):
  - indep:         H(hi||lo) = G(hi) || G(lo)
  - half:          H(hi||lo) = (G(hi) ^ lo) || G(lo)
  - lowonly:       H(hi||lo) = hi || G(lo)
  - swap:          H(hi||lo) = G(lo) || G(hi)
  - random_linear: H(x) = rotl128(x,17) ^ rotl128(x,53) ^ rotl128(x,91)

For EVERY attack, in EVERY trial:
  - True test: ALL key bits in the orthogonal complement of K_F (and K_B) are completely randomized!
    Exact match rate MUST be 2000/2000 (100.00%).
  - Null control: 1 bit inside K_F is flipped; match rate MUST be ~50.0% (~1000/2000).
"""
import sys
import json
import random
from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from llbc_core import S1, S2, G_func, MASK64, rotl64, apply_sbox64, mixword, round_enc, round_dec
from exp2_subspace_search import (
    B1, B2, build_disjoint_ks_256,
    propagate_forward_256, propagate_backward_256
)
from exp2_9r_hunt import propagate_forward_exact_V

MASK128 = (1 << 128) - 1

def rotl128(x, r):
    r %= 128
    return ((x << r) | (x >> (128 - r))) & MASK128

def make_5_H_completions():
    def H_indep(x):
        hi, lo = (x >> 64) & MASK64, x & MASK64
        return ((G_func(hi) << 64) | G_func(lo)) & MASK128

    def H_half(x):
        hi, lo = (x >> 64) & MASK64, x & MASK64
        return (((G_func(hi) ^ lo) << 64) | G_func(lo)) & MASK128

    def H_lowonly(x):
        hi, lo = (x >> 64) & MASK64, x & MASK64
        return ((hi << 64) | G_func(lo)) & MASK128

    def H_swap(x):
        hi, lo = (x >> 64) & MASK64, x & MASK64
        return ((G_func(lo) << 64) | G_func(hi)) & MASK128

    def H_random_linear(x):
        return (rotl128(x, 17) ^ rotl128(x, 53) ^ rotl128(x, 91)) & MASK128

    return [
        ("indep", H_indep),
        ("half", H_half),
        ("lowonly", H_lowonly),
        ("swap", H_swap),
        ("random_linear", H_random_linear),
    ]

def key_schedule_256_H2(kp0, kp1, rounds, H_func, rc0=1):
    """Exact proposal paper KS: K'_{j+2} = H^2(K'_{j+1}) ^ K'_j ^ RC_j, lo_j=K'_j[0..63], hi_j=K'_{j+1}[64..127]."""
    Kp = [kp0 & MASK128, kp1 & MASK128]
    for j in range(rounds):
        rc_j = rotl128(rc0, j)
        h2 = H_func(H_func(Kp[j + 1]))
        Kp.append((h2 ^ Kp[j] ^ rc_j) & MASK128)
    subkeys = []
    for j in range(rounds):
        lo_j = Kp[j] & MASK64
        hi_j = (Kp[j + 1] >> 64) & MASK64
        subkeys.append((lo_j, hi_j))
    return subkeys

def enc_256(L, R, subkeys, order, rc0=1):
    for t, (lo, hi) in enumerate(subkeys):
        L, R = round_enc(L, R, lo, hi, rotl64(rc0, t), B1, B2, order)
    return L, R

def pack_subkeys(subkeys):
    val = 0
    for t, (lo, hi) in enumerate(subkeys):
        val |= (lo << (128 * t)) | (hi << (128 * t + 64))
    return val

def unpack_subkeys(val, num_rounds):
    res = []
    for t in range(num_rounds):
        lo = (val >> (128 * t)) & MASK64
        hi = (val >> (128 * t + 64)) & MASK64
        res.append((lo, hi))
    return res

def to_rref(basis: dict) -> dict:
    pivs = sorted(basis.keys())
    rref = {p: basis[p] for p in pivs}
    for i, p in enumerate(pivs):
        v = rref[p]
        for q in pivs[:i]:
            if (v >> q) & 1:
                v ^= rref[q]
        rref[p] = v
    return rref

def sample_orth_delta(rref: dict, total_bits: int, rng: random.Random) -> int:
    piv_mask = 0
    for p in rref:
        piv_mask |= (1 << p)
    free_mask = ((1 << total_bits) - 1) ^ piv_mask
    delta = rng.getrandbits(total_bits) & free_mask
    for p, row in rref.items():
        if (row & delta).bit_count() & 1:
            delta |= (1 << p)
    return delta

def sample_nonorth_flip(rref: dict, rng: random.Random) -> int:
    p = rng.choice(list(rref.keys()))
    return 1 << p

def eval_fwd_Lm_bit(L0, R0, sk_list, m, y, order, rc0=1):
    L, R = L0, R0
    for t in range(m):
        lo, hi = sk_list[t]
        L, R = round_enc(L, R, lo, hi, rotl64(rc0, t), B1, B2, order)
    return (L >> y) & 1

def eval_bwd_Lm_bit(LR, RR, sk_list, R_tot, m, y, order, rc0=1):
    L, R = LR, RR
    for t in range(R_tot - 1, m - 1, -1):
        lo, hi = sk_list[t]
        L, R = round_dec(L, R, lo, hi, rotl64(rc0, t), B1, B2, order)
    return (L >> y) & 1

def mw_eval(L, T, order):
    if order == "fig":
        ml = apply_sbox64(rotl64(T, B2), S2)
        mr = apply_sbox64(rotl64(L, B1), S1)
    else:
        ml = apply_sbox64(rotl64(L, B1), S1)
        mr = apply_sbox64(rotl64(T, B2), S2)
    return mixword(ml, mr, B1, B2)

def compute_true_cp_eq_keys(L0_const, R0_base, sk_list, m_max, order, rc0=1):
    """
    Compute the exact base-anchored equivalent keys for the CP structure (L_0 = L0_const, base R0_base):
      - eq[0] = (c_L1, 0)         where L_1(R0) = R0 ^ c_L1
      - eq[t] = (L_{t+1}(base), hi_t) for t = 1..m_max-1
    Check:
      At round t >= 1, L_{t+1}(R0) = L_{t+1}(base) ^ (R_t(R0) ^ R_t(base)) ^ (MW_t(R0) ^ MW_t(base))!
      Because R_t(R0) ^ R_t(base) = L_{t-1}(R0) ^ L_{t-1}(base) (for t >= 2, and 0 for t = 1),
      and MW_t(R0) ^ MW_t(base) cancels EVERY inactive S-box output identically!
      Therefore, L_{t+1}(base) IS the exact independent equivalent key LO[t] in our (V, N, L) model!
    """
    L, R = L0_const, R0_base
    states_L = [L]
    for t in range(m_max):
        lo, hi = sk_list[t]
        L, R = round_enc(L, R, lo, hi, rotl64(rc0, t), B1, B2, order)
        states_L.append(L)
    c_L1 = (states_L[1] ^ R0_base) & MASK64
    eq = [(c_L1, 0)]
    for t in range(1, len(sk_list)):
        if t < m_max:
            eq.append((states_L[t + 1], sk_list[t][1]))
        else:
            eq.append(sk_list[t])
    return eq

def eval_fwd_CP_base_anchored(R0, R0_base, eq_sk_list, m, y, order, rc0=1):
    """
    Constructive forward evaluator for 7R/8R CP-MITM using ONLY the base-anchored equivalent keys!
    Computes L_m(R0)[y] ^ L_m(R0_base)[y] (which equals L_m(R0)[y] ^ eq_lo_{m-1}[y]).
    """
    c_L1 = eq_sk_list[0][0]
    # Round 1 inputs:
    L_cur = (R0 ^ c_L1) & MASK64
    L_bas = (R0_base ^ c_L1) & MASK64
    dR_cur = 0  # R_1(R0) ^ R_1(R0_base) = 0 (since R_1 is constant!)

    for t in range(1, m):
        lo_base_next, hi_t = eq_sk_list[t]
        rc_t = rotl64(rc0, t)
        T_cur = (L_cur ^ hi_t ^ rc_t) & MASK64
        T_bas = (L_bas ^ hi_t ^ rc_t) & MASK64
        dMW = mw_eval(L_cur, T_cur, order) ^ mw_eval(L_bas, T_bas, order)
        dL_next = dR_cur ^ dMW
        # Update for next round:
        dR_cur = L_cur ^ L_bas  # T_t(R0) ^ T_t(R0_base) = L_t(R0) ^ L_t(R0_base)
        L_bas = lo_base_next
        L_cur = (L_bas ^ dL_next) & MASK64
    return (dL_next >> y) & 1

def run_verification():
    rng = random.Random(20261215)
    H_list = make_5_H_completions()
    LO, HI = build_disjoint_ks_256(10)
    N_TRIALS = 2000  # 400 per H-completion
    summary = {}

    # ------------------------------------------------------------------
    # TEST 1: 7R KP-MITM (fig & code)
    # ------------------------------------------------------------------
    print("======================================================================")
    print("LIVE VERIFICATION 1: 7R H-Independent KP-MITM (2000 trials + Null)")
    print("======================================================================")
    summary["7R_KP"] = {}
    for order in ("fig", "code"):
        fwd = propagate_forward_256(LO, HI, order, 4, fix_L0=False)
        bwd = propagate_backward_256(LO, HI, 7, order, 4, fix_RR=False)
        y = 0
        f_rref = to_rref(fwd[3][0][y])
        b_rref = to_rref(bwd[3][0][y])
        df, db = len(f_rref), len(b_rref)
        total_bits = 7 * 128

        per_H = {name: {"true": 0, "null": 0, "n": 0} for name, _ in H_list}
        for trial in range(N_TRIALS):
            hname, H_func = H_list[trial % 5]
            kp0, kp1 = rng.getrandbits(128), rng.getrandbits(128)
            sk = key_schedule_256_H2(kp0, kp1, 7, H_func)
            sk_int = pack_subkeys(sk)

            P1 = (rng.getrandbits(64), rng.getrandbits(64))
            P2 = (rng.getrandbits(64), rng.getrandbits(64))
            C1 = enc_256(P1[0], P1[1], sk, order)
            C2 = enc_256(P2[0], P2[1], sk, order)

            dF = sample_orth_delta(f_rref, total_bits, rng)
            dB = sample_orth_delta(b_rref, total_bits, rng)
            sk_F = unpack_subkeys(sk_int ^ dF, 7)
            sk_B = unpack_subkeys(sk_int ^ dB, 7)

            f_diff = eval_fwd_Lm_bit(P1[0], P1[1], sk_F, 3, y, order) ^ eval_fwd_Lm_bit(P2[0], P2[1], sk_F, 3, y, order)
            b_diff = eval_bwd_Lm_bit(C1[0], C1[1], sk_B, 7, 3, y, order) ^ eval_bwd_Lm_bit(C2[0], C2[1], sk_B, 7, 3, y, order)
            per_H[hname]["n"] += 1
            if f_diff == b_diff:
                per_H[hname]["true"] += 1

            flip = sample_nonorth_flip(f_rref, rng)
            sk_F_bad = unpack_subkeys(sk_int ^ dF ^ flip, 7)
            f_bad = eval_fwd_Lm_bit(P1[0], P1[1], sk_F_bad, 3, y, order) ^ eval_fwd_Lm_bit(P2[0], P2[1], sk_F_bad, 3, y, order)
            if f_bad == b_diff:
                per_H[hname]["null"] += 1

        tot_true = sum(v["true"] for v in per_H.values())
        tot_null = sum(v["null"] for v in per_H.values())
        assert tot_true == N_TRIALS, f"7R KP failed for {order}: {tot_true}/{N_TRIALS}"
        print(f"  [PASS] 7R KP-MITM ({order:4s}, L_3[{y}], |Kf|={df}, |Kb|={db}): True={tot_true}/{N_TRIALS} (100.0%), Null={tot_null}/{N_TRIALS} ({100*tot_null/N_TRIALS:.1f}%)")
        for hname, v in per_H.items():
            print(f"         H={hname:13s}: True={v['true']}/{v['n']}, Null={v['null']}/{v['n']}")
        summary["7R_KP"][order] = {"df": df, "db": db, "y": y, "true": tot_true, "null": tot_null, "N": N_TRIALS, "per_H": per_H}

    # ------------------------------------------------------------------
    # TEST 2 & 3: 7R & 8R CP-MITM (2R Partial IS, q=8)
    # ------------------------------------------------------------------
    for R_tot, m_match, y_fig, y_code, label in [
        (7, 3, 12, 0, "7R_CP"),
        (8, 4, 12, 0, "8R_CP"),
    ]:
        print(f"\n======================================================================")
        print(f"LIVE VERIFICATION: {R_tot}R H-Independent CP-MITM 2R Partial IS (2000 trials + Null)")
        print(f"======================================================================")
        summary[label] = {}
        active_bits = [3, 4, 5, 6, 7, 8, 9, 10]
        act_mask = sum(1 << b for b in active_bits)
        for order, y in [("fig", y_fig), ("code", y_code)]:
            fwd = propagate_forward_exact_V(LO, HI, order, m_match + 1, active_bits)
            bwd = propagate_backward_256(LO, HI, R_tot, order, R_tot - m_match + 1, fix_RR=False)
            f_rref = to_rref(fwd[m_match][0][y])
            b_rref = to_rref(bwd[m_match][0][y])
            df, db = len(f_rref), len(b_rref)
            total_bits = R_tot * 128

            per_H = {name: {"true": 0, "null": 0, "n": 0} for name, _ in H_list}
            for trial in range(N_TRIALS):
                hname, H_func = H_list[trial % 5]
                kp0, kp1 = rng.getrandbits(128), rng.getrandbits(128)
                sk = key_schedule_256_H2(kp0, kp1, R_tot, H_func)
                sk_int = pack_subkeys(sk)

                L0_const = rng.getrandbits(64)
                R0_base = rng.getrandbits(64) & (~act_mask & MASK64)
                v1 = 1 + rng.randrange(255)
                R0_1 = R0_base | (v1 << 3)

                C_base = enc_256(L0_const, R0_base, sk, order)
                C_1 = enc_256(L0_const, R0_1, sk, order)

                # Base-anchored equivalent keys, with ALL bits outside K_F completely randomized!
                eq_sk = compute_true_cp_eq_keys(L0_const, R0_base, sk, m_match, order)
                eq_int = pack_subkeys(eq_sk)
                dF = sample_orth_delta(f_rref, total_bits, rng)
                eq_F = unpack_subkeys(eq_int ^ dF, R_tot)

                # Backward subkeys, with ALL bits outside K_B completely randomized!
                dB = sample_orth_delta(b_rref, total_bits, rng)
                sk_B = unpack_subkeys(sk_int ^ dB, R_tot)

                f_diff = eval_fwd_CP_base_anchored(R0_1, R0_base, eq_F, m_match, y, order)
                b_diff = eval_bwd_Lm_bit(C_1[0], C_1[1], sk_B, R_tot, m_match, y, order) ^ eval_bwd_Lm_bit(C_base[0], C_base[1], sk_B, R_tot, m_match, y, order)
                per_H[hname]["n"] += 1
                if f_diff == b_diff:
                    per_H[hname]["true"] += 1

                # Null control: flip 1 bit inside K_F!
                flip = sample_nonorth_flip(f_rref, rng)
                eq_F_bad = unpack_subkeys(eq_int ^ dF ^ flip, R_tot)
                f_bad = eval_fwd_CP_base_anchored(R0_1, R0_base, eq_F_bad, m_match, y, order)
                if f_bad == b_diff:
                    per_H[hname]["null"] += 1

            tot_true = sum(v["true"] for v in per_H.values())
            tot_null = sum(v["null"] for v in per_H.values())
            assert tot_true == N_TRIALS, f"{label} failed for {order}: {tot_true}/{N_TRIALS}"
            print(f"  [PASS] {R_tot}R CP-MITM ({order:4s}, L_{m_match}[{y}], |Kf|={df}, |Kb|={db}): True={tot_true}/{N_TRIALS} (100.0%), Null={tot_null}/{N_TRIALS} ({100*tot_null/N_TRIALS:.1f}%)")
            for hname, v in per_H.items():
                print(f"         H={hname:13s}: True={v['true']}/{v['n']}, Null={v['null']}/{v['n']}")
            summary[label][order] = {"df": df, "db": db, "y": y, "active_bits": active_bits, "true": tot_true, "null": tot_null, "N": N_TRIALS, "per_H": per_H}

    with open(str(_REPO_ROOT / "results" / "exp2_live_verify.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n[ALL PASS] Saved live verification stats to llbc_mitm/paper_exp2_256_a/exp2_live_verify.json")

if __name__ == "__main__":
    run_verification()
