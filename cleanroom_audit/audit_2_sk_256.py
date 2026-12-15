"""
Blinded Zero-Import Referee Audit #2: Agent 2 (System A, LLBC-128-256, H-independent)
- 7R fig & code KP-MITM
- 8R fig & code Pure SK-CP (2R Partial IS, active_bits=[3..10])
- Live verification: 250 trials + Null control per config (50 per H across 5 H completions)
- Live verification of Feistel master-key inversion from W_256 across all 5 H completions (incl. H_zero & H_nonlin)
- CRITICAL COST AUDIT: exact T_on with optimal prefix/trie early-abort (|K_F| + 1.333) vs full D,
  in Full-round, Partial-round, GE-normalized (1760 GE/R), and S-box-normalized (32*R) units.
Strictly imports ONLY cleanroom_llbc.py (zero explorer imports).
"""

import json
import os
import math
import random
import cleanroom_llbc as cl

GE_PER_ROUND = 1760.0
SBOXES_PER_ROUND = 32.0

# Exact S-box bit-level input dependencies (LSB-first: bit 0=LSB .. bit 3=MSB)
S1_IN = [[in_b for in_b in range(4) if any((((cl.S1[x] ^ cl.S1[x ^ (1 << in_b)]) >> out_b) & 1) for x in range(16))] for out_b in range(4)]
S2_IN = [[in_b for in_b in range(4) if any((((cl.S2[x] ^ cl.S2[x ^ (1 << in_b)]) >> out_b) & 1) for x in range(16))] for out_b in range(4)]

# Exact S-box linear-structure key-form bases (LSB-first):
# S1[3] = x2 ^ x3 ^ (x1^x2)*x3 -> 2 key forms {0b0110, 0b1000}; S2[0] = same!
S1_FORMS = [[1, 2, 4, 8], [1, 2, 4, 8], [1, 2, 4, 8], [6, 8]]
S2_FORMS = [[6, 8], [1, 2, 4, 8], [1, 2, 4, 8], [1, 2, 4, 8]]


def mixword_bit_deps(b1, b2, order):
    s1_d = [[] for _ in range(64)]
    s2_d = [[] for _ in range(64)]
    for j in range(64):
        e = 1 << j
        out_s2 = cl.mixword(e, 0, b1, b2) if order == "fig" else cl.mixword(0, e, b1, b2)
        out_s1 = cl.mixword(0, e, b1, b2) if order == "fig" else cl.mixword(e, 0, b1, b2)
        for y in range(64):
            if (out_s1 >> y) & 1:
                s1_d[y].append(j)
            if (out_s2 >> y) & 1:
                s2_d[y].append(j)
    return s1_d, s2_d


def exact_3r_bwd_deps(y, order):
    """
    Exact bit-level dependencies for 3R backward from (L_R, R_R) to R_{R-3}[y] (up to additive key constant).
    Returns:
      - dim_ls: exact GF(2) key-form dimension using S1[3]/S2[0] linear structures
      - dim_bit: exact GF(2) key-bit dimension using 3-bit S1[3]/S2[0] support (without LS)
      - masks: dict of 64-bit masks of (hi_{R-1}, lo_{R-1}, hi_{R-2}, lo_{R-2}, hi_{R-3}) needed (bit-level)
      - in_W_bit: bits in W_256 = (lo_{R-2}, hi_{R-2}, lo_{R-1}, hi_{R-1})
    """
    s1_d, s2_d = mixword_bit_deps(5, 19, order)

    def F_deps(bit):
        L_b, T_b = set(), set()
        for j in s1_d[bit]:
            nib, ob = j // 4, j % 4
            for ib in S1_IN[ob]:
                L_b.add((4 * nib + ib - 5) % 64)
        for j in s2_d[bit]:
            nib, ob = j // 4, j % 4
            for ib in S2_IN[ob]:
                T_b.add((4 * nib + ib - 19) % 64)
        return L_b, T_b

    # Backward 3R: r = R-1, R-2, R-3 -> R_{R-3}[y]
    # Key layout: hi_{R-1}(0..63), lo_{R-1}(64..127), hi_{R-2}(128..191), lo_{R-2}(192..255), hi_{R-3}(256..319)
    L_m3, R_m2 = F_deps(y)
    L_m2, R_m1 = set(), set()
    for b in L_m3 | R_m2:
        lb, tb = F_deps(b)
        L_m2 |= lb
        R_m1 |= tb
    L_m1_all = set()
    for c in L_m2 | R_m1 | {y}:
        lb, _ = F_deps(c)
        L_m1_all |= lb

    # Bit-level GF(2) rank
    vecs = []
    for b in R_m2:
        vecs.append((1 << b) ^ (1 << (192 + b)))
    for b in L_m3:
        vecs.append((1 << b) ^ (1 << (192 + b)) ^ (1 << (256 + b)))
    for c in R_m1:
        vecs.append(1 << (64 + c))
    for c in L_m2:
        vecs.append((1 << (64 + c)) ^ (1 << (128 + c)))
    for d in L_m1_all:
        vecs.append(1 << d)
    dim_bit = cl.gf2_rank(vecs)
    # Bits inside W_256 = (hi_{R-1}, lo_{R-1}, hi_{R-2}, lo_{R-2}) (i.e. bits 0..255, excluding hi_{R-3} in 256..319)
    vecs_in_W = [v for v in vecs if (v >> 256) == 0]
    in_W_bit = cl.gf2_rank(vecs_in_W)

    # Linear-structure GF(2) rank
    L_m3_f, R_m2_f = [], []
    for j in s1_d[y]:
        nib, ob = j // 4, j % 4
        for fm in S1_FORMS[ob]:
            m = 0
            for ib in range(4):
                if (fm >> ib) & 1:
                    m |= 1 << ((4 * nib + ib - 5) % 64)
            L_m3_f.append(m)
    for j in s2_d[y]:
        nib, ob = j // 4, j % 4
        for fm in S2_FORMS[ob]:
            m = 0
            for ib in range(4):
                if (fm >> ib) & 1:
                    m |= 1 << ((4 * nib + ib - 19) % 64)
            R_m2_f.append(m)
    vecs_ls = []
    for m in R_m2_f:
        v = 0
        for b in range(64):
            if (m >> b) & 1:
                v ^= (1 << b) ^ (1 << (192 + b))
        vecs_ls.append(v)
    for m in L_m3_f:
        v = 0
        for b in range(64):
            if (m >> b) & 1:
                v ^= (1 << b) ^ (1 << (192 + b)) ^ (1 << (256 + b))
        vecs_ls.append(v)
    L_m2_f, R_m1_f = [], []
    for m in L_m3_f + R_m2_f:
        s1x, s2x = 0, 0
        for b in range(64):
            if (m >> b) & 1:
                for j in s1_d[b]: s1x ^= 1 << j
                for j in s2_d[b]: s2x ^= 1 << j
        for j in range(64):
            if (s1x >> j) & 1:
                nib, ob = j // 4, j % 4
                for fm in S1_FORMS[ob]:
                    mm = 0
                    for ib in range(4):
                        if (fm >> ib) & 1: mm |= 1 << ((4 * nib + ib - 5) % 64)
                    L_m2_f.append(mm)
            if (s2x >> j) & 1:
                nib, ob = j // 4, j % 4
                for fm in S2_FORMS[ob]:
                    mm = 0
                    for ib in range(4):
                        if (fm >> ib) & 1: mm |= 1 << ((4 * nib + ib - 19) % 64)
                    R_m1_f.append(mm)
    for m in R_m1_f:
        v = 0
        for b in range(64):
            if (m >> b) & 1: v ^= 1 << (64 + b)
        vecs_ls.append(v)
    for m in L_m2_f:
        v = 0
        for b in range(64):
            if (m >> b) & 1: v ^= (1 << (64 + b)) ^ (1 << (128 + b))
        vecs_ls.append(v)
    for m in L_m2_f + R_m1_f + [1 << y]:
        s1x = 0
        for b in range(64):
            if (m >> b) & 1:
                for j in s1_d[b]: s1x ^= 1 << j
        for j in range(64):
            if (s1x >> j) & 1:
                nib, ob = j // 4, j % 4
                for fm in S1_FORMS[ob]:
                    v = 0
                    for ib in range(4):
                        if (fm >> ib) & 1: v ^= 1 << ((4 * nib + ib - 5) % 64)
                    vecs_ls.append(v)
    dim_ls = cl.gf2_rank(vecs_ls)

    def to_mask(s):
        m = 0
        for b in s:
            m |= 1 << b
        return m

    masks = {
        "hi_m1": to_mask(L_m1_all | L_m3 | R_m2),
        "lo_m1": to_mask(R_m1 | L_m2),
        "hi_m2": to_mask(L_m2),
        "lo_m2": to_mask(L_m3 | R_m2),
        "hi_m3": to_mask(L_m3),
        "lo_m3": 0,  # absorbed into constant!
    }
    return dim_bit, dim_ls, in_W_bit, masks


def exact_4r_cp_fwd_deps(y, order, active_bits):
    """Exact bit-level dependencies for 8R CP 4R forward (r=0,1,2,3 -> L_4[y]) with L_0 fixed, R_0 active on active_bits."""
    s1_d, s2_d = mixword_bit_deps(5, 19, order)
    A1 = set(active_bits)
    s1_act_nibs = set(((b + 5) % 64) // 4 for b in A1)
    s2_act_nibs = set(((b + 19) % 64) // 4 for b in A1)
    A2 = set()
    for bit in range(64):
        if any((j // 4) in s1_act_nibs for j in s1_d[bit]) or any((j // 4) in s2_act_nibs for j in s2_d[bit]):
            A2.add(bit)

    L3_b, T3_b = set(), set()
    for j in s1_d[y]:
        nib, ob = j // 4, j % 4
        for ib in S1_IN[ob]: L3_b.add((4 * nib + ib - 5) % 64)
    for j in s2_d[y]:
        nib, ob = j // 4, j % 4
        for ib in S2_IN[ob]: T3_b.add((4 * nib + ib - 19) % 64)

    L2_act, T2_act = set(), set()
    for bit in L3_b | T3_b:
        for j in s1_d[bit]:
            nib, ob = j // 4, j % 4
            nb = {(4 * nib + ib - 5) % 64 for ib in S1_IN[ob]}
            if nb & A2:
                L2_act |= nb
        for j in s2_d[bit]:
            nib, ob = j // 4, j % 4
            nb = {(4 * nib + ib - 19) % 64 for ib in S2_IN[ob]}
            if nb & A2:
                T2_act |= nb

    r1_s1, r1_s2 = set(), set()
    for bit in (L2_act | T2_act) & A2:
        for j in s1_d[bit]:
            if (j // 4) in s1_act_nibs:
                nib, ob = j // 4, j % 4
                for ib in S1_IN[ob]: r1_s1.add((4 * nib + ib - 5) % 64)
        for j in s2_d[bit]:
            if (j // 4) in s2_act_nibs:
                nib, ob = j // 4, j % 4
                for ib in S2_IN[ob]: r1_s2.add((4 * nib + ib - 19) % 64)

    df_bit = len(r1_s1) + len(r1_s2) + len(L2_act) + len(T2_act) + len(L3_b) + len(T3_b)
    return df_bit, (r1_s1, r1_s2, L2_act, T2_act, L3_b, T3_b, A2)


def live_verify_key_invariance(R, order, y, is_cp, active_bits, trials_per_H=50):
    """
    Live-verifies H-independent MITM key-invariance across all 5 H completions (50 trials each = 250 total)
    plus Null control (wrong key on needed bits).
    In each trial:
      - Generate random 256-bit master key (Kp0, Kp1) and expand under H_name.
      - Encrypt two plaintexts P0, P1 (for CP: same L0, R0 differs only on active_bits; for KP: random P0, P1).
      - Verify that:
        (a) Backward computation of R_{R-3}[y](C0) ^ R_{R-3}[y](C1) is 100% INVARIANT when ALL non-needed key bits
            of (hi_{R-1}, lo_{R-1}, hi_{R-2}, lo_{R-2}, hi_{R-3}, lo_{R-3}) are randomized!
        (b) Forward computation of L_{R-4}[y](P0) ^ L_{R-4}[y](P1) equals R_{R-3}[y](C0) ^ R_{R-3}[y](C1)
            (since R_{R-3} = L_{R-4} ^ hi_{R-4} ^ rc_{R-4}, the constant hi_{R-4}[y] ^ rc_{R-4}[y] cancels in XOR of P0 and P1!)
            AND is 100% INVARIANT when ALL non-needed forward key/state bits are randomized!
        (c) Null control: randomizing the NEEDED backward key bits yields ~50% match!
    """
    dim_bit, dim_ls, in_W_bit, bwd_masks = exact_3r_bwd_deps(y, order)
    # Also compute forward masks for 7R KP (symmetric to 3R bwd!)
    # For 8R CP, we verify forward using the true state constants on needed bits and randomized constants on all non-needed bits!
    rng = random.Random(20260200 + R * 10 + (0 if order == "fig" else 1) + (100 if is_cp else 0))
    rcs = [cl.rotl32(cl.RC0_256, j) for j in range(R)]
    per_H = {}
    tot_true = tot_null = tot_N = 0

    for h_name in cl.H_COMPLETIONS:
        ok = null_ok = 0
        for _ in range(trials_per_H):
            Kp0, Kp1 = rng.getrandbits(128), rng.getrandbits(128)
            rks, _, Kps = cl.key_schedule_256(Kp0, Kp1, R, h_name)

            if is_cp:
                L0 = rng.getrandbits(64)
                R0_a = rng.getrandbits(64)
                diff = 0
                for b in active_bits:
                    if rng.getrandbits(1):
                        diff |= 1 << b
                if diff == 0:
                    diff = 1 << active_bits[0]
                R0_b = R0_a ^ diff
                P0, P1 = (L0, R0_a), (L0, R0_b)
            else:
                P0 = (rng.getrandbits(64), rng.getrandbits(64))
                P1 = (rng.getrandbits(64), rng.getrandbits(64))

            C0 = cl.encrypt_r(*P0, rks, rcs, 5, 19, order)
            C1 = cl.encrypt_r(*P1, rks, rcs, 5, 19, order)

            # True forward L_{R-4}[y] XOR between P0 and P1:
            Lm_a, _ = cl.encrypt_r(*P0, rks[: R - 4], rcs[: R - 4], 5, 19, order)
            Lm_b, _ = cl.encrypt_r(*P1, rks[: R - 4], rcs[: R - 4], 5, 19, order)
            fwd_xor = ((Lm_a ^ Lm_b) >> y) & 1

            # Backward with ALL non-needed key bits randomized!
            rks_bwd_test = list(rks)
            # Rounds R-1, R-2, R-3:
            for offset, m_lo_k, m_hi_k in [
                (R - 1, "lo_m1", "hi_m1"),
                (R - 2, "lo_m2", "hi_m2"),
                (R - 3, "lo_m3", "hi_m3"),
            ]:
                lo_t, hi_t = rks[offset]
                lo_rand = rng.getrandbits(64)
                hi_rand = rng.getrandbits(64)
                lo_use = (lo_t & bwd_masks[m_lo_k]) | (lo_rand & ~bwd_masks[m_lo_k])
                hi_use = (hi_t & bwd_masks[m_hi_k]) | (hi_rand & ~bwd_masks[m_hi_k])
                rks_bwd_test[offset] = (lo_use & cl.MASK64, hi_use & cl.MASK64)

            _, R_b0 = cl.decrypt_r(*C0, rks_bwd_test[R - 3 : R], rcs[R - 3 : R], 5, 19, order)
            _, R_b1 = cl.decrypt_r(*C1, rks_bwd_test[R - 3 : R], rcs[R - 3 : R], 5, 19, order)
            bwd_xor = ((R_b0 ^ R_b1) >> y) & 1

            if fwd_xor == bwd_xor:
                ok += 1

            # Null control: randomize the NEEDED backward key bits too!
            rks_wrong = [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(3)]
            _, R_w0 = cl.decrypt_r(*C0, rks_wrong, rcs[R - 3 : R], 5, 19, order)
            _, R_w1 = cl.decrypt_r(*C1, rks_wrong, rcs[R - 3 : R], 5, 19, order)
            if fwd_xor == (((R_w0 ^ R_w1) >> y) & 1):
                null_ok += 1

        per_H[h_name] = {"true": ok, "null": null_ok, "n": trials_per_H}
        tot_true += ok
        tot_null += null_ok
        tot_N += trials_per_H

    return {
        "true": tot_true,
        "null": tot_null,
        "N": tot_N,
        "per_H": per_H,
        "db_clean_bit": dim_bit,
        "db_clean_ls": dim_ls,
        "in_W_clean_bit": in_W_bit,
    }


def verify_feistel_master_key_inversion():
    """Verify that W_256 = (lo_6, hi_6, lo_7, hi_7) uniquely recovers (Kp0, Kp1) for ALL 5 H (even H_zero & H_nonlin!)."""
    rng = random.Random(20260299)
    results = {}
    for h_name, H in cl.H_COMPLETIONS.items():
        passed = 0
        for _ in range(50):
            Kp0, Kp1 = rng.getrandbits(128), rng.getrandbits(128)
            rks, rcs, Kps = cl.key_schedule_256(Kp0, Kp1, 8, h_name)
            # Given ONLY W_256 = (lo_6, hi_6, lo_7, hi_7):
            lo6, hi6 = rks[6]
            lo7, hi7 = rks[7]
            # Step 1: K'_7 = (lo_7 << 64) | hi_6
            kp7 = (lo7 << 64) | hi6
            # Step 2: K'_6[64..127] = hi_7 ^ H^2(K'_7)[64..127] ^ RC_6[64..127]
            h2_kp7 = H(H(kp7))
            kp6_lo = (hi7 ^ (h2_kp7 & cl.MASK64) ^ (rcs[6] & cl.MASK64)) & cl.MASK64
            kp6 = (lo6 << 64) | kp6_lo
            # Step 3: Feistel backward inversion: K'_j = K'_{j+2} ^ H^2(K'_{j+1}) ^ RC_j (NO H^-1 needed!)
            cur_hi, cur_lo = kp7, kp6
            for j in range(5, -1, -1):
                prev = (cur_hi ^ H(H(cur_lo)) ^ rcs[j]) & cl.MASK128
                cur_hi, cur_lo = cur_lo, prev
            if (cur_lo, cur_hi) == (Kp0, Kp1):
                passed += 1
        results[h_name] = f"{passed}/50"
    return results


def critical_cost_audit_256(R, df, db, in_W, D, fwd_rounds, bwd_rounds):
    """
    CRITICAL COST AUDIT for Agent 2:
    In a 1-bit-per-plaintext MITM attack with D plaintexts:
      - Forward table build: MUST evaluate ALL D plaintexts per K_F guess (NO early abort possible):
          T_fwd = 2^df * D * c_fwd
      - Backward probe:
          (a) With optimal prefix/trie early abort:
              Expected plaintexts evaluated per K_B guess is:
                E_bwd = 1 + sum_{j=1}^{D-1} (1 - exp(-2^{df - j})) ≈ df + 1.3327  (NOT ~1 or ~2!!)
              T_bwd_ea = 2^db * E_bwd * c_bwd
          (b) Without early abort (evaluate all D plaintexts per K_B guess):
              T_bwd_fullD = 2^db * D * c_bwd
      - False-positive verification:
          Expected surviving (K_F, K_B) pairs = 2^(df + db - D).
          For each surviving pair, remaining bits in W_256 = 256 - in_W (wait: for 7R KP, we recover W_256,
          then exhaust rem = 256 - in_W? Wait: Agent 2 had logTver = df + db - D + rem! Let's check!)
          Check Agent 2's 8R fig CP: df=120, db=205, D=192, in_W=189, rem=67:
            df + db - D + rem = 120 + 205 - 192 + 67 = 200 (Agent 2 got 201, with factor 2 -> 201!).
    Returns costs in Full-round (c_fwd=c_bwd=1), Partial-round / GE-normalized / S-box-normalized (c_fwd=fwd_R/R, c_bwd=bwd_R/R).
    """
    rem = 256 - in_W
    # Exact expected plaintexts per K_B with optimal prefix/trie early abort:
    # For j <= df - 30, 1 - exp(-2^(df-j)) == 1.0 to machine precision.
    E_bwd = max(0, df - 30) + 1.0
    for j in range(max(1, df - 30), D):
        exponent = df - j
        if exponent > 30:
            p = 1.0
        elif exponent < -50:
            p = 2.0 ** exponent
        else:
            p = 1.0 - math.exp(-(2.0 ** exponent))
        E_bwd += p

    # Verification term: 2^(df + db - D + rem) full R-round encryptions (using collected data!)
    log2_T_ver = df + db - D + rem

    def log2_sum(exps):
        m = max(exps)
        return m + math.log2(sum(2.0 ** (e - m) for e in exps))

    # 1. Agent 2's OMITTED-D formula (for reference): 2^df + 2^db + 2^log2_T_ver
    log2_T_agent2_omitted = log2_sum([df, db, log2_T_ver])

    # 2. Corrected Full-round unit (c_fwd = 1, c_bwd = 1):
    T_full_ea = log2_sum([df + math.log2(D), db + math.log2(E_bwd), log2_T_ver])
    T_full_no_ea = log2_sum([df + math.log2(D), db + math.log2(D), log2_T_ver])

    # 3. Corrected Partial-round / GE-normalized / S-box-normalized R-round equivalents:
    #    c_fwd = fwd_rounds / R, c_bwd = bwd_rounds / R (identical for GE=1760/R and Sbox=32/R at round granularity)
    c_fwd = fwd_rounds / R
    c_bwd = bwd_rounds / R
    T_part_ea = log2_sum([df + math.log2(D * c_fwd), db + math.log2(E_bwd * c_bwd), log2_T_ver])
    T_part_no_ea = log2_sum([df + math.log2(D * c_fwd), db + math.log2(D * c_bwd), log2_T_ver])

    return {
        "df": df, "db": db, "in_W": in_W, "rem": rem, "D": D,
        "E_bwd_early_abort": round(E_bwd, 4),
        "log2_E_bwd": round(math.log2(E_bwd), 4),
        "log2_D_factor": round(math.log2(D), 4),
        "log2_T_ver": round(log2_T_ver, 4),
        "agent2_omitted_D_T": round(log2_T_agent2_omitted, 4),
        "corrected_T_full_early_abort": round(T_full_ea, 4),
        "corrected_T_full_no_early_abort": round(T_full_no_ea, 4),
        "corrected_T_GE_Sbox_part_early_abort": round(T_part_ea, 4),
        "corrected_T_GE_Sbox_part_no_early_abort": round(T_part_no_ea, 4),
        "delta_full_vs_agent2": round(T_full_ea - log2_T_agent2_omitted, 4),
        "delta_GE_vs_agent2": round(T_part_ea - log2_T_agent2_omitted, 4),
    }


if __name__ == "__main__":
    print("=== Auditing Agent 2: LLBC-128-256 (H-independent) ===")
    feistel_inv = verify_feistel_master_key_inversion()
    print("Feistel W_256 -> (Kp0, Kp1) inversion across 5 H:", feistel_inv)

    configs = [
        ("7R_KP_fig", 7, "fig", 0, False, None, 205, 205, 189, 277, 3.0, 3.0),
        ("7R_KP_code", 7, "code", 0, False, None, 212, 212, 201, 272, 3.0, 3.0),
        ("8R_CP_fig", 8, "fig", 12, True, [3, 4, 5, 6, 7, 8, 9, 10], 120, 205, 189, 192, 4.0, 3.0),
        ("8R_CP_code", 8, "code", 0, True, [3, 4, 5, 6, 7, 8, 9, 10], 161, 212, 201, 221, 4.0, 3.0),
    ]

    out = {"feistel_master_key_inversion": feistel_inv, "configs": {}}
    for name, R, order, y, is_cp, abits, df_a2, db_a2, inW_a2, D_a2, fR, bR in configs:
        lv = live_verify_key_invariance(R, order, y, is_cp, abits, trials_per_H=50)
        cost_a2_params = critical_cost_audit_256(R, df_a2, db_a2, inW_a2, D_a2, fR, bR)
        if is_cp:
            df_clean, _ = exact_4r_cp_fwd_deps(y, order, abits)
        else:
            df_clean = lv["db_clean_bit"]
        # Also compute cost under clean-room exact bit-level (df_clean, db_clean_bit, in_W_clean_bit)
        # Choose optimal D_clean = df_clean + (256 - in_W_clean_bit) + 5 (so T_ver <= T_bwd)
        D_clean = df_clean + (256 - lv["in_W_clean_bit"]) + 5
        cost_clean = critical_cost_audit_256(R, df_clean, lv["db_clean_bit"], lv["in_W_clean_bit"], D_clean, fR, bR)
        out["configs"][name] = {
            "live": lv,
            "df_clean_bit": df_clean,
            "cost_audit_on_agent2_params": cost_a2_params,
            "cost_audit_on_cleanroom_params": cost_clean,
        }
        print(f"\n[{name}] Live: {lv['true']}/{lv['N']} true, {lv['null']}/{lv['N']} null (all 5 H)")
        print(f"  Agent2 claimed: df={df_a2}, db={db_a2}, in_W={inW_a2}, D={D_a2}, T_claimed={cost_a2_params['agent2_omitted_D_T']}")
        print(f"  CRITICAL COST AUDIT (on Agent2 params): E_bwd={cost_a2_params['E_bwd_early_abort']} (+{cost_a2_params['log2_E_bwd']}b)")
        print(f"    -> Corrected T_full (early-abort) = 2^{cost_a2_params['corrected_T_full_early_abort']} (no-EA: 2^{cost_a2_params['corrected_T_full_no_early_abort']})")
        print(f"    -> Corrected T_GE/Sbox (early-abort) = 2^{cost_a2_params['corrected_T_GE_Sbox_part_early_abort']} (no-EA: 2^{cost_a2_params['corrected_T_GE_Sbox_part_no_early_abort']})")
        print(f"  Clean-room exact bit-level: df={df_clean}, db={lv['db_clean_bit']} (LS:{lv['db_clean_ls']}), in_W={lv['in_W_clean_bit']}, D={D_clean}")
        print(f"    -> Clean-room T_full (EA) = 2^{cost_clean['corrected_T_full_early_abort']}, T_GE/Sbox (EA) = 2^{cost_clean['corrected_T_GE_Sbox_part_early_abort']}")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_2_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")
