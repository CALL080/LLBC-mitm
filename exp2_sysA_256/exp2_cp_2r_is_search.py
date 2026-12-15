#!/usr/bin/env python3
"""
Agent 2 (System A Explorer): Exact GF(2) subspace search for 2-Round Partial Initial Structure
CP-MITM (L_0 = const, R_0 varies only in a q-bit subset S) on LLBC-128-256 (b1=5, b2=19)
with H-independent disjoint-half key schedule!

Key insight:
  Fix L_0 = const, and fix all bits of R_0 outside a q-bit active set S (giving 2^q CPs).
  - Round 0: L_1 = R_0 ^ c_L1 (constant offset), R_1 = c_R1 (constant).
    So L_1[i] is CONSTANT for all i not in S, and varies linearly with R_0[i] for i in S!
  - Round 1:
    T_1 = L_1 ^ hi_1 ^ RC_1.
    For any nibble of L_1 <<< 5 whose 4 input bits are ALL outside S:
      S1(L_1 <<< 5) on that nibble is CONSTANT across all 2^q CPs!
      Its output is absorbed into the constant offset c_L2 = R_1 ^ lo_1 ^ MW_1_const!
      It requires ZERO key bits of c_L1!
    Similarly, for any nibble of T_1 <<< 19 whose 4 input bits are ALL outside S:
      S2(T_1 <<< 19) on that nibble is CONSTANT across all 2^q CPs!
      It requires ZERO key bits of c_L1 ^ hi_1!
    Even better: for a partially-active nibble (some input bits in S, some outside S),
    ALL 4 input bits of that nibble still enter S-box nonlinearly (for non-constant output bits
    that depend on at least one varying bit), Wait: let's be 100% EXACT using S1/S2 ANF!
    If an output bit of S-box depends on a set of input variables V:
      - If NONE of V is in S (varying), that output bit is CONSTANT across all 2^q CPs!
        So its N = {}, L = 0 (absorbed into constant)!
      - If AT LEAST ONE variable in V is in S (varying), then any fixed input bit in V
        that multiplies a varying bit in the ANF acts as a key bit in N (to be conservative
        and 100% exact: all nl_vars of that output bit enter N, and lo_vars enter L if varying
        or constant if fixed -> wait: if a lo_var is fixed, it just adds a constant to the output
        bit, so it is absorbed into constant, NOT even needed in L!).
        Let's verify this exact rule algebraically!
"""
import sys
import math
import json
from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from llbc_core import S1, S2
from exp2_subspace_search import (
    B1, B2, S1_DEPS, S2_DEPS,
    sub_empty, sub_add, sub_union, sub_dim,
    build_mixword_bit_deps, build_disjoint_ks_256,
    apply_sbox_exact, propagate_backward_256, eval_h_indep_complexity
)

def get_sbox_anf(sbox):
    anfs = []
    for out_bit in range(4):
        tt = [(sbox[x] >> out_bit) & 1 for x in range(16)]
        anf = tt[:]
        for i in range(4):
            for mask in range(16):
                if mask & (1 << i):
                    anf[mask] ^= anf[mask ^ (1 << i)]
        anfs.append(anf)
    return anfs

S1_ANF = get_sbox_anf(S1)
S2_ANF = get_sbox_anf(S2)

def apply_sbox_partial_varying(state_N, state_L, state_V, rot, sbox_anf):
    """
    Exact ANF propagation when each input bit i has:
      - state_V[i]: bool (True if bit i varies with R_0 across the CP structure, False if constant)
      - state_N[i]: GF(2) subspace of nonlinear key bits (empty if constant)
      - state_L[i]: linear key mask (if varying, L[i] is key bit XORed with varying bit; if constant, L[i] is constant key bit)
    Wait: for Round 1, every bit i of L_1 (or T_1) is:
      - if state_V[i] is True:  x_i = R_0[i] ^ k_i  (linear in R_0[i] and k_i)
      - if state_V[i] is False: x_i = k_i           (constant across all 2^q CPs!)
    For any ANF output bit f(x_0, x_1, x_2, x_3) = sum_m a_m prod_{v in m} x_v:
      Expand in the varying variables (those v with state_V[in_idxs[v]] == True):
      - Any monomial m containing ZERO varying variables is a CONSTANT across all 2^q CPs!
        It does NOT affect the varying part of f (it only adds a constant, absorbed into L / const)!
      - Any monomial m containing >= 1 varying variable AND some fixed variables:
        The fixed variables in m multiply the varying variables, so their key bits k_v enter N!
      - Any monomial m containing >= 2 varying variables:
        Expanding prod_{v in m} (R_0[v] ^ k_v) produces cross-terms k_v * R_0[v'], so ALL
        variables in m have their key bits k_v enter N!
      - Any monomial m containing EXACTLY 1 varying variable v and 0 fixed variables (i.e. m = {v}):
        Gives R_0[v] ^ k_v, where k_v is just a constant offset (absorbed into const)!
    CONCLUSION:
      Let V_in = {v in 0..3 : state_V[in_idxs[v]] is True}.
      1. Does f vary at all? Yes iff there is some monomial m with a_m = 1 and (m & V_in) != empty.
         Wait: if f does NOT vary, out_V = False, out_N = {}, out_L = 0 (absorbed into constant!).
      2. If f DOES vary (out_V = True):
         Which input variables u in {0..3} have their key bits enter N(f)?
         A variable u enters N(f) iff there is a monomial m with a_m = 1 such that:
           u in m, AND (m \ {u}) intersects V_in!
         (Because then in the expansion of prod_{w in m} x_w, x_u multiplies at least one varying bit!)
         And if u only appears in linear monomial m = {u}, its key bit is just a constant offset
         absorbed into the round's linear constant!
    Let's double check this! Is this 100% mathematically airtight?
    YES! Because f(R_0 ^ k) = const(k) + sum_{nonempty S subset V_in} c_S(k) * prod_{v in S} R_0[v].
    The coefficient c_S(k) for nonempty S depends ONLY on those k_u such that u appears in some
    monomial m containing S with m != {u} (i.e. |m| >= 2 and (m \ {u}) intersects V_in)!
    And const(k) is constant across all 2^q CPs, so it is absorbed into L_2's constant offset k_1'!
    Wait: what if in Round 2, L_2[y] is CONSTANT (out_V = False for all terms feeding L_2[y])?
    Then L_2[y] is STILL constant across all 2^q CPs, and enters Round 2 as a constant!
    To be 100% safe and track constants accurately in Round 2+, we represent the constant offset
    of each bit y of L_2 as LO[1][y] (which is already a fresh 64-bit equivalent key k_1'[y]!).
    """
    out_N = [None] * 64
    out_L = [0] * 64
    out_V = [False] * 64
    for nib in range(16):
        in_idxs = [(4 * nib + k - rot) % 64 for k in range(4)]
        v_mask = 0
        for v in range(4):
            if state_V[in_idxs[v]]:
                v_mask |= (1 << v)
        for out_bit in range(4):
            anf = sbox_anf[out_bit]
            # Check if output varies
            varies = any(anf[m] and (m & v_mask) for m in range(16))
            if not varies:
                out_N[4 * nib + out_bit] = sub_empty()
                out_L[4 * nib + out_bit] = 0
                out_V[4 * nib + out_bit] = False
                continue
            out_V[4 * nib + out_bit] = True
            bn = sub_empty()
            # Which input bits u enter N?
            for u in range(4):
                enters_n = any(anf[m] and (m & (1 << u)) and ((m & ~(1 << u)) & v_mask) for m in range(16))
                if enters_n:
                    idx = in_idxs[u]
                    for vec in state_N[idx].values():
                        sub_add(bn, vec)
                    if state_L[idx]:
                        sub_add(bn, state_L[idx])
            out_N[4 * nib + out_bit] = bn
            out_L[4 * nib + out_bit] = 0
    return out_N, out_L, out_V

def propagate_forward_partial_R0(LO, HI, order, max_r, active_R0_bits):
    """
    Exact forward propagation for L_0 = const, R_0 varying ONLY on active_R0_bits.
    Round 0:
      L_1[i] = R_0[i] ^ c_L1[i] (varies iff i in active_R0_bits; c_L1 represented by LO[0])
      R_1[i] = c_R1[i]          (constant; absorbed into k_1' = c_R1 ^ lo_1 ^ MW_1_const)
    Round 1:
      T_1[i] = L_1[i] ^ hi_1[i] ^ RC_1[i] (varies iff i in active_R0_bits; key = LO[0][i] ^ HI[1][i])
      ML_1, MR_1 computed via exact partial-varying ANF!
      L_2[y] = (c_R1[y] ^ lo_1[y] ^ const_part) ^ varying_MW_1[y]
      We represent the unknown constant offset of L_2[y] by LO[1][y] (64 bits, completely independent
      of LO[0] and HI[1] because lo_1 is an independent 64-bit subkey!).
      And R_2[y] = T_1[y] = R_0[y] ^ (LO[0][y] ^ HI[1][y] ^ RC_1[y]) -> varies iff y in active_R0_bits;
      its constant offset is absorbed into lo_2' in Round 2 (wait: in Round 2, R_2 is XORed with lo_2,
      so R_2 ^ lo_2 = R_0 ^ (const ^ lo_2) where R_0 is KNOWN and const^lo_2 is just LO[2]!).
      WAIT: let's track R_2's linear key accurately: L(R_2[y]) = LO[0][y] ^ HI[1][y], N(R_2[y]) = {}.
    Round 2..max_r-1:
      Standard exact (N, L) propagation! (Even if some bits of L_2 were constant, standard
      propagation is an exact upper bound — or we can keep tracking V if needed, let's check
      if all 64 bits of L_2 vary or not!)
    """
    ml_bits, mr_bits = build_mixword_bit_deps(B1, B2)
    act_set = set(active_R0_bits)
    # State at r=1
    LN1 = [sub_empty() for _ in range(64)]
    LL1 = [LO[0][i] for i in range(64)]
    LV1 = [i in act_set for i in range(64)]
    RN1 = [sub_empty() for _ in range(64)]
    RL1 = [0] * 64  # constant, absorbed into LO[1]
    RV1 = [False] * 64

    # Round 1
    TN1 = [sub_empty() for _ in range(64)]
    TL1 = [LO[0][i] ^ HI[1][i] for i in range(64)]
    TV1 = LV1[:]

    if order == "fig":
        MLN1, MLL1, MLV1 = apply_sbox_partial_varying(TN1, TL1, TV1, B2, S2_ANF)
        MRN1, MRL1, MRV1 = apply_sbox_partial_varying(LN1, LL1, LV1, B1, S1_ANF)
    else:
        MLN1, MLL1, MLV1 = apply_sbox_partial_varying(LN1, LL1, LV1, B1, S1_ANF)
        MRN1, MRL1, MRV1 = apply_sbox_partial_varying(TN1, TL1, TV1, B2, S2_ANF)

    LN2, LL2, LV2 = [], [], []
    for y in range(64):
        ny = sub_empty()
        vy = False
        for idx in ml_bits[y]:
            ny = sub_union(ny, MLN1[idx])
            vy = vy or MLV1[idx]
        for idx in mr_bits[y]:
            ny = sub_union(ny, MRN1[idx])
            vy = vy or MRV1[idx]
        LN2.append(ny)
        LL2.append(LO[1][y])  # fresh equivalent key k_1'[y] = c_R1[y] ^ lo_1[y] ^ const_MW1[y]
        LV2.append(vy)

    parLN2 = sub_empty()
    parLL2 = 0
    for i in range(64):
        parLL2 ^= LO[1][i]
        parLN2 = sub_union(parLN2, MLN1[i])

    RN2 = [sub_empty() for _ in range(64)]
    RL2 = [LO[0][i] ^ HI[1][i] for i in range(64)]
    parRN2 = sub_empty()
    parRL2 = 0
    for i in range(64):
        parRL2 ^= RL2[i]

    history = {
        2: (LN2, LL2, RN2, RL2, parLN2, parLL2, parRN2, parRL2)
    }

    LN, LL, RN, RL = LN2, LL2, RN2, RL2
    parLN, parLL, parRN, parRL = parLN2, parLL2, parRN2, parRL2

    for t in range(2, max_r):
        TN = [s.copy() for s in LN]
        TL = [LL[i] ^ HI[t][i] for i in range(64)]
        parTN = parLN.copy()
        parTL = parLL
        for i in range(64):
            parTL ^= HI[t][i]

        if order == "fig":
            MLN, MLL = apply_sbox_exact(TN, TL, B2, S2_DEPS)
            MRN, MRL = apply_sbox_exact(LN, LL, B1, S1_DEPS)
        else:
            MLN, MLL = apply_sbox_exact(LN, LL, B1, S1_DEPS)
            MRN, MRL = apply_sbox_exact(TN, TL, B2, S2_DEPS)

        new_LN, new_LL = [], []
        for y in range(64):
            ny = RN[y].copy()
            ly = RL[y] ^ LO[t][y]
            for idx in ml_bits[y]:
                ny = sub_union(ny, MLN[idx])
                ly ^= MLL[idx]
            for idx in mr_bits[y]:
                ny = sub_union(ny, MRN[idx])
                ly ^= MRL[idx]
            new_LN.append(ny)
            new_LL.append(ly)

        new_parLN = parRN.copy()
        new_parLL = parRL
        for i in range(64):
            new_parLL ^= LO[t][i] ^ MLL[i]
            new_parLN = sub_union(new_parLN, MLN[i])

        LN, LL = new_LN, new_LL
        RN, RL = TN, TL
        parLN, parLL = new_parLN, new_parLL
        parRN, parRL = parTN, parTL
        history[t + 1] = (LN, LL, RN, RL, parLN, parLL, parRN, parRL)
    return history, sum(LV2)

def find_best_q_subset(q):
    """
    Find a q-bit subset of R_0 (0..63) that minimizes the total number of active nibbles
    in (R_0 <<< 5) and (R_0 <<< 19).
    """
    best = None
    # Try contiguous bit ranges of length q starting at every bit 0..63
    for start in range(64):
        bits = [(start + k) % 64 for k in range(q)]
        n5 = len({((b + B1) % 64) // 4 for b in bits})
        n19 = len({((b + B2) % 64) // 4 for b in bits})
        score = n5 + n19
        if best is None or score < best[0]:
            best = (score, n5, n19, bits)
    # Also try unions of 3 or 4 nibbles of (R_0 <<< 5) intersected with nibbles of (R_0 <<< 19)
    # Note: bit b is in nibble nib5 = ((b+5)%64)//4 and nib19 = ((b+19)%64)//4.
    # Each (nib5, nib19) pair has 2 bits! (since 19-5 = 14 = 3*4 + 2).
    # So picking k consecutive pairs (2k bits) gives minimal nibbles:
    # e.g. for q=10 bits: 5 consecutive (nib5, nib19) pairs = 3 nib5 + 3 nib19 = 6 nibbles!
    return best

if __name__ == "__main__":
    LO, HI = build_disjoint_ks_256(12)
    ml_bits, mr_bits = build_mixword_bit_deps(B1, B2)

    for q in (9, 10, 11, 12):
        score, n5, n19, bits = find_best_q_subset(q)
        print(f"\n======================================================================")
        print(f"2R PARTIAL IS CP-MITM: q={q} active bits of R_0 (D_max=2^{q}={1<<q} CPs)")
        print(f"  Active bits: {bits} -> n5={n5} nibbles ({4*n5}b), n19={n19} nibbles ({4*n19}b), sum={4*(n5+n19)}b")
        print(f"======================================================================")
        for order in ("fig", "code"):
            fwd, lv2_cnt = propagate_forward_partial_R0(LO, HI, order, 6, bits)
            print(f"\n--- Order: {order} (active bits in L_2: {lv2_cnt}/64) ---")
            for r in range(2, 7):
                LN, LL, RN, RL, parLN, parLL, parRN, parRL = fwd[r]
                ld = [sub_dim(s) for s in LN]
                rd = [sub_dim(s) for s in RN]
                print(f"  fwd r={r}: N(L)=[{min(ld):3d}..{max(ld):3d}], N(R)=[{min(rd):3d}..{max(rd):3d}], "
                      f"N(1^T L)={sub_dim(parLN):3d}, N(1^T R)={sub_dim(parRN):3d}")

            for R in (8, 9):
                bwd = propagate_backward_256(LO, HI, R, order, 6, fix_RR=False)
                cands = []
                for m in range(2, R):
                    if m not in fwd or m not in bwd:
                        continue
                    fLN, fLL, fRN, fRL, fparLN, fparLL, fparRN, fparRL = fwd[m]
                    bLN, bLL, bRN, bRL, bparLN, bparLL, bparRN, bparRL = bwd[m]
                    for y in range(64):
                        df, db = sub_dim(fLN[y]), sub_dim(bLN[y])
                        c = eval_h_indep_complexity(df, db, 1)
                        if c and c[1] <= (1 << q):
                            cands.append((c[0], f"Direct L_{m}[{y}]", m, y, df, db, c[1], c[2]))
                        df, db = sub_dim(fRN[y]), sub_dim(bRN[y])
                        c = eval_h_indep_complexity(df, db, 1)
                        if c and c[1] <= (1 << q):
                            cands.append((c[0], f"Direct R_{m}[{y}]", m, y, df, db, c[1], c[2]))
                    for pname, fsub, bsub in [(f"Parity 1^T L_{m}", fparLN, bparLN),
                                              (f"Parity 1^T R_{m}", fparRN, bparRN)]:
                        df, db = sub_dim(fsub), sub_dim(bsub)
                        c = eval_h_indep_complexity(df, db, 1)
                        if c and c[1] <= (1 << q):
                            cands.append((c[0], pname, m, -1, df, db, c[1], c[2]))

                # Also check FeistelSep & ParitySep at round m
                for m in range(2, R):
                    if m not in fwd or (m + 1) not in bwd:
                        continue
                    fLN, fLL, fRN, fRL, fparLN, fparLL, fparRN, fparRL = fwd[m]
                    bLN, bLL, bRN, bRL, bparLN, bparLL, bparRN, bparRL = bwd[m + 1]
                    fS1N, _ = apply_sbox_exact(fLN, fLL, B1, S1_DEPS)
                    bS2N, _ = apply_sbox_exact(bRN, bRL, B2, S2_DEPS)
                    if order == "fig":
                        for y in range(64):
                            f_sub = fRN[y].copy()
                            for idx in mr_bits[y]: f_sub = sub_union(f_sub, fS1N[idx])
                            b_sub = bLN[y].copy()
                            for idx in ml_bits[y]: b_sub = sub_union(b_sub, bS2N[idx])
                            df, db = sub_dim(f_sub), sub_dim(b_sub)
                            c = eval_h_indep_complexity(df, db, 1)
                            if c and c[1] <= (1 << q):
                                cands.append((c[0], f"FeistelSep(fig) r={m} bit {y}", m, y, df, db, c[1], c[2]))
                        f_sub = fparRN.copy()
                        b_sub = bparLN.copy()
                        for i in range(64): b_sub = sub_union(b_sub, bS2N[i])
                        df, db = sub_dim(f_sub), sub_dim(b_sub)
                        c = eval_h_indep_complexity(df, db, 1)
                        if c and c[1] <= (1 << q):
                            cands.append((c[0], f"ParitySep(fig) r={m}", m, -1, df, db, c[1], c[2]))
                    else:
                        for y in range(64):
                            f_sub = fRN[y].copy()
                            for idx in ml_bits[y]: f_sub = sub_union(f_sub, fS1N[idx])
                            b_sub = bLN[y].copy()
                            for idx in mr_bits[y]: b_sub = sub_union(b_sub, bS2N[idx])
                            df, db = sub_dim(f_sub), sub_dim(b_sub)
                            c = eval_h_indep_complexity(df, db, 1)
                            if c and c[1] <= (1 << q):
                                cands.append((c[0], f"FeistelSep(code) r={m} bit {y}", m, y, df, db, c[1], c[2]))
                        f_sub = fparRN.copy()
                        for i in range(64): f_sub = sub_union(f_sub, fS1N[i])
                        b_sub = bparLN.copy()
                        df, db = sub_dim(f_sub), sub_dim(b_sub)
                        c = eval_h_indep_complexity(df, db, 1)
                        if c and c[1] <= (1 << q):
                            cands.append((c[0], f"ParitySep(code) r={m}", m, -1, df, db, c[1], c[2]))

                if cands:
                    cands.sort(key=lambda x: (x[0], x[6]))
                    best = cands[0]
                    print(f"  [R={R:2d}] BREAKTHROUGH: {best[1]:28s} | |Kf|={best[4]:3d}, |Kb|={best[5]:3d} | D={best[6]:3d} CP, T=2^{best[0]:6.2f}, M=2^{best[7]:3d}")
                else:
                    print(f"  [R={R:2d}] BLOCKED (no attack < 2^256 within D <= 2^{q})")
