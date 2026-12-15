#!/usr/bin/env python3
"""
Agent 2 (System A Explorer: LLBC-128-256 H-Independent MITM Push).
Exact GF(2) subspace (N_i, L_i) propagation and exhaustive search for:
  1. KP-MITM (Known Plaintext, no fixed half) on LLBC-128-256 (b1=5, b2=19)
     with exact disjoint-half H-independent key schedule:
       lo_j = K'_j[0..63], hi_j = K'_{j+1}[64..127] (all lo_j, hi_j independent 64-bit words).
  2. CP-MITM (1R Initial Structure at Round 0: L_0 = const, varying R_0).
  3. CC-MITM (1R Initial Structure at Round R-1: R_R = const, varying L_R).
  4. Exact algebraic key-bit counts for 7R, 8R, 9R across:
     - Direct bit matching (L_m[y], R_m[y])
     - Direct parity matching (1^T L_m, 1^T R_m)
     - Full-round Feistel separated matching at round m
     - Rank-63 parity separated matching (1^T B = 0) at round m
     - Multi-bit subset optimization for Low-Data 7R/8R MITM.
Both fig (M_L=S2, M_R=S1) and code (M_L=S1, M_R=S2) orders are analyzed.
"""
import sys
import json
import math
from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from llbc_core import S1, S2

B1, B2 = 5, 19

def get_sbox_bit_deps(sbox):
    deps = []
    for out_bit in range(4):
        tt = [(sbox[x] >> out_bit) & 1 for x in range(16)]
        anf = tt[:]
        for i in range(4):
            for mask in range(16):
                if mask & (1 << i):
                    anf[mask] ^= anf[mask ^ (1 << i)]
        nl = [v for v in range(4) if any(anf[m] and (m & (1 << v)) and bin(m).count("1") >= 2 for m in range(16))]
        lo = [v for v in range(4) if anf[1 << v] and v not in nl]
        deps.append((nl, lo))
    return deps

S1_DEPS = get_sbox_bit_deps(S1)
S2_DEPS = get_sbox_bit_deps(S2)

# Fast GF(2) subspace operations using dict {pivot_bit: basis_vec_int}
def sub_empty():
    return {}

def sub_add(basis: dict, vec: int) -> bool:
    v = vec
    while v:
        p = v.bit_length() - 1
        b = basis.get(p)
        if b is not None:
            v ^= b
        else:
            basis[p] = v
            return True
    return False

def sub_union(b1: dict, b2: dict) -> dict:
    if len(b1) >= len(b2):
        res = b1.copy()
        for v in b2.values():
            sub_add(res, v)
    else:
        res = b2.copy()
        for v in b1.values():
            sub_add(res, v)
    return res

def sub_dim(b: dict) -> int:
    return len(b)

def build_mixword_bit_deps(b1, b2):
    a_shifts = [(2*b1+b2)%64, (b1+2*b2)%64, (2*b1+2*b2)%64]
    b_shifts = [0, (b1+b2)%64, (2*b1 + b2)%64, (2*b1+2*b2)%64]
    ml_bits = [[(y - s) % 64 for s in a_shifts] for y in range(64)]
    mr_bits = [[(y - s) % 64 for s in b_shifts] for y in range(64)]
    return ml_bits, mr_bits

def build_disjoint_ks_256(max_rounds=12):
    """
    Exact H-independent disjoint-half key schedule for LLBC-128-256:
    Round t uses lo_t (64 bits) and hi_t (64 bits), all pairwise disjoint and independent.
    Bit indexing:
      lo_t[i] -> bit 128*t + i
      hi_t[i] -> bit 128*t + 64 + i
    """
    LO = [[1 << (128 * t + i) for i in range(64)] for t in range(max_rounds)]
    HI = [[1 << (128 * t + 64 + i) for i in range(64)] for t in range(max_rounds)]
    return LO, HI

def apply_sbox_exact(state_N, state_L, rot, sbox_deps):
    out_N = [None] * 64
    out_L = [0] * 64
    for nib in range(16):
        in_idxs = [(4 * nib + k - rot) % 64 for k in range(4)]
        for out_bit in range(4):
            nl_vars, lo_vars = sbox_deps[out_bit]
            bn = {}
            bl = 0
            for v in nl_vars:
                idx = in_idxs[v]
                for vec in state_N[idx].values():
                    sub_add(bn, vec)
                if state_L[idx]:
                    sub_add(bn, state_L[idx])
            for v in lo_vars:
                idx = in_idxs[v]
                for vec in state_N[idx].values():
                    sub_add(bn, vec)
                bl ^= state_L[idx]
            out_N[4 * nib + out_bit] = bn
            out_L[4 * nib + out_bit] = bl
    return out_N, out_L

def propagate_forward_256(LO, HI, order, max_r, fix_L0=False):
    """
    Propagate (N, L) forward for LLBC-128-256 (b1=5, b2=19).
    If fix_L0=True (CP-MITM 1R Initial Structure):
      L_0 is fixed constant across all plaintexts in the structure; R_0 varies.
      Then T_0 = L_0 ^ hi_0 ^ RC_0 is constant (absorbed into an unknown constant c_R1),
      MW_0 = MW(L_0, T_0) is constant, so:
        L_1 = R_0 ^ c_L1  (where c_L1 = lo_0 ^ MW_0 is a single 64-bit equivalent key!)
        R_1 = c_R1        (where c_R1 = T_0 is a single 64-bit constant!)
      We represent c_L1 using LO[0] (64 bits) and c_R1 using HI[0] (64 bits),
      with N(L_1) = {}, L(L_1) = LO[0], N(R_1) = {}, L(R_1) = HI[0].
      Wait: R_1 is CONSTANT across all plaintexts, so in R_1 ^ lo_1 it is just a constant
      (absorbed into lo_1' = R_1 ^ lo_1)!
      Even better: any constant added to a state word before an S-box is STILL an equivalent
      key bit (it affects the S-box input linearly, just like a key bit)!
      Representing c_L1 = LO[0] and c_R1 = HI[0] is EXACT because c_L1 and c_R1 are
      independent of R_0 and independent of lo_1, hi_1, ... (and we track L(R_1) = HI[0]
      so that R_1 ^ lo_1 automatically becomes a SINGLE 64-bit linear combination HI[0] ^ LO[1]
      in the GF(2) subspace!).
    """
    ml_bits, mr_bits = build_mixword_bit_deps(B1, B2)
    LN = [sub_empty() for _ in range(64)]
    LL = [0] * 64
    RN = [sub_empty() for _ in range(64)]
    RL = [0] * 64
    parLN, parLL = sub_empty(), 0
    parRN, parRL = sub_empty(), 0
    history = {0: (LN, LL, RN, RL, parLN, parLL, parRN, parRL)}

    start_r = 0
    if fix_L0:
        # After Round 0 with L_0 fixed:
        # L_1 = R_0 ^ c_L1 (c_L1 represented by LO[0])
        # R_1 = c_R1       (c_R1 represented by HI[0])
        LN = [sub_empty() for _ in range(64)]
        LL = [LO[0][i] for i in range(64)]
        RN = [sub_empty() for _ in range(64)]
        RL = [HI[0][i] for i in range(64)]
        parLN = sub_empty()
        parLL = 0
        for x in LL: parLL ^= x
        parRN = sub_empty()
        parRL = 0
        for x in RL: parRL ^= x
        history[1] = (LN, LL, RN, RL, parLN, parLL, parRN, parRL)
        start_r = 1

    for t in range(start_r, max_r):
        # T_t = L_t ^ hi_t ^ rc_t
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

        # Parity 1^T L_{t+1} = 1^T R_t ^ 1^T lo_t ^ 1^T ML (since 1^T B = 0, 1^T A = 1^T!)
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
    return history

def propagate_backward_256(LO, HI, total_R, order, max_bwd, fix_RR=False):
    """
    Propagate (N, L) backward from (L_R, R_R) for LLBC-128-256 (b1=5, b2=19).
    If fix_RR=True (CC-MITM 1R Initial Structure at round R-1):
      R_R is fixed constant across all ciphertexts; L_R varies.
      In Round R-1 backward:
        T_{R-1} = R_R (known constant)
        L_{R-1} = R_R ^ hi_{R-1} ^ RC_{R-1} = c_L (constant, represented by HI[R-1])
        MW_{R-1} = MW(L_{R-1}, R_R) = constant
        R_{R-1} = L_R ^ (lo_{R-1} ^ MW_{R-1}) = L_R ^ c_R (represented by LO[R-1])
    """
    ml_bits, mr_bits = build_mixword_bit_deps(B1, B2)
    LN = [sub_empty() for _ in range(64)]
    LL = [0] * 64
    RN = [sub_empty() for _ in range(64)]
    RL = [0] * 64
    parLN, parLL = sub_empty(), 0
    parRN, parRL = sub_empty(), 0
    history = {total_R: (LN, LL, RN, RL, parLN, parLL, parRN, parRL)}

    start_step = 0
    if fix_RR:
        t = total_R - 1
        LN = [sub_empty() for _ in range(64)]
        LL = [HI[t][i] for i in range(64)]
        RN = [sub_empty() for _ in range(64)]
        RL = [LO[t][i] for i in range(64)]
        parLN, parRN = sub_empty(), sub_empty()
        parLL, parRL = 0, 0
        for i in range(64):
            parLL ^= LL[i]
            parRL ^= RL[i]
        history[t] = (LN, LL, RN, RL, parLN, parLL, parRN, parRL)
        start_step = 1

    for step in range(start_step, max_bwd):
        t = total_R - 1 - step
        TN = [s.copy() for s in RN]
        TL = RL[:]
        parTN, parTL = parRN.copy(), parRL

        prev_LN = [s.copy() for s in TN]
        prev_LL = [TL[i] ^ HI[t][i] for i in range(64)]
        prev_parLN = parTN.copy()
        prev_parLL = parTL
        for i in range(64):
            prev_parLL ^= HI[t][i]

        if order == "fig":
            MLN, MLL = apply_sbox_exact(TN, TL, B2, S2_DEPS)
            MRN, MRL = apply_sbox_exact(prev_LN, prev_LL, B1, S1_DEPS)
        else:
            MLN, MLL = apply_sbox_exact(prev_LN, prev_LL, B1, S1_DEPS)
            MRN, MRL = apply_sbox_exact(TN, TL, B2, S2_DEPS)

        prev_RN, prev_RL = [], []
        for y in range(64):
            ny = LN[y].copy()
            ly = LL[y] ^ LO[t][y]
            for idx in ml_bits[y]:
                ny = sub_union(ny, MLN[idx])
                ly ^= MLL[idx]
            for idx in mr_bits[y]:
                ny = sub_union(ny, MRN[idx])
                ly ^= MRL[idx]
            prev_RN.append(ny)
            prev_RL.append(ly)

        prev_parRN = parLN.copy()
        prev_parRL = parLL
        for i in range(64):
            prev_parRL ^= LO[t][i] ^ MLL[i]
            prev_parRN = sub_union(prev_parRN, MLN[i])

        LN, LL = prev_LN, prev_LL
        RN, RL = prev_RN, prev_RL
        parLN, parLL = prev_parLN, prev_parLL
        parRN, parRL = prev_parRN, prev_parRL
        history[t] = (LN, LL, RN, RL, parLN, parLL, parRN, parRL)
    return history

def eval_h_indep_complexity(df, db, w_bits, needs_xor_cancel=True):
    """
    Evaluate complexity of an H-independent MITM attack on LLBC-128-256 (256-bit master key)
    where forward chunk guesses df bits, backward chunk guesses db bits (disjoint/independent
    in the H-independent model), and we match w_bits per plaintext (or per XOR pair if
    needs_xor_cancel=True).
    To eliminate all false pairs (K_F, K_B) down to O(1) surviving pairs:
      we need L_match = w_bits * (D - 1) >= df + db  (if needs_xor_cancel)
      or      L_match = w_bits * D >= df + db        (if not needs_xor_cancel).
    Note: Can we use fewer plaintexts D if we test surviving pairs?
    Wait: once K_F is known, how many bits of the 256-bit master key remain unknown?
    At most max(0, 256 - df) bits (if K_F lies inside a 4-half bijection window, e.g. 192+n1 bits,
    then 256 - min(df, 256) or 64 - n1 bits remain). To be conservative and 100% H-independent
    for ANY key schedule, let's report BOTH:
      - Standard O(1)-survivor D_full = ceil((df + db) / w_bits) + (1 if needs_xor_cancel else 0)
      - Time T = 2^df + 2^db (plus O(1) verification), Memory M = 2^min(df, db)
    """
    if df >= 256 or db >= 256:
        return None
    logT = math.log2((2.0 ** (df - max(df, db))) + (2.0 ** (db - max(df, db)))) + max(df, db)
    logM = min(df, db)
    d_pairs = math.ceil((df + db) / w_bits)
    D = d_pairs + (1 if needs_xor_cancel else 0)
    return (logT, D, logM)

def run_search(mode_name, fix_L0=False, fix_RR=False):
    print(f"\n======================================================================")
    print(f"MODE: {mode_name} (fix_L0={fix_L0}, fix_RR={fix_RR})")
    print(f"======================================================================")
    LO, HI = build_disjoint_ks_256(12)
    ml_bits, mr_bits = build_mixword_bit_deps(B1, B2)
    results = {}

    for order in ("fig", "code"):
        print(f"\n--- Order: {order} ---")
        fwd = propagate_forward_256(LO, HI, order, 6, fix_L0=fix_L0)
        print("  Forward dim(N) summary:")
        for r in range(0, 7):
            LN, LL, RN, RL, parLN, parLL, parRN, parRL = fwd[r]
            ld = [sub_dim(s) for s in LN]
            rd = [sub_dim(s) for s in RN]
            print(f"    r={r}: N(L)=[{min(ld):3d}..{max(ld):3d}], N(R)=[{min(rd):3d}..{max(rd):3d}], "
                  f"N(1^T L)={sub_dim(parLN):3d}, N(1^T R)={sub_dim(parRN):3d}")

        order_res = {}
        for R in (7, 8, 9, 10):
            bwd = propagate_backward_256(LO, HI, R, order, 6, fix_RR=fix_RR)
            if R == 8:
                print(f"  Backward dim(N) summary (from R={R}):")
                for r in range(R, R - 7, -1):
                    if r in bwd:
                        LN, LL, RN, RL, parLN, parLL, parRN, parRL = bwd[r]
                        ld = [sub_dim(s) for s in LN]
                        rd = [sub_dim(s) for s in RN]
                        print(f"    r={r}: N(L)=[{min(ld):3d}..{max(ld):3d}], N(R)=[{min(rd):3d}..{max(rd):3d}], "
                              f"N(1^T L)={sub_dim(parLN):3d}, N(1^T R)={sub_dim(parRN):3d}")

            cands = []
            # 1. Direct bit & parity matching at round m
            for m in range(1, R):
                if m not in fwd or m not in bwd:
                    continue
                fLN, fLL, fRN, fRL, fparLN, fparLL, fparRN, fparRL = fwd[m]
                bLN, bLL, bRN, bRL, bparLN, bparLL, bparRN, bparRL = bwd[m]
                for y in range(64):
                    df, db = sub_dim(fLN[y]), sub_dim(bLN[y])
                    c = eval_h_indep_complexity(df, db, 1)
                    if c:
                        cands.append((c[0], f"Direct L_{m}[{y}]", m, y, df, db, c[1], c[2]))
                    df, db = sub_dim(fRN[y]), sub_dim(bRN[y])
                    c = eval_h_indep_complexity(df, db, 1)
                    if c:
                        cands.append((c[0], f"Direct R_{m}[{y}]", m, y, df, db, c[1], c[2]))
                for pname, fsub, bsub in [(f"Parity 1^T L_{m}", fparLN, bparLN),
                                          (f"Parity 1^T R_{m}", fparRN, bparRN)]:
                    df, db = sub_dim(fsub), sub_dim(bsub)
                    c = eval_h_indep_complexity(df, db, 1)
                    if c:
                        cands.append((c[0], pname, m, -1, df, db, c[1], c[2]))

            # 2. Full-round Feistel separated matching & Rank-63 parity separated matching at round m
            for m in range(0, R):
                if m not in fwd or (m + 1) not in bwd:
                    continue
                fLN, fLL, fRN, fRL, fparLN, fparLL, fparRN, fparRL = fwd[m]
                bLN, bLL, bRN, bRL, bparLN, bparLL, bparRN, bparRL = bwd[m + 1]
                fS1N, fS1L = apply_sbox_exact(fLN, fLL, B1, S1_DEPS)
                bS2N, bS2L = apply_sbox_exact(bRN, bRL, B2, S2_DEPS)

                if order == "fig":
                    for y in range(64):
                        f_sub = fRN[y].copy()
                        for idx in mr_bits[y]:
                            f_sub = sub_union(f_sub, fS1N[idx])
                        b_sub = bLN[y].copy()
                        for idx in ml_bits[y]:
                            b_sub = sub_union(b_sub, bS2N[idx])
                        df, db = sub_dim(f_sub), sub_dim(b_sub)
                        c = eval_h_indep_complexity(df, db, 1)
                        if c:
                            cands.append((c[0], f"FeistelSep(fig) r={m} bit {y}", m, y, df, db, c[1], c[2]))
                    # Rank-63 parity: 1^T L_{m+1} ^ 1^T S2(R_{m+1}<<<19) == 1^T R_m ^ 1^T lo_m
                    f_sub = fparRN.copy()
                    b_sub = bparLN.copy()
                    for i in range(64):
                        b_sub = sub_union(b_sub, bS2N[i])
                    df, db = sub_dim(f_sub), sub_dim(b_sub)
                    c = eval_h_indep_complexity(df, db, 1)
                    if c:
                        cands.append((c[0], f"ParitySep(1^T B=0, fig) r={m}", m, -1, df, db, c[1], c[2]))
                else:
                    for y in range(64):
                        f_sub = fRN[y].copy()
                        for idx in ml_bits[y]:
                            f_sub = sub_union(f_sub, fS1N[idx])
                        b_sub = bLN[y].copy()
                        for idx in mr_bits[y]:
                            b_sub = sub_union(b_sub, bS2N[idx])
                        df, db = sub_dim(f_sub), sub_dim(b_sub)
                        c = eval_h_indep_complexity(df, db, 1)
                        if c:
                            cands.append((c[0], f"FeistelSep(code) r={m} bit {y}", m, y, df, db, c[1], c[2]))
                    # Rank-63 parity: 1^T L_{m+1} == 1^T R_m ^ 1^T lo_m ^ 1^T S1(L_m<<<5)
                    f_sub = fparRN.copy()
                    for i in range(64):
                        f_sub = sub_union(f_sub, fS1N[i])
                    b_sub = bparLN.copy()
                    df, db = sub_dim(f_sub), sub_dim(b_sub)
                    c = eval_h_indep_complexity(df, db, 1)
                    if c:
                        cands.append((c[0], f"ParitySep(1^T B=0, code) r={m}", m, -1, df, db, c[1], c[2]))

            if cands:
                cands.sort(key=lambda x: (x[0], x[6]))
                best = cands[0]
                order_res[R] = best
                print(f"  [R={R:2d}] BEST: {best[1]:30s} | |Kf|={best[4]:3d}, |Kb|={best[5]:3d} | D={best[6]:3d}, T=2^{best[0]:6.2f}, M=2^{best[7]:3d}")
                seen = {best[1].split()[0]}
                for c in cands[1:]:
                    t = c[1].split()[0]
                    if t not in seen:
                        seen.add(t)
                        print(f"         ALT : {c[1]:30s} | |Kf|={c[4]:3d}, |Kb|={c[5]:3d} | D={c[6]:3d}, T=2^{c[0]:6.2f}, M=2^{c[7]:3d}")
            else:
                # Print minimum max(df, db) for algebraic wall diagnostics!
                min_wall = 9999
                wall_desc = ""
                for m in range(1, R):
                    if m in fwd and m in bwd:
                        fLN, _, fRN, _, fparLN, _, fparRN, _ = fwd[m]
                        bLN, _, bRN, _, bparLN, _, bparRN, _ = bwd[m]
                        for y in range(64):
                            for lbl, df, db in [(f"L_{m}[{y}]", sub_dim(fLN[y]), sub_dim(bLN[y])),
                                                (f"R_{m}[{y}]", sub_dim(fRN[y]), sub_dim(bRN[y]))]:
                                if max(df, db) < min_wall:
                                    min_wall = max(df, db)
                                    wall_desc = f"{lbl}: |Kf|={df}, |Kb|={db}"
                        for lbl, df, db in [(f"1^T L_{m}", sub_dim(fparLN), sub_dim(bparLN)),
                                            (f"1^T R_{m}", sub_dim(fparRN), sub_dim(bparRN))]:
                            if max(df, db) < min_wall:
                                min_wall = max(df, db)
                                wall_desc = f"{lbl}: |Kf|={df}, |Kb|={db}"
                print(f"  [R={R:2d}] BLOCKED (no attack < 2^256). Closest direct wall: {wall_desc}")
        results[order] = order_res
    return results

if __name__ == "__main__":
    run_search("KP-MITM (Known Plaintext)", fix_L0=False, fix_RR=False)
    run_search("CP-MITM (1R Initial Structure: L_0 = const)", fix_L0=True, fix_RR=False)
    run_search("CC-MITM (1R Initial Structure: R_R = const)", fix_L0=False, fix_RR=True)
