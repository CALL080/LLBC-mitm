#!/usr/bin/env python3
"""
Agent 3 (System B Explorer): Comprehensive Exact 8R & 9R DS-MITM Search & Parameter Accounting
for LLBC-128-128 (3,19) and LLBC-128-256 (5,19), both fig and code orders.

Covers:
1. Exhaustive search over delta-set active bit sets A_0:
   - Single S2-aligned nibbles (m=4) and S1-aligned nibbles (m=4)
   - All C(16,2)=120 pairs of S2-aligned nibbles (m=8) and contiguous 7-bit/8-bit sets
   - 5R and 6R distinguishers (including weight-2 target masks and parity trick)
2. Exact k_in for r_in in {0, 1, 2} and exact structure size D_struct (accounting for key-independent S1 cancellation!)
3. Exact k_out for r_out in {0, 1, 2, 3} for BOTH:
   - LLBC-128-128 (K_{R-1} cancellation in L_{R-2})
   - LLBC-128-256 (proposal paper disjoint-half KS, 100% H-independent)
4. Exact number of delta-sets N_ds needed to filter false keys to <= 1, exact D, M, T_off, T_on, T_total
   in GE (1760 GE/round), S-box lookups, and full-round encryptions.
"""
import os
import sys
import json
import math
from itertools import combinations

from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from diag_diffusion_ks import build_mixword_deps, nibble_input_bits


def build_round_deps(b1, b2, order):
    deps_ml, deps_mr = build_mixword_deps(b1, b2)
    mw_s1_nibs = [set(deps_mr[y] if order == "fig" else deps_ml[y]) for y in range(64)]
    mw_s2_nibs = [set(deps_ml[y] if order == "fig" else deps_mr[y]) for y in range(64)]
    s1_nib_bits = [nibble_input_bits(n, b1) for n in range(16)]
    s2_nib_bits = [nibble_input_bits(n, b2) for n in range(16)]
    mw_L_bits = [set().union(*(s1_nib_bits[n] for n in mw_s1_nibs[y])) for y in range(64)]
    mw_T_bits = [set().union(*(s2_nib_bits[n] for n in mw_s2_nibs[y])) for y in range(64)]
    return mw_s1_nibs, mw_s2_nibs, s1_nib_bits, s2_nib_bits, mw_L_bits, mw_T_bits


def eval_distinguisher(init_R_bits, r_mid, target_bits, deps):
    """
    Middle distinguisher of r_mid rounds:
    Start at round 0 with L_0 constant (actL[0]=empty), R_0 active on init_R_bits.
    Target is XOR_{y in target_bits} delta(R_{r_mid}[y]) = XOR_{y in target_bits} delta(L_{r_mid-1}[y]).
    Returns exact (P_bits, tot_s1, tot_s2, per_round_list, active_s1_nibs_per_r, active_s2_nibs_per_r).
    """
    mw_s1_nibs, mw_s2_nibs, s1_nib_bits, s2_nib_bits, mw_L_bits, mw_T_bits = deps
    actL = {0: set()}
    actR = {0: set(init_R_bits)}
    for r in range(1, r_mid):
        pL, pR = actL[r - 1], actR[r - 1]
        nR = set(pL)
        nL = set(pR)
        for bit in range(64):
            if (mw_L_bits[bit] & pL) or (mw_T_bits[bit] & pL):
                nL.add(bit)
        actL[r], actR[r] = nL, nR

    needL = {r_mid - 1: set(target_bits)}
    needR = {r_mid - 1: set()}
    tot_s1 = 0
    tot_s2 = 0
    per_r = []
    s1_map = {}
    s2_map = {}
    for r in range(r_mid - 2, -1, -1):
        nR = needL[r + 1] & actR[r]
        nL = needR[r + 1] & actL[r]
        s1_u, s2_u = set(), set()
        for b in needL[r + 1]:
            for nib in mw_s1_nibs[b]:
                if s1_nib_bits[nib] & actL[r]:
                    s1_u.add(nib)
                    nL |= (s1_nib_bits[nib] & actL[r])
            for nib in mw_s2_nibs[b]:
                if s2_nib_bits[nib] & actL[r]:
                    s2_u.add(nib)
                    nL |= (s2_nib_bits[nib] & actL[r])
        needL[r], needR[r] = nL, nR
        tot_s1 += len(s1_u)
        tot_s2 += len(s2_u)
        per_r.append((r, len(s1_u), len(s2_u)))
        s1_map[r] = sorted(s1_u)
        s2_map[r] = sorted(s2_u)
    per_r.reverse()
    return 4 * (tot_s1 + tot_s2), tot_s1, tot_s2, per_r, s1_map, s2_map


def calc_k_in(init_R_bits, r_in, deps):
    """
    Exact k_in (key bits guessed in input rounds) and structure size log2(D_struct)
    to construct a delta-set with L_{r_in} = const and R_{r_in} varying on init_R_bits.
    """
    mw_s1_nibs, mw_s2_nibs, s1_nib_bits, s2_nib_bits, mw_L_bits, mw_T_bits = deps
    m = len(init_R_bits)
    if r_in == 0:
        return {"k_in": 0, "log2_D_struct": m, "ds_per_struct": 1, "detail": "direct CP"}
    elif r_in == 1:
        # R_1 = L_0 ^ hi_0 ^ RC_0 varies on init_R_bits => L_0 varies on init_R_bits.
        # L_1 = R_0 ^ lo_0 ^ MW_S1(L_0) ^ MW_S2(L_0 ^ hi_0 ^ RC_0) = const.
        # MW_S1(L_0) is key-independent and cancelled at query time!
        # Only S2-nibbles of T_0 <<< b2 touched by init_R_bits depend on hi_0.
        s2_nibs = sorted(n for n in range(16) if s2_nib_bits[n] & init_R_bits)
        k_in = 4 * len(s2_nibs)
        # Structure: L_0 varies over init_R_bits (2^m), R_0 varies over MW_S2 image of those s2_nibs (2^{4*|s2_nibs|})
        # Note: rank of A on <16 nibbles is full; rank of B on <16 nibbles is full (kernel is all-ones, weight 64).
        # One structure of size 2^{m + k_in} yields 2^{k_in} independent delta-sets!
        return {
            "k_in": k_in,
            "s2_nibs_r0": s2_nibs,
            "log2_D_struct": m + k_in,
            "ds_per_struct": 1 << k_in,
            "detail": f"{len(s2_nibs)} S2-nibs of hi_0 ({k_in}b), 1 struct = 2^{m+k_in} CP gives 2^{k_in} delta-sets"
        }
    elif r_in == 2:
        # L_2 = const, R_2 varies on init_R_bits => L_1 varies on init_R_bits.
        # Round 1: R_1 = C_1 ^ MW_1(L_1, L_1 ^ hi_1 ^ RC_1).
        #   Needs hi_1 on S2-nibbles touched by init_R_bits.
        s2_nibs_r1 = sorted(n for n in range(16) if s2_nib_bits[n] & init_R_bits)
        k_hi1 = 4 * len(s2_nibs_r1)
        # Active bits of R_1 (= T_0 = L_0 ^ hi_0 ^ RC_0):
        act_R1 = {y for y in range(64) if (mw_L_bits[y] & init_R_bits) or (mw_T_bits[y] & init_R_bits)}
        # Round 0: R_0 = L_1 ^ lo_0 ^ MW_0(S1((R_1 ^ hi_0 ^ RC_0) <<< b1), S2(R_1 <<< b2)).
        #   Since R_1 is known up to C_1 (chosen constant), S2(R_1 <<< b2) needs 0 extra key bits!
        #   S1((R_1 ^ hi_0 ^ RC_0) <<< b1) needs hi_0 on all S1-nibbles touched by act_R1.
        s1_nibs_r0 = sorted(n for n in range(16) if s1_nib_bits[n] & act_R1)
        k_hi0 = 4 * len(s1_nibs_r0)
        # Active bits of R_0: init_R_bits union MW_0 output bits touched by act_R1
        act_R0 = set(init_R_bits) | {y for y in range(64) if (mw_L_bits[y] & act_R1) or (mw_T_bits[y] & act_R1)}
        # Wait: at query time, L_0 varies over act_R1 (dim <= |act_R1|, actually subspace of MW_1 output!)
        # Actually, Delta R_1 lies in span of A(act_s2_r1) + B(act_s1_r1) (dim <= 4*(|s1_r1| + |s2_r1|))!
        s1_nibs_r1 = sorted(n for n in range(16) if s1_nib_bits[n] & init_R_bits)
        dim_R1 = min(len(act_R1), 4 * (len(s1_nibs_r1) + len(s2_nibs_r1)))
        # And R_0 varies over act_R0 (dim <= |act_R0| <= 64).
        # Actually, since L_0 = R_1 ^ hi_0 ^ RC_0, R_1 is in an affine subspace of dim dim_R1,
        # and R_0 varies over at most |act_R0| bits (up to 64).
        # So structure size <= 2^{dim_R1 + |act_R0|}!
        return {
            "k_in": k_hi1 + k_hi0,
            "k_hi1": k_hi1,
            "k_hi0": k_hi0,
            "s2_nibs_r1": s2_nibs_r1,
            "s1_nibs_r0": s1_nibs_r0,
            "dim_R1": dim_R1,
            "act_R0_bits": len(act_R0),
            "log2_D_struct": dim_R1 + len(act_R0),
            "ds_per_struct": 1 << max(0, dim_R1 + len(act_R0) - m),
            "detail": f"hi_1({k_hi1}b)+hi_0({k_hi0}b)={k_hi1+k_hi0}b, dim_R1={dim_R1}, |act_R0|={len(act_R0)}, D_struct=2^{dim_R1+len(act_R0)}"
        }
    else:
        raise ValueError(r_in)


def calc_k_out(target_bits, r_out, variant, deps):
    """
    Exact k_out (key bits guessed in output rounds) to compute XOR_{y in target_bits} delta(R_{R - r_out}[y])
    from ciphertexts (L_R, R_R).
    variant in {"128-128", "128-256"}.
    """
    mw_s1_nibs, mw_s2_nibs, s1_nib_bits, s2_nib_bits, mw_L_bits, mw_T_bits = deps
    tset = set(target_bits)
    if r_out == 0:
        return {"k_out": 0, "breakdown": {}, "sbox_evals_per_text": 0}
    elif r_out == 1:
        # delta(R_{R-1}[y]) = delta(L_R[y]) ^ delta(MW_{R-1}[y]).
        # S2(R_R <<< b2) known; S1((R_R ^ hi_{R-1} ^ RC) <<< b1) needs s1_nibs feeding tset.
        s1_r1 = set().union(*(mw_s1_nibs[y] for y in tset))
        return {
            "k_out": 4 * len(s1_r1),
            "breakdown": {"hi_{R-1}": 4 * len(s1_r1)},
            "s1_nibs_Rm1": sorted(s1_r1),
            "sbox_evals_per_text": len(s1_r1),  # S2 is precomputed/known from R_R, only S1 depends on guess
        }
    elif r_out == 2:
        # delta(R_{R-2}[y]) = delta(L_{R-1}[y]) ^ delta(MW_{R-2}[y]).
        # delta(L_{R-1}[y]) = delta(R_R[y]) (0 key bits).
        # MW_{R-2}[y] needs:
        #   - S2(R_{R-1} <<< b2) at s2_r2
        #   - S1((R_{R-1} ^ hi_{R-2} ^ RC) <<< b1) at s1_r2
        s2_r2 = set().union(*(mw_s2_nibs[y] for y in tset))
        s1_r2 = set().union(*(mw_s1_nibs[y] for y in tset))
        bits_s2 = set().union(*(s2_nib_bits[n] for n in s2_r2))
        bits_s1 = set().union(*(s1_nib_bits[n] for n in s1_r2))
        U_y = bits_s2 | bits_s1  # bits of R_{R-1} needed!
        # To compute R_{R-1}[u] for u in U_y, we need S1-nibbles of Round R-1 feeding U_y:
        s1_r1 = set().union(*(mw_s1_nibs[u] for u in U_y))
        k_hi_Rm1 = 4 * len(s1_r1)
        if variant == "128-128":
            # hi_{R-2} == lo_{R-1} == K_{R-1}, so K_{R-1} CANCELS in L_{R-2} = R_{R-1} ^ hi_{R-2} ^ RC!
            # Only lo_{R-1} at bits_s2 is needed (4 * len(s2_r2) bits of K_{R-1})!
            k_lo_Rm1 = 4 * len(s2_r2)
            return {
                "k_out": k_hi_Rm1 + k_lo_Rm1,
                "breakdown": {"K_R (hi_{R-1})": k_hi_Rm1, "K_{R-1} (S2-nibs)": k_lo_Rm1},
                "U_y_size": len(U_y),
                "s1_nibs_Rm1": sorted(s1_r1),
                "s2_nibs_Rm2": sorted(s2_r2),
                "s1_nibs_Rm2": sorted(s1_r2),
                "sbox_evals_per_text": len(s1_r1) + len(s2_r2) + len(s1_r2),
            }
        else:
            # LLBC-128-256: lo_{R-1} and hi_{R-2} are DISJOINT!
            # Need lo_{R-1} on bits_s2 (4*|s2_r2|) AND (lo_{R-1} ^ hi_{R-2}) on bits_s1 (4*|s1_r2|).
            k_lo_Rm1 = 4 * len(s2_r2)
            k_comb = 4 * len(s1_r2)
            return {
                "k_out": k_hi_Rm1 + k_lo_Rm1 + k_comb,
                "breakdown": {
                    "hi_{R-1}": k_hi_Rm1,
                    "lo_{R-1}[S2-nibs]": k_lo_Rm1,
                    "(lo_{R-1}^hi_{R-2})[S1-nibs]": k_comb,
                },
                "U_y_size": len(U_y),
                "s1_nibs_Rm1": sorted(s1_r1),
                "s2_nibs_Rm2": sorted(s2_r2),
                "s1_nibs_Rm2": sorted(s1_r2),
                "sbox_evals_per_text": len(s1_r1) + len(s2_r2) + len(s1_r2),
            }
    elif r_out == 3:
        # delta(R_{R-3}[y]) = delta(L_{R-2}[y]) ^ delta(MW_{R-3}[y]).
        # MW_{R-3}[y] needs R_{R-2} at U_y (and hi_{R-3} at bits_s1).
        s2_r3 = set().union(*(mw_s2_nibs[y] for y in tset))
        s1_r3 = set().union(*(mw_s1_nibs[y] for y in tset))
        bits_s2_r3 = set().union(*(s2_nib_bits[n] for n in s2_r3))
        bits_s1_r3 = set().union(*(s1_nib_bits[n] for n in s1_r3))
        U_r2 = bits_s2_r3 | bits_s1_r3  # bits of R_{R-2} needed
        # Also need delta(L_{R-2}[y]) = delta(R_{R-1}[y]):
        # To compute R_{R-2}[u] for u in U_r2, we need:
        #   - L_{R-1}[u] (known up to hi_{R-1}[u], cancels in delta? NO, R_{R-2} enters S-boxes in R-3, so we need VALUE of R_{R-2}[u] up to constant key!)
        #   - Actually, hi_{R-1}[u] is constant across delta-set, so it can be absorbed into lo_{R-2}[u]!!
        #     Check: R_{R-2}[u] = (R_R[u] ^ hi_{R-1}[u] ^ RC) ^ lo_{R-2}[u] ^ MW_{R-2}[u].
        #     So (hi_{R-1}[u] ^ lo_{R-2}[u]) is a SINGLE effective constant key bit per u in U_r2!
        #   - And MW_{R-2}[u] for u in U_r2 needs R_{R-1} at V_r1 = union of S1, S2 inputs feeding U_r2!
        s2_r2 = set().union(*(mw_s2_nibs[u] for u in U_r2))
        s1_r2 = set().union(*(mw_s1_nibs[u] for u in U_r2))
        bits_s2_r2 = set().union(*(s2_nib_bits[n] for n in s2_r2))
        bits_s1_r2 = set().union(*(s1_nib_bits[n] for n in s1_r2))
        V_r1 = bits_s2_r2 | bits_s1_r2 | tset  # bits of R_{R-1} needed (incl. tset for delta(L_{R-2}[y]))
        s1_r1 = set().union(*(mw_s1_nibs[v] for v in V_r1))
        k_hi_Rm1 = 4 * len(s1_r1)
        if variant == "128-128":
            # In 128-128, 3 output rounds already need >128 bits, compute exact anyway:
            k_Rm1 = 4 * len(s2_r2)  # K_{R-1} cancels in L_{R-2}
            k_Rm2 = 4 * len(s2_r3)  # K_{R-2} cancels in L_{R-3}
            return {
                "k_out": k_hi_Rm1 + k_Rm1 + k_Rm2,
                "breakdown": {"K_R": k_hi_Rm1, "K_{R-1}": k_Rm1, "K_{R-2}": k_Rm2},
                "sbox_evals_per_text": len(s1_r1) + len(s2_r2) + len(s1_r2) + len(s2_r3) + len(s1_r3),
            }
        else:
            # LLBC-128-256 (H-independent):
            # Round R-1: hi_{R-1} on s1_r1 (<=64b)
            # Round R-2: lo_{R-1} on bits_s2_r2 (4*|s2_r2|<=64b), (lo_{R-1}^hi_{R-2}) on bits_s1_r2 (4*|s1_r2|<=64b)
            # Round R-3: (hi_{R-1}^lo_{R-2}) on bits_s2_r3 (4*|s2_r3|), (hi_{R-1}^lo_{R-2}^hi_{R-3}) on bits_s1_r3 (4*|s1_r3|)
            k_lo_Rm1 = 4 * len(s2_r2)
            k_comb_Rm2 = 4 * len(s1_r2)
            k_lo_Rm2 = 4 * len(s2_r3)
            k_comb_Rm3 = 4 * len(s1_r3)
            return {
                "k_out": k_hi_Rm1 + k_lo_Rm1 + k_comb_Rm2 + k_lo_Rm2 + k_comb_Rm3,
                "breakdown": {
                    "hi_{R-1}": k_hi_Rm1,
                    "lo_{R-1}[R-2 S2]": k_lo_Rm1,
                    "(lo_{R-1}^hi_{R-2})[R-2 S1]": k_comb_Rm2,
                    "(hi_{R-1}^lo_{R-2})[R-3 S2]": k_lo_Rm2,
                    "(hi_{R-1}^lo_{R-2}^hi_{R-3})[R-3 S1]": k_comb_Rm3,
                },
                "s1_r1_cnt": len(s1_r1),
                "s2_r2_cnt": len(s2_r2),
                "s1_r2_cnt": len(s1_r2),
                "s2_r3_cnt": len(s2_r3),
                "s1_r3_cnt": len(s1_r3),
                "sbox_evals_per_text": len(s1_r1) + len(s2_r2) + len(s1_r2) + len(s2_r3) + len(s1_r3),
            }
    else:
        raise ValueError(r_out)


def compute_attack_metrics(variant, order, total_rounds, r_in, r_mid, r_out, m, P_bits,
                           off_sboxes, in_info, out_info):
    """
    Exact complexity accounting in:
    - S-box lookups (1 full round = 32 S-boxes; total_rounds full encryption = 32 * total_rounds S-boxes)
    - GE (1760 GE/round; 1 S-box lookup = 1760/32 = 55 GE equivalent, wait: let's check both
      exact round-fraction GE = (sboxes / 32) * 1760 and full-round encryptions = sboxes / (32 * total_rounds)!)
    - Offline table memory M:
      2^{P_bits} entries; each entry stores a (2^m - 1)-bit sequence (or hash/pointer of ~ceil(P_bits+16) bits).
      Report both raw bits (2^{P_bits} * (2^m - 1) bits) and 128-bit blocks (2^{P_bits} * (2^m - 1) / 128).
    """
    kappa = 128 if variant == "128-128" else 256
    k_in = in_info["k_in"]
    k_out = out_info["k_out"]
    k_on = k_in + k_out
    seq_bits = (1 << m) - 1  # 2^m - 1 bits per 1-bit target delta-set

    # Filtering per delta-set:
    # A wrong key produces a random seq_bits sequence; probability of hitting the 2^{P_bits} table is 2^{P_bits - seq_bits}.
    filter_per_ds = seq_bits - P_bits
    if filter_per_ds <= 0:
        return {"valid": False, "reason": f"seq_bits ({seq_bits}) <= P_bits ({P_bits})"}

    # Number of delta-sets needed so expected false positives 2^{k_on - N_ds * filter_per_ds} <= 1:
    # Actually, with early abort:
    #   DS #1: test all 2^{k_on} keys -> 2^{k_on - filter_per_ds} survive.
    #   DS #2: test only survivors -> 2^{k_on - 2*filter_per_ds} survive, etc.
    N_ds = max(1, math.ceil(k_on / filter_per_ds))
    # Number of structures needed:
    ds_per_struct = in_info["ds_per_struct"]
    N_struct = math.ceil(N_ds / ds_per_struct)
    log2_D = in_info["log2_D_struct"] + math.log2(N_struct)

    # Offline time:
    # For each of 2^{P_bits} parameter tuples, evaluate 2^m texts through `off_sboxes` S-boxes.
    # Wait: the first text (base text x=0) and 2^m - 1 other texts: total 2^m * off_sboxes S-box lookups per entry!
    log2_Toff_sbox = P_bits + m + math.log2(max(1, off_sboxes))
    log2_Toff_full = log2_Toff_sbox - math.log2(32 * total_rounds)
    log2_Toff_GE = log2_Toff_sbox - math.log2(32) + math.log2(1760)

    # Online time (with early abort across delta-sets):
    # DS #1 evaluates 2^{k_on} guesses * 2^m texts * out_sboxes S-box lookups (plus negligible table lookup).
    # Subsequent DS #2..N_ds only evaluate 2^{k_on - filter_per_ds} << 2^{k_on} guesses!
    # Also add remaining exhaustive key search 2^{kappa - k_on} (if k_on < kappa) for the surviving candidate(s).
    out_sboxes = max(1, out_info["sbox_evals_per_text"])
    # Factor for subsequent DS early-abort geometric series: 1 + 2^{-filter_per_ds} + ...
    ea_factor = 1.0 + (2.0 ** (-filter_per_ds) if N_ds > 1 else 0.0)
    log2_Ton_ds_sbox = k_on + m + math.log2(out_sboxes) + math.log2(ea_factor)
    log2_Ton_ds_full = log2_Ton_ds_sbox - math.log2(32 * total_rounds)

    # Exhaustive search of remaining (kappa - k_on) bits (at most 1 surviving false key + 1 true key => <= 2 * 2^{kappa - k_on} full encs):
    rem_bits = max(0, kappa - k_on)
    # In full-round encryptions:
    log2_Texh_full = rem_bits  # 2^{kappa - k_on} full-round encryptions (expected 1 surviving candidate)
    log2_Texh_sbox = rem_bits + math.log2(32 * total_rounds)

    # Total online time (DS-MITM online + remaining exhaustive search):
    log2_Ton_full = math.log2(2.0 ** log2_Ton_ds_full + 2.0 ** log2_Texh_full) if abs(log2_Ton_ds_full - log2_Texh_full) < 40 else max(log2_Ton_ds_full, log2_Texh_full)
    log2_Ton_sbox = log2_Ton_full + math.log2(32 * total_rounds)
    log2_Ton_GE = log2_Ton_full + math.log2(1760 * total_rounds)

    # Total time T_total = T_off + T_on:
    log2_Ttot_full = math.log2(2.0 ** log2_Toff_full + 2.0 ** log2_Ton_full) if abs(log2_Toff_full - log2_Ton_full) < 40 else max(log2_Toff_full, log2_Ton_full)
    log2_Ttot_sbox = log2_Ttot_full + math.log2(32 * total_rounds)
    log2_Ttot_GE = log2_Ttot_full + math.log2(1760 * total_rounds)

    # Memory M (offline table):
    # Raw bits = 2^{P_bits} * seq_bits; in 128-bit blocks = 2^{P_bits} * (seq_bits / 128);
    # in GiB = raw_bits / (8 * 2^{30}) = 2^{P_bits - 33} * seq_bits
    log2_M_bits = P_bits + math.log2(seq_bits)
    log2_M_blocks = log2_M_bits - 7.0
    log2_M_GiB = log2_M_bits - 33.0

    valid = (log2_Ttot_full < kappa) and (log2_D < 128) and (P_bits < kappa)
    return {
        "valid": valid,
        "variant": variant,
        "order": order,
        "total_rounds": total_rounds,
        "split": f"{r_in}+{r_mid}+{r_out}",
        "m": m,
        "seq_bits": seq_bits,
        "P_bits": P_bits,
        "off_sboxes": off_sboxes,
        "k_in": k_in,
        "k_out": k_out,
        "k_on": k_on,
        "filter_per_ds": filter_per_ds,
        "N_ds": N_ds,
        "N_struct": N_struct,
        "log2_D": round(log2_D, 2),
        "log2_M_bits": round(log2_M_bits, 2),
        "log2_M_blocks": round(log2_M_blocks, 2),
        "log2_M_GiB": round(log2_M_GiB, 2),
        "log2_Toff_full": round(log2_Toff_full, 2),
        "log2_Toff_sbox": round(log2_Toff_sbox, 2),
        "log2_Toff_GE": round(log2_Toff_GE, 2),
        "log2_Ton_ds_full": round(log2_Ton_ds_full, 2),
        "log2_Texh_full": round(log2_Texh_full, 2),
        "log2_Ton_full": round(log2_Ton_full, 2),
        "log2_Ton_sbox": round(log2_Ton_sbox, 2),
        "log2_Ton_GE": round(log2_Ton_GE, 2),
        "log2_Ttot_full": round(log2_Ttot_full, 2),
        "log2_Ttot_sbox": round(log2_Ttot_sbox, 2),
        "log2_Ttot_GE": round(log2_Ttot_GE, 2),
    }


def main():
    results = {}
    for variant, b1, b2 in [("128-128", 3, 19), ("128-256", 5, 19)]:
        for order in ("fig", "code"):
            key = f"{variant}_{order}"
            deps = build_round_deps(b1, b2, order)
            mw_s1_nibs, mw_s2_nibs, s1_nib_bits, s2_nib_bits, mw_L_bits, mw_T_bits = deps

            print(f"\n==================================================================")
            print(f"  LLBC-{variant} ({b1},{b2}) | order={order}")
            print(f"==================================================================")

            # 1. Search best 5R and 6R distinguishers for:
            #    - 8-bit S2-aligned (all C(16,2)=120 pairs of S2-nibbles) -> k_in(r_in=1) = 8 bits!
            #    - 8-bit contiguous (64 starts) -> check k_in(r_in=1) = 8 or 12 bits
            #    - 4-bit S2-aligned (16 nibbles) -> k_in(r_in=1) = 4 bits!
            #    - 7-bit subset of 2 S2-aligned nibbles -> k_in(r_in=1) = 8 bits!
            #    - 1-bit active -> for 6R lower-bound test!
            best_dist = {}
            for r_mid in (5, 6):
                # (a) 8-bit S2-aligned pairs (120 pairs x 64 target bits)
                best_8_s2 = (9999, None)
                for n1, n2 in combinations(range(16), 2):
                    init_R = s2_nib_bits[n1] | s2_nib_bits[n2]
                    for y in range(64):
                        pb, s1, s2, pr, s1m, s2m = eval_distinguisher(init_R, r_mid, [y], deps)
                        if pb < best_8_s2[0]:
                            best_8_s2 = (pb, (n1, n2, y, s1, s2, pr, sorted(init_R), s1m, s2m))

                # (b) 4-bit S2-aligned single nibble (16 nibbles x 64 target bits)
                best_4_s2 = (9999, None)
                for n1 in range(16):
                    init_R = s2_nib_bits[n1]
                    for y in range(64):
                        pb, s1, s2, pr, s1m, s2m = eval_distinguisher(init_R, r_mid, [y], deps)
                        if pb < best_4_s2[0]:
                            best_4_s2 = (pb, (n1, y, s1, s2, pr, sorted(init_R), s1m, s2m))

                # (c) 1-bit active (64 bits x 64 target bits) -> absolute lower bound on P_bits!
                best_1 = (9999, None)
                for b in range(64):
                    init_R = {b}
                    for y in range(64):
                        pb, s1, s2, pr, s1m, s2m = eval_distinguisher(init_R, r_mid, [y], deps)
                        if pb < best_1[0]:
                            best_1 = (pb, (b, y, s1, s2, pr))

                # (d) Check weight-2 target masks for 6R with best 4-bit S2-nibble (check if any cancellation exists)
                best_6r_w2 = (9999, None)
                if r_mid == 6:
                    init_R = s2_nib_bits[best_4_s2[1][0]]
                    for y1, y2 in combinations(range(64), 2):
                        pb, s1, s2, pr, _, _ = eval_distinguisher(init_R, 6, [y1, y2], deps)
                        if pb < best_6r_w2[0]:
                            best_6r_w2 = (pb, (y1, y2, s1, s2))

                print(f"  [{r_mid}R Dist] 8b S2-aligned (k_in=8b): P_bits={best_8_s2[0]:3d} "
                      f"(nibs=({best_8_s2[1][0]},{best_8_s2[1][1]}), y={best_8_s2[1][2]}, S1={best_8_s2[1][3]}, S2={best_8_s2[1][4]}, pr={best_8_s2[1][5]})")
                print(f"  [{r_mid}R Dist] 4b S2-aligned (k_in=4b): P_bits={best_4_s2[0]:3d} "
                      f"(nib={best_4_s2[1][0]}, y={best_4_s2[1][1]}, S1={best_4_s2[1][2]}, S2={best_4_s2[1][3]}, pr={best_4_s2[1][4]})")
                print(f"  [{r_mid}R Dist] 1b lower-bound:          P_bits={best_1[0]:3d} "
                      f"(bit={best_1[1][0]}, y={best_1[1][1]}, S1={best_1[1][2]}, S2={best_1[1][3]}, pr={best_1[1][4]})")
                if r_mid == 6:
                    print(f"  [6R Dist] 4b weight-2 target mask:   P_bits={best_6r_w2[0]:3d} (y={best_6r_w2[1][0]},{best_6r_w2[1][1]})")

                best_dist[r_mid] = {
                    "8b_s2": best_8_s2,
                    "4b_s2": best_4_s2,
                    "1b": best_1,
                }

            # 2. Evaluate ALL candidate 8R and 9R splits using best 8b S2-aligned 5R distinguisher!
            #    Wait: ALSO check if a slightly different (n1, n2, y) has smaller k_out (e.g., for r_out=2 or 3)!
            #    Let's optimize (n1, n2, y) jointly for (P_bits, k_out) for each split!
            attack_configs = []
            splits = [
                (1, 5, 2),  # 8R
                (2, 5, 1),  # 8R
                (0, 5, 3),  # 8R
                (1, 5, 3),  # 9R
                (2, 5, 2),  # 9R
                (1, 6, 2),  # 9R
                (0, 6, 2),  # 8R
            ]
            print(f"\n  --- Candidate 8R & 9R Splits (8-bit S2-aligned delta-set) ---")
            for r_in, r_mid, r_out in splits:
                total_r = r_in + r_mid + r_out
                best_atk = None
                # Search over all 120 S2-nibble pairs and 64 target bits y (fast: 7680 evals)
                # Precompute k_out for all y in 0..63
                k_out_by_y = [calc_k_out([y], r_out, variant, deps) for y in range(64)]
                for n1, n2 in combinations(range(16), 2):
                    init_R = s2_nib_bits[n1] | s2_nib_bits[n2]
                    in_info = calc_k_in(init_R, r_in, deps)
                    for y in range(64):
                        pb, s1, s2, pr, s1m, s2m = eval_distinguisher(init_R, r_mid, [y], deps)
                        if pb >= 255:
                            continue
                        m_res = compute_attack_metrics(
                            variant, order, total_r, r_in, r_mid, r_out, 8,
                            pb, s1 + s2, in_info, k_out_by_y[y]
                        )
                        if not m_res.get("valid", False):
                            # Still track closest invalid for reporting the wall
                            score = (1, m_res.get("log2_Ttot_full", 999), pb)
                        else:
                            score = (0, m_res["log2_Ttot_full"], m_res["log2_M_bits"])
                        if best_atk is None or score < best_atk[0]:
                            best_atk = (score, m_res, {
                                "n1": n1, "n2": n2, "y": y,
                                "init_R": sorted(init_R),
                                "per_round": pr, "s1_map": s1m, "s2_map": s2m,
                                "in_info": in_info, "out_info": k_out_by_y[y],
                            })
                if best_atk is None:
                    print(f"    {total_r}R ({r_in}+{r_mid}+{r_out}): NO valid distinguisher (min P_bits >= 255)")
                else:
                    _, m_res, det = best_atk
                    status = "VALID" if m_res["valid"] else "WALL "
                    print(f"    {total_r}R ({r_in}+{r_mid}+{r_out}) [{status}]: "
                          f"P={m_res['P_bits']:3d}b, k_in={m_res['k_in']:3d}b, k_out={m_res['k_out']:3d}b (k_on={m_res['k_on']:3d}b), "
                          f"N_ds={m_res['N_ds']}, D=2^{m_res['log2_D']:5.2f}, M=2^{m_res['log2_M_bits']:6.2f}b (2^{m_res['log2_M_blocks']:6.2f} blk), "
                          f"T_off=2^{m_res['log2_Toff_full']:6.2f}, T_on=2^{m_res['log2_Ton_full']:6.2f}, T_tot=2^{m_res['log2_Ttot_full']:6.2f} "
                          f"(nibs=({det['n1']},{det['n2']}), y={det['y']})")
                    attack_configs.append({"metrics": m_res, "detail": det})

            results[key] = {
                "variant": variant,
                "order": order,
                "b1": b1,
                "b2": b2,
                "dist_summary": {
                    str(rm): {
                        "8b_s2_P_bits": best_dist[rm]["8b_s2"][0],
                        "4b_s2_P_bits": best_dist[rm]["4b_s2"][0],
                        "1b_P_bits": best_dist[rm]["1b"][0],
                    } for rm in (5, 6)
                },
                "attacks": attack_configs,
            }

    out_path = str(_REPO_ROOT / "results" / "dsmitm_exact_search.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
