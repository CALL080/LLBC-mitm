#!/usr/bin/env python3
"""
Agent 3 (System B Explorer): Refined Exact 8R & 9R DS-MITM Analysis (Fast Vectorized/Cached)
with corrected r_in=2 key-bit accounting, exact GF(2) key-schedule independence check
for LLBC-128-128, exact H-independent accounting for LLBC-128-256, and 6R wall proof
(including 4-bit multi-target and MixWord rank-63 parity trick).
"""
import sys
import json
import math
from itertools import combinations
import numpy as np

from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from diag_diffusion_ks import build_mixword_deps, nibble_input_bits
from referee_llbc import build_ks128_matrices


def fast_gf2_rank_int(rows_int):
    """Exact GF(2) rank using Python big-int bitmasks (1000x faster than numpy loop)."""
    basis = {}
    for r in rows_int:
        while r:
            msb = r.bit_length() - 1
            if msb in basis:
                r ^= basis[msb]
            else:
                basis[msb] = r
                break
    return len(basis)


def precompute_ks128_row_masks(max_r=12):
    P, _, _ = build_ks128_matrices(max_r)
    P_masks = {}
    for t, mat in P.items():
        masks = []
        for b in range(64):
            m = 0
            for c in range(128):
                if mat[b, c]:
                    m |= (1 << c)
            masks.append(m)
        P_masks[t] = masks
    return P_masks


def build_round_deps(b1, b2, order):
    deps_ml, deps_mr = build_mixword_deps(b1, b2)
    mw_s1_nibs = [set(deps_mr[y] if order == "fig" else deps_ml[y]) for y in range(64)]
    mw_s2_nibs = [set(deps_ml[y] if order == "fig" else deps_mr[y]) for y in range(64)]
    s1_nib_bits = [nibble_input_bits(n, b1) for n in range(16)]
    s2_nib_bits = [nibble_input_bits(n, b2) for n in range(16)]
    mw_L_bits = [set().union(*(s1_nib_bits[n] for n in mw_s1_nibs[y])) for y in range(64)]
    mw_T_bits = [set().union(*(s2_nib_bits[n] for n in mw_s2_nibs[y])) for y in range(64)]
    return mw_s1_nibs, mw_s2_nibs, s1_nib_bits, s2_nib_bits, mw_L_bits, mw_T_bits


def forward_active_sets(init_R_bits, r_mid, deps):
    _, _, _, _, mw_L_bits, mw_T_bits = deps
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
    return actL, actR


def eval_distinguisher_from_act(actL, actR, r_mid, target_bits, deps, parity_all64=False, ml_is_s2=True):
    mw_s1_nibs, mw_s2_nibs, s1_nib_bits, s2_nib_bits, _, _ = deps
    needL = {r_mid - 1: set(range(64)) if parity_all64 else set(target_bits)}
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
        if parity_all64 and r == r_mid - 2:
            if ml_is_s2:
                for nib in range(16):
                    if s2_nib_bits[nib] & actL[r]:
                        s2_u.add(nib)
                        nL |= (s2_nib_bits[nib] & actL[r])
            else:
                for nib in range(16):
                    if s1_nib_bits[nib] & actL[r]:
                        s1_u.add(nib)
                        nL |= (s1_nib_bits[nib] & actL[r])
        else:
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


def calc_k_in_exact(init_R_bits, r_in, deps):
    mw_s1_nibs, mw_s2_nibs, s1_nib_bits, s2_nib_bits, mw_L_bits, mw_T_bits = deps
    m = len(init_R_bits)
    if r_in == 0:
        return {"k_in": 0, "log2_D_struct": m, "ds_per_struct": 1, "s2_nibs_r0": [], "detail": "direct CP"}
    elif r_in == 1:
        s2_nibs = sorted(n for n in range(16) if s2_nib_bits[n] & init_R_bits)
        k_in = 4 * len(s2_nibs)
        return {
            "k_in": k_in,
            "s2_nibs_r0": s2_nibs,
            "log2_D_struct": m + k_in,
            "ds_per_struct": 1 << k_in,
            "detail": f"hi_0[{len(s2_nibs)} S2-nibs]={k_in}b; 1 struct=2^{m+k_in} CP -> 2^{k_in} delta-sets"
        }
    elif r_in == 2:
        s1_nibs_r1 = sorted(n for n in range(16) if s1_nib_bits[n] & init_R_bits)
        s2_nibs_r1 = sorted(n for n in range(16) if s2_nib_bits[n] & init_R_bits)
        k_r1_s1 = 4 * len(s1_nibs_r1)
        k_r1_s2 = 4 * len(s2_nibs_r1)
        act_R1 = {y for y in range(64) if (mw_L_bits[y] & init_R_bits) or (mw_T_bits[y] & init_R_bits)}
        s2_nibs_r0 = sorted(n for n in range(16) if s2_nib_bits[n] & act_R1)
        k_r0_hi0 = 4 * len(s2_nibs_r0)
        k_in = k_r1_s1 + k_r1_s2 + k_r0_hi0
        dim_L0 = min(len(act_R1), k_r1_s1 + k_r1_s2)
        dim_R0 = min(64, m + k_r0_hi0)
        log2_D_struct = dim_L0 + dim_R0
        return {
            "k_in": k_in,
            "k_r1_s1": k_r1_s1,
            "k_r1_s2": k_r1_s2,
            "k_r0_hi0": k_r0_hi0,
            "s1_nibs_r1": s1_nibs_r1,
            "s2_nibs_r1": s2_nibs_r1,
            "s2_nibs_r0": s2_nibs_r0,
            "dim_L0": dim_L0,
            "dim_R0": dim_R0,
            "log2_D_struct": log2_D_struct,
            "ds_per_struct": 1 << max(0, dim_R0 - m),
            "detail": f"R1_S1({k_r1_s1}b)+R1_S2({k_r1_s2}b)+R0_hi0({k_r0_hi0}b)={k_in}b; D_struct=2^{log2_D_struct} (dimL0={dim_L0},dimR0={dim_R0})"
        }
    else:
        raise ValueError(r_in)


def calc_k_out_exact(target_bits, r_out, variant, deps):
    mw_s1_nibs, mw_s2_nibs, s1_nib_bits, s2_nib_bits, mw_L_bits, mw_T_bits = deps
    tset = set(target_bits)
    if r_out == 0:
        return {"k_out": 0, "breakdown": {}, "sbox_evals_per_text": 0}
    elif r_out == 1:
        s1_r1 = sorted(set().union(*(mw_s1_nibs[y] for y in tset)))
        return {
            "k_out": 4 * len(s1_r1),
            "breakdown": {"hi_{R-1}": 4 * len(s1_r1)},
            "s1_nibs_Rm1": s1_r1,
            "bits_KR": sorted(set().union(*(s1_nib_bits[n] for n in s1_r1))),
            "sbox_evals_per_text": len(s1_r1),
        }
    elif r_out == 2:
        s2_r2 = sorted(set().union(*(mw_s2_nibs[y] for y in tset)))
        s1_r2 = sorted(set().union(*(mw_s1_nibs[y] for y in tset)))
        bits_s2 = set().union(*(s2_nib_bits[n] for n in s2_r2))
        bits_s1 = set().union(*(s1_nib_bits[n] for n in s1_r2))
        U_y = bits_s2 | bits_s1
        s1_r1 = sorted(set().union(*(mw_s1_nibs[u] for u in U_y)))
        k_hi_Rm1 = 4 * len(s1_r1)
        if variant == "128-128":
            k_lo_Rm1 = 4 * len(s2_r2)
            return {
                "k_out": k_hi_Rm1 + k_lo_Rm1,
                "breakdown": {"K_R": k_hi_Rm1, "K_{R-1}[S2]": k_lo_Rm1},
                "s1_nibs_Rm1": s1_r1,
                "s2_nibs_Rm2": s2_r2,
                "s1_nibs_Rm2": s1_r2,
                "bits_KR": sorted(set().union(*(s1_nib_bits[n] for n in s1_r1))),
                "bits_KRm1": sorted(bits_s2),
                "sbox_evals_per_text": len(s1_r1) + len(s2_r2) + len(s1_r2),
            }
        else:
            k_lo_Rm1 = 4 * len(s2_r2)
            k_comb = 4 * len(s1_r2)
            return {
                "k_out": k_hi_Rm1 + k_lo_Rm1 + k_comb,
                "breakdown": {"hi_{R-1}": k_hi_Rm1, "lo_{R-1}[S2]": k_lo_Rm1, "(lo_{R-1}^hi_{R-2})[S1]": k_comb},
                "s1_nibs_Rm1": s1_r1,
                "s2_nibs_Rm2": s2_r2,
                "s1_nibs_Rm2": s1_r2,
                "sbox_evals_per_text": len(s1_r1) + len(s2_r2) + len(s1_r2),
            }
    elif r_out == 3:
        s2_r3 = sorted(set().union(*(mw_s2_nibs[y] for y in tset)))
        s1_r3 = sorted(set().union(*(mw_s1_nibs[y] for y in tset)))
        bits_s2_r3 = set().union(*(s2_nib_bits[n] for n in s2_r3))
        bits_s1_r3 = set().union(*(s1_nib_bits[n] for n in s1_r3))
        U_r2 = bits_s2_r3 | bits_s1_r3
        s2_r2 = sorted(set().union(*(mw_s2_nibs[u] for u in U_r2)))
        s1_r2 = sorted(set().union(*(mw_s1_nibs[u] for u in U_r2)))
        bits_s2_r2 = set().union(*(s2_nib_bits[n] for n in s2_r2))
        bits_s1_r2 = set().union(*(s1_nib_bits[n] for n in s1_r2))
        V_r1 = bits_s2_r2 | bits_s1_r2 | tset
        s1_r1 = sorted(set().union(*(mw_s1_nibs[v] for v in V_r1)))
        bits_KR = set().union(*(s1_nib_bits[n] for n in s1_r1)) | bits_s1_r3
        if variant == "128-128":
            k_KR = len(bits_KR)
            k_KRm1 = 4 * len(s2_r2)
            k_KRm2 = 4 * len(s2_r3)
            return {
                "k_out": k_KR + k_KRm1 + k_KRm2,
                "breakdown": {"K_R": k_KR, "K_{R-1}[R-2 S2]": k_KRm1, "K_{R-2}[R-3 S2]": k_KRm2},
                "s1_nibs_Rm1": s1_r1,
                "s2_nibs_Rm2": s2_r2,
                "s1_nibs_Rm2": s1_r2,
                "s2_nibs_Rm3": s2_r3,
                "s1_nibs_Rm3": s1_r3,
                "bits_KR": sorted(bits_KR),
                "bits_KRm1": sorted(bits_s2_r2),
                "bits_KRm2": sorted(bits_s2_r3),
                "sbox_evals_per_text": len(s1_r1) + len(s2_r2) + len(s1_r2) + len(s2_r3) + len(s1_r3),
            }
        else:
            k_hi_Rm1 = 4 * len(s1_r1)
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
                "s1_nibs_Rm1": s1_r1,
                "s2_nibs_Rm2": s2_r2,
                "s1_nibs_Rm2": s1_r2,
                "s2_nibs_Rm3": s2_r3,
                "s1_nibs_Rm3": s1_r3,
                "sbox_evals_per_text": len(s1_r1) + len(s2_r2) + len(s1_r2) + len(s2_r3) + len(s1_r3),
            }
    else:
        raise ValueError(r_out)


def ks128_linear_rank_fast(P_masks, total_r, s2_nibs_r0, s2_nib_bits, out_info):
    rows = []
    if s2_nibs_r0:
        bits_K1 = sorted(set().union(*(s2_nib_bits[n] for n in s2_nibs_r0)))
        for b in bits_K1:
            rows.append(P_masks[1][b])
    for b in out_info.get("bits_KR", []):
        rows.append(P_masks[total_r][b])
    for b in out_info.get("bits_KRm1", []):
        rows.append(P_masks[total_r - 1][b])
    for b in out_info.get("bits_KRm2", []):
        rows.append(P_masks[total_r - 2][b])
    return len(rows), fast_gf2_rank_int(rows)


def compute_attack_metrics(variant, order, total_rounds, r_in, r_mid, r_out, m, P_bits,
                           off_sboxes, in_info, out_info, k_on_eff=None):
    kappa = 128 if variant == "128-128" else 256
    k_in = in_info["k_in"]
    k_out = out_info["k_out"]
    k_on_raw = k_in + k_out
    k_on = k_on_eff if k_on_eff is not None else k_on_raw
    seq_bits = (1 << m) - 1

    filter_per_ds = seq_bits - P_bits
    if filter_per_ds <= 0:
        return {"valid": False, "reason": f"seq_bits ({seq_bits}) <= P_bits ({P_bits})"}

    N_ds = max(1, math.ceil(k_on / filter_per_ds))
    ds_per_struct = in_info["ds_per_struct"]
    N_struct = math.ceil(N_ds / ds_per_struct)
    log2_D = in_info["log2_D_struct"] + math.log2(N_struct)

    log2_Toff_sbox = P_bits + m + math.log2(max(1, off_sboxes))
    log2_Toff_full = log2_Toff_sbox - math.log2(32 * total_rounds)
    log2_Toff_GE = log2_Toff_full + math.log2(1760 * total_rounds)

    out_sboxes = max(1, out_info["sbox_evals_per_text"])
    ea_factor = 1.0 + (2.0 ** (-filter_per_ds) if N_ds > 1 else 0.0)
    log2_Ton_ds_sbox = k_on + m + math.log2(out_sboxes) + math.log2(ea_factor)
    log2_Ton_ds_full = log2_Ton_ds_sbox - math.log2(32 * total_rounds)

    rem_bits = max(0, kappa - k_on)
    log2_Texh_full = float(rem_bits)
    log2_Ton_full = math.log2(2.0 ** log2_Ton_ds_full + 2.0 ** log2_Texh_full) if abs(log2_Ton_ds_full - log2_Texh_full) < 40 else max(log2_Ton_ds_full, log2_Texh_full)
    log2_Ton_sbox = log2_Ton_full + math.log2(32 * total_rounds)
    log2_Ton_GE = log2_Ton_full + math.log2(1760 * total_rounds)

    log2_Ttot_full = math.log2(2.0 ** log2_Toff_full + 2.0 ** log2_Ton_full) if abs(log2_Toff_full - log2_Ton_full) < 40 else max(log2_Toff_full, log2_Ton_full)
    log2_Ttot_sbox = log2_Ttot_full + math.log2(32 * total_rounds)
    log2_Ttot_GE = log2_Ttot_full + math.log2(1760 * total_rounds)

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
        "k_on_raw": k_on_raw,
        "k_on_eff": k_on,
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
    P_masks = precompute_ks128_row_masks(12)
    all_res = {}
    for variant, b1, b2 in [("128-128", 3, 19), ("128-256", 5, 19)]:
        for order in ("fig", "code"):
            key = f"{variant}_{order}"
            deps = build_round_deps(b1, b2, order)
            mw_s1_nibs, mw_s2_nibs, s1_nib_bits, s2_nib_bits, mw_L_bits, mw_T_bits = deps
            ml_is_s2 = (order == "fig")
            print(f"\n==========================================================================")
            print(f"  REFINED EXACT DS-MITM: LLBC-{variant} ({b1},{b2}) | order={order}")
            print(f"==========================================================================")

            # 1. 6R wall check (fast: precompute forward_active_sets once per init_R)
            p6_1b = 9999
            for b in range(64):
                aL, aR = forward_active_sets({b}, 6, deps)
                for y in range(64):
                    pb = eval_distinguisher_from_act(aL, aR, 6, [y], deps)[0]
                    if pb < p6_1b:
                        p6_1b = pb
            p6_4b = 9999
            p6_4b_par = 9999
            for n in range(16):
                aL, aR = forward_active_sets(s2_nib_bits[n], 6, deps)
                pbp = eval_distinguisher_from_act(aL, aR, 6, [], deps, parity_all64=True, ml_is_s2=ml_is_s2)[0]
                if pbp < p6_4b_par:
                    p6_4b_par = pbp
                for y in range(64):
                    pb = eval_distinguisher_from_act(aL, aR, 6, [y], deps)[0]
                    if pb < p6_4b:
                        p6_4b = pb
            p6_8b = 9999
            p6_8b_par = 9999
            dist5_cache = {}
            for n1, n2 in combinations(range(16), 2):
                init_R = s2_nib_bits[n1] | s2_nib_bits[n2]
                aL6, aR6 = forward_active_sets(init_R, 6, deps)
                pbp = eval_distinguisher_from_act(aL6, aR6, 6, [], deps, parity_all64=True, ml_is_s2=ml_is_s2)[0]
                if pbp < p6_8b_par:
                    p6_8b_par = pbp
                for y in range(64):
                    pb6 = eval_distinguisher_from_act(aL6, aR6, 6, [y], deps)[0]
                    if pb6 < p6_8b:
                        p6_8b = pb6
                    # Also cache 5R distinguisher using aL6/aR6 (exact same for r < 5)!
                    dist5_cache[(n1, n2, y)] = eval_distinguisher_from_act(aL6, aR6, 5, [y], deps)

            print(f"  [6R WALL] 1b_min={p6_1b}b | 4b_S2_1bit={p6_4b}b | 8b_S2_1bit={p6_8b}b | "
                  f"4b_parity64={p6_4b_par}b | 8b_parity64={p6_8b_par}b")

            # 2. Evaluate all 8R and 9R splits with corrected r_in=2 and fast KS128 rank
            splits = [
                (1, 5, 2),  # 8R
                (2, 5, 1),  # 8R
                (0, 5, 3),  # 8R
                (1, 5, 3),  # 9R
                (2, 5, 2),  # 9R
            ]
            attacks = []
            for r_in, r_mid, r_out in splits:
                total_r = r_in + r_mid + r_out
                k_out_by_y = [calc_k_out_exact([y], r_out, variant, deps) for y in range(64)]
                best = None
                for n1, n2 in combinations(range(16), 2):
                    init_R = s2_nib_bits[n1] | s2_nib_bits[n2]
                    in_info = calc_k_in_exact(init_R, r_in, deps)
                    for y in range(64):
                        pb, s1, s2, pr, s1m, s2m = dist5_cache[(n1, n2, y)]
                        if pb >= 255:
                            continue
                        k_on_eff = None
                        ks_raw, ks_rk = None, None
                        if variant == "128-128" and r_in <= 1:
                            ks_raw, ks_rk = ks128_linear_rank_fast(P_masks, total_r, in_info["s2_nibs_r0"], s2_nib_bits, k_out_by_y[y])
                            k_on_eff = ks_rk
                        m_res = compute_attack_metrics(
                            variant, order, total_r, r_in, r_mid, r_out, 8,
                            pb, s1 + s2, in_info, k_out_by_y[y], k_on_eff=k_on_eff
                        )
                        score = (0 if m_res["valid"] else 1, m_res["log2_Ttot_full"], m_res["log2_D"], m_res["log2_M_bits"])
                        if best is None or score < best[0]:
                            best = (score, m_res, {
                                "n1": n1, "n2": n2, "y": y,
                                "init_R": sorted(init_R),
                                "per_round": pr, "s1_map": s1m, "s2_map": s2m,
                                "in_info": in_info, "out_info": k_out_by_y[y],
                                "ks128_raw_vs_rank": (ks_raw, ks_rk),
                            })
                _, m_res, det = best
                tag = "VALID" if m_res["valid"] else "WALL "
                ks_str = f" (KS rank={det['ks128_raw_vs_rank'][1]}/{det['ks128_raw_vs_rank'][0]})" if det['ks128_raw_vs_rank'][0] is not None else ""
                print(f"  {total_r}R ({r_in}+{r_mid}+{r_out}) [{tag}]: P={m_res['P_bits']:3d}b, "
                      f"k_in={m_res['k_in']:3d}b, k_out={m_res['k_out']:3d}b, k_on={m_res['k_on_eff']:3d}b{ks_str}, "
                      f"N_ds={m_res['N_ds']}, D=2^{m_res['log2_D']:5.2f}, "
                      f"M=2^{m_res['log2_M_bits']:6.2f}b (2^{m_res['log2_M_blocks']:6.2f} blk, 2^{m_res['log2_M_GiB']:6.2f} GiB), "
                      f"T_off=2^{m_res['log2_Toff_full']:6.2f}, T_on=2^{m_res['log2_Ton_full']:6.2f}, "
                      f"T_tot=2^{m_res['log2_Ttot_full']:6.2f} full / 2^{m_res['log2_Ttot_sbox']:6.2f} Sbox / 2^{m_res['log2_Ttot_GE']:6.2f} GE "
                      f"| nibs=({det['n1']},{det['n2']}), y={det['y']}")
                attacks.append({"metrics": m_res, "detail": det})

            all_res[key] = {
                "variant": variant,
                "order": order,
                "b1": b1,
                "b2": b2,
                "wall_6r": {
                    "1b_min": p6_1b,
                    "4b_s2_1bit": p6_4b,
                    "8b_s2_1bit": p6_8b,
                    "4b_parity64": p6_4b_par,
                    "8b_parity64": p6_8b_par,
                },
                "attacks": attacks,
            }

    out_path = str(_REPO_ROOT / "specs" / "dsmitm_exact_refined.json")
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
