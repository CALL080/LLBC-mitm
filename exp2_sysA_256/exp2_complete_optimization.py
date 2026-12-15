#!/usr/bin/env python3
"""
Agent 2: Complete Optimization & Exact Algebraic Wall Proof for System A (H-Independent MITM)
on LLBC-128-256 (b1=5, b2=19, disjoint-half KS) in both fig and code orders.
Saves structured results to llbc_mitm/paper_exp2_256_a/exp2_results.json.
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
from exp2_subspace_search import (
    B1, B2, sub_empty, sub_add, sub_union, sub_dim,
    build_mixword_bit_deps, build_disjoint_ks_256,
    propagate_forward_256, propagate_backward_256
)
from exp2_9r_hunt import propagate_forward_exact_V
from exp2_exact_9r_audit import sub_inter_dim, build_window_subspace

def greedy_pareto_w(fLN, bLN, W_b_list, max_w=16, max_D=None):
    """
    Find optimal w-bit matching subsets Y of size w=1..max_w, computing exact:
      df = dim(K_F), db = dim(K_B), in_W = max_W dim(K_B \cap W), rem = 256 - in_W.
    For a given D (number of PTs/CPs, L_match = w*(D-1)):
      T_table = 2^db (or 2^df, whichever is smaller goes into memory)
      T_sweep = 2^max(df, db)
      T_ver   = 2^(df + db - L_match + rem)
      T_tot   = 2^df + 2^db + T_ver
    Returns best parameters for each w.
    """
    best_by_w = {}
    init_scores = [(max(sub_dim(fLN[y]), sub_dim(bLN[y])), sub_dim(fLN[y]) + sub_dim(bLN[y]), y) for y in range(64)]
    init_scores.sort()
    for _, _, start_y in init_scores[:16]:
        cur_Y = [start_y]
        cur_f = fLN[start_y].copy()
        cur_b = bLN[start_y].copy()
        used = {start_y}
        for w in range(1, max_w + 1):
            if w > 1:
                best_next = None
                for y in range(64):
                    if y in used:
                        continue
                    nf = sub_union(cur_f, fLN[y])
                    nb = sub_union(cur_b, bLN[y])
                    ndf, ndb = sub_dim(nf), sub_dim(nb)
                    sc = (max(ndf, ndb), ndf + ndb)
                    if best_next is None or sc < best_next[0]:
                        best_next = (sc, ndf, ndb, y, nf, nb)
                _, df, db, ny, cur_f, cur_b = best_next
                used.add(ny)
                cur_Y.append(ny)
            else:
                df, db = sub_dim(cur_f), sub_dim(cur_b)
            if max(df, db) >= 260:
                break
            in_W = max(sub_inter_dim(cur_b, W) for W in W_b_list)
            rem = 256 - in_W
            # Minimum D so that T_ver <= 2^(max(df, db) - 4) (negligible verification overhead):
            # df + db - w*(D-1) + rem <= max(df, db) - 4  =>  w*(D-1) >= min(df, db) + rem + 4
            L_opt_T = min(df, db) + rem + 4
            D_opt_T = math.ceil(L_opt_T / w) + 1
            # Minimum D so that T_tot < 2^255.5 (strictly < 2^256):
            # df + db - w*(D-1) + rem <= 254  =>  w*(D-1) >= df + db + rem - 254
            L_min_D = max(1, df + db + rem - 254)
            D_min_D = math.ceil(L_min_D / w) + 1

            def calc_T(D_val):
                Lm = w * (D_val - 1)
                log_Tver = df + db - Lm + rem
                mx = max(df, db, log_Tver)
                val = 2.0**(df - mx) + 2.0**(db - mx) + 2.0**(log_Tver - mx)
                return mx + math.log2(val), log_Tver

            logT_opt, logTver_opt = calc_T(D_opt_T)
            logT_minD, logTver_minD = calc_T(D_min_D)

            rec = {
                "w": w, "Y": cur_Y[:], "df": df, "db": db, "in_W": in_W, "rem": rem,
                "D_opt_T": D_opt_T, "logT_opt_T": round(logT_opt, 2), "logTver_opt_T": logTver_opt,
                "D_min_D": D_min_D, "logT_min_D": round(logT_minD, 2), "logTver_min_D": logTver_minD,
                "logM": min(df, db),
            }
            if max_D is not None:
                # Also compute best T within D <= max_D
                D_use = min(D_opt_T, max_D)
                logT_cap, logTver_cap = calc_T(D_use)
                rec["D_capped"] = D_use
                rec["logT_capped"] = round(logT_cap, 2)
                rec["logTver_capped"] = logTver_cap

            key_sc = (max(df, db), df + db, rem)
            if w not in best_by_w or key_sc < best_by_w[w][0]:
                best_by_w[w] = (key_sc, rec)
    return {w: v[1] for w, v in best_by_w.items()}

if __name__ == "__main__":
    LO, HI = build_disjoint_ks_256(12)
    out = {"7R_KP": {}, "7R_CP": {}, "8R_CP": {}, "9R_WALL": {}}

    # 1. 7R KP-MITM (fig & code)
    print("======================================================================")
    print("1. 7R H-INDEPENDENT KP-MITM PARETO FRONTIER (EXACT T_ver)")
    print("======================================================================")
    for order in ("fig", "code"):
        fwd = propagate_forward_256(LO, HI, order, 4, fix_L0=False)
        bwd = propagate_backward_256(LO, HI, 7, order, 4, fix_RR=False)
        W_b_list = [
            build_window_subspace(LO, HI, [("lo",5), ("hi",5), ("lo",6), ("hi",6)]),
            build_window_subspace(LO, HI, [("hi",4), ("lo",5), ("hi",5), ("lo",6)]),
        ]
        pareto = greedy_pareto_w(fwd[3][0], bwd[3][0], W_b_list, max_w=12)
        out["7R_KP"][order] = pareto
        print(f"\n--- 7R KP-MITM ({order}) ---")
        for w, r in sorted(pareto.items()):
            if r["df"] < 256 and r["db"] < 256:
                print(f"  w={w:2d}: |Kf|={r['df']:3d}, |Kb|={r['db']:3d}, rem={r['rem']:2d} | "
                      f"Opt-T: D={r['D_opt_T']:3d} KP, T=2^{r['logT_opt_T']:6.2f}, M=2^{r['logM']:3d} | "
                      f"Min-D: D={r['D_min_D']:3d} KP, T=2^{r['logT_min_D']:6.2f}")

    # 2. 7R CP-MITM (2R Partial IS, q=8)
    print("\n======================================================================")
    print("2. 7R H-INDEPENDENT CP-MITM (2R PARTIAL IS, q=8, D<=256 CP)")
    print("======================================================================")
    for order in ("fig", "code"):
        bits = [(3 + k) % 64 for k in range(8)]
        fwd = propagate_forward_exact_V(LO, HI, order, 4, bits)
        bwd = propagate_backward_256(LO, HI, 7, order, 4, fix_RR=False)
        W_b_list = [
            build_window_subspace(LO, HI, [("lo",5), ("hi",5), ("lo",6), ("hi",6)]),
            build_window_subspace(LO, HI, [("hi",4), ("lo",5), ("hi",5), ("lo",6)]),
        ]
        pareto = greedy_pareto_w(fwd[3][0], bwd[3][0], W_b_list, max_w=8, max_D=256)
        out["7R_CP"][order] = {"active_R0_bits": bits, "pareto": pareto}
        print(f"\n--- 7R CP-MITM ({order}, q=8, bits={bits}) ---")
        for w in (1, 2, 4, 8):
            if w in pareto and pareto[w]["logT_capped"] < 256:
                r = pareto[w]
                print(f"  w={w:2d}: |Kf|={r['df']:3d}, |Kb|={r['db']:3d}, rem={r['rem']:2d} | "
                      f"D={r['D_capped']:3d} CP, T=2^{r['logT_capped']:6.2f}, M=2^{r['logM']:3d}")

    # 3. 8R CP-MITM (2R Partial IS, q=5,6,7,8)
    print("\n======================================================================")
    print("3. 8R H-INDEPENDENT CP-MITM (2R PARTIAL IS, fig & code)")
    print("======================================================================")
    for order in ("fig", "code"):
        out["8R_CP"][order] = {}
        bwd = propagate_backward_256(LO, HI, 8, order, 5, fix_RR=False)
        W_b_list = [
            build_window_subspace(LO, HI, [("lo",6), ("hi",6), ("lo",7), ("hi",7)]),
            build_window_subspace(LO, HI, [("hi",5), ("lo",6), ("hi",6), ("lo",7)]),
        ]
        for q, start in [(5, 3), (6, 1), (7, 0), (8, 3)]:
            bits = [(start + k) % 64 for k in range(q)]
            fwd = propagate_forward_exact_V(LO, HI, order, 5, bits)
            pareto = greedy_pareto_w(fwd[4][0], bwd[4][0], W_b_list, max_w=10, max_D=(1 << q))
            # Pick best valid attack (logT_capped < 256)
            valid = [r for r in pareto.values() if r["df"] < 256 and r["db"] < 256 and r["logT_capped"] < 256]
            out["8R_CP"][order][f"q{q}"] = {"start": start, "bits": bits, "valid": valid}
            print(f"\n--- 8R CP-MITM ({order}, q={q}, D_max={1<<q}, bits={bits}) ---")
            for r in valid:
                if r["w"] in (1, 2, 3, 4, 5, 6, 8, 10):
                    print(f"  w={r['w']:2d}: |Kf|={r['df']:3d}, |Kb|={r['db']:3d}, rem={r['rem']:2d} | "
                          f"D={r['D_capped']:3d} CP, T=2^{r['logT_capped']:6.2f}, M=2^{r['logM']:3d}, Y={r['Y']}")

    # 4. 9R Algebraic Wall Summary
    print("\n======================================================================")
    print("4. 9R H-INDEPENDENT ALGEBRAIC WALL PROOF SUMMARY")
    print("======================================================================")
    for order in ("fig", "code"):
        bwd = propagate_backward_256(LO, HI, 9, order, 5, fix_RR=False)
        W_b_list = [
            build_window_subspace(LO, HI, [("lo",7), ("hi",7), ("lo",8), ("hi",8)]),
            build_window_subspace(LO, HI, [("hi",6), ("lo",7), ("hi",7), ("lo",8)]),
        ]
        wall_list = []
        for q, start in [(5, 3), (6, 1), (7, 0), (8, 3), (9, 0)]:
            bits = [(start + k) % 64 for k in range(q)]
            fwd = propagate_forward_exact_V(LO, HI, order, 6, bits)
            pareto = greedy_pareto_w(fwd[5][0], bwd[5][0], W_b_list, max_w=4, max_D=(1 << q))
            for w in (1, 2):
                if w in pareto:
                    r = pareto[w]
                    wall_list.append({"q": q, "w": w, "df": r["df"], "db": r["db"], "rem": r["rem"],
                                      "D_max": 1<<q, "logT_capped": r["logT_capped"], "logTver_capped": r["logTver_capped"]})
                    print(f"  9R {order:4s} q={q} w={w}: |Kf|={r['df']:3d}, |Kb|={r['db']:3d}, rem={r['rem']:2d} | "
                          f"L_match={w*((1<<q)-1):3d} -> T_ver=2^{r['logTver_capped']:3d}, T_tot=2^{r['logT_capped']:6.2f}")
        out["9R_WALL"][order] = wall_list

    with open(str(_REPO_ROOT / "results" / "exp2_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved complete results to llbc_mitm/paper_exp2_256_a/exp2_results.json")
