#!/usr/bin/env python3
"""
Agent 2: Multi-bit matching optimizer for:
  1. 9R Single-Key H-Independent CP-MITM (fig) & CC-MITM (code) on LLBC-128-256!
  2. 8R Single-Key H-Independent CP-MITM (fig & code) Low-Data optimization!
  3. 7R Single-Key H-Independent KP-MITM (fig & code) Low-Data optimization!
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
    B1, B2, sub_empty, sub_union, sub_dim,
    build_disjoint_ks_256, propagate_forward_256, propagate_backward_256
)
from exp2_9r_hunt import propagate_forward_exact_V

def greedy_best_w_bits(fLN, bLN, max_w=24, limit=256):
    """
    Find subsets Y of size w = 1..max_w minimizing max(|Kf(Y)|, |Kb(Y)|).
    Try starting from each of the 64 bits (actually we can sample/check all 64 starts,
    greedily adding the bit that minimizes max(dim(fU), dim(bU)), tie-break by dim(fU)+dim(bU)).
    """
    best_by_w = {}
    # Pre-filter starts: only try starts with minimal initial max(df, db) + a few others
    init_scores = [(max(sub_dim(fLN[y]), sub_dim(bLN[y])), sub_dim(fLN[y]) + sub_dim(bLN[y]), y) for y in range(64)]
    init_scores.sort()
    # Try top 16 starting bits (fast and covers all mod-4 alignments)
    for _, _, start_y in init_scores[:16]:
        cur_Y = [start_y]
        cur_f = fLN[start_y].copy()
        cur_b = bLN[start_y].copy()
        df, db = sub_dim(cur_f), sub_dim(cur_b)
        if 1 not in best_by_w or (max(df, db), df + db) < (max(best_by_w[1][0], best_by_w[1][1]), best_by_w[1][0] + best_by_w[1][1]):
            best_by_w[1] = (df, db, cur_Y[:])
        used = {start_y}
        for w in range(2, max_w + 1):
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
            if max(df, db) >= limit + 16:
                break
            if w not in best_by_w or (max(df, db), df + db) < (max(best_by_w[w][0], best_by_w[w][1]), best_by_w[w][0] + best_by_w[w][1]):
                best_by_w[w] = (df, db, cur_Y[:])
    return best_by_w

def optimize_9r_cp():
    print("======================================================================")
    print("1. 9R SINGLE-KEY H-INDEPENDENT CP-MITM SEARCH (LLBC-128-256)")
    print("======================================================================")
    LO, HI = build_disjoint_ks_256(12)
    bwd9_fig = propagate_backward_256(LO, HI, 9, "fig", 5, fix_RR=False)
    bLN5_fig = bwd9_fig[5][0]

    # Search all 64 start positions for q = 5, 6, 7, 8 on fig order
    for q in (5, 6, 7, 8):
        print(f"\n--- fig order, q={q} (D_max = 2^{q} = {1<<q} CPs, max diffs = {(1<<q)-1}) ---")
        # First rank all 64 start positions by min_y dim(LN5[y])
        cand_starts = []
        for start in range(64):
            bits = [(start + k) % 64 for k in range(q)]
            n5 = len({((b + B1) % 64) // 4 for b in bits})
            n19 = len({((b + B2) % 64) // 4 for b in bits})
            if n5 + n19 <= (4 if q <= 6 else 5):
                fwd = propagate_forward_exact_V(LO, HI, "fig", 6, bits)
                LN5 = fwd[5][0]
                m5 = min(sub_dim(LN5[y]) for y in range(64))
                cand_starts.append((m5, n5 + n19, start, bits, LN5))
        cand_starts.sort(key=lambda x: x[0])
        print(f"  Evaluated {len(cand_starts)} minimal-nibble starts; top 3 min dim(L_5[y]): {[(c[0], c[2]) for c in cand_starts[:3]]}")

        best_valid = None
        for m5, nsum, start, bits, LN5 in cand_starts[:4]:
            by_w = greedy_best_w_bits(LN5, bLN5_fig, max_w=20, limit=256)
            for w, (df, db, Y) in sorted(by_w.items()):
                if df < 256 and db < 256:
                    # Check if D <= 2^q suffices for O(1) surviving pairs: w * (2^q - 1) >= df + db
                    max_match = w * ((1 << q) - 1)
                    if max_match >= df + db:
                        D_req = math.ceil((df + db) / w) + 1
                        logT = math.log2(2.0 ** (df - max(df, db)) + 2.0 ** (db - max(df, db))) + max(df, db)
                        logM = min(df, db)
                        rec = (logT, df, db, w, D_req, logM, start, bits, Y)
                        if best_valid is None or rec[0] < best_valid[0]:
                            best_valid = rec
        if best_valid:
            logT, df, db, w, D_req, logM, start, bits, Y = best_valid
            print(f"  [9R VALID BREAKTHROUGH!] start={start}, w={w} bits of L_5: |Kf|={df}, |Kb|={db}, "
                  f"D={D_req} CP (<= {1<<q}), T=2^{logT:.2f}, M=2^{logM}, Y={Y}")
        else:
            # Show closest miss for the best start
            m5, nsum, start, bits, LN5 = cand_starts[0]
            by_w = greedy_best_w_bits(LN5, bLN5_fig, max_w=16, limit=256)
            print(f"  [9R NO FULL-FILTER HIT for q={q}] Closest trade-offs (start={start}):")
            for w in sorted(by_w.keys()):
                df, db, Y = by_w[w]
                max_match = w * ((1 << q) - 1)
                if w in (1, 2, 4, 6, 8, 10, 12, 16):
                    print(f"    w={w:2d}: |Kf|={df:3d}, |Kb|={db:3d}, df+db={df+db:3d}, max_match={max_match:4d}")

def optimize_7r_kp_and_8r_cp():
    print("\n======================================================================")
    print("2. 7R LOW-DATA KP-MITM OPTIMIZATION (fig & code)")
    print("======================================================================")
    LO, HI = build_disjoint_ks_256(12)
    for order in ("fig", "code"):
        fwd = propagate_forward_256(LO, HI, order, 4, fix_L0=False)
        bwd = propagate_backward_256(LO, HI, 7, order, 4, fix_RR=False)
        fLN3, bLN3 = fwd[3][0], bwd[3][0]
        by_w = greedy_best_w_bits(fLN3, bLN3, max_w=32, limit=256)
        print(f"\n--- 7R KP-MITM ({order}), matching w bits of L_3 ---")
        for w in sorted(by_w.keys()):
            df, db, Y = by_w[w]
            if df < 256 and db < 256:
                D_full = math.ceil((df + db) / w) + 1
                logT = math.log2(2.0 ** (df - max(df, db)) + 2.0 ** (db - max(df, db))) + max(df, db)
                logM = min(df, db)
                if w in (1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24) or df == max(v[0] for v in by_w.values() if v[0] < 256):
                    print(f"  w={w:2d}: |Kf|={df:3d}, |Kb|={db:3d} | D={D_full:3d} KP, T=2^{logT:6.2f}, M=2^{logM:3d}")

    print("\n======================================================================")
    print("3. 8R LOW-DATA CP-MITM OPTIMIZATION (fig & code)")
    print("======================================================================")
    for order in ("fig", "code"):
        bits = [0, 1, 2, 3, 4, 5] # q=6 (64 CPs)
        if order == "fig":
            # Pick best q=6 start
            bits = [1, 2, 3, 4, 5, 6]
        fwd = propagate_forward_exact_V(LO, HI, order, 5, bits)
        bwd = propagate_backward_256(LO, HI, 8, order, 5, fix_RR=False)
        fLN4, bLN4 = fwd[4][0], bwd[4][0]
        by_w = greedy_best_w_bits(fLN4, bLN4, max_w=24, limit=256)
        print(f"\n--- 8R CP-MITM ({order}, q=6, D_max=64 CPs), matching w bits of L_4 ---")
        for w in sorted(by_w.keys()):
            df, db, Y = by_w[w]
            if df < 256 and db < 256:
                D_full = math.ceil((df + db) / w) + 1
                if D_full <= 64:
                    logT = math.log2(2.0 ** (df - max(df, db)) + 2.0 ** (db - max(df, db))) + max(df, db)
                    logM = min(df, db)
                    if w in (6, 7, 8, 10, 12, 16, 20, 24):
                        print(f"  w={w:2d}: |Kf|={df:3d}, |Kb|={db:3d} | D={D_full:3d} CP (<=64), T=2^{logT:6.2f}, M=2^{logM:3d}")

if __name__ == "__main__":
    optimize_9r_cp()
    optimize_7r_kp_and_8r_cp()
