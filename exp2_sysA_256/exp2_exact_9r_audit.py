#!/usr/bin/env python3
"""
Agent 2: Exact Audit of 9R CP-MITM (fig) & 9R CC-MITM (code), plus exact bijection-window
intersection dim(K_B \cap W_256) and non-contiguous q-bit subset optimization!
"""
import sys
import math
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
from exp2_cp_2r_is_search import S1_ANF, S2_ANF
from exp2_9r_hunt import propagate_forward_exact_V

def sub_inter_dim(b1, b2):
    return len(b1) + len(b2) - len(sub_union(b1, b2))

def build_window_subspace(LO, HI, rounds_lo_hi):
    """Build GF(2) subspace spanned by specified (kind, r) 64-bit subkey halves."""
    W = sub_empty()
    for kind, r in rounds_lo_hi:
        arr = LO[r] if kind == "lo" else HI[r]
        for v in arr:
            sub_add(W, v)
    return W

def propagate_backward_exact_V(LO, HI, total_R, order, max_bwd, active_LR_bits):
    """
    Exact backward (V, N, L) propagation for CC-MITM 2R+ Partial IS:
    R_R = const, L_R varies ONLY on active_LR_bits.
    Round R-1 backward:
      T_{R-1} = R_R (constant!)
      L_{R-1} = R_R ^ hi_{R-1} ^ RC_{R-1} = c_L (constant, absorbed into LO[R-2] later!)
      MW_{R-1} = constant
      R_{R-1}[i] = L_R[i] ^ c_R[i] (varies iff i in active_LR_bits; c_R represented by LO[R-1])
    """
    ml_bits, mr_bits = build_mixword_bit_deps(B1, B2)
    act_set = set(active_LR_bits)

    def apply_sbox_general_V(sN, sL, sV, rot, sbox_anf):
        out_N = [None] * 64
        out_L = [0] * 64
        out_V = [False] * 64
        for nib in range(16):
            in_idxs = [(4 * nib + k - rot) % 64 for k in range(4)]
            v_mask = 0
            for v in range(4):
                if sV[in_idxs[v]]:
                    v_mask |= (1 << v)
            for out_bit in range(4):
                anf = sbox_anf[out_bit]
                varies = any(anf[m] and (m & v_mask) for m in range(16))
                if not varies:
                    out_N[4 * nib + out_bit] = sub_empty()
                    out_L[4 * nib + out_bit] = 0
                    out_V[4 * nib + out_bit] = False
                    continue
                out_V[4 * nib + out_bit] = True
                bn = sub_empty()
                bl = 0
                for u in range(4):
                    idx = in_idxs[u]
                    mult_v = any(anf[m] and (m & (1 << u)) and ((m & ~(1 << u)) & v_mask) for m in range(16))
                    lin_u = bool(anf[1 << u])
                    if mult_v:
                        for vec in sN[idx].values():
                            sub_add(bn, vec)
                        if sL[idx]:
                            sub_add(bn, sL[idx])
                    elif lin_u and sV[idx]:
                        for vec in sN[idx].values():
                            sub_add(bn, vec)
                        bl ^= sL[idx]
                out_N[4 * nib + out_bit] = bn
                out_L[4 * nib + out_bit] = bl
        return out_N, out_L, out_V

    # State at r = total_R - 1
    t0 = total_R - 1
    LN = [sub_empty() for _ in range(64)]
    LL = [0] * 64
    LV = [False] * 64
    RN = [sub_empty() for _ in range(64)]
    RL = [LO[t0][i] for i in range(64)]
    RV = [i in act_set for i in range(64)]

    history = {}
    for step in range(1, max_bwd):
        t = total_R - 1 - step
        TN = [s.copy() for s in RN]
        TL = RL[:]
        TV = RV[:]

        prev_LN = [s.copy() for s in TN]
        prev_LL = [TL[i] ^ HI[t][i] for i in range(64)]
        prev_LV = TV[:]

        if order == "fig":
            MLN, MLL, MLV = apply_sbox_general_V(TN, TL, TV, B2, S2_ANF)
            MRN, MRL, MRV = apply_sbox_general_V(prev_LN, prev_LL, prev_LV, B1, S1_ANF)
        else:
            MLN, MLL, MLV = apply_sbox_general_V(prev_LN, prev_LL, prev_LV, B1, S1_ANF)
            MRN, MRL, MRV = apply_sbox_general_V(TN, TL, TV, B2, S2_ANF)

        prev_RN, prev_RL, prev_RV = [], [], []
        for y in range(64):
            ny = LN[y].copy() if LV[y] else sub_empty()
            ly = LO[t][y]
            vy = LV[y]
            for idx in ml_bits[y]:
                ny = sub_union(ny, MLN[idx])
                vy = vy or MLV[idx]
            for idx in mr_bits[y]:
                ny = sub_union(ny, MRN[idx])
                vy = vy or MRV[idx]
            prev_RN.append(ny)
            prev_RL.append(ly)
            prev_RV.append(vy)

        LN, LL, LV = prev_LN, prev_LL, prev_LV
        RN, RL, RV = prev_RN, prev_RL, prev_RV
        history[t] = (LN, LL, LV, RN, RL, RV)
    return history

if __name__ == "__main__":
    LO, HI = build_disjoint_ks_256(12)

    print("=== 1. EXACT BIJECTION-WINDOW INTERSECTION FOR 4-ROUND CHUNKS ===")
    # Forward 3 rounds (L_3[y] in 7R KP, or L_4[y] in 9R CC):
    # Wait: in 9R CC-MITM, forward goes r=0 -> r=4 (L_4[y] uses 4 rounds? No, r=0->1->2->3->4 is 4 rounds, wait:
    # in 7R KP, L_3[y] is 3 rounds forward (r=0,1,2) and 4 rounds backward (r=6,5,4,3 -> L_3[y] uses r=6,5,4 -> R_4 -> L_3)!
    # Let's check exact subkey breakdown of fwd L_3[0] (3 fwd rounds) and bwd L_5[0] from R=9 (4 bwd rounds)!
    for order in ("fig", "code"):
        fwd = propagate_forward_256(LO, HI, order, 4, fix_L0=False)
        bwd9 = propagate_backward_256(LO, HI, 9, order, 5, fix_RR=False)
        f3 = fwd[3][0][0]   # L_3[0] forward (3 rounds: 0,1,2)
        b5 = bwd9[5][0][0]  # L_5[0] backward from R=9 (4 rounds: 8,7,6,5; L_5 = R_6 ^ hi_5 ^ RC_5)

        # 256-bit bijection windows:
        # Any 4 consecutive 64-bit halves: (lo_r, hi_r, lo_{r+1}, hi_{r+1}) or (hi_r, lo_{r+1}, hi_{r+1}, lo_{r+2})
        W_f_01 = build_window_subspace(LO, HI, [("lo",0), ("hi",0), ("lo",1), ("hi",1)])
        W_f_012 = build_window_subspace(LO, HI, [("hi",0), ("lo",1), ("hi",1), ("lo",2)])
        W_b_78 = build_window_subspace(LO, HI, [("lo",7), ("hi",7), ("lo",8), ("hi",8)])
        W_b_678 = build_window_subspace(LO, HI, [("hi",6), ("lo",7), ("hi",7), ("lo",8)])

        print(f"\nOrder: {order}")
        print(f"  Forward L_3[0]: dim={sub_dim(f3)}")
        print(f"    inter with (lo0,hi0,lo1,hi1) [256b]: {sub_inter_dim(f3, W_f_01)} -> unknown in W = {256 - sub_inter_dim(f3, W_f_01)}")
        print(f"    inter with (hi0,lo1,hi1,lo2) [256b]: {sub_inter_dim(f3, W_f_012)} -> unknown in W = {256 - sub_inter_dim(f3, W_f_012)}")
        # Check which subkeys appear in f3
        for kind, r in [("lo",0),("hi",0),("lo",1),("hi",1),("lo",2),("hi",2)]:
            W1 = build_window_subspace(LO, HI, [(kind, r)])
            # Wait: also check how much of f3 is outside all other subkeys
            pass
        print(f"  Backward L_5[0] (from R=9): dim={sub_dim(b5)}")
        print(f"    inter with (lo7,hi7,lo8,hi8) [256b]: {sub_inter_dim(b5, W_b_78)} -> unknown in W = {256 - sub_inter_dim(b5, W_b_78)}")
        print(f"    inter with (hi6,lo7,hi7,lo8) [256b]: {sub_inter_dim(b5, W_b_678)} -> unknown in W = {256 - sub_inter_dim(b5, W_b_678)}")

    print("\n=== 2. 9R CP-MITM (fig) & 9R CC-MITM (code) EXACT T_VERIFY CHECK ===")
    # Check 9R CP-MITM (fig, q=8, start=3)
    bits_q8 = [(3 + k) % 64 for k in range(8)]
    fwd_fig = propagate_forward_exact_V(LO, HI, "fig", 6, bits_q8)
    bwd9_fig = propagate_backward_256(LO, HI, 9, "fig", 5, fix_RR=False)
    W_b_678 = build_window_subspace(LO, HI, [("hi",6), ("lo",7), ("hi",7), ("lo",8)])
    W_b_78 = build_window_subspace(LO, HI, [("lo",7), ("hi",7), ("lo",8), ("hi",8)])
    best_fig = None
    for y in range(64):
        f_sub = fwd_fig[5][0][y]
        b_sub = bwd9_fig[5][0][y]
        df, db = sub_dim(f_sub), sub_dim(b_sub)
        # Best 256-bit window for K_B:
        in_W = max(sub_inter_dim(b_sub, W_b_78), sub_inter_dim(b_sub, W_b_678))
        rem_bits = 256 - in_W
        # With D = 256 CPs, L_match = 255 bits
        log_surv = df + db - 255
        log_Tver = log_surv + rem_bits
        log_Ttot = math.log2(2.0**(df - max(df, log_Tver)) + 2.0**(log_Tver - max(df, log_Tver))) + max(df, log_Tver)
        if best_fig is None or log_Ttot < best_fig[0]:
            best_fig = (log_Ttot, y, df, db, in_W, rem_bits, log_surv, log_Tver)
    print(f"  9R CP-MITM (fig, q=8, start=3): best y={best_fig[1]} | |Kf|={best_fig[2]}, |Kb|={best_fig[3]}, "
          f"in_W256={best_fig[4]} (rem={best_fig[5]}b) | surv=2^{best_fig[6]}, T_ver=2^{best_fig[7]}, T_tot=2^{best_fig[0]:.2f}")

    # Check 9R CC-MITM (code, q=8) matching at R_4[y] (5 bwd rounds r=8,7,6,5,4 -> R_4, 4 fwd rounds r=0,1,2,3 -> R_4)
    # Wait: forward R_4 = L_3 ^ hi_3 ^ RC_3 -> dim(N(R_4)) = dim(N(L_3)) = 212 bits!!
    fwd_code = propagate_forward_256(LO, HI, "code", 5, fix_L0=False)
    W_f_01 = build_window_subspace(LO, HI, [("lo",0), ("hi",0), ("lo",1), ("hi",1)])
    W_f_012 = build_window_subspace(LO, HI, [("hi",0), ("lo",1), ("hi",1), ("lo",2)])
    best_code = None
    for start in range(64):
        bits = [(start + k) % 64 for k in range(8)]
        n5 = len({((b + B1) % 64) // 4 for b in bits})
        n19 = len({((b + B2) % 64) // 4 for b in bits})
        if n5 + n19 > 5:
            continue
        bwd_cc = propagate_backward_exact_V(LO, HI, 9, "code", 6, bits)
        # Match at R_4[y]: fwd_code[4][2][y] (RN4) vs bwd_cc[4][3][y] (RN4)
        for y in range(64):
            f_sub = fwd_code[4][2][y]
            b_sub = bwd_cc[4][3][y]
            df, db = sub_dim(f_sub), sub_dim(b_sub)
            in_W = max(sub_inter_dim(f_sub, W_f_01), sub_inter_dim(f_sub, W_f_012))
            rem_bits = 256 - in_W
            log_surv = df + db - 255
            log_Tver = log_surv + rem_bits
            log_Ttot = math.log2(2.0**(db - max(db, log_Tver)) + 2.0**(log_Tver - max(db, log_Tver))) + max(db, log_Tver)
            if best_code is None or log_Ttot < best_code[0]:
                best_code = (log_Ttot, start, y, df, db, in_W, rem_bits, log_surv, log_Tver)
    print(f"  9R CC-MITM (code, q=8): best start={best_code[1]}, y={best_code[2]} | |Kf|={best_code[3]} (in_W={best_code[5]}, rem={best_code[6]}b), "
          f"|Kb|={best_code[4]} | surv=2^{best_code[7]}, T_ver=2^{best_code[8]}, T_tot=2^{best_code[0]:.2f}")
