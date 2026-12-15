#!/usr/bin/env python3
"""
Fast structural diagnostics for LLBC-128-128 & LLBC-128-256:
1. Exact bit-level dependency propagation of (K_odd, K_even) and individual key bits forward/backward.
2. Exact full-diffusion round R_f (state-to-state and key-to-state) for both fig and code orders.
3. Exact key-schedule invariant subspaces, periods, and zero-subkey counts over 20 rounds.
"""
import numpy as np
from llbc_core import G_func, build_mat64, gf2_rank, rotl64, MASK64

def build_mixword_deps(b1, b2):
    """For each output bit y in 0..63 of MixWord(ML, MR), return (ml_nibbles_set, mr_nibbles_set)."""
    # A = L^{2b1+b2} ^ L^{b1+2b2} ^ L^{2b1+2b2}
    # B = I ^ L^{b1+b2} ^ L^{2b1+b2} ^ L^{2b1+2b2}
    a_shifts = [(2*b1+b2)%64, (b1+2*b2)%64, (2*b1+2*b2)%64]
    b_shifts = [0, (b1+b2)%64, (2*b1 + b2)%64, (2*b1+2*b2)%64]
    deps_ml = []
    deps_mr = []
    for y in range(64):
        # y = (x + s) % 64  =>  x = (y - s) % 64
        ml_nibs = set(((y - s) % 64) // 4 for s in a_shifts)
        mr_nibs = set(((y - s) % 64) // 4 for s in b_shifts)
        deps_ml.append(ml_nibs)
        deps_mr.append(mr_nibs)
    return deps_ml, deps_mr

def nibble_input_bits(nib, shift):
    """Input bits to rotl64(X, shift) that land in nibble `nib` (bits 4*nib..4*nib+3)."""
    return set((4*nib + k - shift) % 64 for k in range(4))

def analyze_diffusion(b1, b2, order="fig"):
    deps_ml, deps_mr = build_mixword_deps(b1, b2)
    # Precompute for each output bit y of MixWord:
    # which bits of L and T affect MixWord[y]
    mw_L_bits = [set() for _ in range(64)]
    mw_T_bits = [set() for _ in range(64)]
    for y in range(64):
        if order == "fig":
            # ML = S2(T <<< b2), MR = S1(L <<< b1)
            for nib in deps_ml[y]:
                mw_T_bits[y] |= nibble_input_bits(nib, b2)
            for nib in deps_mr[y]:
                mw_L_bits[y] |= nibble_input_bits(nib, b1)
        else:
            # ML = S1(L <<< b1), MR = S2(T <<< b2)
            for nib in deps_ml[y]:
                mw_L_bits[y] |= nibble_input_bits(nib, b1)
            for nib in deps_mr[y]:
                mw_T_bits[y] |= nibble_input_bits(nib, b2)

    # 1. State-to-state forward diffusion from single bit in L0 or R0
    for src_name, init_L, init_R in [("L0[0]", {0}, set()), ("R0[0]", set(), {0})]:
        depL = [set([i]) if i in init_L else set() for i in range(64)]
        depR = [set([i]) if i in init_R else set() for i in range(64)]
        counts = []
        for r in range(1, 6):
            # T = L ^ hi ^ rc -> same state dep as L
            depT = [s.copy() for s in depL]
            newR = depT
            newL = [set() for _ in range(64)]
            for y in range(64):
                s = set(depR[y])
                for b in mw_L_bits[y]:
                    s |= depL[b]
                for b in mw_T_bits[y]:
                    s |= depT[b]
                newL[y] = s
            depL, depR = newL, newR
            cntL = sum(1 for s in depL if s)
            cntR = sum(1 for s in depR if s)
            counts.append((r, cntL, cntR))
        print(f"  State diff ({b1},{b2}) {order} from {src_name}: " +
              ", ".join(f"R{r}:(L={cL},R={cR})" for r, cL, cR in counts))

    # 2. Key-half (odd vs even) dependency forward from (L0, R0) known
    # Each round t uses lo_t = K_t, hi_t = K_{t+1}.
    # Odd bits of K_t: bits 16..31, 48..63. Even bits of K_t: bits 0..15, 32..47.
    odd_bits = set(range(16, 32)) | set(range(48, 64))
    even_bits = set(range(0, 16)) | set(range(32, 48))

    for tag, active_kbits in [("K_odd(64b)", odd_bits), ("K_even(64b)", even_bits), ("K_single_bit0", {0})]:
        # Forward: L0, R0 known (no dep)
        depL = [False]*64
        depR = [False]*64
        fwd_res = []
        for r in range(1, 7):
            # Round t = r-1: T = L ^ K_r ^ rc; L_next = R ^ K_{r-1} ^ MW(L, T)
            depT = [depL[i] or (i in active_kbits) for i in range(64)]
            newR = depT
            newL = [False]*64
            for y in range(64):
                d = depR[y] or (y in active_kbits)
                if not d:
                    for b in mw_L_bits[y]:
                        if depL[b]:
                            d = True; break
                if not d:
                    for b in mw_T_bits[y]:
                        if depT[b]:
                            d = True; break
                newL[y] = d
            depL, depR = newL, newR
            fwd_res.append((r, sum(not x for x in depL), sum(not x for x in depR)))
        print(f"  FWD free-of-{tag} ({b1},{b2}) {order}: " +
              ", ".join(f"R{r}:(L_free={cL},R_free={cR})" for r, cL, cR in fwd_res))

        # Backward: L_end, R_end known (no dep)
        # T = R_next; L = T ^ K_{t+1} ^ rc; R = L_next ^ K_t ^ MW(L, T)
        depL = [False]*64
        depR = [False]*64
        bwd_res = []
        for r in range(1, 7):
            depT = depR[:]
            prevL = [depT[i] or (i in active_kbits) for i in range(64)]
            prevR = [False]*64
            for y in range(64):
                d = depL[y] or (y in active_kbits)
                if not d:
                    for b in mw_L_bits[y]:
                        if prevL[b]:
                            d = True; break
                if not d:
                    for b in mw_T_bits[y]:
                        if depT[b]:
                            d = True; break
                prevR[y] = d
            depL, depR = prevL, prevR
            bwd_res.append((r, sum(not x for x in depL), sum(not x for x in depR)))
        print(f"  BWD free-of-{tag} ({b1},{b2}) {order}: " +
              ", ".join(f"R{r}:(L_free={cL},R_free={cR})" for r, cL, cR in bwd_res))

def analyze_key_schedule_subspaces():
    print("\n=== Key Schedule Subspace & Related-Key Zero-Subkey Analysis ===")
    MG = build_mat64(G_func)
    MG2 = (MG @ MG) % 2
    MKS = np.zeros((128, 128), dtype=np.uint8)
    MKS[:64, 64:] = np.eye(64, dtype=np.uint8)
    MKS[64:, :64] = np.eye(64, dtype=np.uint8)
    MKS[64:, 64:] = MG2

    # Compute MKS^t for t=0..25
    # K_t = P_t @ [K0; K1] where P_t is top 64 rows of MKS^t
    P = []
    cur = np.eye(128, dtype=np.uint8)
    for t in range(41):
        P.append(cur[:64, :].copy())
        cur = (MKS @ cur) % 2

    # Check K_20 when K0=0 vs general (K0, K1)
    # Since nullity(dK1 -> dK_20) = 64, P[20][:, 64:] is ZERO!
    print("Is P[20][:, 64:] all zero?", np.all(P[20][:, 64:] == 0))
    print("Is P[20][:, :64] == I_64?", np.array_equal(P[20][:, :64], np.eye(64, dtype=np.uint8)))
    print("Is P[21][:, 64:] == I_64?", np.array_equal(P[21][:, 64:], np.eye(64, dtype=np.uint8)))
    print("Is P[21][:, :64] all zero?", np.all(P[21][:, :64] == 0))
    # What IS (P[20], P[21])?
    print("rank(P[20][:, :64] ^ I):", gf2_rank((P[20][:, :64] ^ np.eye(64, dtype=np.uint8)) % 2))
    print("rank(P[21][:, 64:] ^ I):", gf2_rank((P[21][:, 64:] ^ np.eye(64, dtype=np.uint8)) % 2))
    print("rank(P[21][:, :64]):", gf2_rank(P[21][:, :64]))

    # Check if MKS^20 == I? Earlier we saw period=40, so MKS^20 != I! Let's inspect MKS^20!
    M20 = np.vstack([P[20], P[21]])
    diff20 = (M20 ^ np.eye(128, dtype=np.uint8)) % 2
    print("rank(MKS^20 ^ I):", gf2_rank(diff20))
    # Check eigenvalues/fixed points of MKS^t for t=1..40!
    for t in [1, 2, 3, 4, 5, 8, 10, 15, 20, 40]:
        Mt = np.vstack([P[t], P[(t+1)%40 if t<40 else 1]]) if t < 40 else np.eye(128, dtype=np.uint8)
        if t < 40:
            null_fix = 128 - gf2_rank((Mt ^ np.eye(128, dtype=np.uint8)) % 2)
            print(f"  dim ker(MKS^{t} - I) [exact {t}-round periodic key diffs]: {null_fix}")

    # Check for each subset of rounds: can we have dK_t = 0 at multiple rounds?
    # Specifically, for dK_0 = 0, dK_20 = 0 is ALWAYS true for ALL 2^64 choices of dK_1!
    # What about dK_0 = 0 AND dK_5 = 0 AND dK_10 = 0 AND dK_15 = 0 AND dK_20 = 0?
    for rounds_zero in [
        [0, 5], [0, 10], [0, 15], [0, 20],
        [0, 5, 10], [0, 5, 10, 15, 20],
        [0, 10, 20], [5, 10, 15], [0, 4, 8], [0, 6, 12],
        [0, 2, 4], [0, 3, 6], [0, 1, 20],
    ]:
        Mstack = np.vstack([P[r] for r in rounds_zero])
        dim_ker = 128 - gf2_rank(Mstack)
        if dim_ker > 0:
            print(f"  Zero subkeys at {rounds_zero}: dim = {dim_ker} (2^{dim_ker} key diffs!)")

    # Check 1-bit-periodic (all-ones in each 16-bit word) subspace!
    # Basis: 4 words in K0, 4 words in K1 -> 8 bits
    basis = []
    for k_idx in range(2):
        for w in range(4):
            vec = np.zeros(128, dtype=np.uint8)
            for b in range(16):
                vec[k_idx*64 + w*16 + b] = 1
            basis.append(vec)
    print("\n  Testing 16-bit-constant key diffs (all-ones words):")
    for mask in range(1, 256):
        v = np.zeros(128, dtype=np.uint8)
        for i in range(8):
            if (mask >> i) & 1:
                v ^= basis[i]
        # Count how many K_t (t=0..20) are 0
        zeros = [t for t in range(21) if not np.any((P[t] @ v) % 2)]
        if len(zeros) >= 5:
            # Also check period
            w_desc = bin(mask)[2:].zfill(8)
            print(f"    mask={w_desc}: {len(zeros)} zero subkeys at t={zeros}")
            break

    # Check ALL 256 masks for max zero subkeys in t=0..20
    best_z = 0
    best_masks = []
    for mask in range(1, 256):
        v = np.zeros(128, dtype=np.uint8)
        for i in range(8):
            if (mask >> i) & 1:
                v ^= basis[i]
        zeros = [t for t in range(21) if not np.any((P[t] @ v) % 2)]
        if len(zeros) > best_z:
            best_z = len(zeros)
            best_masks = [(mask, zeros)]
        elif len(zeros) == best_z:
            best_masks.append((mask, zeros))
    print(f"  Max zero subkeys in 16-bit-const subspace (t=0..20): {best_z}, examples: {best_masks[:4]}")

if __name__ == "__main__":
    print("=== Diffusion & Key-Half Dependency ===")
    for b1, b2 in [(3, 19), (5, 19)]:
        for order in ("fig", "code"):
            analyze_diffusion(b1, b2, order)
    analyze_key_schedule_subspaces()
