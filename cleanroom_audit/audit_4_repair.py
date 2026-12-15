"""
Agent 7 (Blinded Zero-Import Referee) - Audit 4: Agent 6 Zero-GE Repair
Independently verifies (7, 45) diffusion + G'_wire64_s7 + H'_wire128_s7
strictly using cleanroom_llbc.py (zero explorer imports).
"""

import json
import os
from cleanroom_llbc import (
    MASK64, MASK128, MASK16, S1, S2,
    rotl64, rotl16, rotl128,
    mixword_A, mixword_B, G_func
)


def gf2_rank(rows, nbits):
    """Gaussian elimination rank of a list of integer bit-vectors over GF(2)."""
    basis = {}
    for v in rows:
        x = v
        while x:
            msb = x.bit_length() - 1
            if msb in basis:
                x ^= basis[msb]
            else:
                basis[msb] = x
                break
    return len(basis)


def gf2_mat_mul(A, B, n):
    """Multiply n x n GF(2) matrices (list of n row-ints, MSB-first or LSB-first consistent)."""
    # Row i of A has bit j = A[i][j] (using bit j = (row >> j) & 1)
    # Row i of A*B is XOR of B[j] for all j where (A[i] >> j) & 1 == 1
    out = [0] * n
    for i in range(n):
        acc = 0
        row = A[i]
        while row:
            lsb = row & -row
            j = lsb.bit_length() - 1
            acc ^= B[j]
            row ^= lsb
        out[i] = acc
    return out


def gf2_mat_add(A, B):
    return [a ^ b for a, b in zip(A, B)]


def gf2_mat_from_func(fn, n):
    """
    Build n x n GF(2) matrix M such that for column vector x (bit j = (x >> j) & 1),
    y = fn(x) has bit i = parity(M[i] & x).
    """
    cols = [fn(1 << j) for j in range(n)]
    M = [0] * n
    for i in range(n):
        row = 0
        for j in range(n):
            if (cols[j] >> i) & 1:
                row |= (1 << j)
        M[i] = row
    return M


def gf2_eye(n):
    return [1 << i for i in range(n)]


def gf2_submatrix_rank(M, row_indices, col_indices):
    rows = []
    for r in row_indices:
        v = 0
        for ci, c in enumerate(col_indices):
            if (M[r] >> c) & 1:
                v |= (1 << ci)
        rows.append(v)
    return gf2_rank(rows, len(col_indices))


def mixword_ranks(b1, b2):
    """Compute GF(2) ranks of A, B, and A^B for MixWord(b1, b2)."""
    cols_A = [mixword_A(1 << j, b1, b2) for j in range(64)]
    cols_B = [mixword_B(1 << j, b1, b2) for j in range(64)]
    cols_AB = [a ^ b for a, b in zip(cols_A, cols_B)]
    return (gf2_rank(cols_A, 64), gf2_rank(cols_B, 64), gf2_rank(cols_AB, 64))


def sbox_bit_deps(sbox):
    """
    For a 4-bit S-box (MSB-first bit 0..3), return list of 4 masks (4-bit)
    where mask[out_b] has bit in_b set iff out_b algebraically depends on in_b.
    Bit indexing: 0=MSB (val>>3), 3=LSB (val>>0).
    """
    deps = []
    for ob in range(4):
        shift_o = 3 - ob
        mask = 0
        for ib in range(4):
            shift_i = 3 - ib
            dep = False
            for x in range(16):
                y0 = (sbox[x] >> shift_o) & 1
                y1 = (sbox[x ^ (1 << shift_i)] >> shift_o) & 1
                if y0 != y1:
                    dep = True
                    break
            if dep:
                mask |= (1 << ib)
        deps.append(mask)
    return deps


def linear_bit_taps(fn):
    """
    For a linear 64-bit function fn, return list of 64 lists of input bit positions
    (MSB-first 0..63) that each output bit pos depends on.
    """
    # Input pos p corresponds to bit (63 - p)
    cols = [fn(1 << (63 - p)) for p in range(64)]
    taps = [[] for _ in range(64)]
    for p in range(64):
        c = cols[p]
        for out_p in range(64):
            if (c >> (63 - out_p)) & 1:
                taps[out_p].append(p)
    return taps


def compute_diffusion(b1, b2, order, direction="fwd", max_r=6, exact_sbox=True):
    """
    Exact bit-level dependency propagation for LLBC (128-bit state: L[0..63], R[64..127]).
    Returns dict with Rf, min_bits_by_round, max_bits_by_round.
    """
    s1_deps = sbox_bit_deps(S1) if exact_sbox else [0xF] * 4
    s2_deps = sbox_bit_deps(S2) if exact_sbox else [0xF] * 4

    taps_A = linear_bit_taps(lambda x: mixword_A(x, b1, b2))
    taps_B = linear_bit_taps(lambda x: mixword_B(x, b1, b2))

    # Initial dependency sets: bit i depends on {i}
    L_dep = [1 << i for i in range(64)]
    R_dep = [1 << (64 + i) for i in range(64)]

    min_by_r = {}
    Rf = None

    for r in range(1, max_r + 1):
        # Forward: T = L (mod key), F = MixWord(ML, MR), L_next = F ^ R, R_next = T
        # Backward: T = R_next, L = T (mod key), F = MixWord(ML, MR), R = L_next ^ F
        # Note: in backward, the branch feeding F is R_next (instead of L) and XOR target is L_next!
        if direction == "fwd":
            src = L_dep
            xor_tgt = R_dep
        else:
            src = R_dep
            xor_tgt = L_dep

        # L' = S1(src <<< b1), L'' = S2(src <<< b2)
        # In MSB-first indexing, bit p of (x <<< s) is bit (p + s) % 64 of x.
        rot_b1 = [src[(p + b1) % 64] for p in range(64)]
        rot_b2 = [src[(p + b2) % 64] for p in range(64)]

        lp_dep = [0] * 64
        lpp_dep = [0] * 64
        for nib in range(16):
            base = 4 * nib
            for ob in range(4):
                m1 = s1_deps[ob]
                acc1 = 0
                for ib in range(4):
                    if (m1 >> ib) & 1:
                        acc1 |= rot_b1[base + ib]
                lp_dep[base + ob] = acc1

                m2 = s2_deps[ob]
                acc2 = 0
                for ib in range(4):
                    if (m2 >> ib) & 1:
                        acc2 |= rot_b2[base + ib]
                lpp_dep[base + ob] = acc2

        if order == "fig":
            ml_dep, mr_dep = lpp_dep, lp_dep
        else:
            ml_dep, mr_dep = lp_dep, lpp_dep

        F_dep = [0] * 64
        for p in range(64):
            acc = 0
            for q in taps_A[p]:
                acc |= ml_dep[q]
            for q in taps_B[p]:
                acc |= mr_dep[q]
            F_dep[p] = acc

        if direction == "fwd":
            L_next = [F_dep[p] | xor_tgt[p] for p in range(64)]
            R_next = list(src)
            L_dep, R_dep = L_next, R_next
        else:
            L_prev = list(src)
            R_prev = [F_dep[p] | xor_tgt[p] for p in range(64)]
            L_dep, R_dep = L_prev, R_prev

        counts = [m.bit_count() for m in L_dep] + [m.bit_count() for m in R_dep]
        min_c = min(counts)
        min_by_r[r] = min_c
        if Rf is None and min_c == 128:
            Rf = r

    return {"Rf": Rf, "min_bits_by_round": min_by_r}


def G_swap(x: int) -> int:
    w0 = (x >> 48) & MASK16
    w1 = (x >> 32) & MASK16
    w2 = (x >> 16) & MASK16
    w3 = x & MASK16
    r0 = rotl16(w0, 3)
    r1 = rotl16(w1, 1)
    return ((r0 ^ w3) << 48) | ((r1 ^ w2) << 32) | (r0 << 16) | r1


def G_wire64_s7(x: int) -> int:
    return rotl64(G_swap(x), 7)


def H_wire128_s7(x: int) -> int:
    # W1..W8 MSB-first 16-bit words
    w = [(x >> (112 - 16 * i)) & MASK16 for i in range(8)]
    y0 = rotl16(w[0], 3) ^ rotl16(w[7], 5)
    y1 = rotl16(w[1], 1) ^ rotl16(w[6], 7)
    y2 = rotl16(w[2], 5) ^ rotl16(w[5], 11)
    y3 = rotl16(w[3], 7) ^ rotl16(w[4], 13)
    y4 = rotl16(w[1], 1)
    y5 = rotl16(w[2], 5)
    y6 = rotl16(w[3], 7)
    y7 = rotl16(w[0], 3)
    res = (
        (y0 << 112) | (y1 << 96) | (y2 << 80) | (y3 << 64) |
        (y4 << 48) | (y5 << 32) | (y6 << 16) | y7
    )
    return rotl128(res, 7)


def analyze_ks_linear_map(name, fn, nbits, max_t=20, max_period=1000):
    M = gf2_mat_from_func(fn, nbits)
    M2 = gf2_mat_mul(M, M, nbits)
    rank_1 = gf2_rank(M, nbits)
    rank_2 = gf2_rank(M2, nbits)

    if nbits == 64:
        # Even/odd 16-bit word pairs: (w1,w3) vs (w2,w4)
        hi_idx = list(range(16, 32)) + list(range(48, 64))
        lo_idx = list(range(0, 16)) + list(range(32, 48))
        cross_basis = "even_odd_16bit_word_pairs"
    else:
        half = nbits // 2
        hi_idx = list(range(half, nbits))
        lo_idx = list(range(0, half))
        cross_basis = "64bit_halves"
    cross_1 = [
        gf2_submatrix_rank(M, hi_idx, lo_idx),
        gf2_submatrix_rank(M, lo_idx, hi_idx),
    ]
    cross_2 = [
        gf2_submatrix_rank(M2, hi_idx, lo_idx),
        gf2_submatrix_rank(M2, lo_idx, hi_idx),
    ]

    # Rot(-4) commutator ker dim: dim ker(M2 * R - R * M2) where R = rotr(x, 4)
    if nbits == 64:
        R_mat = gf2_mat_from_func(lambda x: rotl64(x, 60), 64)
    else:
        R_mat = gf2_mat_from_func(lambda x: rotl128(x, 124), 128)
    comm = gf2_mat_add(gf2_mat_mul(M2, R_mat, nbits), gf2_mat_mul(R_mat, M2, nbits))
    rot4_comm_ker = nbits - gf2_rank(comm, nbits)

    # Companion recurrence: K_{t+1} = M2 * K_t ^ K_{t-1}
    # With dK_0 = 0, dK_1 = I -> track A_t where dK_t = A_t * dK_1
    I = gf2_eye(nbits)
    Z = [0] * nbits
    A_prev = Z
    A_curr = I
    nullities = {}
    for t in range(1, max_t + 1):
        if t == 1:
            At = I
        else:
            At = gf2_mat_add(gf2_mat_mul(M2, A_curr, nbits), A_prev)
            A_prev, A_curr = A_curr, At
        nul = nbits - gf2_rank(At, nbits)
        if nul > 0:
            nullities[str(t)] = nul

    # Companion matrix period: state (X, Y) -> (Y, X ^ M2*Y)
    # Period is smallest p >= 1 where (A_{p}, A_{p+1}) == (0, I) AND (B_{p}, B_{p+1}) == (I, 0)
    # Equivalently, since B_p = A_{p-1}, smallest p >= 1 with A_p == 0 and A_{p+1} == I (and A_{p-1} == I).
    A_p_minus_1 = I  # t=1
    A_p = M2         # t=2
    period = f">{max_period}"
    # Check p=1..max_period:
    # Start at t=0: A_0 = Z, A_1 = I.
    # For step p >= 1: advance (A_{p-1}, A_p) -> (A_p, A_{p+1})
    u, v = Z, I
    for p in range(1, max_period + 1):
        w = gf2_mat_add(gf2_mat_mul(M2, v, nbits), u)
        u, v = v, w
        # Now u = A_p, v = A_{p+1}. Wait: companion C^p has top-left B_p, top-right A_p,
        # bottom-left B_{p+1}, bottom-right A_{p+1}. Since B_0=I, B_1=0, B_2=I, ..., B_p = A_{p-1} for p>=1!
        # Let's track (B, A) explicitly to be 100% certain.
        pass

    # Explicit (B, A) tracking: C^0 = [[I, 0], [0, I]]
    B_prev, B_curr = I, Z
    A_prev, A_curr = Z, I
    period = f">{max_period}"
    for p in range(1, max_period + 1):
        B_next = gf2_mat_add(gf2_mat_mul(M2, B_curr, nbits), B_prev)
        A_next = gf2_mat_add(gf2_mat_mul(M2, A_curr, nbits), A_prev)
        B_prev, B_curr = B_curr, B_next
        A_prev, A_curr = A_curr, A_next
        if B_prev == I and A_prev == Z and B_curr == Z and A_curr == I:
            period = p
            break

    return {
        "name": name,
        "nbits": nbits,
        "rank_1": rank_1,
        "rank_2": rank_2,
        "cross_basis": cross_basis,
        "cross_1": cross_1,
        "cross_2": cross_2,
        "rot4_comm_ker_dim_M2": rot4_comm_ker,
        "rot4_comm_ker_dim": rot4_comm_ker,
        "zero_subkey_nullities": nullities,
        "mks_period": period,
    }


def main():
    results = {"recommended_primary": "(7,20) + G'_wire64_s7", "recommended_secondary": "(17,56) + G'_wire64_s7", "diffusion": [], "ks_128": [], "ks_256": {}}

    print("=== AUDIT 4: AGENT 6 ZERO-GE REPAIR (CLEAN-ROOM VERIFICATION) ===")
    print("\n1. MixWord Ranks & Exact Bit-Level Diffusion (R_f):")
    for label, b1, b2 in [
        ("Orig_128_128_(3,19)", 3, 19),
        ("Orig_128_256_(5,19)", 5, 19),
        ("Primary_(7,20)", 7, 20),
        ("Secondary_(17,56)", 17, 56),
        ("Control_(7,45)", 7, 45),
        ("Control_(5,15)", 5, 15),
        ("Legacy_(3,14)", 3, 14),
    ]:
        ranks = mixword_ranks(b1, b2)
        df_fig_fwd = compute_diffusion(b1, b2, "fig", "fwd", max_r=6, exact_sbox=True)
        df_fig_bwd = compute_diffusion(b1, b2, "fig", "bwd", max_r=6, exact_sbox=True)
        df_code_fwd = compute_diffusion(b1, b2, "code", "fwd", max_r=6, exact_sbox=True)
        df_code_bwd = compute_diffusion(b1, b2, "code", "bwd", max_r=6, exact_sbox=True)

        # Also check nibble-level (full 4-bit S-box assumption) to see if Rf differs
        df_fig_fwd_nib = compute_diffusion(b1, b2, "fig", "fwd", max_r=6, exact_sbox=False)
        df_code_fwd_nib = compute_diffusion(b1, b2, "code", "fwd", max_r=6, exact_sbox=False)

        entry = {
            "label": label,
            "b1": b1,
            "b2": b2,
            "b2_minus_b1_mod4": (b2 - b1) % 4,
            "mixword_ranks": list(ranks),
            "exact_sbox": {
                "fig_fwd_Rf": df_fig_fwd["Rf"],
                "fig_bwd_Rf": df_fig_bwd["Rf"],
                "code_fwd_Rf": df_code_fwd["Rf"],
                "code_bwd_Rf": df_code_bwd["Rf"],
                "fig_3R_min": df_fig_fwd["min_bits_by_round"][3],
                "code_3R_min": df_code_fwd["min_bits_by_round"][3],
                "fig_4R_min": df_fig_fwd["min_bits_by_round"][4],
                "code_4R_min": df_code_fwd["min_bits_by_round"][4],
            },
            "full_nibble_sbox": {
                "fig_fwd_Rf": df_fig_fwd_nib["Rf"],
                "code_fwd_Rf": df_code_fwd_nib["Rf"],
                "fig_3R_min": df_fig_fwd_nib["min_bits_by_round"][3],
                "code_3R_min": df_code_fwd_nib["min_bits_by_round"][3],
            },
        }
        results["diffusion"].append(entry)
        print(
            f"  {label:22s}: ranks={ranks}, "
            f"Rf(fig F/B, code F/B)=({df_fig_fwd['Rf']},{df_fig_bwd['Rf']},{df_code_fwd['Rf']},{df_code_bwd['Rf']}), "
            f"3R_min(fig/code)=({df_fig_fwd['min_bits_by_round'][3]}/{df_code_fwd['min_bits_by_round'][3]}), "
            f"4R_min=({df_fig_fwd['min_bits_by_round'][4]}/{df_code_fwd['min_bits_by_round'][4]})"
        )

    print("\n2. Key-Schedule Linear Algebra Audit (128-bit G vs G'_wire64_s7):")
    for name, fn in [
        ("G_orig", G_func),
        ("G_swap", G_swap),
        ("G'_wire64_s7", G_wire64_s7),
    ]:
        info = analyze_ks_linear_map(name, fn, 64, max_t=20, max_period=1000)
        results["ks_128"].append(info)
        print(
            f"  {name:15s}: rank(G)={info['rank_1']}, rank(G^2)={info['rank_2']}, "
            f"cross(G^2)={info['cross_2']}, rot4_ker(G^2)={info['rot4_comm_ker_dim_M2']}, "
            f"period={info['mks_period']}, nullities={info['zero_subkey_nullities']}"
        )

    print("\n3. Key-Schedule Linear Algebra Audit (256-bit H'_wire128_s7):")
    h_info = analyze_ks_linear_map("H'_wire128_s7", H_wire128_s7, 128, max_t=25, max_period=250)
    results["ks_256"] = h_info
    print(
        f"  {h_info['name']:15s}: rank(H)={h_info['rank_1']}, rank(H^2)={h_info['rank_2']}, "
        f"cross(H'^2)={h_info['cross_2']}, rot4_ker(H'^2)={h_info['rot4_comm_ker_dim_M2']}, "
        f"period={h_info['mks_period']}, nullities={h_info['zero_subkey_nullities']}"
    )

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_4_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
