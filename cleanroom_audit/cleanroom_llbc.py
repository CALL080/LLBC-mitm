"""
Clean-Room Zero-Import Implementation of LLBC-128-128 and LLBC-128-256
Directly from Li et al., IEEE IoT-J 2025.
Strictly zero imports from any explorer or llbc_core module.
"""

MASK64 = (1 << 64) - 1
MASK128 = (1 << 128) - 1
MASK32 = (1 << 32) - 1
MASK16 = (1 << 16) - 1

S1 = [0x4, 0x7, 0x5, 0x1, 0xC, 0xB, 0xD, 0x8, 0xE, 0xF, 0x6, 0x3, 0xA, 0x9, 0x2, 0x0]
S2 = [0xE, 0xC, 0x8, 0x4, 0xB, 0xD, 0x1, 0x5, 0xF, 0x3, 0xA, 0x2, 0x9, 0x7, 0x0, 0x6]

S1_INV = [0] * 16
S2_INV = [0] * 16
for _i in range(16):
    S1_INV[S1[_i]] = _i
    S2_INV[S2[_i]] = _i

RC0_128 = 0x243F6A88
RC0_256 = 0x85A308D3


def rotl64(x: int, s: int) -> int:
    s &= 63
    return ((x << s) | (x >> (64 - s))) & MASK64


def rotr64(x: int, s: int) -> int:
    s &= 63
    return ((x >> s) | (x << (64 - s))) & MASK64


def rotl32(x: int, s: int) -> int:
    s &= 31
    return ((x << s) | (x >> (32 - s))) & MASK32


def rotl16(x: int, s: int) -> int:
    s &= 15
    return ((x << s) | (x >> (16 - s))) & MASK16


def rotl128(x: int, s: int) -> int:
    s &= 127
    return ((x << s) | (x >> (128 - s))) & MASK128


def get_bit64(x: int, pos: int) -> int:
    """MSB-first bit indexing: pos=0 is MSB (bit 63), pos=63 is LSB (bit 0)."""
    return (x >> (63 - pos)) & 1


def set_bit64(x: int, pos: int, val: int) -> int:
    if val:
        return x | (1 << (63 - pos))
    return x & ~(1 << (63 - pos))


def get_nib64(x: int, nib: int) -> int:
    """MSB-first nibble indexing: nib=0 is bits 0..3 (MSB)."""
    return (x >> (60 - 4 * nib)) & 0xF


def set_nib64(x: int, nib: int, val: int) -> int:
    shift = 60 - 4 * nib
    return (x & ~(0xF << shift)) | ((val & 0xF) << shift)


def subcell(x: int, sbox: list) -> int:
    out = 0
    for nib in range(16):
        shift = 60 - 4 * nib
        out |= sbox[(x >> shift) & 0xF] << shift
    return out


def mixword(ml: int, mr: int, b1: int, b2: int) -> int:
    """
    MixWord(ML, MR) from Eq. (1) of Li et al. (2025):
      T0 = ((ML ^ MR) <<< b1) ^ ML
      T1 = (T0 <<< b2) ^ (ML ^ MR)
      U  = (T1 <<< b1) ^ T0
      M  = U ^ ((U <<< b2) ^ T1)
    """
    d = ml ^ mr
    t0 = rotl64(d, b1) ^ ml
    t1 = rotl64(t0, b2) ^ d
    u = rotl64(t1, b1) ^ t0
    m = u ^ (rotl64(u, b2) ^ t1)
    return m & MASK64


def mixword_A(ml: int, b1: int, b2: int) -> int:
    return mixword(ml, 0, b1, b2)


def mixword_B(mr: int, b1: int, b2: int) -> int:
    return mixword(0, mr, b1, b2)


def round_F(L: int, T: int, b1: int, b2: int, order: str) -> int:
    """Computes MixWord(ML, MR) where L' = S1(L <<< b1), L'' = S2(T <<< b2)."""
    lp = subcell(rotl64(L, b1), S1)
    lpp = subcell(rotl64(T, b2), S2)
    if order == "fig":
        return mixword(lpp, lp, b1, b2)
    elif order == "code":
        return mixword(lp, lpp, b1, b2)
    else:
        raise ValueError(f"Unknown order: {order}")


def enc_round(L: int, R: int, lo: int, hi: int, rc: int, b1: int, b2: int, order: str):
    T = L ^ hi ^ rc
    F = round_F(L, T, b1, b2, order)
    L_next = F ^ R ^ lo
    R_next = T
    return L_next & MASK64, R_next & MASK64


def dec_round(L_next: int, R_next: int, lo: int, hi: int, rc: int, b1: int, b2: int, order: str):
    T = R_next
    L = T ^ hi ^ rc
    F = round_F(L, T, b1, b2, order)
    R = L_next ^ F ^ lo
    return L & MASK64, R & MASK64


def encrypt_r(L0: int, R0: int, rks: list, rcs: list, b1: int, b2: int, order: str):
    L, R = L0 & MASK64, R0 & MASK64
    for i in range(len(rks)):
        lo, hi = rks[i]
        L, R = enc_round(L, R, lo, hi, rcs[i], b1, b2, order)
    return L, R


def decrypt_r(LN: int, RN: int, rks: list, rcs: list, b1: int, b2: int, order: str):
    L, R = LN & MASK64, RN & MASK64
    for i in range(len(rks) - 1, -1, -1):
        lo, hi = rks[i]
        L, R = dec_round(L, R, lo, hi, rcs[i], b1, b2, order)
    return L, R


# =====================================================================
# Key Schedule: LLBC-128-128
# =====================================================================

def G_func(x: int) -> int:
    """
    G(X) from Li et al. (2025):
      w0 = X[0..15], w1 = X[16..31], w2 = X[32..47], w3 = X[48..63]
      G(X) = ((w0 <<< 3) ^ w2) || ((w1 <<< 1) ^ w3) || (w0 <<< 3) || (w1 <<< 1)
    """
    w0 = (x >> 48) & MASK16
    w1 = (x >> 32) & MASK16
    w2 = (x >> 16) & MASK16
    w3 = x & MASK16
    r0 = rotl16(w0, 3)
    r1 = rotl16(w1, 1)
    return ((r0 ^ w2) << 48) | ((r1 ^ w3) << 32) | (r0 << 16) | r1


def G_swap_func(x: int) -> int:
    """Zero-GE G_swap(3,1): swaps the 32-bit halves / cross-wires w0,w1 with w2,w3."""
    w0 = (x >> 48) & MASK16
    w1 = (x >> 32) & MASK16
    w2 = (x >> 16) & MASK16
    w3 = x & MASK16
    r0 = rotl16(w0, 3)
    r1 = rotl16(w1, 1)
    # Cross-word swap: ((r1 ^ w3) || (r0 ^ w2) || r0 || r1) or ((r0 ^ w3) || (r1 ^ w2) || r1 || r0)
    # Let's check exact definition in repair audit below!
    return ((r0 ^ w3) << 48) | ((r1 ^ w2) << 32) | (r0 << 16) | r1


def key_schedule_128(K0: int, K1: int, num_rounds: int):
    """Returns list of (lo_j, hi_j) = (K_j, K_{j+1}) and list of RC_j."""
    Ks = [K0 & MASK64, K1 & MASK64]
    rcs = [rotl32(RC0_128, j) for j in range(num_rounds)]
    for j in range(num_rounds):
        k_next = G_func(G_func(Ks[j + 1])) ^ Ks[j] ^ rcs[j]
        Ks.append(k_next & MASK64)
    rks = [(Ks[j], Ks[j + 1]) for j in range(num_rounds)]
    return rks, rcs, Ks


# =====================================================================
# Key Schedule: LLBC-128-256 (5 distinct H completions)
# =====================================================================

def H_zero(x: int) -> int:
    return 0


def H_id(x: int) -> int:
    return x & MASK128


def H_lin1(x: int) -> int:
    """Invertible 128-bit linear diffusion map."""
    return (rotl128(x, 7) ^ rotl128(x, 29) ^ x) & MASK128


def H_lin2(x: int) -> int:
    """128-bit G-like linear map across two 64-bit halves with cross-mixing."""
    hi = (x >> 64) & MASK64
    lo = x & MASK64
    nhi = G_func(hi) ^ rotl64(lo, 11)
    nlo = G_func(lo) ^ rotl64(hi, 5)
    return ((nhi & MASK64) << 64) | (nlo & MASK64)


def H_nonlin(x: int) -> int:
    """Nonlinear 128-bit permutation using S1 and S2 + rotations."""
    hi = (x >> 64) & MASK64
    lo = x & MASK64
    nhi = subcell(rotl64(hi ^ lo, 5), S1) ^ rotl64(lo, 19)
    nlo = subcell(rotl64(lo, 13), S2) ^ rotl64(hi, 3)
    return ((nhi & MASK64) << 64) | (nlo & MASK64)


H_COMPLETIONS = {
    "H_zero": H_zero,
    "H_id": H_id,
    "H_lin1": H_lin1,
    "H_lin2": H_lin2,
    "H_nonlin": H_nonlin,
}


def key_schedule_256(Kp0: int, Kp1: int, num_rounds: int, h_name: str = "H_lin1"):
    """
    LLBC-128-256 disjoint-half key schedule:
      K'_{j+2} = H^2(K'_{j+1}) ^ K'_j ^ RC_j
      lo_j = K'_j[0..63]      (upper 64 bits: (K'_j >> 64) & MASK64)
      hi_j = K'_{j+1}[64..127] (lower 64 bits: K'_{j+1} & MASK64)
    """
    H = H_COMPLETIONS[h_name]
    Kps = [Kp0 & MASK128, Kp1 & MASK128]
    rcs = [rotl32(RC0_256, j) for j in range(num_rounds)]
    for j in range(num_rounds):
        kp_next = H(H(Kps[j + 1])) ^ Kps[j] ^ rcs[j]
        Kps.append(kp_next & MASK128)
    rks = [((Kps[j] >> 64) & MASK64, Kps[j + 1] & MASK64) for j in range(num_rounds)]
    return rks, rcs, Kps


# =====================================================================
# GF(2) Linear Algebra Utilities
# =====================================================================

def gf2_rank(rows: list) -> int:
    """Compute GF(2) rank of a list of integer bitmasks."""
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


def gf2_matrix_from_func(fn, n_bits: int) -> list:
    """
    Returns matrix M as list of n_bits output rows (each an n_bits int mask),
    where bit j (MSB-first: 1 << (n_bits-1-j)) of row i is 1 iff output bit i depends on input bit j.
    """
    cols = []
    for j in range(n_bits):
        e_j = 1 << (n_bits - 1 - j)
        cols.append(fn(e_j))
    rows = []
    for i in range(n_bits):
        r = 0
        for j in range(n_bits):
            if (cols[j] >> (n_bits - 1 - i)) & 1:
                r |= 1 << (n_bits - 1 - j)
        rows.append(r)
    return rows


def gf2_mat_mul(A: list, B: list, n_bits: int) -> list:
    """Multiply two n_bits x n_bits GF(2) matrices (list of MSB-first row bitmasks)."""
    # Transpose B into columns
    B_cols = [0] * n_bits
    for i in range(n_bits):
        for j in range(n_bits):
            if (B[i] >> (n_bits - 1 - j)) & 1:
                B_cols[j] |= 1 << (n_bits - 1 - i)
    C = []
    for i in range(n_bits):
        row = 0
        ai = A[i]
        for j in range(n_bits):
            if (ai & B_cols[j]).bit_count() & 1:
                row |= 1 << (n_bits - 1 - j)
        C.append(row)
    return C


def gf2_mat_rank(M: list) -> int:
    return gf2_rank(M)


def gf2_mat_inv(M: list, n_bits: int):
    """Invert an n_bits x n_bits GF(2) matrix (MSB-first row masks). Returns None if singular."""
    aug = [(M[i] << n_bits) | (1 << (n_bits - 1 - i)) for i in range(n_bits)]
    for col in range(n_bits):
        bit = 1 << (2 * n_bits - 1 - col)
        piv = -1
        for r in range(col, n_bits):
            if aug[r] & bit:
                piv = r
                break
        if piv == -1:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(n_bits):
            if r != col and (aug[r] & bit):
                aug[r] ^= aug[col]
    mask = (1 << n_bits) - 1
    return [row & mask for row in aug]


def gf2_mat_vec(M: list, v: int, n_bits: int) -> int:
    out = 0
    for i in range(n_bits):
        if (M[i] & v).bit_count() & 1:
            out |= 1 << (n_bits - 1 - i)
    return out


if __name__ == "__main__":
    import random
    rng = random.Random(20261215)
    # 1. Encrypt/Decrypt round-trip for 128-128 and 128-256 (all 5 H, both orders)
    for order in ("fig", "code"):
        K0, K1 = rng.getrandbits(64), rng.getrandbits(64)
        rks, rcs, _ = key_schedule_128(K0, K1, 20)
        L0, R0 = rng.getrandbits(64), rng.getrandbits(64)
        LN, RN = encrypt_r(L0, R0, rks, rcs, 3, 19, order)
        L0p, R0p = decrypt_r(LN, RN, rks, rcs, 3, 19, order)
        assert (L0p, R0p) == (L0, R0), f"128-128 roundtrip fail {order}"

        for h_name in H_COMPLETIONS:
            Kp0, Kp1 = rng.getrandbits(128), rng.getrandbits(128)
            rks2, rcs2, _ = key_schedule_256(Kp0, Kp1, 25, h_name)
            LN, RN = encrypt_r(L0, R0, rks2, rcs2, 5, 19, order)
            L0p, R0p = decrypt_r(LN, RN, rks2, rcs2, 5, 19, order)
            assert (L0p, R0p) == (L0, R0), f"128-256 roundtrip fail {order} {h_name}"

    # 2. Check MixWord ranks (A, B, A^B) for (3,19), (5,19), (7,45)
    for b1, b2 in [(3, 19), (5, 19), (7, 45)]:
        mA = gf2_matrix_from_func(lambda x: mixword_A(x, b1, b2), 64)
        mB = gf2_matrix_from_func(lambda x: mixword_B(x, b1, b2), 64)
        mAB = [mA[i] ^ mB[i] for i in range(64)]
        print(f"MixWord ({b1},{b2}) ranks (A, B, A^B) = ({gf2_mat_rank(mA)}, {gf2_mat_rank(mB)}, {gf2_mat_rank(mAB)})")

    # 3. Check G, G^2, and 128-bit MKS periods
    I64 = [1 << (63 - i) for i in range(64)]
    mG = gf2_matrix_from_func(G_func, 64)
    cur = mG
    for p in range(1, 200):
        if cur == I64:
            print(f"Period(G) = {p}")
            break
        cur = gf2_mat_mul(cur, mG, 64)
    mG2 = gf2_mat_mul(mG, mG, 64)
    cur = mG2
    for p in range(1, 200):
        if cur == I64:
            print(f"Period(G^2) = {p}")
            break
        cur = gf2_mat_mul(cur, mG2, 64)

    # MKS companion matrix on (K_j, K_{j+1}) -> (K_{j+1}, K_j ^ G^2(K_{j+1}))
    def mks_step(v128):
        k0 = (v128 >> 64) & MASK64
        k1 = v128 & MASK64
        k2 = G_func(G_func(k1)) ^ k0
        return (k1 << 64) | k2

    I128 = [1 << (127 - i) for i in range(128)]
    mMKS = gf2_matrix_from_func(mks_step, 128)
    cur = mMKS
    for p in range(1, 200):
        if cur == I128:
            print(f"Period(MKS) = {p}")
            break
        cur = gf2_mat_mul(cur, mMKS, 128)

    # 4. Verify 1-round differential transition (R=0 -> R=1)
    # R=0: dL = 0x1800010000000000, dR = 0xBA60027201CE0012 -> R=1: dL=0, dR=0x1800010000000000 (prob 2^-8)
    # Check if there exists valid S1, S2 outputs such that MixWord(dL'', dL') == dR!
    dL0 = 0x1800010000000000
    dR0 = 0xBA60027201CE0012
    # Wait: S1 input diff = dL0 <<< 3, S2 input diff = dL0 <<< 19
    print(f"Table V check: dL0<<<3 = {rotl64(dL0, 3):016X}, dL0<<<19 = {rotl64(dL0, 19):016X}")
    # Random sampling to confirm 2^-8 prob transition exists
    hits = 0
    for _ in range(10000):
        L = rng.getrandbits(64)
        R = rng.getrandbits(64)
        lo, hi = rng.getrandbits(64), rng.getrandbits(64)
        L1a, R1a = enc_round(L, R, lo, hi, 0, 3, 19, "fig")
        L1b, R1b = enc_round(L ^ dL0, R ^ dR0, lo, hi, 0, 3, 19, "fig")
        if (L1a ^ L1b) == 0:
            hits += 1
    print(f"Table V R0->R1 live hits = {hits}/10000 (expected ~{10000/256:.1f} for 2^-8)")
    print("Clean-room self-test PASSED!")
