#!/usr/bin/env python3
"""
Exact LLBC-128-128 and LLBC-128-256 reference implementation and GF(2) structural analyzer.
Ground truth from:
  Li et al., "LLBC: A Novel Feistel-Based Low-Latency Block Cipher for IoT Applications",
  IEEE IoT-J, Vol. 12, No. 21, pp. 45583-45595, Nov. 2025.
"""
import numpy as np

S1 = [0x4, 0x7, 0x5, 0x1, 0xC, 0xB, 0xD, 0x8, 0xE, 0xF, 0x6, 0x3, 0xA, 0x9, 0x2, 0x0]
S2 = [0xE, 0xC, 0x8, 0x4, 0xB, 0xD, 0x1, 0x5, 0xF, 0x3, 0xA, 0x2, 0x9, 0x7, 0x0, 0x6]

MASK64 = (1 << 64) - 1
MASK16 = (1 << 16) - 1

RC128 = 0x243F6A88
RC256 = 0x85A308D3

def round_constant(seed, index):
    """32-bit rotation followed by zero extension, Eqs. (7), (9)."""
    r = index % 32
    return ((seed << r) | (seed >> (32-r))) & 0xffffffff

def rotl64(x: int, r: int) -> int:
    r %= 64
    return ((x << r) | (x >> (64 - r))) & MASK64

def rotl16(x: int, r: int) -> int:
    r %= 16
    return ((x << r) | (x >> (16 - r))) & MASK16

def apply_sbox64(x: int, sbox) -> int:
    out = 0
    for i in range(16):
        nib = (x >> (4 * i)) & 0xF
        out |= sbox[nib] << (4 * i)
    return out

def mixword(ml: int, mr: int, b1: int, b2: int) -> int:
    # A = L^{2b1+b2} ^ L^{b1+2b2} ^ L^{2b1+2b2}
    # B = I ^ L^{b1+b2} ^ L^{2b1+b2} ^ L^{2b1+2b2}
    a_part = rotl64(ml, 2*b1 + b2) ^ rotl64(ml, b1 + 2*b2) ^ rotl64(ml, 2*b1 + 2*b2)
    b_part = mr ^ rotl64(mr, b1 + b2) ^ rotl64(mr, 2*b1 + b2) ^ rotl64(mr, 2*b1 + 2*b2)
    return (a_part ^ b_part) & MASK64

def G_func(k: int) -> int:
    """
    K = (W1 || W2 || W3 || W4) where W1 is MSB 16 bits [63..48], W4 is LSB 16 bits [15..0].
    Note: Whether W1 is MSB or LSB, (W1,W3) and (W2,W4) are always decoupled 32-bit halves;
    let's check standard MSB-first indexing: W1=(k>>48)&0xFFFF, W2=(k>>32)&0xFFFF, W3=(k>>16)&0xFFFF, W4=k&0xFFFF.
    G(K) = (W1<<<3 ^ W3) || (W2<<<1 ^ W4) || (W1<<<3) || (W2<<<1)
    """
    w1 = (k >> 48) & MASK16
    w2 = (k >> 32) & MASK16
    w3 = (k >> 16) & MASK16
    w4 = k & MASK16
    nw1 = rotl16(w1, 3) ^ w3
    nw2 = rotl16(w2, 1) ^ w4
    nw3 = rotl16(w1, 3)
    nw4 = rotl16(w2, 1)
    return (nw1 << 48) | (nw2 << 32) | (nw3 << 16) | nw4

def key_schedule_128(k0: int, k1: int, rounds: int = 20, rc0: int = RC128):
    K = [k0 & MASK64, k1 & MASK64]
    for j in range(rounds):
        rc_j = round_constant(rc0, j)
        kj2 = G_func(G_func(K[j+1])) ^ K[j] ^ rc_j
        K.append(kj2 & MASK64)
    # Round t (0 <= t < rounds) uses (lo_t, hi_t) = (K[t], K[t+1])
    return K

def round_enc(L: int, R: int, lo: int, hi: int, rc: int, b1: int, b2: int, order: str = "fig"):
    T = (L ^ hi ^ rc) & MASK64
    if order == "fig":
        ml = apply_sbox64(rotl64(T, b2), S2)
        mr = apply_sbox64(rotl64(L, b1), S1)
    elif order == "code":
        ml = apply_sbox64(rotl64(L, b1), S1)
        mr = apply_sbox64(rotl64(T, b2), S2)
    else:
        raise ValueError(order)
    L_next = (R ^ lo ^ mixword(ml, mr, b1, b2)) & MASK64
    R_next = T
    return L_next, R_next

def round_dec(L_next: int, R_next: int, lo: int, hi: int, rc: int, b1: int, b2: int, order: str = "fig"):
    T = R_next
    L = (T ^ hi ^ rc) & MASK64
    if order == "fig":
        ml = apply_sbox64(rotl64(T, b2), S2)
        mr = apply_sbox64(rotl64(L, b1), S1)
    elif order == "code":
        ml = apply_sbox64(rotl64(L, b1), S1)
        mr = apply_sbox64(rotl64(T, b2), S2)
    else:
        raise ValueError(order)
    R = (L_next ^ lo ^ mixword(ml, mr, b1, b2)) & MASK64
    return L, R

def encrypt_128(L: int, R: int, k0: int, k1: int, rounds: int = 20, order: str = "fig", rc0: int = RC128):
    K = key_schedule_128(k0, k1, rounds, rc0)
    for t in range(rounds):
        L, R = round_enc(L, R, K[t], K[t+1], round_constant(rc0, t), 3, 19, order)
    return L, R

def decrypt_128(L: int, R: int, k0: int, k1: int, rounds: int = 20, order: str = "fig", rc0: int = RC128):
    K = key_schedule_128(k0, k1, rounds, rc0)
    for t in range(rounds - 1, -1, -1):
        L, R = round_dec(L, R, K[t], K[t+1], round_constant(rc0, t), 3, 19, order)
    return L, R

def gf2_rank(M: np.ndarray) -> int:
    A = M.copy() % 2
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r

def build_mat64(func):
    M = np.zeros((64, 64), dtype=np.uint8)
    for j in range(64):
        y = func(1 << j)
        for i in range(64):
            M[i, j] = (y >> i) & 1
    return M

if __name__ == "__main__":
    import random
    rng = random.Random(42)
    for order in ("fig", "code"):
        for _ in range(10):
            L, R = rng.getrandbits(64), rng.getrandbits(64)
            k0, k1 = rng.getrandbits(64), rng.getrandbits(64)
            cL, cR = encrypt_128(L, R, k0, k1, 20, order)
            dL, dR = decrypt_128(cL, cR, k0, k1, 20, order)
            assert (dL, dR) == (L, R), f"Mismatch in {order}"
    print("[OK] LLBC-128-128 enc/dec roundtrip verified for both fig and code orders.")

    # Analyze G and key schedule linear algebra
    MG = build_mat64(G_func)
    MG2 = (MG @ MG) % 2
    print("rank(G):", gf2_rank(MG), "rank(G^2):", gf2_rank(MG2))

    # Build 128x128 companion matrix for (K_j, K_{j+1}) -> (K_{j+1}, K_j ^ G^2(K_{j+1}))
    MKS = np.zeros((128, 128), dtype=np.uint8)
    MKS[:64, 64:] = np.eye(64, dtype=np.uint8)
    MKS[64:, :64] = np.eye(64, dtype=np.uint8)
    MKS[64:, 64:] = MG2

    # Check nullity of (dK1 -> dK_t) with dK0 = 0, and also check period of MKS
    cur = np.eye(128, dtype=np.uint8)
    period = None
    nullities = {}
    for t in range(1, 200):
        cur = (MKS @ cur) % 2
        if t <= 30:
            # Top-right 64x64 block maps K1 -> K_t when K0 = 0
            B_t = cur[:64, 64:]
            nullities[t] = 64 - gf2_rank(B_t)
        if period is None and np.array_equal(cur, np.eye(128, dtype=np.uint8)):
            period = t
            break
    print("Nullity(dK1 -> dK_t) for t=1..30:", {k: v for k, v in nullities.items() if v > 0})
    print("Period of 128-bit key schedule linear recurrence MKS:", period)

    # Check separately the two 64-bit decoupled halves: (W1,W3) and (W2,W4)
    idx_odd = list(range(16, 32)) + list(range(48, 64))   # W3, W1
    idx_even = list(range(0, 16)) + list(range(32, 48))   # W4, W2
    cross1 = MG[np.ix_(idx_odd, idx_even)].sum()
    cross2 = MG[np.ix_(idx_even, idx_odd)].sum()
    print(f"Decoupling check: cross(odd,even)={cross1}, cross(even,odd)={cross2}")

    # Check periods of each 64-bit half independently
    for name, idx in [("odd (W1,W3)", idx_odd), ("even (W2,W4)", idx_even)]:
        idx128 = idx + [i + 64 for i in idx]
        sub = MKS[np.ix_(idx128, idx128)]
        c = np.eye(64, dtype=np.uint8)
        p = None
        null_sub = {}
        for t in range(1, 300):
            c = (sub @ c) % 2
            if t <= 25:
                n = 32 - gf2_rank(c[:32, 32:])
                if n > 0:
                    null_sub[t] = n
            if p is None and np.array_equal(c, np.eye(64, dtype=np.uint8)):
                p = t
                break
        print(f"  Half {name}: period={p}, nullity(dK1->dKt)={null_sub}")

    # Check A and B matrices for (3,19) and (5,19)
    for b1, b2 in [(3, 19), (5, 19)]:
        MA = build_mat64(lambda x: rotl64(x, 2*b1+b2) ^ rotl64(x, b1+2*b2) ^ rotl64(x, 2*b1+2*b2))
        MB = build_mat64(lambda x: x ^ rotl64(x, b1+b2) ^ rotl64(x, 2*b1 + b2) ^ rotl64(x, 2*b1+2*b2))
        print(f"MixWord ({b1},{b2}): rank(A)={gf2_rank(MA)}, rank(B)={gf2_rank(MB)}, rank(A^B)={gf2_rank((MA^MB)%2)}")
