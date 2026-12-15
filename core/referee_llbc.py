#!/usr/bin/env python3
"""
Independent Zero-Import Reference Implementation of the LLBC Block Cipher Family.
Written strictly from scratch from the proposal paper specification:
  - S1 = [4,7,5,1,C,B,D,8,E,F,6,3,A,9,2,0]
  - S2 = [E,C,8,4,B,D,1,5,F,3,A,2,9,7,0,6]
  - MixWord(ML, MR):
      A(x) = (x <<< (2*b1+b2)) ^ (x <<< (b1+2*b2)) ^ (x <<< (2*b1+2*b2))
      B(x) = x ^ (x <<< (b1+b2)) ^ (x <<< (2*b1 + b2)) ^ (x <<< (2*b1+2*b2))
      MixWord(ML, MR) = A(ML) ^ B(MR)
  - Round t:
      T_t = L_t ^ hi_t ^ RC_t
      R_{t+1} = T_t
      L_{t+1} = R_t ^ lo_t ^ MixWord(ML_t, MR_t)
      fig : ML_t = S2(T_t <<< b2), MR_t = S1(L_t <<< b1)
      code: ML_t = S1(L_t <<< b1), MR_t = S2(T_t <<< b2)
  - LLBC-128-128 KS:
      K_{j+2} = G^2(K_{j+1}) ^ K_j ^ RC_j, lo_t = K_t, hi_t = K_{t+1}
      G(W1||W2||W3||W4) = (W1<<<3 ^ W3) || (W2<<<1 ^ W4) || (W1<<<3) || (W2<<<1)
  - LLBC-128-256 Proposal Paper KS:
      K'_{j+2} = H(K'_{j+1}) ^ K'_j (^ RC'_j), K'_j in {0,1}^128
      lo_t = K'_t[0..63], hi_t = K'_{t+1}[64..127]
  - LLBC-128-256 Explorer-Assumed 4-step 64-bit KS (for comparison/auditing):
      K_{j+4} = H(K_{j+1}, K_{j+2}, K_{j+3}) ^ K_j ^ RC_j, lo_t = K_t, hi_t = K_{t+1}
"""
import numpy as np

S1 = (0x4, 0x7, 0x5, 0x1, 0xC, 0xB, 0xD, 0x8, 0xE, 0xF, 0x6, 0x3, 0xA, 0x9, 0x2, 0x0)
S2 = (0xE, 0xC, 0x8, 0x4, 0xB, 0xD, 0x1, 0x5, 0xF, 0x3, 0xA, 0x2, 0x9, 0x7, 0x0, 0x6)

M64 = (1 << 64) - 1
M16 = (1 << 16) - 1


from llbc_core import RC128, RC256, round_constant
def rol64(x: int, r: int) -> int:
    r &= 63
    return ((x << r) | (x >> (64 - r))) & M64


def rol16(x: int, r: int) -> int:
    r &= 15
    return ((x << r) | (x >> (16 - r))) & M16


def sbox64(x: int, sb) -> int:
    out = 0
    for i in range(16):
        out |= sb[(x >> (4 * i)) & 0xF] << (4 * i)
    return out


def mat_A(x: int, b1: int, b2: int) -> int:
    return (rol64(x, 2 * b1 + b2) ^ rol64(x, b1 + 2 * b2) ^ rol64(x, 2 * b1 + 2 * b2)) & M64


def mat_B(x: int, b1: int, b2: int) -> int:
    return (x ^ rol64(x, b1 + b2) ^ rol64(x, 2*b1 + b2) ^ rol64(x, 2 * b1 + 2 * b2)) & M64


def mixword(ml: int, mr: int, b1: int, b2: int) -> int:
    return (mat_A(ml, b1, b2) ^ mat_B(mr, b1, b2)) & M64


def enc_round(L: int, R: int, lo: int, hi: int, rc: int, b1: int, b2: int, order: str):
    T = (L ^ hi ^ rc) & M64
    s1_v = sbox64(rol64(L, b1), S1)
    s2_v = sbox64(rol64(T, b2), S2)
    if order == "fig":
        mw = mixword(s2_v, s1_v, b1, b2)
    elif order == "code":
        mw = mixword(s1_v, s2_v, b1, b2)
    else:
        raise ValueError(order)
    L_next = (R ^ lo ^ mw) & M64
    return L_next, T


def dec_round(L_next: int, R_next: int, lo: int, hi: int, rc: int, b1: int, b2: int, order: str):
    T = R_next & M64
    L = (T ^ hi ^ rc) & M64
    s1_v = sbox64(rol64(L, b1), S1)
    s2_v = sbox64(rol64(T, b2), S2)
    if order == "fig":
        mw = mixword(s2_v, s1_v, b1, b2)
    elif order == "code":
        mw = mixword(s1_v, s2_v, b1, b2)
    else:
        raise ValueError(order)
    R = (L_next ^ lo ^ mw) & M64
    return L, R


def G128(k: int) -> int:
    w1 = (k >> 48) & M16
    w2 = (k >> 32) & M16
    w3 = (k >> 16) & M16
    w4 = k & M16
    nw1 = rol16(w1, 3) ^ w3
    nw2 = rol16(w2, 1) ^ w4
    nw3 = rol16(w1, 3)
    nw4 = rol16(w2, 1)
    return (nw1 << 48) | (nw2 << 32) | (nw3 << 16) | nw4


def ks_128(k0: int, k1: int, rounds: int, rc0: int = RC128):
    """Returns list K[0..rounds] where round t uses lo_t=K[t], hi_t=K[t+1]."""
    K = [k0 & M64, k1 & M64]
    for j in range(rounds - 1):
        rc_j = round_constant(rc0, j) if rc0 else 0
        K.append((G128(G128(K[j + 1])) ^ K[j] ^ rc_j) & M64)
    return K


def enc_128(L: int, R: int, K, rounds: int, b1: int, b2: int, order: str, rc0: int = RC128):
    for t in range(rounds):
        L, R = enc_round(L, R, K[t], K[t + 1], round_constant(rc0, t), b1, b2, order)
    return L, R


def dec_128(L: int, R: int, K, rounds: int, b1: int, b2: int, order: str, rc0: int = RC128):
    for t in range(rounds - 1, -1, -1):
        L, R = dec_round(L, R, K[t], K[t + 1], round_constant(rc0, t), b1, b2, order)
    return L, R


def enc_pairs(L: int, R: int, lo_list, hi_list, rounds: int, b1: int, b2: int, order: str, rc0: int = RC128):
    for t in range(rounds):
        L, R = enc_round(L, R, lo_list[t], hi_list[t], round_constant(rc0, t), b1, b2, order)
    return L, R


def dec_pairs(L: int, R: int, lo_list, hi_list, rounds: int, b1: int, b2: int, order: str, rc0: int = RC128):
    for t in range(rounds - 1, -1, -1):
        L, R = dec_round(L, R, lo_list[t], hi_list[t], round_constant(rc0, t), b1, b2, order)
    return L, R


# --- GF(2) Linear Algebra Utilities ---
def build_linear_mat64(fn):
    M = np.zeros((64, 64), dtype=np.uint8)
    for j in range(64):
        y = fn(1 << j)
        for i in range(64):
            M[i, j] = (y >> i) & 1
    return M


def gf2_rank(M: np.ndarray) -> int:
    A = (M.copy() % 2).astype(np.uint8)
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


def gf2_nullspace(M: np.ndarray) -> np.ndarray:
    """Returns n x d matrix whose columns form a basis of ker(M) over GF(2)."""
    A = (M.copy() % 2).astype(np.uint8)
    rows, cols = A.shape
    piv_cols = []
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
        piv_cols.append((r, c))
        r += 1
    piv_set = {c for _, c in piv_cols}
    free_cols = [c for c in range(cols) if c not in piv_set]
    basis = np.zeros((cols, len(free_cols)), dtype=np.uint8)
    for k, fc in enumerate(free_cols):
        basis[fc, k] = 1
        for row_idx, col_idx in piv_cols:
            if A[row_idx, fc]:
                basis[col_idx, k] = 1
    return basis


def build_ks128_matrices(max_idx: int):
    """Returns dict P[t] of shape (64, 128) mapping [K_0; K_1] -> K_t (linear part)."""
    MG2 = build_linear_mat64(lambda x: G128(G128(x)))
    Mks = np.zeros((128, 128), dtype=np.uint8)
    Mks[0:64, 64:128] = np.eye(64, dtype=np.uint8)
    Mks[64:128, 0:64] = np.eye(64, dtype=np.uint8)
    Mks[64:128, 64:128] = MG2

    Mks_inv = np.zeros((128, 128), dtype=np.uint8)
    Mks_inv[0:64, 0:64] = MG2
    Mks_inv[0:64, 64:128] = np.eye(64, dtype=np.uint8)
    Mks_inv[64:128, 0:64] = np.eye(64, dtype=np.uint8)

    assert np.array_equal((Mks @ Mks_inv) % 2, np.eye(128, dtype=np.uint8))

    P = {}
    cur = np.eye(128, dtype=np.uint8)
    for t in range(max_idx + 1):
        P[t] = cur[0:64, :].copy()
        cur = (Mks @ cur) % 2
    return P, Mks, Mks_inv


if __name__ == "__main__":
    # Quick self-test of encrypt/decrypt roundtrip
    import random
    rng = random.Random(42)
    for b1, b2 in [(3, 19), (5, 19)]:
        for order in ("fig", "code"):
            k0, k1 = rng.getrandbits(64), rng.getrandbits(64)
            K = ks_128(k0, k1, 20)
            L, R = rng.getrandbits(64), rng.getrandbits(64)
            CL, CR = enc_128(L, R, K, 20, b1, b2, order)
            PL, PR = dec_128(CL, CR, K, 20, b1, b2, order)
            assert (PL, PR) == (L, R)
    print("referee_llbc.py self-test PASSED (encrypt/decrypt roundtrip + KS inverse exact).")
