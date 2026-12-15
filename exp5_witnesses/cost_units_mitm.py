#!/usr/bin/env python3
"""
Unified Zero-Circularity Cost Engine for LLBC-128-128 & LLBC-128-256 MITM Cryptanalysis
(Table 1 generator for System A and System B adopted attacks).

Hardware / Operation Cost Models (recomputed from first principles):
  1. Midori-style GE model (LLBC proposal paper, Li et al., IEEE IoT-J 2025):
       - 4-bit S-box (S1 or S2): 18.5 GE  (32 S-boxes/round  =  592.0 GE)
       - 2-input XOR gate      :  2.0 GE  (576 XORs/round    = 1152.0 GE)
       - Inverter (RC, <=32)   :  0.5 GE  (<=32 inv/round    =   16.0 GE)
       - 1 Full Round          = 32*18.5 + 576*2.0 + 32*0.5  = 1760.0 GE
       - 1 Full R-round Enc    = 1760.0 * R GE
  2. S-box-lookup-equivalent:
       - 1 Full Round          = 32 S-box lookups
       - 1 Full R-round Enc    = 32 * R S-box lookups
  3. Full-round-equivalent:
       - Partial-round fraction r_eval / R per partial evaluation
       - (Plus ultra-conservative 1.0 full-R-enc per MITM step where applicable)

Reports for every adopted System A & System B attack on LLBC-128-128 and LLBC-128-256 (fig & code):
  - D (data complexity & model: KP / CP / CC)
  - T_off, T_on, T_total (attack-only) and T_total_with_D (D + T_off + T_on) in ALL 3 units
  - M (memory) in BOTH bits (log2 bits) AND 128-bit blocks / GiB
"""
import json
import math
import os

# ==============================================================================
# 1. Exact Gate & Operation Primitives (Zero-Circularity Constants)
# ==============================================================================
GE_SBOX = 18.5
GE_XOR = 2.0
GE_INV = 0.5

SBOXES_PER_ROUND = 32
XORS_PER_ROUND = 576      # 64 (L^hi) + 384 (MixWord A,B,A^B) + 128 (R^lo^MW)
INVS_PER_ROUND = 32       # "at most 32 inverters" per LLBC proposal paper

GE_PER_ROUND = SBOXES_PER_ROUND * GE_SBOX + XORS_PER_ROUND * GE_XOR + INVS_PER_ROUND * GE_INV
assert GE_PER_ROUND == 1760.0, f"Expected 1760.0 GE/round, got {GE_PER_ROUND}"


def partial_round_ge(n_sbox: float, n_out_bits: int = 64, key_xors_per_sbox: int = 4) -> float:
    """
    Exact GE cost of a partial round evaluating `n_sbox` active 4-bit S-boxes
    to produce `n_out_bits` output bits (capped at GE_PER_ROUND).
      - S-boxes: n_sbox * 18.5 GE
      - Input key XORs: n_sbox * key_xors_per_sbox * 2.0 GE
      - MixWord + Feistel XORs: 6 XORs per MixWord output bit + 2 Feistel XORs = 8 * n_out_bits * 2.0 GE
      - RC inverters: proportional <= (n_sbox / 32) * 32 * 0.5 GE
    """
    ge = (
        n_sbox * GE_SBOX
        + (n_sbox * key_xors_per_sbox + 8 * n_out_bits) * GE_XOR
        + n_sbox * GE_INV
    )
    return min(ge, GE_PER_ROUND)


def log2_add(a: float, b: float) -> float:
    """Compute log2(2^a + 2^b) accurately without overflow."""
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    m = max(a, b)
    return m + math.log2(1.0 + 2.0 ** (min(a, b) - m))


def log2_sum(vals) -> float:
    acc = float("-inf")
    for v in vals:
        acc = log2_add(acc, v)
    return acc


def format_memory(log2_bits: float):
    """Return memory formatted in log2(bits), log2(128-bit blocks), and human-readable GiB."""
    log2_blocks = log2_bits - 7.0
    log2_bytes = log2_bits - 3.0
    log2_gib = log2_bytes - 30.0
    if log2_gib < 40:
        gib_val = 2.0 ** log2_gib
        gib_str = f"{gib_val:.3g} GiB" if gib_val >= 1e-3 else f"{2.0**log2_bytes:.1f} B"
    else:
        gib_str = f"2^{log2_gib:.2f} GiB"
    return {
        "log2_bits": round(log2_bits, 2),
        "log2_blocks_128b": round(log2_blocks, 2),
        "gib_str": gib_str,
    }


# ==============================================================================
# 2. Attack Builders (Recomputing Every Cost from Raw Operations)
# ==============================================================================
def build_kp_mitm(
    name, cipher, order, R, kappa,
    df, db, dc, m_bits, d_kp,
    r_fwd_full, fwd_last_sbox,
    r_bwd_full, bwd_last_sbox,
    r_fwd_coarse, r_bwd_coarse,
    t_verify=1,
):
    """
    Low-Data / Classical KP-MITM (System A):
      - Outer loop: 2^{dc} guesses of common key K_c (dc=0 for H-independent 256-bit)
      - Forward table: d_kp plaintexts x 2^{df - dc} forward keys -> store (d_kp-1)*m_bits tags
      - Backward probe: d_kp ciphertexts x 2^{db - dc} backward keys
      - Surviving candidates: 2^{kappa - (d_kp - 1)*m_bits}, each verified with t_verify full R-round encs
        strictly using pairs already in D = d_kp.
    """
    full_ge = R * GE_PER_ROUND
    full_sb = R * SBOXES_PER_ROUND

    # Cost of 1 forward partial evaluation (r_fwd_full full rounds + 1 partial round with fwd_last_sbox)
    fwd_ge = r_fwd_full * GE_PER_ROUND + partial_round_ge(fwd_last_sbox, m_bits)
    fwd_sb = r_fwd_full * SBOXES_PER_ROUND + fwd_last_sbox
    fwd_fr = r_fwd_coarse / R

    bwd_ge = r_bwd_full * GE_PER_ROUND + partial_round_ge(bwd_last_sbox, m_bits)
    bwd_sb = r_bwd_full * SBOXES_PER_ROUND + bwd_last_sbox
    bwd_fr = r_bwd_coarse / R

    # Total evaluations (in log2)
    n_fwd_log2 = math.log2(d_kp) + df
    n_bwd_log2 = math.log2(d_kp) + db
    n_ver_log2 = math.log2(t_verify) + max(0.0, kappa - (d_kp - 1) * m_bits)

    # All work is online (depends on known plaintexts/ciphertexts); T_off = 0
    t_on_ge = log2_sum([n_fwd_log2 + math.log2(fwd_ge / full_ge),
                        n_bwd_log2 + math.log2(bwd_ge / full_ge),
                        n_ver_log2])
    t_on_sb = log2_sum([n_fwd_log2 + math.log2(fwd_sb / full_sb),
                        n_bwd_log2 + math.log2(bwd_sb / full_sb),
                        n_ver_log2])
    t_on_fr = log2_sum([n_fwd_log2 + math.log2(fwd_fr),
                        n_bwd_log2 + math.log2(bwd_fr),
                        n_ver_log2])

    d_log2 = math.log2(d_kp)
    # Memory: smaller table stores 2^{min(df-dc, db-dc)} entries of (tag + key_index) bits
    entry_bits = (d_kp - 1) * m_bits + min(df - dc, db - dc)
    mem_mitm_bits = min(df - dc, db - dc) + math.log2(max(1, entry_bits))
    mem_data_bits = d_log2 + 8.0  # 256 bits per (P, C) pair
    mem_total_bits = log2_add(mem_mitm_bits, mem_data_bits)

    return {
        "system": "A",
        "name": name,
        "cipher": cipher,
        "order": order,
        "rounds": R,
        "kappa": kappa,
        "data_model": "KP",
        "D_log2": round(d_log2, 2),
        "D_exact": f"{d_kp} KP",
        "T_off_GE": None,
        "T_on_GE": round(t_on_ge, 2),
        "T_tot_GE": round(t_on_ge, 2),
        "T_tot_plus_D_GE": round(log2_add(t_on_ge, d_log2), 2),
        "T_tot_Sbox": round(t_on_sb, 2),
        "T_tot_plus_D_Sbox": round(log2_add(t_on_sb, d_log2), 2),
        "T_tot_FullR": round(t_on_fr, 2),
        "T_tot_plus_D_FullR": round(log2_add(t_on_fr, d_log2), 2),
        "M_MITM": format_memory(mem_mitm_bits),
        "M_total": format_memory(mem_total_bits),
        "params": f"|Kf|={df}, |Kb|={db}, |Kc|={dc}, m={m_bits}, D={d_kp}",
    }


def build_splice_cut(
    name, cipher, order, R, kappa, data_model,
    d_R, d_B, m_bits, k_is, d_base_log2,
    fwd_sbox_total, fwd_ge_total, r_fwd_coarse,
    bwd_sbox_total, bwd_ge_total, r_bwd_coarse,
):
    """
    Splice-and-Cut + 1R/2R Initial Structure (System A):
      - Outer loop: 2^{kappa - d_R - d_B} values of K_G
      - Forward: k_is * 2^{d_B} partial evaluations
      - Backward: k_is * 2^{d_R} partial evaluations
      - False positives: 2^{kappa - k_is * m_bits} full R-round verifications using pairs in D
    """
    full_ge = R * GE_PER_ROUND
    full_sb = R * SBOXES_PER_ROUND
    outer = kappa - d_R - d_B

    n_fwd_log2 = outer + math.log2(k_is) + d_B
    n_bwd_log2 = outer + math.log2(k_is) + d_R
    n_ver_log2 = kappa - k_is * m_bits

    t_on_ge = log2_sum([n_fwd_log2 + math.log2(fwd_ge_total / full_ge),
                        n_bwd_log2 + math.log2(bwd_ge_total / full_ge),
                        n_ver_log2])
    t_on_sb = log2_sum([n_fwd_log2 + math.log2(fwd_sbox_total / full_sb),
                        n_bwd_log2 + math.log2(bwd_sbox_total / full_sb),
                        n_ver_log2])
    t_on_fr = log2_sum([n_fwd_log2 + math.log2(r_fwd_coarse / R),
                        n_bwd_log2 + math.log2(r_bwd_coarse / R),
                        n_ver_log2])
    # Also compute ultra-conservative 1.0 full-enc per MITM step (for peer-review transparency)
    t_on_ultra = log2_sum([n_fwd_log2, n_bwd_log2, n_ver_log2])

    d_log2 = d_base_log2 + math.log2(k_is)
    mem_mitm_bits = min(d_R, d_B) + math.log2(max(1, k_is * m_bits + min(d_R, d_B)))
    mem_data_bits = d_log2 + 7.0  # 128-bit ciphertext/plaintext lookup table
    mem_total_bits = log2_add(mem_mitm_bits, mem_data_bits)

    return {
        "system": "A",
        "name": name,
        "cipher": cipher,
        "order": order,
        "rounds": R,
        "kappa": kappa,
        "data_model": data_model,
        "D_log2": round(d_log2, 2),
        "D_exact": f"2^{d_log2:.2f} {data_model}",
        "T_off_GE": None,
        "T_on_GE": round(t_on_ge, 2),
        "T_tot_GE": round(t_on_ge, 2),
        "T_tot_plus_D_GE": round(log2_add(t_on_ge, d_log2), 2),
        "T_tot_Sbox": round(t_on_sb, 2),
        "T_tot_plus_D_Sbox": round(log2_add(t_on_sb, d_log2), 2),
        "T_tot_FullR": round(t_on_fr, 2),
        "T_tot_plus_D_FullR": round(log2_add(t_on_fr, d_log2), 2),
        "T_tot_Ultra1Enc": round(t_on_ultra, 2),
        "M_MITM": format_memory(mem_mitm_bits),
        "M_total": format_memory(mem_total_bits),
        "params": f"d_R={d_R}, d_B={d_B}, m={m_bits}, k={k_is}",
    }


def build_ds_mitm(
    name, cipher, order, R, kappa,
    ds_bits, p_bits, off_sboxes,
    k_in, k_out, on_sboxes, on_rounds_coarse,
):
    """
    8-Round Demirci-Selcuk MITM (1 + 5 + 2) (System A):
      - Offline: 2^{p_bits} parameter vectors x 2^{ds_bits} delta-set elements,
                 each evaluating `off_sboxes` active S-boxes in the 5R cone.
      - Online : 2^{k_in + k_out} outer key guesses x 2^{ds_bits} delta-set elements,
                 each evaluating r_in=1 + r_out=2 (`on_sboxes` active S-boxes).
      - Data   : D = 2^{ds_bits + k_in} chosen plaintexts.
      - Memory : Offline hash table of 2^{p_bits} ordered sequences (each 2^{ds_bits}-1 bits).
    """
    full_ge = R * GE_PER_ROUND
    full_sb = R * SBOXES_PER_ROUND

    # Offline per-element cost (spread across 5 rounds)
    off_ge = partial_round_ge(off_sboxes, n_out_bits=min(64, 4 * off_sboxes))
    # More faithfully: each active S-box in the 5R cone costs S-box + 4 key XORs + ~12 MixWord/Feistel XORs + 0.5 inv
    off_ge_exact = off_sboxes * (GE_SBOX + 16 * GE_XOR + GE_INV)
    off_fr = 5.0 / R

    # Online per-element cost: r_in=1 partial + r_out=2 (1 full round + 1 partial round)
    on_ge_exact = GE_PER_ROUND + partial_round_ge(on_sboxes - 32, n_out_bits=16)
    on_fr = on_rounds_coarse / R

    n_off_log2 = p_bits + ds_bits
    n_on_log2 = (k_in + k_out) + ds_bits
    # Remaining key testing for surviving (2^{k_in + k_out + p_bits - (2^ds_bits - 1)} << 1) + remaining kappa - (k_in+k_out) bits?
    # Note: offline table filters to 1 candidate of (k_in, k_out) since seq_len = 255 > k_in + k_out + p_bits (for 128-bit)
    # Wait: for LLBC-128-256 code, k_on + p_bits = 100 + 160 = 260 > 255 -> 2^5 false hits -> 2^{5 + 156} = 2^{161}!
    # Remaining unguessed key bits after recovering (k_in, k_out): kappa - (k_in + k_out) (actually brute-forcing remaining key bits if needed:
    # wait — for 128-bit: kappa - (k_in + k_out) = 128 - 84 = 44 (fig) / 128 - 88 = 40 (code), negligible vs T_on=2^92/2^96!
    # For 256-bit: kappa - (k_in + k_out) = 256 - 104 = 152 (fig) / 256 - 100 = 156 (code)!)
    rem_key_log2 = max(0.0, (k_in + k_out) + p_bits - ((1 << ds_bits) - 1)) + (kappa - (k_in + k_out))

    t_off_ge = n_off_log2 + math.log2(off_ge_exact / full_ge)
    t_off_sb = n_off_log2 + math.log2(off_sboxes / full_sb)
    t_off_fr = n_off_log2 + math.log2(off_fr)

    t_on_ge = log2_add(n_on_log2 + math.log2(on_ge_exact / full_ge), rem_key_log2)
    t_on_sb = log2_add(n_on_log2 + math.log2(on_sboxes / full_sb), rem_key_log2)
    t_on_fr = log2_add(n_on_log2 + math.log2(on_fr), rem_key_log2)

    t_tot_ge = log2_add(t_off_ge, t_on_ge)
    t_tot_sb = log2_add(t_off_sb, t_on_sb)
    t_tot_fr = log2_add(t_off_fr, t_on_fr)

    d_log2 = float(ds_bits + k_in)
    seq_bits = (1 << ds_bits) - 1
    mem_off_bits = p_bits + math.log2(seq_bits)
    mem_data_bits = d_log2 + 7.0
    mem_total_bits = log2_add(mem_off_bits, mem_data_bits)

    return {
        "system": "A",
        "name": name,
        "cipher": cipher,
        "order": order,
        "rounds": R,
        "kappa": kappa,
        "data_model": "CP",
        "D_log2": round(d_log2, 2),
        "D_exact": f"2^{d_log2:.0f} CP",
        "T_off_GE": round(t_off_ge, 2),
        "T_on_GE": round(t_on_ge, 2),
        "T_tot_GE": round(t_tot_ge, 2),
        "T_tot_plus_D_GE": round(log2_add(t_tot_ge, d_log2), 2),
        "T_tot_Sbox": round(t_tot_sb, 2),
        "T_tot_plus_D_Sbox": round(log2_add(t_tot_sb, d_log2), 2),
        "T_tot_FullR": round(t_tot_fr, 2),
        "T_tot_plus_D_FullR": round(log2_add(t_tot_fr, d_log2), 2),
        "M_MITM": format_memory(mem_off_bits),
        "M_total": format_memory(mem_total_bits),
        "params": f"P={p_bits}b, k_in={k_in}b, k_out={k_out}b, ds={ds_bits}b",
    }


def build_dmitm_pp(
    name, cipher, order, R, kappa,
    p_weight, k_out, n5, n19,
):
    """
    Differential-MITM + Parallel Partitioning (1_PP + r_mid + 2) (System B):
      - Data: D = 2^{p_weight + 1} chosen plaintexts (2^{p_weight + 1 - 64} cosets of 2^{64} texts)
      - Memory: M = 2^{64} 128-bit blocks (1 coset stored in hash table at a time -> 2^{71} bits)
      - Online matching (r_out = 2):
          2^{p_weight + k_out} evaluations of `compute_Cp_from_kout`:
            Round R-1 backward (32 S-boxes, 1 full round)
            + Round R-2 delta MW (2*(n5 + n19) S-boxes)
            + Round R-1 forward for C' (32 S-boxes, 1 full round)
            => 64 + 2*(n5 + n19) active S-boxes, ~2.0 + partial rounds
      - Key recovery from surviving 2^{p_weight + k_out - 128} = 2^{p_weight} pairs:
          For each surviving (pair, k_out), recover remaining 256 - k_out = 128 bits
          (using r_in=1 A^{-1}+DDT filtering ~44 bits of hi_0 + testing remaining ~84 bits,
           or conservatively 2^{p_weight + 128} full R-round encryptions).
          Note: With r_in=1 hi_0 DDT filtering (~43.7 bits filtered, ~20.3 bits left in hi_0
          + 64 bits uninvolved = 84.3 bits left per survivor -> 2^{p + 84.3} << 2^{p + 128}),
          the matching phase 2^{p + k_out} dominates! To be conservative, we include BOTH
          T_match (2^{p + k_out} outer evals) AND T_rec (2^{p + 128} full encs? Wait:
          T_rec with hi_0 filtering is 2^{p + 84.3}, while without hi_0 filtering it's 2^{p + 128};
          in exp4_256, T_rec was conservatively counted as 2^{p + 128} = 2^{254} full encs ->
          let's report exact T_match + T_rec_with_PP_filter AND note conservative T_rec!).
    """
    full_ge = R * GE_PER_ROUND
    full_sb = R * SBOXES_PER_ROUND

    match_sboxes = 64 + 2 * (n5 + n19)
    match_ge = 2 * GE_PER_ROUND + 2 * partial_round_ge(n5 + n19, n_out_bits=64)
    match_fr = 3.0 / R  # 2 rounds + 1 partial pair-round

    n_match_log2 = float(p_weight + k_out)
    # After 128-bit C' match: 2^{p_weight + k_out - 128} = 2^{p_weight} survivors.
    # Each survivor invokes r_in=1 A^{-1}+DDT (recovers ~43.7 bits of hi_0, leaving 2^{20.3} hi_0 x 2^{64} other = 2^{84.3} keys)
    n_rec_pp_log2 = float(p_weight) + 85.0  # conservative 2^{85} remaining key tests per survivor

    t_on_ge = log2_add(n_match_log2 + math.log2(match_ge / full_ge), n_rec_pp_log2)
    t_on_sb = log2_add(n_match_log2 + math.log2(match_sboxes / full_sb), n_rec_pp_log2)
    t_on_fr = log2_add(n_match_log2 + math.log2(match_fr), n_rec_pp_log2)
    t_on_cons_no_hi0 = log2_add(n_match_log2 + math.log2(match_fr), float(p_weight + 128))

    d_log2 = float(p_weight + 1)
    mem_bits = 64.0 + 7.0  # 2^{64} 128-bit blocks (1 coset)

    return {
        "system": "B",
        "name": name,
        "cipher": cipher,
        "order": order,
        "rounds": R,
        "kappa": kappa,
        "data_model": "CP",
        "D_log2": round(d_log2, 2),
        "D_exact": f"2^{d_log2:.0f} CP",
        "T_off_GE": None,
        "T_on_GE": round(t_on_ge, 2),
        "T_tot_GE": round(t_on_ge, 2),
        "T_tot_plus_D_GE": round(log2_add(t_on_ge, d_log2), 2),
        "T_tot_Sbox": round(t_on_sb, 2),
        "T_tot_plus_D_Sbox": round(log2_add(t_on_sb, d_log2), 2),
        "T_tot_FullR": round(t_on_fr, 2),
        "T_tot_plus_D_FullR": round(log2_add(t_on_fr, d_log2), 2),
        "T_tot_NoHi0Filter_FullR": round(t_on_cons_no_hi0, 2),
        "M_MITM": format_memory(mem_bits),
        "M_total": format_memory(mem_bits),
        "params": f"p={p_weight}, k_in=0, k_out={k_out} (n5={n5},n19={n19})",
    }


def build_all_attacks():
    rows = []

    # ==========================================================================
    # LLBC-128-128 (3,19) — System A
    # ==========================================================================
    # 1. 7R fig Low-Data KP-MITM (L_3[0]: |Kf|=111, |Kb|=103, |Kc|=86, m=1, D=17)
    #    Fwd 0->3: 2 full rounds + 7 S-boxes in round 2; Bwd 7->3: 3 full rounds + 7 S-boxes in round 3
    rows.append(build_kp_mitm(
        "7R Low-Data KP-MITM", "LLBC-128-128", "fig", 7, 128,
        df=111, db=103, dc=86, m_bits=1, d_kp=17,
        r_fwd_full=2, fwd_last_sbox=7,
        r_bwd_full=3, bwd_last_sbox=7,
        r_fwd_coarse=3.0, r_bwd_coarse=4.0,
    ))

    # 2. 7R code Low-Data KP-MITM min-D (L_3[14,15,36,13]: |Kf|=123, |Kb|=123, |Kc|=118, m=4, D=2)
    rows.append(build_kp_mitm(
        "7R Low-Data KP-MITM (min-D)", "LLBC-128-128", "code", 7, 128,
        df=123, db=123, dc=118, m_bits=4, d_kp=2,
        r_fwd_full=2, fwd_last_sbox=14,
        r_bwd_full=3, bwd_last_sbox=14,
        r_fwd_coarse=3.0, r_bwd_coarse=4.0,
    ))

    # 3. 7R code Low-Data KP-MITM min-T (L_3[60]: |Kf|=117, |Kb|=118, |Kc|=107, m=1, D=11)
    rows.append(build_kp_mitm(
        "7R Low-Data KP-MITM (min-T)", "LLBC-128-128", "code", 7, 128,
        df=117, db=118, dc=107, m_bits=1, d_kp=11,
        r_fwd_full=2, fwd_last_sbox=7,
        r_bwd_full=3, bwd_last_sbox=7,
        r_fwd_coarse=3.0, r_bwd_coarse=4.0,
    ))

    # 4. 8R fig 1R-IS@7 Splice-and-Cut (d_R=16, d_B=16, m=1, k=18)
    #    Fwd: 1R-IS partial (~16 S-boxes) + 2 full rounds + 7 S-boxes = 87 S-boxes
    #    Bwd: 1R-IS partial (~16 S-boxes) + 2 full rounds + 7 S-boxes = 87 S-boxes
    is1_ge = partial_round_ge(16, 64)
    sc8_ge = is1_ge + 2 * GE_PER_ROUND + partial_round_ge(7, 1)
    rows.append(build_splice_cut(
        "8R 1R-IS@7 Splice-and-Cut", "LLBC-128-128", "fig", 8, 128, "CC",
        d_R=16, d_B=16, m_bits=1, k_is=18, d_base_log2=16,
        fwd_sbox_total=87, fwd_ge_total=sc8_ge, r_fwd_coarse=4.0,
        bwd_sbox_total=87, bwd_ge_total=sc8_ge, r_bwd_coarse=4.0,
    ))

    # 5. 8R code 1R-IS@7 Splice-and-Cut (d_R=11, d_B=6, m=2, k=4)
    sc8c_ge = is1_ge + 2 * GE_PER_ROUND + partial_round_ge(11, 2)
    rows.append(build_splice_cut(
        "8R 1R-IS@7 Splice-and-Cut", "LLBC-128-128", "code", 8, 128, "CC",
        d_R=11, d_B=6, m_bits=2, k_is=4, d_base_log2=6,
        fwd_sbox_total=91, fwd_ge_total=sc8c_ge, r_fwd_coarse=4.0,
        bwd_sbox_total=91, bwd_ge_total=sc8c_ge, r_bwd_coarse=4.0,
    ))

    # 6. 8R fig DS-MITM (1+5+2): P_bits=60 (15 S-boxes), k_in=8, k_out=76 (39 S-boxes + 4 in r_in)
    rows.append(build_ds_mitm(
        "8R DS-MITM (1+5+2)", "LLBC-128-128", "fig", 8, 128,
        ds_bits=8, p_bits=60, off_sboxes=15,
        k_in=8, k_out=76, on_sboxes=43, on_rounds_coarse=3.0,
    ))

    # 7. 8R code DS-MITM (1+5+2): P_bits=108 (27 S-boxes), k_in=8, k_out=80 (40 S-boxes + 4 in r_in)
    rows.append(build_ds_mitm(
        "8R DS-MITM (1+5+2)", "LLBC-128-128", "code", 8, 128,
        ds_bits=8, p_bits=108, off_sboxes=27,
        k_in=8, k_out=80, on_sboxes=44, on_rounds_coarse=3.0,
    ))

    # 8. 9R fig Sym 2R-IS@(0,1) Splice-and-Cut (d_R=3, d_B=5, m=1, k=3 -> optimal partial; k=2 -> optimal full)
    #    Fwd (2R-IS B-side + 2->5): IS has h1_B (8 S-boxes) + f1_B (15 S-boxes) + S2(T1) (16 S-boxes) = 39 S-boxes
    #      + 2 full rounds (64) + 7 S-boxes = 110 S-boxes
    #    Bwd (2R-IS R-side + 9->6): IS has g_R (1 S-box) + h2_R (8 S-boxes) + S1(L0) (16 S-boxes) = 25 S-boxes
    #      + 2 full rounds (64) + 7 S-boxes = 96 S-boxes
    fwd_9f_ge = partial_round_ge(23, 64) + GE_PER_ROUND + 2 * GE_PER_ROUND + partial_round_ge(7, 1)
    bwd_9f_ge = partial_round_ge(25, 64) + 2 * GE_PER_ROUND + partial_round_ge(7, 1)
    rows.append(build_splice_cut(
        "9R Sym 2R-IS@(0,1) (k=3)", "LLBC-128-128", "fig", 9, 128, "CP",
        d_R=3, d_B=5, m_bits=1, k_is=3, d_base_log2=39,
        fwd_sbox_total=110, fwd_ge_total=fwd_9f_ge, r_fwd_coarse=4.0,
        bwd_sbox_total=96, bwd_ge_total=bwd_9f_ge, r_bwd_coarse=4.0,
    ))

    # 9. 9R code Gen 2R-IS@(7,8) Splice-and-Cut (d_R=1, d_B=2, m=1, k=1, D=2^34 CC)
    #    Fwd (2R-IS B-side + 0->3): IS B-side has h1_B(1) + f1_B(7) + S2(T8)(16) = 24 S-boxes + 2 full (64) + 7 = 95 S-boxes
    #    Bwd (2R-IS R-side + 7->4): IS R-side has g_R(9) + h2_R(15) + S1(L7)(16) = 40 S-boxes + 2 full (64) + 7 = 111 S-boxes
    fwd_9c_ge = partial_round_ge(24, 64) + 2 * GE_PER_ROUND + partial_round_ge(7, 1)
    bwd_9c_ge = partial_round_ge(24, 64) + GE_PER_ROUND + 2 * GE_PER_ROUND + partial_round_ge(7, 1)
    rows.append(build_splice_cut(
        "9R Gen 2R-IS@(7,8) (k=1)", "LLBC-128-128", "code", 9, 128, "CC",
        d_R=1, d_B=2, m_bits=1, k_is=1, d_base_log2=34,
        fwd_sbox_total=95, fwd_ge_total=fwd_9c_ge, r_fwd_coarse=4.0,
        bwd_sbox_total=111, bwd_ge_total=bwd_9c_ge, r_bwd_coarse=4.0,
    ))

    # ==========================================================================
    # LLBC-128-256 (5,19) H-Independent (Proposal Paper KS) — System A
    # ==========================================================================
    # 10 & 11. 7R Classical KP-MITM (fig & code): |Kf|=|Kb|=220, |Kc|=0, m=2, D=221 KP
    #          Fwd: 2 full rounds + 7 S-boxes (28 active bits / 4); Bwd: 2 full rounds + 7 S-boxes
    for order in ("fig", "code"):
        rows.append(build_kp_mitm(
            "7R Classical KP-MITM (H-indep)", "LLBC-128-256", order, 7, 256,
            df=220, db=220, dc=0, m_bits=2, d_kp=221,
            r_fwd_full=2, fwd_last_sbox=7,
            r_bwd_full=2, bwd_last_sbox=7,
            r_fwd_coarse=3.0, r_bwd_coarse=3.0,
        ))

    # 12. 8R fig DS-MITM (1+5+2, H-indep): P_bits=128 (32 S-boxes), k_in=12, k_out=92 (on_sboxes=45)
    rows.append(build_ds_mitm(
        "8R DS-MITM (1+5+2, H-indep)", "LLBC-128-256", "fig", 8, 256,
        ds_bits=8, p_bits=128, off_sboxes=32,
        k_in=12, k_out=92, on_sboxes=45, on_rounds_coarse=3.0,
    ))

    # 13. 8R code DS-MITM (1+5+2, H-indep): P_bits=160 (40 S-boxes), k_in=8, k_out=92 (on_sboxes=43)
    rows.append(build_ds_mitm(
        "8R DS-MITM (1+5+2, H-indep)", "LLBC-128-256", "code", 8, 256,
        ds_bits=8, p_bits=160, off_sboxes=40,
        k_in=8, k_out=92, on_sboxes=43, on_rounds_coarse=3.0,
    ))

    # ==========================================================================
    # LLBC-128-256 (5,19) H-Independent — System B (Diff-MITM + PP)
    # ==========================================================================
    # 14. 10R fig Diff-MITM + PP (1_PP + 7 + 2): p=94, k_out=128, n5=7, n19=9
    rows.append(build_dmitm_pp(
        "10R Diff-MITM + PP (H-indep)", "LLBC-128-256", "fig", 10, 256,
        p_weight=94, k_out=128, n5=7, n19=9,
    ))

    # 15. 11R fig Diff-MITM + PP (H-indep): p=126, k_out=128, n5=7, n19=9
    rows.append(build_dmitm_pp(
        "11R Diff-MITM + PP (H-indep)", "LLBC-128-256", "fig", 11, 256,
        p_weight=126, k_out=128, n5=7, n19=9,
    ))

    # 16. 10R code Diff-MITM + PP (H-indep): p=122, k_out=128, n5=8, n19=8
    rows.append(build_dmitm_pp(
        "10R Diff-MITM + PP (H-indep)", "LLBC-128-256", "code", 10, 256,
        p_weight=122, k_out=128, n5=8, n19=8,
    ))

    return rows


def main():
    rows = build_all_attacks()
    print("=" * 138)
    print("UNIFIED TABLE 1: ZERO-CIRCULARITY COMPLEXITY ENGINE (GE = 1760 GE/round [Midori model, <=32 inv], S-box = 32*R, Full-Round)")
    print("=" * 138)
    hdr = (
        f"{'Sys':<3} | {'Cipher':<12} | {'Ord':<4} | {'Attack':<30} | {'D':<11} | "
        f"{'T_off(GE)':<9} | {'T_on(GE)':<8} | {'T_tot(GE/+D)':<13} | "
        f"{'T(Sbox)':<7} | {'T(FullR)':<8} | {'M (bits / blocks / GiB)'}"
    )
    print(hdr)
    print("-" * 138)
    for r in rows:
        toff = f"2^{r['T_off_GE']:.2f}" if r["T_off_GE"] is not None else "  --   "
        ton = f"2^{r['T_on_GE']:.2f}"
        tge = f"{r['T_tot_GE']:.2f}/{r['T_tot_plus_D_GE']:.2f}"
        tsb = f"2^{r['T_tot_Sbox']:.2f}"
        tfr = f"2^{r['T_tot_FullR']:.2f}"
        mt = r["M_total"]
        mstr = f"2^{mt['log2_bits']:.1f}b / 2^{mt['log2_blocks_128b']:.1f}blk ({mt['gib_str']})"
        print(
            f"{r['system']:<3} | {r['cipher']:<12} | {r['order']:<4} | {r['name']:<30} | {r['D_exact']:<11} | "
            f"{toff:<9} | {ton:<8} | {tge:<13} | {tsb:<7} | {tfr:<8} | {mstr}"
        )
    print("=" * 138)
    print("Notes:")
    print("  - T_tot(GE/+D) shows log2(T_off + T_on) / log2(D + T_off + T_on) in Midori GE full-encryption equivalents.")
    r9c = next(r for r in rows if r["name"] == "9R Gen 2R-IS@(7,8) (k=1)")
    r11f = next(r for r in rows if r["name"] == "11R Diff-MITM + PP (H-indep)")
    r10c = next(r for r in rows if r["name"] == "10R Diff-MITM + PP (H-indep)" and r["order"] == "code")
    print(f"  - 9R code Gen 2R-IS@(7,8): T(GE)=2^{r9c['T_tot_GE']:.2f}, T(Sbox)=2^{r9c['T_tot_Sbox']:.2f}, T(FullR)=2^{r9c['T_tot_FullR']:.2f} (< 2^128), while ultra-conservative 1-enc/step = 2^{r9c['T_tot_Ultra1Enc']:.2f}.")
    print(f"  - 11R fig / 10R code Diff-MITM + PP: T_tot uses exact r_in=1 A^{{-1}}+DDT hi_0 filter (~43.7b filtered); without hi_0 filter, T(FullR)=2^{r11f['T_tot_NoHi0Filter_FullR']:.2f} (11R fig) / 2^{r10c['T_tot_NoHi0Filter_FullR']:.2f} (10R code).")

    out_path = os.path.join(os.path.dirname(__file__), "table1_cost_units.json")
    with open(out_path, "w") as f:
        json.dump({
            "cost_model": {
                "ge_sbox_4bit": GE_SBOX,
                "ge_xor_2in": GE_XOR,
                "ge_inv": GE_INV,
                "sboxes_per_round": SBOXES_PER_ROUND,
                "xors_per_round": XORS_PER_ROUND,
                "invs_per_round_max": INVS_PER_ROUND,
                "ge_per_round": GE_PER_ROUND,
            },
            "attacks": rows,
        }, f, indent=2)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
