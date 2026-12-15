"""Normalized three-metric cost estimates (GE, S-box, Full-Round) for revised 7R KP and Diff-MITM rows.
For S&C, DS-MITM, and H-independent System A, see the corresponding audit/experiment logs.
These are analytical estimates grounded in the exact LLBC round gate/S-box counts, not measured runtimes.
"""
import json
import math
import os
from pathlib import Path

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
# 2. Attack Builders (Consistent Partial-Round Accounting Across All 3 Metrics)
# ==============================================================================
def build_kp_mitm(
    name, cipher, order, R, kappa,
    df, db, dc, m_bits, d_kp,
    r_fwd_full, fwd_last_sbox,
    r_bwd_full, bwd_last_sbox,
    r_fwd_coarse, r_bwd_coarse,
    t_verify=1,
):
    full_ge = R * GE_PER_ROUND
    full_sb = R * SBOXES_PER_ROUND

    fwd_ge = r_fwd_full * GE_PER_ROUND + partial_round_ge(fwd_last_sbox, m_bits)
    fwd_sb = r_fwd_full * SBOXES_PER_ROUND + fwd_last_sbox
    fwd_fr = r_fwd_coarse / R

    bwd_ge = r_bwd_full * GE_PER_ROUND + partial_round_ge(bwd_last_sbox, m_bits)
    bwd_sb = r_bwd_full * SBOXES_PER_ROUND + bwd_last_sbox
    bwd_fr = r_bwd_coarse / R

    n_fwd_log2 = math.log2(d_kp) + df
    n_bwd_log2 = math.log2(d_kp) + db
    n_ver_log2 = math.log2(t_verify) + max(0.0, kappa - (d_kp - 1) * m_bits)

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
    entry_bits = (d_kp - 1) * m_bits + min(df - dc, db - dc)
    mem_mitm_bits = min(df - dc, db - dc) + math.log2(max(1, entry_bits))
    mem_data_bits = d_log2 + 8.0
    mem_total_bits = log2_add(mem_mitm_bits, mem_data_bits)

    assert t_on_ge <= t_on_fr + 1e-9 and t_on_sb <= t_on_fr + 1e-9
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


def build_dmitm_pp(
    name, cipher, order, R, kappa,
    p_weight, k_out, n5, n19,
):
    """
    Consistent partial-round accounting for r_out=2 Diff-MITM matching across T_full, T_Sbox, and T_GE:
      - Full-round unit (T_full): 2.0 / R (two outer rounds counted conservatively at full-round granularity).
      - GE unit (T_GE): 1 full outer round (R-1) + 1 partial round (R-2) with (n5 + n19) active S-boxes -> strictly <= 2.0 / R.
      - S-box unit (T_Sbox): 32 S-boxes (R-1) + (n5 + n19) active S-boxes (R-2) -> strictly <= 64 / (32*R) = 2.0 / R.
      - Recovery term: conservative 2^{p + 128} (does not rely on unverified hi_0 filtering).
    """
    full_ge = R * GE_PER_ROUND
    full_sb = R * SBOXES_PER_ROUND

    match_fr = 2.0 / R
    match_ge = GE_PER_ROUND + partial_round_ge(n5 + n19, n_out_bits=64)
    match_sboxes = SBOXES_PER_ROUND + (n5 + n19)

    assert match_ge / full_ge <= match_fr + 1e-12
    assert match_sboxes / full_sb <= match_fr + 1e-12

    n_match_log2 = float(p_weight + k_out)
    n_rec_pp_log2 = float(p_weight + 128)

    t_on_ge = log2_add(n_match_log2 + math.log2(match_ge / full_ge), n_rec_pp_log2)
    t_on_sb = log2_add(n_match_log2 + math.log2(match_sboxes / full_sb), n_rec_pp_log2)
    t_on_fr = log2_add(n_match_log2 + math.log2(match_fr), n_rec_pp_log2)

    assert t_on_ge <= t_on_fr + 1e-9 and t_on_sb <= t_on_fr + 1e-9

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
        "M_MITM": format_memory(mem_bits),
        "M_total": format_memory(mem_bits),
        "params": f"p={p_weight}, k_in=0, k_out={k_out} (n5={n5}, n19={n19})",
    }


def build_all_attacks():
    root = Path(__file__).resolve().parents[1]
    trails = json.loads((root / "specs" / "best_dmitm_256.json").read_text(encoding="utf-8"))
    rows = []
    for order, df, db, dc, bits, d in [
        ("fig", 121, 109, 102, [0], 7),
        ("code", 110, 116, 98, [37], 12),
        ("code", 119, 119, 110, [37, 57, 58, 59], 3),
    ]:
        n = sum(
            len({((y - r) % 64) // 4 for y in bits for r in offsets})
            for offsets in ((25, 41, 44), (0, 22, 25, 44))
        )
        row = build_kp_mitm("7R KP", "LLBC-128-128", order, 7, 128, df, db, dc, len(bits), d, 2, n, 3, n, 3, 4)
        row.update(bits=bits, partial_boxes=n)
        rows.append(row)

    dmitm_specs = [
        ("10R Diff-MITM (min-weight, Markov)", "fig", trails["fig"]["10"]),
        ("10R Diff-MITM (collapse-free, 0/100 dead keys)", "fig", trails["fig"]["10_collapse_free"]),
        ("10R Diff-MITM (collapse-free, 0/100 dead keys)", "code", trails["code"]["10"]),
        ("11R Diff-MITM (rejected: exceeds codebook)", "fig", trails["fig"]["11"]),
    ]
    for label, order, x in dmitm_specs:
        row = build_dmitm_pp(label, "LLBC-128-256", order, x["R"], 256, x["p"], x["k_out"], x["n5"], x["n19"])
        row.update(
            delta=x["delta"],
            weights=x["weights"],
            fits_codebook=(x["p"] + 1 <= 128),
            collapse_free=x.get("collapse_free", None),
        )
        rows.append(row)
    return rows


if __name__ == "__main__":
    rows = build_all_attacks()
    print(json.dumps(rows, indent=2))
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "table1_cost_units.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
