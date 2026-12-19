#!/usr/bin/env python3
"""
Experiment 6c: Repair Completeness, 4,096-Pair Diffusion Funnel, 4 Surviving Optimal
Pairs, Legacy (3,14) 64-Trial Round-Trip Verification, and (5,19) 3R Half-Branch DDT Asymmetry Audit.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from llbc_core import S1, S2, MASK64, rotl64, mixword, round_enc, round_dec
from exp6_repair_eval import (
    exact_bit_diffusion,
    make_G_candidate,
    build_ks_rows_from_G,
    check_kp_mitm,
)

OUT_DIR = _REPO_ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def audit_stage1_4096_funnel():
    """Exact Stage-1 filter over all 4,096 (b1, b2) in [0..63]^2: R_f = 4 in all 4 directions."""
    t0 = time.time()
    pass_s1 = []
    for b1 in range(64):
        for b2 in range(64):
            f_rf, b_rf, _, _ = exact_bit_diffusion([(b1, b2)], "fig", max_rounds=4)
            if f_rf != 4 or b_rf != 4:
                continue
            cf_rf, cb_rf, _, _ = exact_bit_diffusion([(b1, b2)], "code", max_rounds=4)
            if cf_rf == 4 and cb_rf == 4:
                pass_s1.append((b1, b2))
    dt = time.time() - t0
    assert len(pass_s1) == 839, f"Expected 839 Stage-1 survivors, got {len(pass_s1)}"
    return {"total_pairs": 4096, "stage1_rf4_all4_count": len(pass_s1), "elapsed_s": round(dt, 2)}


def audit_final_4_candidates():
    """Verify the 4 final surviving optimal pairs: {(7,20), (17,56), (35,8), (37,48)}."""
    Gp = make_G_candidate("swap", r1=3, r2=1, r3=0, r4=0, outer_rot64=7)
    P_ints = build_ks_rows_from_G(Gp, 10)
    cands = [(7, 20), (17, 56), (35, 8), (37, 48)]
    out = {}
    for b1, b2 in cands:
        res_fig = check_kp_mitm(P_ints, [(b1, b2)], "fig", R_list=(6, 7, 8))
        res_code = check_kp_mitm(P_ints, [(b1, b2)], "code", R_list=(6, 7, 8))
        assert not res_fig["7"]["attack_found"] and not res_code["7"]["attack_found"]
        assert not res_fig["8"]["attack_found"] and not res_code["8"]["attack_found"]
        f_rf, b_rf, _, _ = exact_bit_diffusion([(b1, b2)], "fig", max_rounds=4)
        cf_rf, cb_rf, _, _ = exact_bit_diffusion([(b1, b2)], "code", max_rounds=4)
        assert (f_rf, b_rf, cf_rf, cb_rf) == (4, 4, 4, 4)
        out[f"({b1},{b2})"] = {
            "rf_all4": [f_rf, b_rf, cf_rf, cb_rf],
            "kp_7r_8r_resistant": True,
        }
    return out


def audit_legacy_3_14_pocket():
    """Verify 64-trial live 6R round-trip sanity on legacy (3,14) + G'_wire64 (fig order)."""
    Gp = make_G_candidate("swap", r1=3, r2=1, r3=0, r4=0, outer_rot64=7)
    rng = random.Random(20260314)
    ok_trials = 0
    total_pairs = 0
    for _ in range(64):
        k0 = rng.getrandbits(64)
        k1 = rng.getrandbits(64)
        sk = []
        a, b = k0, k1
        for r in range(6):
            sk.append((a, b))
            a, b = Gp(b), a
        for _p in range(32):
            L, R = rng.getrandbits(64), rng.getrandbits(64)
            L0, R0 = L, R
            for r in range(6):
                L, R = round_enc(L, R, sk[r][0], sk[r][1], 0, 3, 14, order="fig")
            for r in range(5, -1, -1):
                L, R = round_dec(L, R, sk[r][0], sk[r][1], 0, 3, 14, order="fig")
            assert (L, R) == (L0, R0)
            total_pairs += 1
        ok_trials += 1
    assert ok_trials == 64 and total_pairs == 2048
    return {"trials": ok_trials, "verified_pairs": total_pairs}


def audit_519_3r_half_branch_ddt():
    """Verify (5,19) 10R JSON 3R half-branch DDT weights: fig bwd=52/fwd=54, code bwd=53/fwd=53."""
    with open(_REPO_ROOT / "specs" / "best_dmitm_256.json") as f:
        data = json.load(f)
    fig_w = data["fig"]["10"]["weights"]
    code_w = data["code"]["10"]["weights"]
    fig_bwd, fig_fwd = sum(fig_w[:3]), sum(fig_w[4:7])
    code_bwd, code_fwd = sum(code_w[:3]), sum(code_w[4:7])
    assert (fig_bwd, fig_fwd) == (52, 54), f"Unexpected fig 3R weights: {(fig_bwd, fig_fwd)}"
    assert (code_bwd, code_fwd) == (53, 53), f"Unexpected code 3R weights: {(code_bwd, code_fwd)}"
    return {
        "fig_weights": fig_w, "fig_3r_bwd": fig_bwd, "fig_3r_fwd": fig_fwd,
        "code_weights": code_w, "code_3r_bwd": code_bwd, "code_3r_fwd": code_fwd,
    }


def main():
    print("=== Exp 6c: Repair Completeness, 4,096 Funnel & (5,19) DDT Asymmetry Audit ===")
    s1 = audit_stage1_4096_funnel()
    print(f"  [PASS] Stage-1 4,096 funnel: {s1['stage1_rf4_all4_count']}/4096 achieve R_f=4 in all 4 dirs ({s1['elapsed_s']}s)")
    c4 = audit_final_4_candidates()
    print(f"  [PASS] Final 4 optimal candidates verified (7R/8R KP-MITM resistant): {list(c4.keys())}")
    ddt = audit_519_3r_half_branch_ddt()
    print(f"  [PASS] (5,19) 10R 3R half-branch DDT: fig bwd={ddt['fig_3r_bwd']}/fwd={ddt['fig_3r_fwd']}, code bwd={ddt['code_3r_bwd']}/fwd={ddt['code_3r_fwd']}")
    leg = audit_legacy_3_14_pocket()
    print(f"  [PASS] Legacy (3,14)+G' round-trip sanity: {leg['trials']}/64 keys, {leg['verified_pairs']}/2048 pairs")

    report = {"stage1_funnel": s1, "final_4_candidates": c4, "ddt_519_3r": ddt, "legacy_3_14_sanity": leg}
    out_path = OUT_DIR / "exp6c_repair_completeness.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
