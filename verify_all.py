#!/usr/bin/env python3
"""
One-command reproducibility runner for the JISA LLBC single-key MITM & +0 GE repair paper.
Runs the clean-room audit suite, all 4 live reduced-key-space witnesses, unified cost-unit check,
and +0 GE / +0 depth repair verification from a clean state.
"""
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Clean-Room Audit 1 (128-bit System A)", "cleanroom_audit/audit_1_sk_128.py", "cleanroom_audit"),
    ("Clean-Room Audit 2 (256-bit H-independent System A)", "cleanroom_audit/audit_2_sk_256.py", "cleanroom_audit"),
    ("Clean-Room Audit 3 (DS-MITM 9R Ceiling)", "cleanroom_audit/audit_3_dsmitm.py", "cleanroom_audit"),
    ("Clean-Room Audit 4 (+0 GE Repair Verification)", "cleanroom_audit/audit_4_repair.py", "cleanroom_audit"),
    ("Clean-Room Unified Audit Compiler", "cleanroom_audit/compile_final_audit.py", "cleanroom_audit"),
    ("Unified Three-Metric Cost Units (Table 1)", "exp5_witnesses/cost_units_mitm.py", "."),
    ("Witness 1: 7R LLBC-128-128 SK-KP MITM", "exp5_witnesses/witness_1_7r_128_kp.py", "."),
    ("Witness 2: 9R LLBC-128-128 Splice-and-Cut 2R-IS", "exp5_witnesses/witness_2_9r_128_sc_2ris.py", "."),
    ("Witness 3: 7R LLBC-128-256 H-Independent KP (5 H)", "exp5_witnesses/witness_3_7r_256_kp_5H.py", "."),
    ("Witness 4: 11R LLBC-128-256 Diff-MITM (5 H)", "exp5_witnesses/witness_4_11r_256_dmitm_5H.py", "."),
    ("Hardware Repair Evaluation (+0 GE / +0 Depth)", "exp6_repair/exp6_repair_eval.py", "."),
    ("Live 8R System A (code) Verification", "exp1_sysA_128/exp1a_verify_8r_and_proof.py", "."),
    ("Live 8R System A (256-bit 2R-PIS) Verification", "exp2_sysA_256/exp2_live_verify.py", "."),
    ("Live 9R DS-MITM Verification", "exp3_dsmitm/dsmitm_live_verify.py", "."),
]


def main() -> int:
    t_total = time.time()
    passed = 0
    failed = []

    print("=" * 72)
    print("LLBC Single-Key MITM & +0 GE Repair — Clean-Room Reproducibility Suite")
    print("=" * 72)

    for label, rel_script, rel_cwd in STEPS:
        script_path = REPO_ROOT / rel_script
        cwd_path = REPO_ROOT / rel_cwd
        t0 = time.time()
        print(f"\n[RUN] {label} ({rel_script})...", flush=True)
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(cwd_path),
            capture_output=True,
            text=True,
        )
        dt = time.time() - t0
        if proc.returncode == 0:
            passed += 1
            print(f"[PASS] {label} ({dt:.2f}s)")
        else:
            failed.append((label, rel_script, proc.returncode))
            print(f"[FAIL] {label} (rc={proc.returncode}, {dt:.2f}s)")
            print("--- STDERR ---")
            print(proc.stderr[-1500:])
            print("--- STDOUT ---")
            print(proc.stdout[-1000:])

    print("\n" + "=" * 72)
    print(f"Summary: {passed}/{len(STEPS)} passed in {time.time() - t_total:.2f}s")
    if failed:
        for lbl, scr, rc in failed:
            print(f"  FAILED: {lbl} ({scr}) rc={rc}")
        return 1
    print("ALL CLEAN-ROOM REPRODUCIBILITY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
