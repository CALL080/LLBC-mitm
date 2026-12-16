#!/usr/bin/env python3
"""
One-command clean-room reproducibility runner for LLBC Single-Key MITM & +0 GE Repair (True Eq. 5).
Runs spec verification, all 4 clean-room audits + unified compiler, all 4 live witnesses
(with Witness 4 targeting the surviving 10R code collapse-free Diff-MITM), unified three-metric
cost units, +0 GE repair evaluation (including 5R DS-MITM absorption), and live System A / DS-MITM verifications.
Fails immediately (non-zero exit) if any step fails.
"""
import os
os.environ["PYTHONUTF8"] = "1"
import subprocess
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Cross-Implementation Spec & Trail Verification", "test_spec.py", "."),
    ("Clean-Room Audit 1 (128-bit System A, True Eq. 5)", "cleanroom_audit/audit_1_sk_128.py", "cleanroom_audit"),
    ("Clean-Room Audit 2 (256-bit H-Independent System A)", "cleanroom_audit/audit_2_sk_256.py", "cleanroom_audit"),
    ("Clean-Room Audit 3 (DS-MITM 9R Ceiling)", "cleanroom_audit/audit_3_dsmitm.py", "cleanroom_audit"),
    ("Clean-Room Audit 4 (+0 GE Repair Verification)", "cleanroom_audit/audit_4_repair.py", "cleanroom_audit"),
    ("Clean-Room Unified Audit Compiler", "cleanroom_audit/compile_final_audit.py", "cleanroom_audit"),
    ("Unified Three-Metric Cost Units (GE / S-box / Full-Round)", "exp5_witnesses/cost_units_mitm.py", "."),
    ("Witness 1: 7R LLBC-128-128 SK-KP MITM", "exp5_witnesses/witness_1_7r_128_kp.py", "."),
    ("Witness 2: 9R LLBC-128-128 Splice-and-Cut 2R-IS", "exp5_witnesses/witness_2_9r_128_sc_2ris.py", "."),
    ("Witness 3: 7R LLBC-128-256 H-Independent KP (5 H)", "exp5_witnesses/witness_3_7r_256_kp_5H.py", "."),
    ("Witness 4: 10R LLBC-128-256 Collapse-Free Diff-MITM (5 H)", "exp5_witnesses/witness_4_10r_256_dmitm_5H.py", "."),
    ("Zero-Gate-Overhead Wiring Repair Evaluation (+0 GE / +0 Depth)", "exp6_repair/exp6_repair_eval.py", "."),
    ("Wiring Repair 5R DS-MITM Absorption Evaluation", "exp6_repair/exp6b_repair_dsmitm.py", "."),
    ("Live 8R System A (code) Verification", "exp1_sysA_128/exp1a_verify_8r_and_proof.py", "."),
    ("Live 8R System A (256-bit 2R-PIS) Verification", "exp2_sysA_256/exp2_live_verify.py", "."),
    ("Live 9R DS-MITM Verification", "exp3_dsmitm/dsmitm_live_verify.py", "."),
]


def main() -> int:
    t_total = time.time()
    passed = 0

    print("=" * 72)
    print("LLBC Single-Key MITM & +0 GE Repair -- Clean-Room Reproducibility Suite")
    print("=" * 72)

    for idx, (label, rel_script, rel_cwd) in enumerate(STEPS, 1):
        script_path = REPO_ROOT / rel_script
        cwd_path = REPO_ROOT / rel_cwd
        t0 = time.time()
        print(f"\n[{idx:02d}/{len(STEPS):02d}] [RUN] {label} ({rel_script})...", flush=True)
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(cwd_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        dt = time.time() - t0
        if proc.returncode == 0:
            passed += 1
            print(f"[PASS] {label} ({dt:.2f}s)")
        else:
            print(f"[FAIL] {label} (rc={proc.returncode}, {dt:.2f}s)")
            print("--- STDERR ---")
            print(proc.stderr[-1500:])
            print("--- STDOUT ---")
            print(proc.stdout[-1000:])
            print("\nABORTING IMMEDIATELY ON FIRST FAILURE.")
            return proc.returncode if proc.returncode != 0 else 1

    print("\n" + "=" * 72)
    print(f"Summary: {passed}/{len(STEPS)} passed in {time.time() - t_total:.2f}s")
    print("ALL CLEAN-ROOM REPRODUCIBILITY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
