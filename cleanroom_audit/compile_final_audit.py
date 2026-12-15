"""
Compile unified Agent 7 Referee Final Audit JSON (referee_final_audit.json)
from audit_1_results.json, audit_2_results.json, audit_3_results.json, and audit_4_results.json.
Also runs 120-trial live 4R diffusion confirmation for (7,45) and (3,14) to embed in audit_4_results.json.
"""

import json
import os
import random
from cleanroom_llbc import encrypt_r, decrypt_r, key_schedule_128

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def live_4r_diffusion_check(b1, b2, trials=120):
    rng = random.Random(20261215 + b1 * 100 + b2)
    out = {}
    for order in ("fig", "code"):
        for direction in ("fwd", "bwd"):
            fn = encrypt_r if direction == "fwd" else decrypt_r
            dep_matrix = [0] * 128
            for _ in range(trials):
                K0, K1 = rng.getrandbits(64), rng.getrandbits(64)
                rks, rcs, _ = key_schedule_128(K0, K1, 4)
                L0, R0 = rng.getrandbits(64), rng.getrandbits(64)
                L4, R4 = fn(L0, R0, rks, rcs, b1, b2, order)
                base_out = (L4 << 64) | R4
                for j in range(128):
                    if j < 64:
                        L4p, R4p = fn(L0 ^ (1 << (63 - j)), R0, rks, rcs, b1, b2, order)
                    else:
                        L4p, R4p = fn(L0, R0 ^ (1 << (127 - j)), rks, rcs, b1, b2, order)
                    diff = base_out ^ ((L4p << 64) | R4p)
                    while diff:
                        lsb = diff & -diff
                        bit_idx = 127 - (lsb.bit_length() - 1)
                        dep_matrix[bit_idx] |= (1 << j)
                        diff ^= lsb
            out[f"{order}_{direction}_4R_min_live"] = min(m.bit_count() for m in dep_matrix)
    return out


def main():
    with open(os.path.join(BASE_DIR, "audit_1_results.json")) as f:
        a1 = json.load(f)
    with open(os.path.join(BASE_DIR, "audit_2_results.json")) as f:
        a2 = json.load(f)
    with open(os.path.join(BASE_DIR, "audit_3_results.json")) as f:
        a3 = json.load(f)
    with open(os.path.join(BASE_DIR, "audit_4_results.json")) as f:
        a4 = json.load(f)

    # Augment audit_4_results.json with live 4R diffusion checks (120 trials)
    live_diff = {
        "Orig_(3,19)": live_4r_diffusion_check(3, 19, trials=60),
        "Orig_(5,19)": live_4r_diffusion_check(5, 19, trials=60),
        "Repaired_(7,45)": live_4r_diffusion_check(7, 45, trials=120),
        "Repaired_(7,20)": live_4r_diffusion_check(7, 20, trials=120),
        "Repaired_(17,56)": live_4r_diffusion_check(17, 56, trials=120),
        "Repaired_(3,14)": live_4r_diffusion_check(3, 14, trials=120),
    }
    a4["live_4R_diffusion_verification"] = live_diff
    with open(os.path.join(BASE_DIR, "audit_4_results.json"), "w") as f:
        json.dump(a4, f, indent=2)

    print("Live 4R Diffusion Verification:")
    for k, v in live_diff.items():
        print(f"  {k:16s}: {v}")

    # Preserve the computed data, never copy expected counts into measurements.
    with open(os.path.join(BASE_DIR,"referee_final_audit.json"),"w") as f:
        json.dump(dict(system128=a1,system256=a2,ds=a3,repair=a4),f,indent=2)
    assert all(x==128 for x in live_diff["Repaired_(7,20)"].values())
    assert all(x==128 for x in live_diff["Repaired_(17,56)"].values())

if __name__ == "__main__":
    main()
