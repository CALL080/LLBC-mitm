"""
Compile unified Agent 7 Referee Final Audit JSON (referee_final_audit.json)
from audit_1_results.json, audit_2_results.json, audit_3_results.json, and audit_4_results.json.
Also runs 120-trial live 4R diffusion confirmation for (7,45) and (3,14) to embed in audit_4_results.json.
"""

import json
import os
import random
from cleanroom_llbc import encrypt_r, decrypt_r, key_schedule_128

BASE_DIR = os.path.dirname(__file__)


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
        "Repaired_(3,14)": live_4r_diffusion_check(3, 14, trials=120),
    }
    a4["live_4R_diffusion_verification"] = live_diff
    with open(os.path.join(BASE_DIR, "audit_4_results.json"), "w") as f:
        json.dump(a4, f, indent=2)

    print("Live 4R Diffusion Verification:")
    for k, v in live_diff.items():
        print(f"  {k:16s}: {v}")

    # Build Unified Referee Table 1 (all audited attacks + repair)
    unified_table_1 = [
        # --- Agent 1 (System A, LLBC-128-128) ---
        {
            "id": "A1-1",
            "agent": "Agent 1",
            "cipher": "LLBC-128-128",
            "order": "fig",
            "rounds": 9,
            "attack_type": "Pure SK-CP Splice-and-Cut + 2R-IS (ys=[2,3])",
            "D": "2^39.00 CP (k=1) / 2^40.00 CP (k=2)",
            "T_full_norm": "2^127.00 (k=1) / 2^127.17 (k=2)",
            "T_GE_Sbox_norm": "2^126.53 [cons 4/9] / 2^126.19 (k=2) [exact: 2^125.96]",
            "M": "2^3 table (2^39 data)",
            "live_verification": "500/500 true (0 IS/fwd/bwd fail), 132/500 null (exp 125.0)",
            "H_scope": "N/A (128-bit G KS)",
            "verdict": "ADOPT",
            "notes": "Exact match to Agent 1; false-positive check (2^126 at k=1, 2^124 at k=2) uses ONLY collected data (0 extra queries)."
        },
        {
            "id": "A1-2",
            "agent": "Agent 1",
            "cipher": "LLBC-128-128",
            "order": "code",
            "rounds": 8,
            "attack_type": "Pure SK-CP Splice-and-Cut + 1R-IS (ys=[14,15])",
            "D": "2^12.59 CP (k=3) / 2^13.00 CP (k=4)",
            "T_full_norm": "2^124.03 (k=3) [clean 3b-Sbox: 2^123.35]",
            "T_GE_Sbox_norm": "2^123.21 (k=4) [exact: 2^122.85; clean 3b: 2^122.36]",
            "M": "2^6 table (2^13 data)",
            "live_verification": "500/500 true (0 IS/fwd/bwd fail), 104/500 null (exp 125.0)",
            "H_scope": "N/A (128-bit G KS)",
            "verdict": "ADOPT",
            "notes": "Exact 4-decimal match to Agent 1; clean-room 3-bit S1[0]/S2[3] optimization further improves to T_full=2^123.35 / T_part=2^122.36."
        },
        # --- Agent 2 (System A, LLBC-128-256) ---
        {
            "id": "A2-1",
            "agent": "Agent 2",
            "cipher": "LLBC-128-256",
            "order": "fig",
            "rounds": 7,
            "attack_type": "SK-KP MITM (H-independent)",
            "D": "277 KP (Agent 2) / 276 KP (clean)",
            "T_full_norm": "2^213.92 EA [no-EA: 2^214.11] (Agent 2 claimed 2^206.04)",
            "T_GE_Sbox_norm": "2^212.70 EA [no-EA: 2^212.89] (clean bit-level: 2^220.72)",
            "M": "2^205 entries (Agent 2) / 2^213 (clean)",
            "live_verification": "250/250 true (50/50 x 5 H), 119/250 null (exp 125.0); Feistel W_256->MK 50/50 x 5 H",
            "H_scope": "Distinguisher & W_256 recovery: H-agnostic; full MK inversion: ANY H via forward H^2 Feistel recurrence (bijectivity/linearity NOT required)",
            "verdict": "MODIFY",
            "notes": "CRITICAL COST CORRECTION: Agent 2 omitted unavoidable plaintext-evaluation factor (D in fwd, E_bwd = |K_F|+1.33 in optimal trie early-abort bwd), adding +7.90b (full) / +6.68b (GE/S-box). Attack remains valid and << 2^256."
        },
        {
            "id": "A2-2",
            "agent": "Agent 2",
            "cipher": "LLBC-128-256",
            "order": "code",
            "rounds": 7,
            "attack_type": "SK-KP MITM (H-independent)",
            "D": "272 KP",
            "T_full_norm": "2^220.93 EA [no-EA: 2^221.09] (clean: 2^218.92; claimed 2^213.04)",
            "T_GE_Sbox_norm": "2^219.70 EA [no-EA: 2^219.87] (clean: 2^217.70)",
            "M": "2^212 entries (Agent 2) / 2^210 (clean)",
            "live_verification": "250/250 true (50/50 x 5 H), 122/250 null (exp 125.0); Feistel W_256->MK 50/50 x 5 H",
            "H_scope": "Distinguisher & W_256 recovery: H-agnostic; full MK inversion: ANY H via forward H^2",
            "verdict": "MODIFY",
            "notes": "CRITICAL COST CORRECTION: Omitted plaintext-evaluation factor adds +7.90b (full) / +6.68b (GE/S-box). Clean-room bit-level (df=db=210) is 2 bits better than Agent 2's 212."
        },
        {
            "id": "A2-3",
            "agent": "Agent 2",
            "cipher": "LLBC-128-256",
            "order": "fig",
            "rounds": 8,
            "attack_type": "Pure SK-CP 2R Partial IS (L_4[12], H-independent)",
            "D": "192 CP (Agent 2) / 204 CP (clean)",
            "T_full_norm": "2^211.94 EA [no-EA: 2^212.59] (claimed 2^205.09; clean: 2^220.16)",
            "T_GE_Sbox_norm": "2^210.52 EA [no-EA: 2^211.17] (clean: 2^218.75)",
            "M": "2^120 entries (Agent 2) / 2^141 (clean)",
            "live_verification": "250/250 true (50/50 x 5 H), 111/250 null (exp 125.0); Feistel W_256->MK 50/50 x 5 H",
            "H_scope": "Distinguisher & W_256 recovery: H-agnostic; full MK inversion: ANY H via forward H^2",
            "verdict": "MODIFY",
            "notes": "CRITICAL COST CORRECTION: Optimal trie early-abort still evaluates E_bwd = |K_F|+1.33 = 122.33 plaintexts per K_B guess (+6.93b), raising T from 2^205.09 to 2^211.94 full / 2^210.52 GE-Sbox (no-EA: 2^212.59 / 2^211.17). Remains valid & << 2^256."
        },
        {
            "id": "A2-4",
            "agent": "Agent 2",
            "cipher": "LLBC-128-256",
            "order": "code",
            "rounds": 8,
            "attack_type": "Pure SK-CP 2R Partial IS (L_4[0], H-independent)",
            "D": "221 CP (Agent 2) / 224 CP (clean)",
            "T_full_norm": "2^219.35 EA [no-EA: 2^219.79] (claimed 2^212.09; clean: 2^217.36)",
            "T_GE_Sbox_norm": "2^217.94 EA [no-EA: 2^218.37] (clean: 2^215.95)",
            "M": "2^161 entries (Agent 2) / 2^162 (clean)",
            "live_verification": "250/250 true (50/50 x 5 H), 122/250 null (exp 125.0); Feistel W_256->MK 50/50 x 5 H",
            "H_scope": "Distinguisher & W_256 recovery: H-agnostic; full MK inversion: ANY H via forward H^2",
            "verdict": "MODIFY",
            "notes": "CRITICAL COST CORRECTION: E_bwd = 163.33 (+7.35b) raises T from 2^212.09 to 2^219.35 full / 2^217.94 GE-Sbox (clean-room bit-level: 2^217.36 full / 2^215.95 GE-Sbox). Remains valid & << 2^256."
        },
        # --- Agent 3 (System B, 8R & 9R DS-MITM, 12 configs) ---
        {
            "id": "A3-1",
            "agent": "Agent 3",
            "cipher": "LLBC-128-128",
            "order": "fig",
            "rounds": 8,
            "attack_type": "DS-MITM 1+5+2 (P=52 claimed / 72 clean-abs)",
            "D": "2^16.00 CP",
            "T_full_norm": "2^68.09 (Agent 3 S-box gran.) / 2^78.83 (clean conservative)",
            "T_GE_Sbox_norm": "Same as normalized full-R (raw S-box +8.00b, raw GE +13.78b)",
            "M": "2^52.99 blk / 2^26.99 GiB (Agent 3) | 2^72.99 blk / 2^46.99 GiB (clean)",
            "live_verification": "200/200 true, 0/200 null",
            "H_scope": "N/A (128-bit G KS)",
            "verdict": "MODIFY",
            "notes": "Live 200/200 verified. Flag (1) raw vs normalized GE/S-box units in Agent 3 JSON, and (2) nibble-13 in s1_d[16] (clean k_out=64 vs claimed 52). Both well below 2^128."
        },
        {
            "id": "A3-2",
            "agent": "Agent 3",
            "cipher": "LLBC-128-128",
            "order": "fig",
            "rounds": 9,
            "attack_type": "DS-MITM 2+5+2 (P=52 claimed / 72 clean-abs)",
            "D": "2^57.00 CP",
            "T_full_norm": "2^107.83 (Agent 3) / 2^119.83 (clean conservative)",
            "T_GE_Sbox_norm": "Normalized (raw S-box +8.17b, raw GE +13.95b)",
            "M": "2^52.99 blk / 2^26.99 GiB (Agent 3) | 2^72.99 blk / 2^46.99 GiB (clean)",
            "live_verification": "200/200 true, 0/200 null",
            "H_scope": "N/A (128-bit G KS)",
            "verdict": "MODIFY",
            "notes": "Live 200/200 verified. Normalize raw GE/S-box units and document nibble-13 conservative bound (2^119.83 << 2^128)."
        },
        {
            "id": "A3-3",
            "agent": "Agent 3",
            "cipher": "LLBC-128-128",
            "order": "fig",
            "rounds": 9,
            "attack_type": "DS-MITM 1+5+3 min-M (P=52 claimed / 72 clean-abs)",
            "D": "2^16.00 CP",
            "T_full_norm": "2^117.15 (Agent 3) / 2^124.83 (clean conservative)",
            "T_GE_Sbox_norm": "Normalized (raw S-box +8.17b, raw GE +13.95b)",
            "M": "2^52.99 blk / 2^26.99 GiB (Agent 3) | 2^72.99 blk / 2^46.99 GiB (clean)",
            "live_verification": "200/200 true, 0/200 null",
            "H_scope": "N/A (128-bit G KS)",
            "verdict": "MODIFY",
            "notes": "Live 200/200 verified. Normalize raw GE/S-box units and document conservative k_out=112 bound (2^124.83 < 2^128)."
        },
        {
            "id": "A3-4",
            "agent": "Agent 3",
            "cipher": "LLBC-128-128",
            "order": "fig",
            "rounds": 9,
            "attack_type": "DS-MITM 1+5+3 min-T (P=88 claimed / 96 clean-abs)",
            "D": "2^16.00 CP",
            "T_full_norm": "2^111.15 (Agent 3) / 2^119.83 (clean conservative)",
            "T_GE_Sbox_norm": "Normalized (raw S-box +8.17b, raw GE +13.95b)",
            "M": "2^88.99 blk / 2^62.99 GiB (Agent 3) | 2^96.99 blk / 2^70.99 GiB (clean)",
            "live_verification": "200/200 true, 0/200 null",
            "H_scope": "N/A (128-bit G KS)",
            "verdict": "MODIFY",
            "notes": "Live 200/200 verified. Normalize raw GE/S-box units and document conservative k_out=112 bound (2^119.83 < 2^128)."
        },
        {
            "id": "A3-5",
            "agent": "Agent 3",
            "cipher": "LLBC-128-128",
            "order": "code",
            "rounds": 8,
            "attack_type": "DS-MITM 1+5+2 (P=92 claimed / 88 clean-abs)",
            "D": "2^16.00 CP",
            "T_full_norm": "2^96.52 (Agent 3) / 2^92.46 (clean-abs)",
            "T_GE_Sbox_norm": "Normalized (raw S-box +8.00b, raw GE +13.78b)",
            "M": "2^88.99 blk / 2^62.99 GiB",
            "live_verification": "200/200 true, 0/200 null",
            "H_scope": "N/A (128-bit G KS)",
            "verdict": "ADOPT",
            "notes": "Live 200/200 verified; clean-room P_abs=88 yields even lower T=2^92.46. Normalize raw GE/S-box columns in table."
        },
        {
            "id": "A3-6",
            "agent": "Agent 3",
            "cipher": "LLBC-128-128",
            "order": "code",
            "rounds": 9,
            "attack_type": "DS-MITM 2+5+2 (P=92 claimed / 88 clean-abs)",
            "D": "2^61.00 CP",
            "T_full_norm": "2^115.83 (Agent 3) / 2^119.83 (clean conservative)",
            "T_GE_Sbox_norm": "Normalized (raw S-box +8.17b, raw GE +13.95b)",
            "M": "2^88.99 blk / 2^62.99 GiB",
            "live_verification": "200/200 true, 0/200 null",
            "H_scope": "N/A (128-bit G KS)",
            "verdict": "ADOPT",
            "notes": "Live 200/200 verified; conservative k_out=60 gives 2^119.83 (vs Agent 3 2^115.83). Normalize raw GE/S-box columns."
        },
        {
            "id": "A3-7",
            "agent": "Agent 3",
            "cipher": "LLBC-128-256",
            "order": "fig",
            "rounds": 8,
            "attack_type": "DS-MITM 1+5+2 (P=140 claimed / 148 clean-abs)",
            "D": "2^16.00 CP",
            "T_full_norm": "2^156.19 (linear H) / 2^164.00 (arbitrary/nonlinear H)",
            "T_GE_Sbox_norm": "Normalized (raw S-box +8.00b, raw GE +13.78b)",
            "M": "2^148.99 blk / 2^122.99 GiB",
            "live_verification": "200/200 true (40/40 x 5 H), 0/200 null",
            "H_scope": "Distinguisher & outer RK: H-agnostic; full MK exhaustive search: 2^156 (linear H) vs 2^164 (nonlinear H, k_in=8 cannot reduce W_256 loop)",
            "verdict": "MODIFY",
            "notes": "Live 200/200 verified (all 5 H). Exact k_in=8, k_out=92 match. Must distinguish linear-H (2^156.19) vs nonlinear-H (2^164.00) T_exh and normalize GE/S-box units."
        },
        {
            "id": "A3-8",
            "agent": "Agent 3",
            "cipher": "LLBC-128-256",
            "order": "fig",
            "rounds": 9,
            "attack_type": "DS-MITM 2+5+2 (P=140 claimed / 148 clean-abs)",
            "D": "2^80.00 CP (N_ds=2)",
            "T_full_norm": "2^170.83 (round gran.) / 2^168.35 (S-box gran.) [nonlin H: 2^170.84]",
            "T_GE_Sbox_norm": "Normalized (raw S-box +8.17b, raw GE +13.95b)",
            "M": "2^148.99 blk / 2^122.99 GiB",
            "live_verification": "200/200 true (40/40 x 5 H), 0/200 null",
            "H_scope": "Fully H-independent total complexity (T_exh=2^164 remains subdominant even for arbitrary nonlinear H!)",
            "verdict": "ADOPT",
            "notes": "Live 200/200 verified (all 5 H). Exact k_in=72, k_out=92, k_eff=164 match. Headline 9R 128-256 fig attack is invariant across linear & nonlinear H! Normalize raw GE/S-box units."
        },
        {
            "id": "A3-9",
            "agent": "Agent 3",
            "cipher": "LLBC-128-256",
            "order": "fig",
            "rounds": 9,
            "attack_type": "DS-MITM 1+5+3 (P=140 claimed / 148 clean-abs)",
            "D": "2^16.00 CP (N_ds=3)",
            "T_full_norm": "2^221.53 (Agent 3, k_out=208) / 2^234.83 (clean, k_out=220)",
            "T_GE_Sbox_norm": "Normalized (raw S-box +8.17b, raw GE +13.95b)",
            "M": "2^148.99 blk / 2^122.99 GiB",
            "live_verification": "200/200 true (40/40 x 5 H), 0/200 null",
            "H_scope": "Fully H-independent total complexity (T_exh <= 2^52 negligible for all H)",
            "verdict": "MODIFY",
            "notes": "Live 200/200 verified (all 5 H). Clean-room nibble-level k_out=220 vs Agent 3's 208 (document conservative 2^234.83 or verify 12-bit reduction). Normalize raw GE/S-box units."
        },
        {
            "id": "A3-10",
            "agent": "Agent 3",
            "cipher": "LLBC-128-256",
            "order": "code",
            "rounds": 8,
            "attack_type": "DS-MITM 1+5+2 (P=160 raw / 152 abs)",
            "D": "2^16.00 CP",
            "T_full_norm": "2^160.20 (clean-abs lin H) / 2^165.36 (Agent 3 lin H) / 2^168.00 (nonlin H)",
            "T_GE_Sbox_norm": "Normalized (raw S-box +8.00b, raw GE +13.78b)",
            "M": "2^152.99 blk / 2^126.99 GiB",
            "live_verification": "200/200 true (40/40 x 5 H), 0/200 null",
            "H_scope": "Distinguisher & outer RK: H-agnostic; full MK exhaustive search: 2^160 (linear H) vs 2^168 (nonlinear H)",
            "verdict": "MODIFY",
            "notes": "Live 200/200 verified (all 5 H). Exact P=160, k_in=8, k_out=88 match. Must report nonlinear-H T_exh=2^168.00 alongside linear-H bound and normalize GE/S-box units."
        },
        {
            "id": "A3-11",
            "agent": "Agent 3",
            "cipher": "LLBC-128-256",
            "order": "code",
            "rounds": 9,
            "attack_type": "DS-MITM 2+5+2 (P=160 raw / 152 abs)",
            "D": "2^84.00 CP (N_ds=2)",
            "T_full_norm": "2^170.83 (lin H) / 2^171.02 (nonlin H) [S-box gran: 2^168.44 / 2^169.36]",
            "T_GE_Sbox_norm": "Normalized (raw S-box +8.17b, raw GE +13.95b)",
            "M": "2^152.99 blk / 2^126.99 GiB",
            "live_verification": "200/200 true (40/40 x 5 H), 0/200 null",
            "H_scope": "Nearly H-invariant (+0.19b round-gran / +0.92b S-box-gran for arbitrary nonlinear H)",
            "verdict": "ADOPT",
            "notes": "Live 200/200 verified (all 5 H). Exact P=160, k_in=76, k_out=88, k_eff=164 match. Note +0.19b/+0.92b nonlinear-H adjustment and normalize raw GE/S-box units."
        },
        {
            "id": "A3-12",
            "agent": "Agent 3",
            "cipher": "LLBC-128-256",
            "order": "code",
            "rounds": 9,
            "attack_type": "DS-MITM 1+5+3 (P=160 raw / 152 abs)",
            "D": "2^16.00 CP (N_ds=3)",
            "T_full_norm": "2^230.83 (round gran.) / 2^229.58 (S-box gran.)",
            "T_GE_Sbox_norm": "Normalized (raw S-box +8.17b, raw GE +13.95b)",
            "M": "2^152.99 blk / 2^126.99 GiB",
            "live_verification": "200/200 true (40/40 x 5 H), 0/200 null",
            "H_scope": "Fully H-independent total complexity (T_exh <= 2^56 negligible for all H)",
            "verdict": "ADOPT",
            "notes": "Live 200/200 verified (all 5 H). Exact P=160, k_in=8, k_out=216, k_eff=224 match. Normalize raw GE/S-box units."
        },
        # --- Agent 6 (Zero-GE Repair) ---
        {
            "id": "A6-1",
            "agent": "Agent 6",
            "cipher": "LLBC-128-128 / 256",
            "order": "fig & code",
            "rounds": "Full (20R/25R)",
            "attack_type": "Zero-GE Repair: (7,45) + G'_wire64_s7 (+ H'_wire128_s7)",
            "D": "N/A",
            "T_full_norm": "+0 GE, +0 gate depth",
            "T_GE_Sbox_norm": "32 XOR2 (G'), 64 XOR2 (H')",
            "M": "N/A",
            "live_verification": "MixWord (7,45) ranks (64,63,64) OK; G'_wire64_s7 rank=64, period>1000, nullities<=1b (0 at 20R) OK; H'_wire128_s7 rank=128, period>250 OK; BUT (7,45) live 4R diffusion is 128/128 (fig) and 126/128 (code, R_f=5)! Clean-room (3,14) gives ranks (64,63,64) AND live 128/128 (R_f=4) in ALL 4 directions.",
            "H_scope": "Explicit bijective 128-bit H'_wire128_s7 resolves undefined Eq.(6) bits [64..127]",
            "verdict": "MODIFY",
            "notes": "ADOPT G'_wire64_s7 and H'_wire128_s7 verbatim. MODIFY rotation recommendation: on true Li et al. MixWord Eq.(1) (verified 51/10000 against Table V), (7,45) achieves R_f=4 in fig F/B (128/128) and nibble-level code, but exact bit-level/live code F/B is 126/128 (R_f=5) due to 3-input-bit S1[0]/S2[3]. Switching to (3,14) achieves ranks (64,63,64) AND exact bit-level/live R_f=4 (128/128) in ALL 4 directions at +0 GE."
        }
    ]

    final_doc = {
        "referee": "Agent 7 (Blinded Zero-Import Referee)",
        "zero_import_compliance": "STRICT: Clean-room cipher (cleanroom_llbc.py) built solely from Li et al. (IEEE IoT-J 2025) specification and verified against Table V (51/10000 live hits vs 39.1 expected). Zero explorer .py files imported or read.",
        "verdict_summary": {
            "ADOPT": sum(1 for r in unified_table_1 if r["verdict"] == "ADOPT"),
            "MODIFY": sum(1 for r in unified_table_1 if r["verdict"] == "MODIFY"),
            "REJECT": sum(1 for r in unified_table_1 if r["verdict"] == "REJECT"),
            "total_audited": len(unified_table_1)
        },
        "unified_table_1": unified_table_1,
        "audit_1_sk_128": a1,
        "audit_2_sk_256": a2,
        "audit_3_dsmitm": a3,
        "audit_4_repair": a4
    }

    out_path = os.path.join(BASE_DIR, "referee_final_audit.json")
    with open(out_path, "w") as f:
        json.dump(final_doc, f, indent=2)
    print(f"\nSaved {out_path} ({len(unified_table_1)} audited items: "
          f"{final_doc['verdict_summary']['ADOPT']} ADOPT, "
          f"{final_doc['verdict_summary']['MODIFY']} MODIFY, "
          f"{final_doc['verdict_summary']['REJECT']} REJECT)")


if __name__ == "__main__":
    main()
