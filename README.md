# Single-Key Meet-in-the-Middle Cryptanalysis and Zero-Overhead Hardware Repair of LLBC

Reproducibility artifact and verification repository accompanying:

> **Single-Key Meet-in-the-Middle Cryptanalysis and Zero-Overhead Hardware Repair of the Low-Latency IoT Block Cipher LLBC**  
> *(Submitted to Journal of Information Security and Applications)*

This repository contains **only** the cipher reference implementations (`fig` and `code` branch orderings, plus the five $H$ completions $\mathcal{H}_5$), algebraic/SAT/MITM search models, live reduced-key-space witnesses (`oracle.lock()`), clean-room audit scripts, and +0 GE / +0-depth hardware repair verification code. LaTeX sources and figure-plotting scripts are intentionally excluded to keep the verification artifact minimal and self-contained.

---

## 1. Quick Start (Clean-Room Verification)

Requirements: Python 3.10+ with `numpy` and `python-sat`.

```bash
pip install -r requirements.txt
python3 verify_all.py
```

`verify_all.py` executes all 14 core verification scripts from a clean state (~2 minutes on a standard CPU) and checks:
1. **Clean-Room Audits 1–4 & Unified Compiler** (`cleanroom_audit/`): Independent re-verification of all System A (128-bit & 256-bit), System B-1 (DS-MITM), and +0 GE repair claims.
2. **Unified Three-Metric Cost Accounting** (`exp5_witnesses/cost_units_mitm.py`): Exact $\log_2 T_{\mathrm{full}}$, $\log_2 T_{\mathrm{GE}}$, and $\log_2 T_{\mathrm{Sbox}}$ conversions.
3. **Live Reduced-Key-Space Witnesses 1–4** (`exp5_witnesses/witness_*.py`): Live key recovery and filter-rate calibration under strict `oracle.lock()` ($0$ extra queries), including 5-$H$ independence on `LLBC-128-256`.
4. **Hardware Repair Verification** (`exp6_repair/exp6_repair_eval.py`): Exact $128/128$ bit-level 4-round diffusion ($R_f = 4$) across all 4 directions, invertibility of $G'_{\mathrm{wire64\_s7}}$ and $H'_{\mathrm{wire128\_s7}}$, and zero-subkey nullity elimination.
5. **Live Attack & Wall Proofs** (`exp1_sysA_128/exp1a_verify_8r_and_proof.py`, `exp2_sysA_256/exp2_live_verify.py`, `exp3_dsmitm/dsmitm_live_verify.py`).

---

## 2. Repository Structure

| Directory | Purpose |
|---|---|
| `core/` | `llbc_core.py` (LLBC-128-128/256 `fig` & `code` reference implementations), `diag_diffusion_ks.py` (exact bit-level diffusion & key-schedule diagnostics), `referee_llbc.py`, `audit_exp5.py`, `verify_all_256.py` ($\mathcal{H}_5$ completions), `step2_fast_sat.py` / `step5_deep_extend.py` (SAT differential core helpers) |
| `specs/` | Fixed input JSON specifications (`best_11r_fig.json`, `best_dmitm_256.json`, `dsmitm_exact_refined.json`) consumed by downstream verification scripts |
| `exp1_sysA_128/` | System A direct MITM on LLBC-128-128: 7R KP, 9R `fig` `2R-IS@(0,1)`, 8R `code` `1R-IS@(0)`, 10R impossibility wall, and 4-convention key-schedule bit-order robustness |
| `exp2_sysA_256/` | System A $H$-independent MITM on LLBC-128-256: 7R KP, 8R `2R-PIS` + prefix-trie early-abort, 9R algebraic impossibility audit, and live verification |
| `exp3_dsmitm/` | System B-1 deterministic Demirci–Selçuk MITM: 5R distinguisher, 6R parameter ceiling ($P_{\min}$), 8R/9R key recovery, and 200-trial live verification |
| `exp4_dmitm/` | System B-2 Differential-MITM: SAT 8R differential core bounds, 10R/11R `1_PP+8+2` complexity audit, 12R barriers, and 100-key empirical fixed-key contrast audit |
| `exp5_witnesses/` | Live reduced-key-space witnesses (Witnesses 1–4) under `oracle.lock()` and unified cost-unit calculator |
| `exp6_repair/` | +0 GE / +0-depth wire-only repair evaluation: rotations $(3,14)$, $G'_{\mathrm{wire64\_s7}}$, $H'_{\mathrm{wire128\_s7}}$, and 6R–8R MITM resistance |
| `cleanroom_audit/` | Independent clean-room implementation (`cleanroom_llbc.py`) and audit suite (`audit_1`–`audit_4`, `compile_final_audit.py`) |

---

## 3. Paper-to-Code Mapping (Tables, Figures & Theorems)

| Paper Element | Description | Primary Script(s) |
|---|---|---|
| **Table 1** | Master summary of clean-room audited attacks ($T_{\mathrm{full}}, T_{\mathrm{GE}}, T_{\mathrm{Sbox}}$) | `exp5_witnesses/cost_units_mitm.py`, `cleanroom_audit/compile_final_audit.py` |
| **Table 2** & **Fig. 1** | `fig` vs. `code` discrepancy, $(3,19)$ nibble alignment ($R_f=5$), $G$ period-40 & 64-bit nullity, 4-convention KS robustness | `core/diag_diffusion_ks.py`, `exp1_sysA_128/exp1c_ks_bitorder_robustness.py` |
| **Table 3** & **Fig. 2** | System A direct MITM (`128` & `256`, early-abort costs, 9R/10R impossibility walls) | `exp1_sysA_128/exp1a_code_pure_cp.py`, `exp1b_fig_10r_push.py`, `exp2_sysA_256/exp2_complete_optimization.py`, `cleanroom_audit/audit_1_sk_128.py`, `audit_2_sk_256.py` |
| **Table 4** & **Fig. 3** | System B-1 deterministic DS-MITM (universal 9R ceiling, 6R $P_{\min}$ wall, 200-trial live checks) | `exp3_dsmitm/dsmitm_exact_refined.py`, `exp3_dsmitm/dsmitm_live_verify.py`, `cleanroom_audit/audit_3_dsmitm.py` |
| **Table 5**, **Fig. 4**, **Fig. A.1** | System B-2 Differential-MITM (`1_PP+8+2`, 12R barriers, 100-key fixed-key collapse contrast) | `exp4_dmitm/exp2_12r_and_complexity_audit.py`, `exp4_dmitm/exp3_100key_fixed_key_audit.py`, `exp4_dmitm/exp3b_collapse_free_519.py` |
| **Table 6** & **Fig. B.1** | Live reduced-key-space calibration (Witnesses 1–4 under `oracle.lock()`) | `exp5_witnesses/witness_1_7r_128_kp.py` – `witness_4_11r_256_dmitm_5H.py` |
| **Table 8** & **Fig. 6** | +0 GE / +0-depth hardware repair: $(3,14)$, $G'_{\mathrm{wire64\_s7}}$, $H'_{\mathrm{wire128\_s7}}$, $R_f=4$ ceiling (Theorem 9) | `exp6_repair/exp6_repair_eval.py`, `cleanroom_audit/audit_4_repair.py` |
| **Table A.1** | Exact reproducible bit and nibble coordinates for System A and System B-1 | `exp1_sysA_128/`, `exp2_sysA_256/`, `exp3_dsmitm/dsmitm_exact_refined.py` |

---

## 4. Running Heavy Search & Fixed-Key Audits Individually

The full SAT differential searches and 100-key empirical fixed-key audits take longer than the quick suite and can be run individually from the repository root:

```bash
# System A 4-convention key-schedule robustness (Table 2 Panel B)
python3 exp1_sysA_128/exp1c_ks_bitorder_robustness.py

# System A 9R code / 10R fig impossibility wall enumeration (Proposition 3)
python3 exp1_sysA_128/exp1a_code_pure_cp.py
python3 exp1_sysA_128/exp1b_fig_10r_push.py

# System B-2 12R complexity barrier audit (Theorem 8, Table 5 Panel A)
python3 exp4_dmitm/exp2_12r_and_complexity_audit.py

# System B-2 100-key empirical fixed-key collapse contrast (Proposition 4, Table 5 Panel B)
python3 exp4_dmitm/exp3_100key_fixed_key_audit.py
python3 exp4_dmitm/exp3b_collapse_free_519.py

# SAT 8R differential lower-bound verification (Theorem 8)
python3 exp4_dmitm/exp1b_sat_exact_bounds.py
```

---

## 5. Notes for Third-Party Reproducibility

- **Clean-room execution**: No pre-computed result logs are bundled; running `verify_all.py` or individual scripts generates fresh JSON outputs under `results/` from scratch.
- **Platform note**: On Windows, replace `python3` with `python` (Python 3.10+ tested).
- **Fixed input specs (`specs/`)**: Contains only the minimal structural parameters (`best_11r_fig.json`, `best_dmitm_256.json`, `dsmitm_exact_refined.json`) needed by downstream complexity and live-witness scripts; each can also be regenerated via the search scripts in Section 4.
- **Zero extra oracle queries**: All four live reduced-key-space witnesses (`exp5_witnesses/witness_*.py`) enforce `oracle.lock()`, guaranteeing strictly zero uncounted verification queries.
