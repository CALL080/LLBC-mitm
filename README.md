# LLBC Single-Key MITM Cryptanalysis & Zero-Gate-Overhead Wiring Repair (Reproducibility Artifact)

Clean-room reproducibility artifact for single-key Meet-in-the-Middle (MITM), Demirci--Selcuk MITM (DS-MITM), Differential-MITM (Diff-MITM), and $+0$~GE / $+0$ logic-level fixed-wiring design repairs on **LLBC-128-128** and **LLBC-128-256** under the published `MixWord` specification of Li et al. (IEEE Internet of Things Journal, Vol. 12, No. 21, pp. 45583--45595, Nov. 2025, DOI `10.1109/JIOT.2025.3600289`), covering both diagram (`fig`) and reference-code (`code`) branch orderings and five adversarial $H$ completions ($\mathcal{H}_5$) for LLBC-128-256.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python3 verify_all.py
```

`verify_all.py` runs all **20 clean-room verification steps** from a clean state (zero pre-generated result files) and exits immediately with a non-zero code if any assertion fails.

## Key Verified Results (Published `MixWord` Specification)

- **LLBC-128-128 (System A, Deterministic Single-Key MITM)**:
  - 7R Low-Data KP-MITM (`code`, $D = 12$ KP): $T_{\text{full}} = 2^{119.16}$, $T_{\text{GE}} = 2^{118.88}$; data-prioritized (`code`, $D = 3$ KP): $T_{\text{full}} = 2^{121.32}$; (`fig`, $D = 7$ KP): $T_{\text{full}} = 2^{123.32}$, $T_{\text{GE}} = 2^{123.04}$.
  - 8R Pure SK-CP (`code`, `1R-IS@(0)`, $y \in \{9,10\}$, $d_{\text{fwd}} = 7, d_{\text{bwd}} = 12, k = 4$): $D = 2^{14}$, $T_{\text{full}} = 2^{123.21}$.
  - 9R Pure SK-CP (`fig`, `2R-IS@(0,1)`, $y \in \{45,46\}$, $d_{\text{fwd}} = 1, d_{\text{bwd}} = 3, k = 1$): $D = 2^{39}$, $T_{\text{full}} = 2^{127.81}$.
- **LLBC-128-256 (System A & System B-1 Deterministic; System B-2 Conditional Diff-MITM, $H$-Independent Across $\mathcal{H}_5$)**:
  - **9R Deterministic DS-MITM (`2+5+2`)**: LLBC-128-128 reaches $T_{\text{full}} = 2^{119.83}$ (`fig`, $D = 2^{57}, M = 2^{72.99}$ blk) and $2^{120.83}$ (`code`); LLBC-128-256 reaches $T_{\text{full}} = 2^{170.83}$ (`fig` $D = 2^{80}$ / `code` $D = 2^{84}$).
  - **10R `code` collapse-free Diff-MITM** (`1_PP + 7 + 2`, $\Delta = \text{0x4}$, $p = 106$, weights `[18, 31, 4, 0, 4, 31, 18]`, 0/100 zero-hit keys): $D = 2^{107}$, $T_{\text{full}} = 2^{234.26}$, $T_{\text{GE}} = 2^{234.24}$, $M = 2^{64}$ entries.
  - **10R `fig` min-weight (Markov) Diff-MITM** (`1_PP + 7 + 2`, $\Delta = \text{0x2}$, $p = 106$, weights `[27, 20, 5, 0, 5, 20, 29]`): $D = 2^{107}$, $T_{\text{full}} = 2^{234.26}$, $T_{\text{GE}} = 2^{234.24}$, $M = 2^{64}$ entries.
  - **10R `fig` collapse-free Diff-MITM** (`1_PP + 7 + 2`, $\Delta = \text{0x1}$, $p = 114$, weights `[16, 34, 4, 0, 4, 34, 22]`, 0/100 zero-hit keys): $D = 2^{115}$, $T_{\text{full}} = 2^{242.26}$, $T_{\text{GE}} = 2^{242.24}$, $M = 2^{64}$ entries.
  - **11R `fig` (rejected)**: Best verified 8R core has $p = 132$ ($D = 2^{133} > 2^{128}$ codebook limit, `fits_codebook: false`).
- **Zero-Gate-Overhead Wiring Repair (`+0 GE / +0 Logic Levels`, Fixed-Wiring Model)**:
  - Exhaustive 4,096-pair rotation screen: $4{,}096 \to 839 \to 477 \to 235 \to 38 \to 4$ (`(7,20)`, `(17,56)`, `(35,8)`, `(37,48)`).
  - **Primary recommended**: `(7, 20) + G'_wire64_s7` (secondary: `(17, 56) + G'_wire64_s7`), achieving $R_f = (4,4,4,4)$ across (`fig`/`code`, fwd/bwd), 128/128 4R bit-level diffusion, `MixWord` ranks `(64, 63, 64)`, even/odd 16-bit word-pair `cross(G'^2) = [24, 16]` (vs. `[0, 0]` for `G_orig`), `rot4_ker(H'^2) = 29`, full 6R/7R/8R examined KP-MITM resistance across both branch orderings, and shifting all 7,680 examined 5R DS-MITM enumerations per branch order on LLBC-128-128 beyond $2^{128}$ ($P_{\text{abs}} = 152/152$ b vs. $72/76$ b original; bit-dependency lower bound $145/147$ b $> 128$ b; $+4.00$ b on 9R LLBC-128-256 to $2^{174.83}$, and $160/164$ b / $2^{178.83}$ for `(17,56)`).

## 20-Step Verification Modules by Cryptanalysis Topic

Scripts are organized by invariant cryptanalysis topic rather than mutable manuscript table/section numbers:

- **Specification & Unified Cost Model**: `test_spec.py`, `exp5_witnesses/cost_units_mitm.py` — Published `MixWord`, round constants, `fig`/`code` branch orderings, 5 $H$ completions ($\mathcal{H}_5$), and unified three-metric cost normalization ($T_{\text{GE}}, T_{\text{S-box}}, T_{\text{full}}$).
- **System A (LLBC-128-128 Direct MITM)**: `cleanroom_audit/audit_1_sk_128.py`, `exp1_sysA_128/exp1a_verify_8r_and_proof.py` — 7R low-data KP-MITM (including 3-KP `code` min-$D$), 8R `code` `1R-IS@(0)` and 9R `fig` `2R-IS@(0,1)` SK-CP Splice-and-Cut, plus 4-convention key-schedule bit-order robustness.
- **System A (LLBC-128-256 $H$-Independent MITM)**: `cleanroom_audit/audit_2_sk_256.py`, `exp2_sysA_256/exp2_live_verify.py` — 7R KP-MITM, 8R `2R-PIS` with prefix-trie early-abort, and forward-$H^2$ Feistel master-key inversion.
- **System B-1 (Deterministic DS-MITM)**: `cleanroom_audit/audit_3_dsmitm.py`, `exp3_dsmitm/dsmitm_live_verify.py` — 8R/9R universal ceiling (`2+5+2`, `1+5+3`), 6R distinguisher parameter lower bounds, 10R `2+5+3` $\mathbb{F}_2$-rank ceilings, and live consistency checks.
- **System B-2 (Conditional Diff-MITM & Fixed-Key Audit)**: `exp4_dmitm/exp2_12r_and_complexity_audit.py`, `exp4_dmitm/exp3_100key_fixed_key_audit.py`, `exp4_dmitm/exp3b_collapse_free_519.py`, `specs/best_dmitm_256.json` — 10R `1_PP+7+2` trails, dual full-64b/active-bit $\mathbb{F}_2$-rank audits, 100-key empirical fixed-key collapse contrast (`[4,0,4]` vs. `[5,0,5]`), and 11R/12R boundary evaluation.
- **Live Reduced-Key-Space Witnesses (W1--W4)**: `exp5_witnesses/witness_1..4*.py` — End-to-end reduced-key-space key recovery / outer-key retention and wrong-key null controls under strict `oracle.lock()` (zero extra verification queries).
- **Zero-GE / Zero-Depth Fixed-Wiring Repair**: `cleanroom_audit/audit_4_repair.py`, `cleanroom_audit/compile_final_audit.py`, `exp6_repair/exp6_repair_eval.py`, `exp6_repair/exp6b_repair_dsmitm.py`, `exp6_repair/exp6c_repair_completeness.py` — 4-direction 4R bit-level diffusion, repaired key-schedule algebra (`G'_wire64_s7`, `H'_wire128_s7`), exhaustive 4,096-pair funnel, 6R--8R KP-MITM screening, `(5,19)` 3R half-branch DDT, legacy `(3,14)` pocket verification, and exhaustive 5R DS-MITM absorption evaluation.

## Directory Layout

- `core/`: Reference implementations (`llbc_core.py`, `referee_llbc.py`, `verify_all_256.py`) and SAT/analysis utilities.
- `cleanroom_audit/`: Zero-import independent clean-room implementation (`cleanroom_llbc.py`) and Audits 1--4 + compiler.
- `exp1_sysA_128/`, `exp2_sysA_256/`, `exp3_dsmitm/`, `exp4_dmitm/`: Search and verification scripts for Systems A, DS-MITM, and Diff-MITM.
- `exp5_witnesses/`: Live reduced-key-space witnesses W1--W4 and unified three-metric cost model.
- `exp6_repair/`: Zero-gate-overhead wiring repair evaluation (diffusion, 4,096-pair funnel, KP-MITM, and 5R DS-MITM).
- `specs/`: Verified Diff-MITM and DS-MITM specification JSON files.
- `results/`: Empty in clean-room distribution (`.gitkeep` only); populated on execution.
