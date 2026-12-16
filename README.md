# LLBC Single-Key MITM Cryptanalysis & Zero-Gate-Overhead Wiring Repair (Reproducibility Artifact)

Clean-room reproducibility artifact for single-key Meet-in-the-Middle (MITM), Differential-MITM (Diff-MITM), Demirci-Selcuk MITM (DS-MITM), and +0 GE / +0 depth wire-only design repairs on **LLBC-128-128** and **LLBC-128-256** under the exact proposal specification (True Eq. (5) `MixWord`: $B(x) = x \oplus (x \lll (b_1+b_2)) \oplus (x \lll (2b_1+b_2)) \oplus (x \lll (2b_1+2b_2))$, with both `fig` and `code` branch orderings and 5 independent $H$ completions for LLBC-128-256).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python3 verify_all.py
```

`verify_all.py` runs all 16 verification steps from a clean state (zero pre-generated result files) and exits immediately with a non-zero code if any assertion fails.

## Key Verified Results (True Eq. (5))

- **LLBC-128-128 (System A, Single-Key MITM)**:
  - 7R Low-Data KP-MITM (`code`, $D = 12$ KP): $T_{\text{full}} = 2^{119.16}$, $T_{\text{GE}} = 2^{118.88}$; (`fig`, $D = 7$ KP): $T_{\text{full}} = 2^{123.32}$, $T_{\text{GE}} = 2^{123.04}$.
  - 8R Pure SK-CP (`code`, 1R-IS@(0), $y \in \{9,10\}$, $d_R = 12, d_B = 7, k = 4$): $D = 2^{14}$, $T_{\text{full}} = 2^{123.21}$.
  - 9R Pure SK-CP (`fig`, 2R-IS@(0,1), $y \in \{45,46\}$, $d_R = 3, d_B = 1, k = 1$): $D = 2^{39}$, $T_{\text{full}} = 2^{127.81}$.
- **LLBC-128-256 (System B, 10R Diff-MITM, $H$-Independent Outer-Key Filtering Across 5 Completions)**:
  - **10R `code` collapse-free** (`1_PP + 7 + 2`, $\Delta = \text{0x4}$, $p = 106$, weights `[18, 31, 4, 0, 4, 31, 18]`, 0/100 zero-hit keys): $D = 2^{107}$, $T_{\text{full}} = 2^{234.26}$, $T_{\text{GE}} = 2^{234.24}$, $M = 2^{64}$ entries.
  - **10R `fig` lowest-weight found (Markov)** (`1_PP + 7 + 2`, $\Delta = \text{0x2}$, $p = 106$, weights `[27, 20, 5, 0, 5, 20, 29]`): $D = 2^{107}$, $T_{\text{full}} = 2^{234.26}$, $T_{\text{GE}} = 2^{234.24}$, $M = 2^{64}$ entries.
  - **10R `fig` collapse-free** (`1_PP + 7 + 2`, $\Delta = \text{0x1}$, $p = 114$, weights `[16, 34, 4, 0, 4, 34, 22]`, 0/100 zero-hit keys): $D = 2^{115}$, $T_{\text{full}} = 2^{242.26}$, $T_{\text{GE}} = 2^{242.24}$, $M = 2^{64}$ entries.
  - **11R `fig` (rejected)**: Best 8R core found has $p = 132$ ($D = 2^{133} > 2^{128}$ codebook limit, `fits_codebook: false`).
- **Zero-Gate-Overhead Wiring Repair (`+0 GE / +0 Logic Depth`, Fixed-Wiring Model)**:
  - **Primary recommended**: `(7, 20) + G'_wire64_s7` (secondary: `(17, 56) + G'_wire64_s7`), achieving $R_f = (4,4,4,4)$ across (`fig`/`code`, fwd/bwd), 128/128 4R bit-level diffusion, MixWord ranks `(64, 63, 64)`, even/odd 16-bit word-pair `cross(G^2) = [24, 16]` (vs. `[0, 0]` for `G_orig`), `rot4_ker(H'^2) = 29`, full 6R/7R/8R KP-MITM resistance across both branch orderings, and pushing every examined 5R $S_2$-aligned DS-MITM enumeration (7,680 configs/order) beyond $2^{128}$ on LLBC-128-128 (nibble $P_{\text{abs}}$ shifts from $72\text{--}128$ / $76\text{--}132\text{ b}$ on original $(3,19)$ to $152\text{--}172\text{ b}$ with $0 \le 128$, and bit-dependency from $66\text{--}128$ / $74\text{--}128\text{ b}$ to $145\text{--}172$ / $147\text{--}170\text{ b}$; $+4.00\text{ b}$ under linear-$H$ on 9R LLBC-128-256 to $2^{174.83}$, and $160\text{--}172$ / $164\text{--}172\text{ b}$ and $2^{178.83}$ for `(17,56)`).

## Verification Modules by Cryptanalysis Topic

Scripts are organized by invariant cryptanalysis topic rather than mutable manuscript table/section numbers:

- **Specification & Unified Cost Model**: `test_spec.py`, `exp5_witnesses/cost_units_mitm.py` — True Eq. (5) `MixWord`, published round constants, `fig`/`code` branch orderings, 5 $H$ completions, and unified three-metric cost normalization ($T_{\text{GE}}, T_{\text{S-box}}, T_{\text{full}}$).
- **System A (LLBC-128-128 Direct MITM)**: `cleanroom_audit/audit_1_sk_128.py`, `exp1_sysA_128/exp1a_verify_8r_and_proof.py` — 7R low-data KP-MITM, 8R `code` `1R-IS@(0)` and 9R `fig` `2R-IS@(0,1)` SK-CP Splice-and-Cut, plus 4-convention key-schedule bit-order robustness.
- **System A (LLBC-128-256 $H$-Independent MITM)**: `cleanroom_audit/audit_2_sk_256.py`, `exp2_sysA_256/exp2_live_verify.py` — 7R KP-MITM, 8R `2R-PIS` with prefix-trie early-abort, and forward-$H^2$ Feistel master-key inversion.
- **System B-1 (Deterministic DS-MITM)**: `cleanroom_audit/audit_3_dsmitm.py`, `exp3_dsmitm/dsmitm_live_verify.py` — 8R/9R examined ceiling (`2+5+2`, `1+5+3`), 6R distinguisher parameter walls, and live consistency checks.
- **System B-2 (Conditional Diff-MITM & Fixed-Key Audit)**: `specs/best_dmitm_256.json`, `exp5_witnesses/cost_units_mitm.py`, `core/verify_all_256.py` — 10R `1_PP+7+2` trails, 100-key empirical fixed-key collapse contrast, and 11R codebook boundary.
- **Live Reduced-Key-Space Witnesses (W1--W4)**: `exp5_witnesses/witness_1..4*.py` — End-to-end reduced-key-space full master-key recovery (W1--W3, strict `oracle.lock()` with zero extra queries) and fixed-middle-boundary outer-key retention / wrong-key null controls (W4, 100/100 across 20 keys $\times$ 5 $H$).
- **Zero-Gate-Overhead Wiring Repair**: `cleanroom_audit/audit_4_repair.py`, `cleanroom_audit/compile_final_audit.py`, `exp6_repair/exp6_repair_eval.py`, `exp6_repair/exp6b_repair_dsmitm.py` — 4-direction 4R bit-level diffusion, repaired key-schedule algebra (`G'_wire64_s7`, `H'_wire128_s7`), 6R--8R KP-MITM screening, and exhaustive 5R DS-MITM absorption evaluation (`(7,20)` primary, `(17,56)` secondary).

## Directory Layout

- `core/`: Reference implementations (`llbc_core.py`, `referee_llbc.py`, `verify_all_256.py`) and SAT/analysis utilities.
- `cleanroom_audit/`: Zero-import independent clean-room implementation (`cleanroom_llbc.py`) and Audits 1--4 + compiler.
- `exp1_sysA_128/`, `exp2_sysA_256/`, `exp3_dsmitm/`, `exp4_dmitm/`: Search and verification scripts for Systems A, DS-MITM, and Diff-MITM.
- `exp5_witnesses/`: Live reduced-key-space witnesses W1--W4 and unified three-metric cost model.
- `exp6_repair/`: Zero-gate-overhead wiring repair evaluation (diffusion, KP-MITM, and 5R DS-MITM).
- `specs/`: Verified Diff-MITM and DS-MITM specification JSON files.
- `results/`: Empty in clean-room distribution (`.gitkeep` only); populated on execution.
