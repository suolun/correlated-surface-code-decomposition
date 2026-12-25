# Error Decomposition in Correlated Surface-Code Decoding — Data & Code Archive

Companion computer-assisted proof verifiers, detector-error-model (DEM) decomposition software, and numerical datasets for:

> **Error decomposition shapes effective-distance loss in correlated surface-code decoding**  
> Xingyuan Lin, Qinglin Zhao, Li Feng, and Bing Lin

## Overview

This self-contained repository provides all finite-proof verification programs, machine-readable local catalogs and exact rational witness certificates, reference Calderbank--Shor--Steane (CSS) sector-regrouping and auxiliary two-edge DEM compilers, pinned superconducting (`SI1000`) benchmark circuits, simulation drivers, and summary datasets supporting **Theorem 1**, **Propositions 2--4**, **Eq. (6)**, **Figs. 1--4**, **Tables 1--2**, **Supplementary Figs. S1--S2**, and **Supplementary Tables S1--S21**.

## Quick Start (One-Command Verification)

Requires Python `>= 3.11` with `stim==1.16.0`, `pymatching==2.4.0`, `numpy>=1.26`, and `scipy>=1.11`:

```bash
python -m pip install -r requirements.txt
python -B -X utf8 verify_all.py
```

`verify_all.py` checks SHA-256 manifest integrity and runs all four formal verification stages in ~4 seconds on a standard desktop CPU:

1. **Symbolic Catalog Domain & Circuit Placement (`paper/tools/verify_catalog_domain.py`)** — Enumerates all `1,036` clipped coordinate/temporal location types and `7,236` nonidentity physical gate-fault outcomes, verifying gate placement on the tagged $d=21$ representative circuit (`runs/physical_low_noise_20260909/d21/tagged.stim`; Supplementary Sec. S2.1).
2. **Fresh Clifford Propagation, Source Neighborhoods & Height Function (`paper/tools/verify_core_proof.py`)** — Propagates `2,536` Pauli basis injections through Stim 1.16.0, reconstructs all `7,236` decompositions (`9,984` component occurrences) and `9,368` nonempty CSS projections, and checks Pass-1 uniqueness, the `9`-edge native vs `13`-edge CSS discounted sets, and the global height-function lower bounds across $d = 7, 13, 19, 25, 31$ (**Theorem 1** and **Propositions 2--4**; Supplementary Secs. S2--S3).
3. **Complete `2,036`-Star Circuit-Compression Bounds (`paper/tools/verify_structural_protection.py`)** — Computes Cayley-BFS / dynamic-programming coset-leader output radii $\rho$ and exact recursion / mixed-integer linear programming (`scipy.optimize.milp`) degree-$\le 2$ bounds $\nu_2$ across all `2,036` representative correlation stars and the separate `502`-star $d=5$ circuit, reproducing **Eq. (6)** and **Supplementary Table S21** ($\lceil d/9 \rceil$ for O--C and $\lceil d/7 \rceil$ for C--C and O--C$_{\mathrm{opp}}$; Supplementary Sec. S7).
4. **Rational Low-Noise Witness Certificates & DEM Carrier Equivalence** — Verifies exact rational $p \to 0$ certificates for the `28/32` strict three-fault $d=7$ C--C witnesses (plus exact Pass-1 ties on indices `9, 16, 22, 24`) and the `6` two-fault $d=7$ C--C configurations proving $m_0^{\mathrm{C-C}}(7) = m_0^{\mathrm{O-C}}(7) = 2$ (Fig. 2d & Supplementary Sec. S3.2), non-graphlike fallback diagnostics of CSS regrouping, and exact 24-bit integer Pass-1/Pass-2 equivalence of the auxiliary two-edge DEM carriers ($\alpha$-regularized and opposite-sector $X \leftrightarrow Z$).

## Repository Layout

- `verify_all.py` — Standalone one-command verification runner (`EXIT=0`).
- `paper/tools/` — Finite-catalog, Clifford-propagation, zero-order rank, and star-compression verifiers.
- `paper/certificates/` — Machine-readable `1,036`-type catalog and exact rational witness certificates ($d=7, 13, 19$ chains, `32` three-fault witnesses, all-round temporal translations, and `6` $d=7$ two-fault witnesses).
- `src/` — Reference CSS sector-regrouping pass and auxiliary two-edge DEM carrier compiler (`canonicalize_and_carriers.py`), plus PyMatching 2.4.0 correlation-rule and quantization audit utilities (`topic_a/`).
- `circuits/` — Pinned benchmark $d=5$ `XZZX SI1000` circuit and detector-assignment decomposition utility (`cesar-hernando/regularized-correlated-matching` commit `f84415af0cc3596aab96f0e4e8a37052db2729c0`), distributed with upstream Apache-2.0 `LICENSE` and `NOTICE`.
- `datasets/` — Complete machine-readable CSV and JSON source data for Figs. 1--4, Tables 1--2 (`table1_key_paired_comparisons.csv`, `table2_study_families.csv` with $M_{\mathrm{main}}=6{,}425$ and $M_{\mathrm{ctrl}}=2{,}568$), Supplementary Figs. S1--S2, and Supplementary Tables S1--S21.
- `reproduction_scripts/` — Simulation and audit drivers for exact 80-digit real vs 24-bit integer quantization checks, temporal boundary localization, global multiplicity (`0.05/6425` and two-stage sequential $d=9$) audits, opposite-sector native ablation, unbiased direct $d=7$ & BM30 timing suites, multi-rate/$d=7$ `SI1000` & noise-channel ablation controls, and multi-round ($R \in \{5, 10, 20\}$) & sliding-window ($W=5, C=2$) streaming simulations.
- `manifest.json` — SHA-256 checksums and byte sizes of all files in the archive.
- `LICENSE` & `CITATION.cff` — MIT license (with Apache-2.0 notice for `circuits/`) and citation metadata.
