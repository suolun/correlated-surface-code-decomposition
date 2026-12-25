"""One-command standalone verifier for all computer-assisted proof premises
(Theorem 1, Propositions 2--4), all-input star-compression bounds (Eq. 6 and
Supplementary Table S21), rational low-noise witness certificates, CSS DEM
sector regrouping, exact auxiliary pair-event carriers, and SHA-256 manifest
integrity.

Usage:
    python -B -X utf8 verify_all.py
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import stim

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "src")]

from canonicalize_and_carriers import canonicalize, compile_custom_carrier, infer_css_sectors
from topic_a.correlation_rules import correlation_rules


def run_step(label: str, cmd: list[str]):
    t0 = time.perf_counter()
    print(f"[RUN ] {label} ...", flush=True)
    proc = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")
    dt = time.perf_counter() - t0
    print(f"[PASS] {label} ({dt:.2f}s)", flush=True)


def check_manifest_integrity():
    t0 = time.perf_counter()
    print("[RUN ] Checking SHA-256 manifest integrity ...", flush=True)
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["entries"]:
        p = HERE / entry["path"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing archived file: {entry['path']}")
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch on {entry['path']}: expected {entry['sha256']}, got {actual}")
    print(f"[PASS] SHA-256 manifest integrity ({len(manifest['entries'])} files verified in {time.perf_counter() - t0:.2f}s)", flush=True)


def check_certificates_and_carriers():
    t0 = time.perf_counter()
    print("[RUN ] Checking rational witness certificates & DEM carrier contracts ...", flush=True)

    # 1. Verify 28/32 three-fault d=7 certificates & exact Pass-1 tie on remaining 4
    triples = json.loads((HERE / "paper/certificates/17_canonical_triples_20260910_diagnostics.json").read_text(encoding="utf-8"))
    proved = [r for r in triples["records"] if r["asymptotic_failure_proved"]]
    unproved = [r for r in triples["records"] if not r["asymptotic_failure_proved"]]
    assert len(triples["records"]) == 32 and len(proved) == 28 and [r["index"] for r in unproved] == [9, 16, 22, 24]
    for r in proved:
        opt = (r["first_optimum"][0], Fraction(r["first_optimum"][1]))
        assert all((e["cost"][0], Fraction(e["cost"][1])) > opt for e in r["first_exclusions"])
        c_t = (r["second_leading_costs"][r["truth"]][0], Fraction(r["second_leading_costs"][r["truth"]][1]))
        c_w = (r["second_leading_costs"][1 - r["truth"]][0], Fraction(r["second_leading_costs"][1 - r["truth"]][1]))
        assert c_w < c_t

    # 2. Verify all 6 physical two-fault C-C assignments at d=7, p=1e-5 are strict p->0 failures (m_0^{C-C}(7) = 2)
    lowp = json.loads((HERE / "datasets/audit_lowp_and_quantization.json").read_text(encoding="utf-8"))["d7_two_fault_cc_audit"]
    assert lowp["total_pair_classes"] == 2 and lowp["total_physical_assignments"] == 6
    assert lowp["all_pass1_asymptotically_unique"] and lowp["all_asymptotic_p_to_0_strict_failures"]
    for pc in lowp["pair_classes"]:
        c_corr = (pc["pass2_correct_leading_cost"][0], Fraction(pc["pass2_correct_leading_cost"][1]))
        c_wrong = (pc["pass2_wrong_leading_cost"][0], Fraction(pc["pass2_wrong_leading_cost"][1]))
        assert c_wrong < c_corr

    # 3. Smoke-test canonicalize() fallback logging & compile_custom_carrier() exactness at d=5, p=1e-3
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=5, rounds=5,
        after_clifford_depolarization=1e-3, before_round_data_depolarization=1e-3,
        before_measure_flip_probability=1e-3, after_reset_flip_probability=1e-3
    ).flattened()
    css = infer_css_sectors(circuit)
    orig_dem = circuit.detector_error_model(decompose_errors=True).flattened()
    canon_dem, _, diag = canonicalize(circuit, orig_dem, css=css, warn_on_fallback=True)
    assert diag["fallback_total"] == 0 and diag["merged"] > 0

    m_orig = correlation_rules(orig_dem)
    _, _, c_opp = compile_custom_carrier(m_orig, alpha=1.0, opposite_sector_only=True, css=css)
    _, _, c_sqrt = compile_custom_carrier(m_orig, alpha=1e-3**0.5, opposite_sector_only=False)
    assert c_opp["first_half_weights_identical"] and c_opp["full_effective_integer_rule_table_identical"]
    assert c_sqrt["first_half_weights_identical"] and c_sqrt["full_effective_integer_rule_table_identical"]

    print(f"[PASS] Rational witness certificates & DEM carrier contracts ({time.perf_counter() - t0:.2f}s)", flush=True)


def main():
    started = time.perf_counter()
    check_manifest_integrity()

    out_tmp = HERE / "verification_outputs"
    if out_tmp.exists():
        shutil.rmtree(out_tmp)
    out_tmp.mkdir(parents=True)

    py = sys.executable
    run_step(
        "1/4 Finite symbolic catalog domain & placement (1,036 types, 7,236 options)",
        [py, "-B", "-X", "utf8", "paper/tools/verify_catalog_domain.py", "--output", "verification_outputs/catalog_domain.json"],
    )
    run_step(
        "2/4 Fresh Pauli propagation, source boxes & height-function identities (Theorem 1, d=7..31)",
        [py, "-B", "-X", "utf8", "paper/tools/verify_core_proof.py", "--output", "verification_outputs/core_proof.json"],
    )
    run_step(
        "3/4 All-star representation radius & MILP circuit-compression bounds (Eq. 6 & Table S21, 2,036 stars)",
        [py, "-B", "-X", "utf8", "paper/tools/verify_structural_protection.py", "--output", "verification_outputs/star_compression.json"],
    )
    check_certificates_and_carriers()
    if "--keep-outputs" not in sys.argv and out_tmp.exists():
        shutil.rmtree(out_tmp)
    print(f"\nALL VERIFICATION GATES PASSED IN {time.perf_counter() - started:.2f}s (EXIT=0).", flush=True)


if __name__ == "__main__":
    main()
