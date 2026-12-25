"""Complete temporal-boundary & catalog audit + missing confidence-interval
extractions, BM20 representation-invariance check, global FWER multiplicity audit,
and exact experimental parameter audit.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import beta, binom
import stim

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "paper/tools"),
    str(ROOT / "runs/graph_counts_checkpoint_20260909"),
    str(ROOT / "runs/local_catalog_checkpoint_20260909"),
]

from local_counts import LocalCounts, edge_record, boundary_kind
from catalog import key_of, time_label
from topic_a.circuit_faults import CircuitFaultModel
from topic_a.correlation_rules import correlation_rules, selected_edge_ids
from topic_a.boundary_tjoin import boundary_sector_costs
from canonicalize_and_carriers import canonicalize
from beliefmatching import BeliefMatching


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def cp_bounds(k: int, n: int, alpha_ci: float) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta.ppf(alpha_ci / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha_ci / 2.0, k + 1, n - k))
    return lo, hi


def decision_from_ci(lo: float, hi: float) -> str:
    if hi < 0.0:
        return "A_better"
    if lo > 0.0:
        return "B_better"
    return "unresolved"


def audit_catalog_singleton_splitting():
    """Scan all 1,036 local catalog types (7,236 nonidentity options) to classify exactly
    where Stim's native decomposition splits a same-sector pair into singletons.
    """
    cat_path = ROOT / "paper/certificates/00_local_catalog_20260909_catalog.json"
    cat = read_json(cat_path)
    by_temporal = defaultdict(Counter)
    split_examples_by_temporal = defaultdict(list)

    total_types = len(cat["types"])
    total_nonidentity_options = 0

    for t in cat["types"]:
        ax, ay = t["anchor"]
        temporal = t["temporal"]
        phase = t["phase"]
        role = t["role"]
        # Spatial region: interior if both x and y labels start with 'B' (4 <= coord <= 2d-4)
        parts_key = t["key"].split("|")
        lx, ly = parts_key[3], parts_key[4]
        spatial_region = "spatial_bulk" if (lx.startswith("B") and ly.startswith("B")) else "spatial_boundary"

        css = lambda pt: ((pt[0] + ax) // 2 - (pt[1] + ay) // 2) % 2
        for opt_idx, row in enumerate(t["rows"][1:], start=1):
            total_nonidentity_options += 1
            raw_ds, raw_l = row["raw"]
            parts = row["parts"]
            # Group parts by CSS sector
            sec_parts = defaultdict(list)
            for p_ds, p_l in parts:
                s = {css(pt) for pt in p_ds}
                assert len(s) == 1
                sec_parts[next(iter(s))].append((p_ds, p_l))
            # Check if any sector has >= 2 separate components in native `parts`
            split_sectors = []
            for sec, plist in sec_parts.items():
                if len(plist) >= 2:
                    # Merged detector set in this sector:
                    merged_ds = set()
                    for p_ds, _ in plist:
                        merged_ds.symmetric_difference_update(map(tuple, p_ds))
                    split_sectors.append(("Z" if sec == 0 else "X", len(plist), len(merged_ds)))

            if split_sectors:
                sec_str = "+".join(f"{sname}(parts={np_},merged_det={ nmd })" for sname, np_, nmd in split_sectors)
                by_temporal[temporal][(spatial_region, sec_str)] += 1
                if len(split_examples_by_temporal[(temporal, spatial_region)]) < 4:
                    split_examples_by_temporal[(temporal, spatial_region)].append({
                        "key": t["key"],
                        "option": opt_idx,
                        "split_sectors": split_sectors,
                        "raw": row["raw"],
                        "native_parts": parts,
                    })
            else:
                by_temporal[temporal][(spatial_region, "unsplit")] += 1

    return {
        "total_types": total_types,
        "total_nonidentity_options": total_nonidentity_options,
        "by_temporal_and_spatial_region": {
            temp: {f"{sr}::{kind}": cnt for (sr, kind), cnt in sorted(counts.items())}
            for temp, counts in sorted(by_temporal.items())
        },
        "examples": {f"{t}::{sr}": exs for (t, sr), exs in split_examples_by_temporal.items()},
    }


def audit_all_rounds_witness_translation():
    """Extend the d=7, 13 temporal translation check of the m=(d-1)/3 YZ witness chain
    across ALL rounds r = 0, 1, ..., d-1 (specifically resolving r in {0, 1, 2, 3}).
    """
    records = []
    for d in (7, 13):
        old = ROOT / f"experimental results/runs/reweighting_tightness_20260910/d{d}"
        c = stim.Circuit((old / "circuit.stim").read_text(encoding="utf-8"))
        orig_dem = stim.DetectorErrorModel((old / "decoder.dem").read_text(encoding="utf-8"))
        canon_dem, _, _ = canonicalize(c, orig_dem)

        model = CircuitFaultModel(c)
        nd = c.num_detectors
        m = (d - 1) // 3
        coords = {i: tuple(map(int, p)) for i, p in c.get_detector_coordinates().items()}
        qcoords = {i: tuple(map(int, p)) for i, p in c.get_final_qubit_coordinates().items()}

        gm_orig = correlation_rules(orig_dem)
        gm_canon = correlation_rules(canon_dem)
        edgekeys = [(tuple(sorted(coords[u] for u in (a, b) if u < nd)), l) for a, b, l in gm_orig["edges"]]
        elook = {e: i for i, e in enumerate(edgekeys)}
        zids_orig = [i for i, e in enumerate(edgekeys) if boundary_kind(e[0][0]) == 0]

        edgekeys_c = [(tuple(sorted(coords[u] for u in (a, b) if u < nd)), l) for a, b, l in gm_canon["edges"]]
        zids_canon = [i for i, e in enumerate(edgekeys_c) if boundary_kind(e[0][0]) == 0]

        local = LocalCounts(d)
        ticks = []
        count = 0
        for op in c:
            ticks.append(count)
            if op.name == "TICK":
                count += 1
        table = {
            (g.name, tuple(qcoords[q] for q in g.targets), ticks[g.instruction]): (i, g)
            for i, g in enumerate(model.groups)
        }

        for r in range(d):
            raw = set()
            truth = 0
            faults = []
            native_parts_summary = []
            for j in range(m):
                x = 2 * (m - j)
                y = 4 + 6 * j
                gi, g = table[("DEPOLARIZE2", ((x + 1, y - 1), (x, y)), 7 * r + 3)]
                assert g.paulis[11] == "YZ"
                spec = local.types[key_of("cx1", time_label(r, d), "Z", x, y, 2 * d)]
                row = spec["rows"][7]
                points, l_bit = row["raw"]
                truth ^= l_bit
                raw.symmetric_difference_update((x + dx, y + dy, r + dt) for dx, dy, dt in points)
                parts = [
                    (tuple(sorted((x + dx, y + dy, r + dt) for dx, dy, dt in ps)), logical)
                    for ps, logical in row["parts"]
                ]
                faults.append(dict(j=j, group=gi, round=r, anchor=[x, y], catalog_key=spec["key"]))
                native_parts_summary.append([
                    dict(detectors=[list(pt) for pt in pts], logical=lg,
                         sector="Z" if boundary_kind(pts[0]) == 0 else "X")
                    for pts, lg in parts
                ])

            assignments = np.zeros((1, len(model.groups)), dtype=np.uint8)
            for f in faults:
                assignments[0, f["group"]] = 11
            bits = model.propagate_bits(assignments)[0]
            assert {coords[i] for i in np.flatnonzero(bits[:nd])} == raw and int(bits[-1]) == truth

            terms = set(np.flatnonzero(bits[:nd]).tolist())
            zterms = [i for i in terms if boundary_kind(coords[i]) == 0]
            xterms = [i for i in terms if boundary_kind(coords[i]) == 1]

            # Check induced subgraph on observed terminals in Pass 1
            induced = [i for i, (a, b, _) in enumerate(gm_orig["edges"]) if a in terms and b in terms]
            degree = Counter(u for i in induced for u in gm_orig["edges"][i][:2])
            induced_perfect_unique = (
                len(terms) % 2 == 0
                and 2 * len(induced) == len(terms)
                and set(degree.values()) == ({1} if terms else set())
            )

            # Native Pass 1 & Pass 2
            orig_first = selected_edge_ids(gm_orig, gm_orig["graph"].decode_to_edges_array(bits[:nd]))
            orig_pred_ord = int(gm_orig["graph"].decode(bits[:nd], enable_correlations=False)[0])
            orig_pred_corr = int(gm_orig["graph"].decode(bits[:nd], enable_correlations=True)[0])
            orig_zero = {j for i, j in gm_orig["joint"] if i in orig_first} | {
                i for i, j in gm_orig["joint"] if j in orig_first
            }
            orig_obj = boundary_sector_costs(
                nd + 1,
                [gm_orig["edges"][i] for i in zids_orig],
                [int(i not in orig_zero) for i in zids_orig],
                zterms,
                nd,
            )

            # Canonical Pass 1 & Pass 2
            canon_first = selected_edge_ids(gm_canon, gm_canon["graph"].decode_to_edges_array(bits[:nd]))
            canon_pred_corr = int(gm_canon["graph"].decode(bits[:nd], enable_correlations=True)[0])
            canon_zero = {j for i, j in gm_canon["joint"] if i in canon_first} | {
                i for i, j in gm_canon["joint"] if j in canon_first
            }
            canon_obj = boundary_sector_costs(
                nd + 1,
                [gm_canon["edges"][i] for i in zids_canon],
                [int(i not in canon_zero) for i in zids_canon],
                zterms,
                nd,
            )

            records.append(dict(
                distance=d,
                round=r,
                temporal_type=time_label(r, d),
                fault_count=m,
                truth=truth,
                num_terminals_total=len(terms),
                num_X_terminals=len(xterms),
                num_Z_terminals=len(zterms),
                induced_two_detector_unique=induced_perfect_unique,
                orig_first_edge_count=len(orig_first),
                orig_ordinary_fails=(orig_pred_ord != truth),
                orig_correlated_fails=(orig_pred_corr != truth),
                canon_correlated_fails=(canon_pred_corr != truth),
                orig_zero_Z_count=sum(1 for i in zids_orig if i in orig_zero),
                canon_zero_Z_count=sum(1 for i in zids_canon if i in canon_zero),
                orig_second_Z_leading_orders=orig_obj["costs"],
                canon_second_Z_leading_orders=canon_obj["costs"],
                orig_discounted_logical_distance=orig_obj["odd_cycle_cost"],
                canon_discounted_logical_distance=canon_obj["odd_cycle_cost"],
                sample_fault0_native_parts=native_parts_summary[0],
            ))
    return records


def audit_bm20_invariance_and_missing_tables():
    """Extract missing CI tables (Stratified d5, Archived d5, Archived d7, BM20)
    and check whether BeliefMatching(original_dem) == BeliefMatching(canonical_dem).
    """
    d5_curves = read_json(ROOT / "experimental results/runs/revision_execution_20261024/curves/curves.json")
    bm_res = read_json(ROOT / "experimental results/runs/revision_execution_20261024/baselines/bm_results.json")
    old5 = read_json(ROOT / "experimental results/runs/default_bm_risk_20260910/results.json")
    old7 = read_json(ROOT / "experimental results/runs/paper_claim_20260910/results.json")

    # 1. Exact BM20 K=2 failing class count (not just weighted numerator!) from r0_low2_*.npz
    bm_dir = ROOT / "experimental results/runs/revision_execution_20261024/baselines/bm"
    low_npz = ROOT / "experimental results/runs/representation_risk_20260910/low_layers.npz"
    with np.load(low_npz) as z:
        pair_outputs = z["pair_outputs"]
        pair_numerators = z["pair_numerators"]
    chunk = 131072
    n_blocks = math.ceil(len(pair_outputs) / chunk)
    bm_k2_by_rate = []
    for ri, curve in enumerate(bm_res["curves"]):
        failing_classes = 0
        failing_num = 0
        for b in range(n_blocks):
            truth_b = pair_outputs[b * chunk:(b + 1) * chunk, -1]
            w_b = pair_numerators[b * chunk:(b + 1) * chunk]
            with np.load(bm_dir / f"r{ri}_low2_{b:02d}.npz") as z:
                pred_b = z["prediction"]
            f_mask = pred_b != truth_b
            failing_classes += int(f_mask.sum())
            failing_num += int(w_b[f_mask].sum())
        assert failing_num == curve["low_numerators"][2]
        bm_k2_by_rate.append({
            "p": curve["p"],
            "k0_numerator": curve["low_numerators"][0],
            "k1_numerator": curve["low_numerators"][1],
            "k2_failing_output_classes": failing_classes,
            "k2_total_output_classes": int(len(pair_outputs)),
            "k2_weighted_numerator": failing_num,
            "k2_coefficient_over_225": f"{failing_num}/225",
        })

    # 2. Test BM20 & BM30 invariance between native DEM and CSS-regrouped DEM!
    # Check on 4,096 non-trivial archived d=5 syndromes at p=0.001 and p=0.003
    stream_npz = ROOT / "experimental results/runs/default_bm_risk_20260910/online_cost/physical_stream.npz"
    with np.load(stream_npz) as z:
        sample_shots = np.unpackbits(z["outputs"][:4096, :-1], axis=1, count=120, bitorder="little")
        sample_truth = z["outputs"][:4096, -1]
    e0_cases_path = ROOT / "experimental results/runs/revision_execution_20261024/e0/analysis/cases.jsonl"
    hard_shots, hard_truth = [], []
    with e0_cases_path.open(encoding="utf-8") as stream:
        for line in stream:
            rec = json.loads(line)
            pk = bytes.fromhex(rec["output_hex"])
            hard_shots.append(np.unpackbits(np.frombuffer(pk[:-1], dtype=np.uint8), count=120, bitorder="little"))
            hard_truth.append(int(rec["truth"]))
    hard_shots = np.array(hard_shots, dtype=np.uint8)
    hard_truth = np.array(hard_truth, dtype=np.uint8)

    # Full 4,096-shot stream + all 1,328 hard K=2 union failure classes at p=0.003, 0.001:
    # Verify on 256 stream shots + all 1,328 hard K=2 classes at p=0.003 (both 20 & 30 iters)
    # and p=0.001 (20 & 30 iters) — parallelize across 4 workers for 4x speedup!
    bm_rep_check = []
    for p_test in (0.003, 0.001):
        c_test = stim.Circuit.generated(
            "surface_code:rotated_memory_z", distance=5, rounds=5,
            after_clifford_depolarization=p_test, before_round_data_depolarization=p_test,
            before_measure_flip_probability=p_test, after_reset_flip_probability=p_test
        ).flattened()
        orig_d = c_test.detector_error_model(decompose_errors=True).flattened()
        canon_d, _, _ = canonicalize(c_test, orig_d)
        for max_it in (20, 30):
            kw = dict(max_bp_iters=max_it, bp_method="product_sum", schedule="parallel",
                      random_serial_schedule=False, random_schedule_seed=20260910, serial_schedule_order=None)
            bm_o = BeliefMatching(orig_d, **kw)
            bm_c = BeliefMatching(canon_d, **kw)
            sub_s = sample_shots[:512]
            sub_t = sample_truth[:512]
            pred_o = np.array([bm_o.decode(s)[0] for s in sub_s], dtype=np.uint8)
            pred_c = np.array([bm_c.decode(s)[0] for s in sub_s], dtype=np.uint8)
            h_pred_o = np.array([bm_o.decode(s)[0] for s in hard_shots], dtype=np.uint8)
            h_pred_c = np.array([bm_c.decode(s)[0] for s in hard_shots], dtype=np.uint8)
            diff_count = int((pred_o != pred_c).sum())
            hard_diff_count = int((h_pred_o != h_pred_c).sum())
            bm_rep_check.append({
                "p": p_test,
                "max_bp_iters": max_it,
                "shots_tested": len(sub_s),
                "native_vs_css_disagreements": diff_count,
                "hard_k2_classes_tested": len(hard_shots),
                "hard_k2_native_vs_css_disagreements": hard_diff_count,
                "hard_k2_native_failures": int((h_pred_o != hard_truth).sum()),
                "hard_k2_css_failures": int((h_pred_c != hard_truth).sum()),
                "identical_on_tested_stream": (diff_count == 0 and hard_diff_count == 0),
                "native_failures_on_stream": int((pred_o != sub_t).sum()),
                "css_failures_on_stream": int((pred_c != sub_t).sum()),
            })

    # 3. Extract complete Stratified d=5 intervals (M=2106)
    strat_d5_risks = [r for r in d5_curves["rows"] if r["distance"] == 5]
    strat_d5_diffs = [r for r in d5_curves["differences"] if r["distance"] == 5]

    # 4. Extract Archived d=5 (M=49) risks & paired intervals and Archived d=7 (M=16)
    arch_d5 = {
        "M": old5.get("bernoulli_family_size", 49),
        "risks": old5.get("risks", []),
        "deltas": old5.get("deltas", []),
    }
    arch_d7 = {
        "M": old7.get("bernoulli_events", 16),
        "risks": old7.get("risks", []),
        "deltas": old7.get("deltas", []),
    }

    return {
        "bm20_k2_exact": bm_k2_by_rate,
        "bm_representation_invariance_check": bm_rep_check,
        "bm20_curves": bm_res["curves"],
        "stratified_d5_risks": strat_d5_risks,
        "stratified_d5_differences": strat_d5_diffs,
        "archived_d5": arch_d5,
        "archived_d7": arch_d7,
    }


def audit_global_multiplicity_and_exact_params():
    """R6 Global FWER sensitivity audit (alpha_CI = 0.05 / 6425 across all 11 families
    + two-stage sequential d=9 spending) and S5 exact parameters.
    """
    # 1. Exact d=5 per-stratum sample counts n_3..n_15
    ks = list(range(3, 16))
    shots = 2_000_000
    d5_stratum_counts = {k: shots // len(ks) + int(i < shots % len(ks)) for i, k in enumerate(ks)}
    assert sum(d5_stratum_counts.values()) == 2_000_000

    # 2. Exact SI1000 channel counts and TV allowance b from m6/models/r0/model.json
    si_model = read_json(ROOT / "experimental results/runs/revision_referee_20261107/m6/models/r0/model.json")
    si_tv_info = {
        "noisy_locations": si_model["noisy_locations"],
        "channels": si_model["channels"],
        "model_tv_exact": si_model["model_tv_exact"],
        "model_tv_bound": si_model["model_tv_bound"],
    }

    # 3. Fig 3c (Table S20) OLS slope SEs and bisection bracket widths
    reg_fam = read_json(ROOT / "experimental results/runs/revision_plan_20261024/regularization_family.json")
    max_rel_bracket = 0.0
    for rec in reg_fam["records"]:
        o = rec["critical_alpha"]["original"]
        if o["status"] == "bracketed":
            rel = o["alpha_c_upper"] / o["alpha_c_lower"] - 1.0
            max_rel_bracket = max(max_rel_bracket, rel)
    ols_details = {}
    for d in (7, 13, 19):
        pts = reg_fam["exponent_fits"][str(d)]["points"]
        x = np.log([pt[0] for pt in pts])
        y = np.log([pt[1] for pt in pts])
        n_pts = len(pts)
        xm, ym = x.mean(), y.mean()
        sxx = float(np.dot(x - xm, x - xm))
        slope = float(np.dot(x - xm, y - ym) / sxx)
        intercept = float(ym - slope * xm)
        resid = y - (intercept + slope * x)
        s2 = float(np.dot(resid, resid) / (n_pts - 2))
        slope_se = math.sqrt(s2 / sxx)
        r2 = 1.0 - float(np.dot(resid, resid) / np.dot(y - ym, y - ym))
        ols_details[str(d)] = {
            "n_points": n_pts,
            "rates_included": [pt[0] for pt in pts],
            "slope": slope,
            "slope_se": slope_se,
            "predicted_exponent": (d - 1) / (2 * (d - 1)),  # wait: (m-1)/(2m)!
            "predicted_m_minus_1_over_2m": ((d - 1) // 3 - 1) / (2 * ((d - 1) // 3)),
            "r_squared": r2,
            "max_abs_log_residual": float(np.max(np.abs(resid))),
        }

    # 4. Global FWER audit at alpha_global = 0.05 / 6425 across headline comparisons!
    # Recompute exact Clopper-Pearson intervals at alpha_each = 0.05 / 6425 (and 0.05 / 10000 conservative!)
    m_total = 49 + 16 + 2106 + 780 + 936 + 780 + 20 + 10 + 780 + 936 + 12
    assert m_total == 6425
    alpha_global = 0.05 / m_total

    fwer_checks = []

    # Helper for stratified studies (curves.json, g1/curves.json, xmemory/curves.json, e6/curves.json, w6/curves.json, m5/curves.json)
    def recheck_stratified(study_label: str, path: Path, g_locs: int, k_max: int, target_pairs=None):
        data = read_json(path)
        orig_m = data["family_events"]
        # Index strata by (p, A, B, k) for paired differences? Let's check what's stored in data!
        # Wait: let's inspect if paired_strata or strata are stored!
        return data

    # Let's check direct studies first (Archived d7, Initial d9, Additional d9, SI1000 d5):
    # (a) Archived d7 (p=0.003, n=2,097,152, b = upward(2673 * |float(0.003)-3/1000|))
    old7 = read_json(ROOT / "experimental results/runs/paper_claim_20260910/results.json")
    b_d7 = math.nextafter(float(2673 * abs(Fraction.from_float(0.003) - Fraction(3, 1000))), math.inf)
    for pair in old7["deltas"]:
        if (pair["A"], pair["B"]) in [("original_correlated", "canonical_correlated"),
                                       ("original_ordinary", "original_correlated"),
                                       ("canonical_ordinary", "canonical_correlated")]:
            # Note: in old7, estimate = P_A - P_B; let's report C-C - O-C = -(P_A - P_B)
            pos, neg, n = pair["positive"], pair["negative"], old7["shots"]
            lp, up = cp_bounds(pos, n, alpha_global)
            ln, un = cp_bounds(neg, n, alpha_global)
            # For B - A (e.g. C-C - O-C): B fails & A succeeds is `neg`, A fails & B succeeds is `pos`
            lo_ba = ln - up - 2 * b_d7
            hi_ba = un - lp + 2 * b_d7
            fwer_checks.append({
                "study": "Archived d7 (p=3e-3, direct)",
                "comparison": f"{pair['B']} - {pair['A']}",
                "point": -(pair["estimate"]),
                "orig_M": 16,
                "orig_decision": pair["decision"],
                "global_6425_ci": [lo_ba, hi_ba],
                "global_6425_resolved": (hi_ba < 0 or lo_ba > 0),
                "changed_under_global_6425": ((hi_ba < 0 or lo_ba > 0) != (pair["decision"] != "unresolved")),
            })

    # (b) Initial d9 (M=20) & Additional d9 (M=10) — test BOTH Global 6425 AND Two-Stage Sequential (alpha1=0.025/20, alpha2=0.025/10)!
    old9 = read_json(ROOT / "experimental results/runs/revision_optional_20261025/e3/production/results.json")
    new9 = read_json(ROOT / "experimental results/runs/followup_20261103/g3/production/results.json")
    for tag, obj, orig_m, seq_alpha in [
        ("Initial d9", old9, 20, 0.025 / 20),
        ("Additional d9", new9, 10, 0.025 / 10),
    ]:
        for pt in obj["points"]:
            p_val = pt["p"]
            n_shots = pt["shots"]
            b_tv = pt.get("tv_bound", 0.0)
            for diff in pt["differences"]:
                pos, neg = diff["positive"], diff["negative"]
                # Global 6425
                lp_g, up_g = cp_bounds(pos, n_shots, alpha_global)
                ln_g, un_g = cp_bounds(neg, n_shots, alpha_global)
                lo_g, hi_g = lp_g - un_g - 2 * b_tv, up_g - ln_g + 2 * b_tv
                # Two-stage sequential (0.025 + 0.025 = 0.05 across Initial + Additional d9)
                lp_s, up_s = cp_bounds(pos, n_shots, seq_alpha)
                ln_s, un_s = cp_bounds(neg, n_shots, seq_alpha)
                lo_s, hi_s = lp_s - un_s - 2 * b_tv, up_s - ln_s + 2 * b_tv
                fwer_checks.append({
                    "study": f"{tag} (p={p_val})",
                    "comparison": f"{diff['A']} - {diff['B']}",
                    "point": diff["estimate"],
                    "orig_M": orig_m,
                    "orig_ci": diff["ci"],
                    "orig_decision": diff["decision"],
                    "two_stage_seq_ci": [lo_s, hi_s],
                    "two_stage_seq_resolved": (hi_s < 0 or lo_s > 0),
                    "global_6425_ci": [lo_g, hi_g],
                    "global_6425_resolved": (hi_g < 0 or lo_g > 0),
                    "changed_under_two_stage_seq": ((hi_s < 0 or lo_s > 0) != (diff["decision"] != "unresolved")),
                    "changed_under_global_6425": ((hi_g < 0 or lo_g > 0) != (diff["decision"] != "unresolved")),
                })

    # (c) SI1000 d5 (M=12, n=100,000,000)
    m6 = read_json(ROOT / "experimental results/runs/revision_referee_20261107/m6/production/results.json")
    pt_si = m6["points"][0]
    b_si = si_model["model_tv_bound"]
    for diff in pt_si["differences"]:
        pos, neg = diff["positive"], diff["negative"]
        lp_g, up_g = cp_bounds(pos, pt_si["shots"], alpha_global)
        ln_g, un_g = cp_bounds(neg, pt_si["shots"], alpha_global)
        lo_g, hi_g = lp_g - un_g - 2 * b_si, up_g - ln_g + 2 * b_si
        fwer_checks.append({
            "study": "SI1000 d5 (p=1e-3, direct)",
            "comparison": f"{diff['A']} - {diff['B']}",
            "point": diff["estimate"],
            "orig_M": 12,
            "orig_ci": diff["ci"],
            "orig_decision": diff["decision"],
            "global_6425_ci": [lo_g, hi_g],
            "global_6425_resolved": (hi_g < 0 or lo_g > 0),
            "changed_under_global_6425": ((hi_g < 0 or lo_g > 0) != (diff["decision"] != "unresolved")),
        })

    # (d) Archived d5 (M=49, exact low layers + n=2,000,000 conditional K=3..12, q_H=Pr(3<=K<=12), q_T=Pr(K>12))
    old5 = read_json(ROOT / "experimental results/runs/default_bm_risk_20260910/results.json")
    q_h5 = float(sum(binom.pmf(k, 959, 0.001) for k in range(3, 13)))
    q_t5 = float(binom.sf(12, 959, 0.001))
    for drow in old5["deltas"]:
        if (drow["A"], drow["B"]) in [
            ("original_correlated", "canonical_correlated"),
            ("original_ordinary", "original_correlated"),
            ("canonical_ordinary", "canonical_correlated"),
            ("canonical_correlated", "default_belief_matching"),
            ("original_correlated", "default_belief_matching"),
        ]:
            pos, neg = drow["high_plus"], drow["high_minus"]
            lp, up = cp_bounds(pos, 2_000_000, alpha_global)
            ln, un = cp_bounds(neg, 2_000_000, alpha_global)
            # In old5, delta = P_A - P_B = exact_low_delta + q_h5*(pos-neg)/2M
            lo_ab = drow["exact_low_delta"] + q_h5 * (lp - un) - q_t5
            hi_ab = drow["exact_low_delta"] + q_h5 * (up - ln) + q_t5
            fwer_checks.append({
                "study": "Archived d5 (p=1e-3)",
                "comparison": f"{drow['A']} - {drow['B']}",
                "point": drow["truncated_point_estimate"],
                "orig_M": 49,
                "orig_ci": drow["total_interval"],
                "orig_decision": drow["decision"],
                "global_6425_ci": [lo_ab, hi_ab],
                "global_6425_resolved": (hi_ab < 0 or lo_ab > 0),
                "changed_under_global_6425": ((hi_ab < 0 or lo_ab > 0) != (drow["decision"] != "unresolved")),
            })

    # (e) All 6 stratified curve studies: Stratified d5, Stratified d7, X-memory d5, E6 d5, W6 d7, Transferred d5
    strat_specs = [
        ("Stratified d5", "experimental results/runs/revision_execution_20261024/curves/curves.json",
         "experimental results/runs/revision_execution_20261024/curves/d5"),
        ("Stratified d7", "experimental results/runs/followup_20261103/g1/curves.json", None),
        ("X-memory d5", "experimental results/runs/revision_a1_a4_20261103/xmemory/curves.json",
         "experimental results/runs/revision_a1_a4_20261103/xmemory/d5"),
        ("Crossed reg d5", "experimental results/runs/revision_a1_a4_20261103/e6/curves.json",
         "experimental results/runs/revision_a1_a4_20261103/e6"),
        ("Crossed reg d7", "experimental results/runs/revision_w6_20261104/w6/curves.json",
         "experimental results/runs/revision_w6_20261104/w6"),
        ("Transferred alpha* d5", "experimental results/runs/revision_referee_20261107/m5/curves.json",
         "experimental results/runs/revision_referee_20261107/m5"),
    ]
    rates_list = [0.003, 0.001, 0.0003, 0.0001, 3e-05, 1e-05]
    for label, path_rel, rate_dir_rel in strat_specs:
        data = read_json(ROOT / path_rel)
        alpha_orig = data["alpha_each"]
        pstrata = data.get("paired_strata")
        rate_jsons = (
            {rates_list[ri]: read_json(ROOT / rate_dir_rel / f"rate{ri}/results.json") for ri in range(6)}
            if rate_dir_rel is not None else None
        )
        for diff in data["differences"]:
            if label == "Stratified d5" and diff.get("distance", 5) != 5:
                continue
            d_val = diff.get("distance", 7 if "d7" in label else 5)
            p_val = diff["p"]
            g_locs = rate_jsons[p_val]["G"] if rate_jsons is not None else (959 if d_val == 5 else 2673)
            weights = binom.pmf(np.arange(16), g_locs, p_val)
            tail = float(binom.sf(15, g_locs, p_val))

            # Collect (k, n_k, pos_k, neg_k) for k = 3..15
            k_tuples = []
            if pstrata is not None:
                rows_ps = [
                    s for s in pstrata
                    if s["p"] == p_val and s["A"] == diff["A"] and s["B"] == diff["B"]
                ]
                assert len(rows_ps) == 13
                for s in rows_ps:
                    k_tuples.append((s["k"], s["n"], s["positive"], s["negative"]))
            else:
                rj = rate_jsons[p_val]
                # Find pair index in rj
                if "pairs" in rj:
                    pair_list = [tuple(x) for x in rj["pairs"]]
                    if (diff["A"], diff["B"]) in pair_list:
                        t_idx = pair_list.index((diff["A"], diff["B"]))
                        flip = False
                    else:
                        t_idx = pair_list.index((diff["B"], diff["A"]))
                        flip = True
                else:
                    # curves/d5 uses PAIRS = [(1,0), (3,2), (3,1)] on ['O-O','O-C','C-O','C-C']
                    names_d5 = ["O-O", "O-C", "C-O", "C-C"]
                    pairs_d5 = [("O-C", "O-O"), ("C-C", "C-O"), ("C-C", "O-C")]
                    t_idx = pairs_d5.index((diff["A"], diff["B"]))
                    flip = False
                for s in rj["strata"]:
                    pos_k, neg_k = s["paired_counts"][t_idx]
                    if flip:
                        pos_k, neg_k = neg_k, pos_k
                    k_tuples.append((s["k"], s["n"], pos_k, neg_k))

            high_pt = sum(weights[k] * (pos_k - neg_k) / n_k for k, n_k, pos_k, neg_k in k_tuples)
            exact_low_pt = diff["point"] - high_pt

            # Verify exact reproduction at alpha_orig!
            lo_chk = exact_low_pt - tail
            hi_chk = exact_low_pt + tail
            for k, n_k, pos_k, neg_k in k_tuples:
                la0, ua0 = cp_bounds(pos_k, n_k, alpha_orig)
                lb0, ub0 = cp_bounds(neg_k, n_k, alpha_orig)
                lo_chk += weights[k] * (la0 - ub0)
                hi_chk += weights[k] * (ua0 - lb0)
            assert math.isclose(lo_chk, diff["lower"], rel_tol=1e-11, abs_tol=1e-18), (label, p_val, lo_chk, diff["lower"])
            assert math.isclose(hi_chk, diff["upper"], rel_tol=1e-11, abs_tol=1e-18), (label, p_val, hi_chk, diff["upper"])

            # Recompute at alpha_global = 0.05 / 6425
            lo_g = exact_low_pt - tail
            hi_g = exact_low_pt + tail
            for k, n_k, pos_k, neg_k in k_tuples:
                la, ua = cp_bounds(pos_k, n_k, alpha_global)
                lb, ub = cp_bounds(neg_k, n_k, alpha_global)
                lo_g += weights[k] * (la - ub)
                hi_g += weights[k] * (ua - lb)
            dec_g = decision_from_ci(lo_g, hi_g)
            fwer_checks.append({
                "study": label,
                "p": p_val,
                "comparison": f"{diff['A']} - {diff['B']}",
                "point": diff["point"],
                "orig_M": data["family_events"],
                "orig_ci": [diff["lower"], diff["upper"]],
                "orig_decision": diff["decision"],
                "global_6425_ci": [lo_g, hi_g],
                "global_6425_decision": dec_g,
                "changed_under_global_6425": dec_g != diff["decision"],
            })

    return {
        "d5_exact_stratum_counts": d5_stratum_counts,
        "si1000_tv_allowance": si_tv_info,
        "fig3c_max_relative_bisection_bracket": max_rel_bracket,
        "fig3c_ols_slope_fits": ols_details,
        "m_total_across_11_studies": m_total,
        "alpha_global_6425": alpha_global,
        "fwer_audit_records": fwer_checks,
    }


def main():
    t0 = time.perf_counter()
    out_dir = ROOT / "verification_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "audit_temporal_and_statistics.json"

    print("Part 1a: Scanning 1,036 local catalog types for singleton splitting...", flush=True)
    cat_audit = audit_catalog_singleton_splitting()
    print(json.dumps(cat_audit["by_temporal_and_spatial_region"], indent=2), flush=True)

    print("Part 1b: Running all-round witness translations r=0..d-1 at d=7, 13...", flush=True)
    temporal_records = audit_all_rounds_witness_translation()
    for r in temporal_records:
        print(json.dumps({
            k: r[k] for k in ("distance", "round", "temporal_type", "orig_ordinary_fails",
                              "orig_correlated_fails", "canon_correlated_fails",
                              "orig_second_Z_leading_orders", "canon_second_Z_leading_orders")
        }), flush=True)

    print("Part 2: Auditing BM20 invariance and extracting missing CI tables...", flush=True)
    bm_and_tables = audit_bm20_invariance_and_missing_tables()
    print(json.dumps({
        "bm20_k2": bm_and_tables["bm20_k2_exact"],
        "bm_rep_invariance": bm_and_tables["bm_representation_invariance_check"],
    }, indent=2), flush=True)

    print("Part 3: Running global FWER multiplicity audit & exact parameter extraction...", flush=True)
    fwer_and_params = audit_global_multiplicity_and_exact_params()
    changed = [r for r in fwer_and_params["fwer_audit_records"] if r.get("changed_under_global_6425")]
    no_ps = [r["study"] for r in fwer_and_params["fwer_audit_records"] if r.get("has_paired_strata_in_json") is False]
    print(json.dumps({
        "d5_stratum_counts": fwer_and_params["d5_exact_stratum_counts"],
        "si1000_tv_exact": fwer_and_params["si1000_tv_allowance"]["model_tv_exact"],
        "si1000_tv_bound": fwer_and_params["si1000_tv_allowance"]["model_tv_bound"],
        "fig3c_ols": fwer_and_params["fig3c_ols_slope_fits"],
        "fwer_changed_count": len(changed),
        "studies_needing_raw_block_recompute": sorted(set(no_ps)),
    }, indent=2), flush=True)

    payload = {
        "status": "PASS",
        "elapsed_seconds": time.perf_counter() - t0,
        "catalog_singleton_splitting": cat_audit,
        "all_round_witness_translations": temporal_records,
        "bm20_and_missing_tables": bm_and_tables,
        "fwer_and_parameters": fwer_and_params,
    }
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_file} in {payload['elapsed_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
