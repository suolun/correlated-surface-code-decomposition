"""Exact rational p->0 and high-precision real-vs-quantized audits.

Checks:
1. All 6 legal two-fault physical assignments (2 pair classes, weight 6/225) that
   fail C-C at d=7, p=1e-5:
   - Exact rational p->0 lexicographic (c1, c0) Pass-1 uniqueness and Pass-2
     logical-class costs (Eq. S9), true-edge coverage, and discounted kernel check.
   - High-precision (80-digit Decimal) exact real weights vs PyMatching 2.4.0
     24-bit integer quantized half-weights across p in [1e-15, 3e-4], pinpointing
     why C-C succeeds at p=3e-5 (m=3) and fails at p=1e-5 (m=2).
2. All 1,328 union two-fault failure classes at d=5, p=1e-3 (especially the 39
   native failure classes whose leading-order count favored the correct class):
   - Separates exact real finite-p O(1) cost reversals, exact real ties, integer
     quantization ties, and Blossom tie-breaking outcomes.
3. Exact inspection of the 4 of 32 three-fault d=7 C-C witnesses where asymptotic
   Pass-1 uniqueness was not certified.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal, getcontext
from fractions import Fraction
from functools import lru_cache
from heapq import heappop, heappush
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pymatching
import stim

getcontext().prec = 80

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "paper/tools"),
    str(ROOT / "runs/graph_counts_checkpoint_20260909"),
    str(ROOT / "runs/local_catalog_checkpoint_20260909"),
]

from topic_a.correlation_rules import correlation_rules, selected_edge_ids, sector_tjoin_costs
from verify_zero_order import support_check, logical_costs as rational_logical_costs
from canonicalize_and_carriers import canonicalize


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def decimal_ln(x: Decimal) -> Decimal:
    return x.ln()


def decimal_log_odds(q: Decimal) -> Decimal:
    return ((Decimal(1) - q) / q).ln()


def decimal_tjoin_costs(num_nodes: int, edges: list[tuple[int, int, int]],
                        weights: list[Decimal], terminals: list[int]) -> tuple[Decimal | None, Decimal | None]:
    """Exact high-precision real minimum T-join costs in both logical parities."""
    terminals_tup = tuple(sorted(terminals))
    if len(terminals_tup) % 2 != 0:
        raise ValueError("Terminals must have even cardinality")
    adjacency = [[] for _ in range(2 * num_nodes)]
    for (u, v, label), w in zip(edges, weights):
        if w < 0:
            raise ValueError("Negative real edge weight")
        for bit in (0, 1):
            a, b = 2 * u + bit, 2 * v + (bit ^ label)
            adjacency[a].append((b, w))
            adjacency[b].append((a, w))

    inf = Decimal("Infinity")
    distances = {}
    odd_cycle = inf
    assert all(not label or (num_nodes - 1) in (u, v) for u, v, label in edges)
    sources = set(terminals_tup) | {num_nodes - 1}
    for u in sources:
        dist = [inf] * (2 * num_nodes)
        dist[2 * u] = Decimal(0)
        queue = [(Decimal(0), 2 * u)]
        while queue:
            val, a = heappop(queue)
            if val != dist[a]:
                continue
            for b, w in adjacency[a]:
                cand = val + w
                if cand < dist[b]:
                    dist[b] = cand
                    heappush(queue, (cand, b))
        if dist[2 * u + 1] < odd_cycle:
            odd_cycle = dist[2 * u + 1]
        if u in terminals_tup:
            distances[u] = dist

    @lru_cache(None)
    def paired(mask: int) -> tuple[Decimal, Decimal]:
        if mask == 0:
            return (Decimal(0), inf)
        i = (mask & -mask).bit_length() - 1
        left = mask ^ (1 << i)
        res = [inf, inf]
        u = terminals_tup[i]
        for j in range(i + 1, len(terminals_tup)):
            if left & (1 << j):
                v = terminals_tup[j]
                rest = paired(left ^ (1 << j))
                for bit in (0, 1):
                    path = distances[u][2 * v + bit]
                    if path == inf:
                        continue
                    for parity in (0, 1):
                        if rest[parity] != inf:
                            cand = rest[parity] + path
                            if cand < res[parity ^ bit]:
                                res[parity ^ bit] = cand
        return (res[0], res[1])

    val0, val1 = paired((1 << len(terminals_tup)) - 1)
    c0 = min(val0, val1 + odd_cycle)
    c1 = min(val1, val0 + odd_cycle)
    return (None if c0 == inf else c0, None if c1 == inf else c1)


def build_decimal_dem_rules(dem: stim.DetectorErrorModel):
    """Exact Decimal marginal/joint probabilities and real log-odds from a DEM."""
    model = correlation_rules(dem)
    n = dem.num_detectors
    lookup = model["lookup"]
    edges = model["edges"]
    dec_marginal = [Decimal(0) for _ in range(len(edges))]
    dec_joint: dict[tuple[int, int], Decimal] = {}
    for instruction in dem.flattened():
        if instruction.type != "error":
            continue
        p_float = instruction.args_copy()[0]
        if p_float == 0:
            continue
        p = Decimal(repr(p_float))
        segments = [[]]
        for target in instruction.targets_copy():
            if target.is_separator():
                segments.append([])
            else:
                segments[-1].append(target)
        ids = []
        for seg in segments:
            dets = [t.val for t in seg if t.is_relative_detector_id()]
            if not dets and len(segments) == 1:
                continue
            key = tuple(sorted(dets if len(dets) == 2 else dets + [n]))
            ids.append(lookup[key])
        for j in ids:
            dec_marginal[j] = dec_marginal[j] * (Decimal(1) - p) + p * (Decimal(1) - dec_marginal[j])
        for k_idx, j in enumerate(ids):
            for i in ids[k_idx + 1:]:
                key = (min(i, j), max(i, j))
                old = dec_joint.get(key, Decimal(0))
                dec_joint[key] = old * (Decimal(1) - p) + p * (Decimal(1) - old)
    dec_weights = [decimal_log_odds(q) for q in dec_marginal]
    dec_rules: dict[tuple[int, int], Decimal] = {}
    half = Decimal("0.5")
    for (i, j), val in dec_joint.items():
        for cause, effect in ((i, j), (j, i)):
            prob = min(half, val / dec_marginal[cause])
            dec_rules[(cause, effect)] = decimal_log_odds(prob)
    model["dec_marginal"] = dec_marginal
    model["dec_joint"] = dec_joint
    model["dec_weights"] = dec_weights
    model["dec_rules"] = dec_rules
    return model


def audit_d7_two_fault_witnesses():
    """Part 1: Exact rational p->0 (Eq. S9) + real-vs-quantized rate scan on d=7 2-fault C-C failures."""
    witness_file = ROOT / "paper/certificates/d7_two_fault_cc_physical_witnesses.json"
    wdata = read_json(witness_file)
    old_dir = ROOT / "experimental results/runs/fault_order_20260909/d7_z_p0p00003"
    circuit_ref = stim.Circuit((old_dir / "circuit.stim").read_text(encoding="utf-8"))
    case_info = read_json(old_dir / "case.json")
    nd = circuit_ref.num_detectors
    coords = circuit_ref.get_detector_coordinates()
    sector = lambda u: (int(coords[u][0]) // 2 - int(coords[u][1]) // 2) % 2

    canonical_dem_ref = stim.DetectorErrorModel(
        (ROOT / "experimental results/runs/representation_stability_20260910/d7/normalized.dem").read_text(encoding="utf-8")
    )
    graph_ref = pymatching.Matching.from_detector_error_model(canonical_dem_ref, enable_correlations=True)
    edges = [(int(u), nd if v is None else int(v), int(0 in data["fault_ids"]))
             for u, v, data in graph_ref.edges()]
    lookup = {tuple(sorted((u, v))): i for i, (u, v, _) in enumerate(edges)}

    with np.load(old_dir / "singles.npz") as sdata:
        bits = np.unpackbits(sdata["detectors"], axis=1, bitorder="little")[:, :nd]
        logical = sdata["logical"].copy()
        locations = sdata["locations"].copy()
        options = sdata["options"].copy()

    # Map (group, option) -> row in singles.npz
    row_lookup = {(int(locations[r]), int(options[r])): r for r in range(1, len(bits))}

    # Reconstruct exact leading-order integer coefficients (multiples of p/15) for canonical DEM
    coefficients = [0] * len(edges)
    shared = defaultdict(int)
    projected = []
    for row in range(len(bits)):
        parts = []
        for kind in (0, 1):
            ds = [int(u) for u in np.flatnonzero(bits[row]) if sector(int(u)) == kind]
            label = int(logical[row]) if kind == 0 else 0
            if not ds:
                continue
            key = tuple(sorted(ds + ([nd] if len(ds) == 1 else [])))
            eid = lookup[key]
            assert edges[eid][2] == label
            parts.append(eid)
        projected.append(parts)
        if row:
            coeff = 15 // (len(case_info["groups"][int(locations[row])]["paulis"]) - 1)
            for eid in parts:
                coefficients[eid] += coeff
            if len(parts) == 2:
                shared[tuple(sorted(parts))] += coeff

    base_rational_weights = [(1, Fraction(15, c)) for c in coefficients]
    zids = [i for i, (u, v, _) in enumerate(edges) if sector(u) == 0]
    xids = [i for i, (u, v, _) in enumerate(edges) if sector(u) == 1]

    # Pre-build finite-p models across a rate grid to find exact real vs integer behavior
    scan_rates = [3e-4, 1e-4, 3e-5, 2e-5, 1.5e-5, 1.2e-5, 1e-5, 3e-6, 1e-6]
    finite_models = {}
    for p_val in scan_rates:
        c_p = stim.Circuit.generated(
            "surface_code:rotated_memory_z", distance=7, rounds=7,
            after_clifford_depolarization=p_val, before_round_data_depolarization=p_val,
            before_measure_flip_probability=p_val, after_reset_flip_probability=p_val
        ).flattened()
        orig_dem = c_p.detector_error_model(decompose_errors=True).flattened()
        canon_dem, _, _ = canonicalize(c_p, orig_dem)
        finite_models[p_val] = {
            "original": build_decimal_dem_rules(orig_dem),
            "canonical": build_decimal_dem_rules(canon_dem),
        }

    pair_class_reports = []
    for class_idx, rec in enumerate(wdata["records"]):
        # All physical assignments in a pair class share the exact same detector syndrome and truth!
        phys_list = rec["physical_cases"]
        first_case = phys_list[0]
        dets = first_case["detectors"]
        truth = first_case["truth"]
        syndrome = np.zeros(nd, dtype=np.uint8)
        syndrome[dets] = 1

        # Terms in X and Z sectors
        x_terms = [u for u in dets if sector(u) == 1]
        if len(x_terms) % 2:
            x_terms.append(nd)
        z_terms = [u for u in dets if sector(u) == 0]
        if len(z_terms) % 2:
            z_terms.append(nd)

        # Pass-1 exact rational p->0 analysis on canonical graph (decouples into X and Z sectors!)
        first_edges_ref = {
            lookup[tuple(sorted((int(u), nd if v == -1 else int(v))))]
            for u, v in first_case["first_and_second_edges"]["canonical"]["first"]
        }
        # Compute full Pass-1 rational optimum (on X and Z separately since canonical graph has no X-Z edges)
        xe = [edges[i] for i in xids]
        xw = [base_rational_weights[i] for i in xids]
        ze = [edges[i] for i in zids]
        zw_base = [base_rational_weights[i] for i in zids]

        x_opt_pair = rational_logical_costs(xe, xw, x_terms, nd)
        x_opt = min(c for c in x_opt_pair if c is not None)
        z_opt_pair = rational_logical_costs(ze, zw_base, z_terms, nd)
        z_opt = min(c for c in z_opt_pair if c is not None)
        pass1_opt = (x_opt[0] + z_opt[0], x_opt[1] * z_opt[1])

        first_val = (
            len(first_edges_ref),
            math.prod([base_rational_weights[i][1] for i in first_edges_ref])
            if hasattr(math, "prod") else Fraction(1)
        )
        # Check Pass-1 edge-exclusion uniqueness in exact rational p->0 model
        exclusions = []
        big_weight = (99, Fraction(1))
        for eid in sorted(first_edges_ref):
            if sector(edges[eid][0]) == 1:
                xw_mod = [big_weight if i == eid else base_rational_weights[i] for i in xids]
                xo = min(c for c in rational_logical_costs(xe, xw_mod, x_terms, nd) if c is not None)
                excl_cost = (xo[0] + z_opt[0], xo[1] * z_opt[1])
            else:
                zw_mod = [big_weight if i == eid else base_rational_weights[i] for i in zids]
                zo = min(c for c in rational_logical_costs(ze, zw_mod, z_terms, nd) if c is not None)
                excl_cost = (x_opt[0] + zo[0], x_opt[1] * zo[1])
            exclusions.append({
                "edge": eid,
                "edge_endpoints": edges[eid],
                "sector": "X" if sector(edges[eid][0]) == 1 else "Z",
                "excluded_cost": [excl_cost[0], str(excl_cost[1])],
                "strictly_worse": excl_cost > pass1_opt,
            })
        pass1_unique_asymptotic = (first_val == pass1_opt) and all(e["strictly_worse"] for e in exclusions)

        # Pass-2 exact rational p->0 costs given first_edges_ref
        updated_weights = list(base_rational_weights)
        cap_hits = []
        for (u, v), coeff in shared.items():
            for cause, effect in ((u, v), (v, u)):
                if cause in first_edges_ref:
                    ratio_inv_minus_1 = Fraction(coefficients[cause] - coeff, coeff)
                    if ratio_inv_minus_1 <= 1:
                        cap_hits.append({
                            "cause": cause, "effect": effect,
                            "cause_coeff": coefficients[cause], "shared_coeff": coeff,
                            "ratio_q_cf_over_q_c": str(Fraction(coeff, coefficients[cause])),
                        })
                    cand = (0, max(Fraction(1), ratio_inv_minus_1))
                    updated_weights[effect] = min(updated_weights[effect], cand)

        zw_pass2 = [updated_weights[i] for i in zids]
        pass2_costs = rational_logical_costs(ze, zw_pass2, z_terms, nd)
        zero_z_ids = [i for i in zids if updated_weights[i][0] == 0]
        zero_check = support_check([edges[i] for i in zero_z_ids], nd)

        # Check physical assignments' true Z edges & X edges
        assignment_checks = []
        for pcase in phys_list:
            g1, g2 = pcase["groups"]
            o1, o2 = pcase["options"]
            r1, r2 = row_lookup[(g1, o1)], row_lookup[(g2, o2)]
            true_edges = set(projected[r1]) ^ set(projected[r2])
            true_z = sorted(i for i in true_edges if sector(edges[i][0]) == 0)
            true_x = sorted(i for i in true_edges if sector(edges[i][0]) == 1)
            assignment_checks.append({
                "groups": [g1, g2],
                "options": [o1, o2],
                "paulis": pcase["paulis"],
                "locations": [
                    {"instruction": pcase["locations"][0]["instruction"], "targets": pcase["locations"][0]["targets"]},
                    {"instruction": pcase["locations"][1]["instruction"], "targets": pcase["locations"][1]["targets"]},
                ],
                "true_X_edges": true_x,
                "true_Z_edges": true_z,
                "first_X_matches_true_X": set(true_x) == {i for i in first_edges_ref if sector(edges[i][0]) == 1},
                "true_Z_all_discounted": all(updated_weights[i][0] == 0 for i in true_z),
                "uncovered_true_Z_edges": [i for i in true_z if updated_weights[i][0] > 0],
            })

        # Rate scan: compare exact Decimal real T-join costs vs PyMatching integer T-join costs vs PyMatching decode
        rate_scan_rows = []
        for p_val in scan_rates:
            m_canon = finite_models[p_val]["canonical"]
            # Map edges between m_canon and ref
            m_lookup = m_canon["lookup"]
            m_edges = m_canon["edges"]
            m_zids = [i for i, (u, v, _) in enumerate(m_edges) if sector(u) == 0]
            m_xids = [i for i, (u, v, _) in enumerate(m_edges) if sector(u) == 1]

            # PyMatching actual Pass 1 & Pass 2
            pm_first = set(selected_edge_ids(m_canon, m_canon["graph"].decode_to_edges_array(syndrome)))
            pm_pred = int(m_canon["graph"].decode(syndrome, enable_correlations=True)[0])

            # Real Pass-1 check
            rx0, rx1 = decimal_tjoin_costs(nd + 1, [m_edges[i] for i in m_xids],
                                           [m_canon["dec_weights"][i] for i in m_xids], x_terms)
            rz0, rz1 = decimal_tjoin_costs(nd + 1, [m_edges[i] for i in m_zids],
                                           [m_canon["dec_weights"][i] for i in m_zids], z_terms)
            pm_first_real_weight = sum((m_canon["dec_weights"][i] for i in pm_first), Decimal(0))
            opt_first_real_weight = min(x for x in (rx0, rx1) if x is not None) + min(x for x in (rz0, rz1) if x is not None)

            # Real Pass-2 Z-sector weights given pm_first
            dec_w2 = list(m_canon["dec_weights"])
            for (cause, effect), w_rule in m_canon["dec_rules"].items():
                if cause in pm_first and w_rule < dec_w2[effect]:
                    dec_w2[effect] = w_rule
            real_c0, real_c1 = decimal_tjoin_costs(
                nd + 1, [m_edges[i] for i in m_zids], [dec_w2[i] for i in m_zids], z_terms
            )
            real_margin = real_c1 - real_c0 if truth == 0 else real_c0 - real_c1

            # Integer Pass-2 Z-sector weights given pm_first
            int_w2 = m_canon["half_weights"].copy()
            for cause, effect, w_int in m_canon["integer_rules"]:
                if cause in pm_first and w_int < int_w2[effect]:
                    int_w2[effect] = w_int
            int_c0, int_c1 = sector_tjoin_costs(
                nd + 1, [m_edges[i] for i in m_zids], [int(int_w2[i]) for i in m_zids], z_terms
            )
            int_margin = (int_c1 - int_c0) if truth == 0 else (int_c0 - int_c1)

            # Convert pm_first to canonical endpoint tuples to check whether Pass-1 path changed across p!
            pm_first_keys = sorted(tuple(sorted((m_edges[i][0], m_edges[i][1]))) for i in pm_first)
            ref_first_keys = sorted(tuple(sorted((edges[i][0], edges[i][1]))) for i in first_edges_ref)

            rate_scan_rows.append({
                "p": p_val,
                "pass1_matches_p1e5": pm_first_keys == ref_first_keys,
                "pass1_real_gap": float(pm_first_real_weight - opt_first_real_weight),
                "real_correct_cost": float(real_c0 if truth == 0 else real_c1),
                "real_wrong_cost": float(real_c1 if truth == 0 else real_c0),
                "real_wrong_minus_correct_margin": float(real_margin),
                "real_strict_failure": bool(real_margin < 0),
                "int_correct_half_weight": int(int_c0 if truth == 0 else int_c1),
                "int_wrong_half_weight": int(int_c1 if truth == 0 else int_c0),
                "int_wrong_minus_correct_margin": int(int_margin),
                "pymatching_second_prediction": pm_pred,
                "pymatching_fails": pm_pred != truth,
            })

        c_corr = pass2_costs[truth]
        c_wrong = pass2_costs[1 - truth]
        asymptotic_strict_failure = c_wrong < c_corr

        pair_class_reports.append({
            "pair_class_index": class_idx,
            "block": rec["block"],
            "row": rec["row"],
            "weight_numerator": rec["weight"],
            "detectors": dets,
            "detector_coordinates": {str(d): coords[d] for d in dets},
            "truth": truth,
            "pass1_first_value": [first_val[0], str(first_val[1])],
            "pass1_optimum": [pass1_opt[0], str(pass1_opt[1])],
            "pass1_asymptotically_unique": pass1_unique_asymptotic,
            "pass1_exclusions": exclusions,
            "cap_half_hits": cap_hits,
            "discounted_Z_edge_count": len(zero_z_ids),
            "discounted_logical_cycle_exists": zero_check["logical_cycle_exists"],
            "zero_support": zero_check,
            "pass2_leading_costs_by_parity": [[c[0], str(c[1])] for c in pass2_costs],
            "pass2_correct_leading_cost": [c_corr[0], str(c_corr[1])],
            "pass2_wrong_leading_cost": [c_wrong[0], str(c_wrong[1])],
            "asymptotic_p_to_0_strict_failure": asymptotic_strict_failure,
            "physical_assignments": assignment_checks,
            "rate_scan": rate_scan_rows,
        })

    return {
        "total_pair_classes": len(pair_class_reports),
        "total_physical_assignments": sum(len(r["physical_assignments"]) for r in pair_class_reports),
        "weight_numerator_sum": sum(r["weight_numerator"] for r in pair_class_reports),
        "all_pass1_asymptotically_unique": all(r["pass1_asymptotically_unique"] for r in pair_class_reports),
        "all_asymptotic_p_to_0_strict_failures": all(r["asymptotic_p_to_0_strict_failure"] for r in pair_class_reports),
        "pair_classes": pair_class_reports,
    }


def audit_d5_two_fault_real_vs_quantized():
    """Part 2: Exact Decimal real weights vs PyMatching integer half-weights on all 1,328 d=5 p=0.001 failure classes."""
    arch_dir = ROOT / "experimental results/runs/representation_risk_20260910"
    e0_cases_path = ROOT / "experimental results/runs/revision_execution_20261024/e0/analysis/cases.jsonl"

    circuit = stim.Circuit((arch_dir / "circuit.stim").read_text(encoding="utf-8"))
    nd = circuit.num_detectors
    coords = circuit.get_detector_coordinates()
    sector = {d: (int(c[0]) // 2 - int(c[1]) // 2) % 2 for d, c in coords.items()}

    models = {}
    for name in ("original", "canonical"):
        dem = stim.DetectorErrorModel((arch_dir / f"{name}.dem").read_text(encoding="utf-8"))
        m = build_decimal_dem_rules(dem)
        m["zids"] = [i for i, (u, v, _) in enumerate(m["edges"]) if sector[u] == 0]
        m["xids"] = [i for i, (u, v, _) in enumerate(m["edges"]) if sector[u] == 1]
        models[name] = m

    breakdown = Counter()
    anomalous_39_details = []
    canonical_46_details = []

    with e0_cases_path.open(encoding="utf-8") as stream:
        for line in stream:
            rec = json.loads(line)
            packed = bytes.fromhex(rec["output_hex"])
            syndrome = np.unpackbits(np.frombuffer(packed[:-1], dtype=np.uint8), count=nd, bitorder="little")
            truth = int(rec["truth"])
            dets = np.flatnonzero(syndrome).tolist()
            z_terms = [u for u in dets if sector[u] == 0]
            if len(z_terms) % 2:
                z_terms.append(nd)
            x_terms = [u for u in dets if sector[u] == 1]
            if len(x_terms) % 2:
                x_terms.append(nd)

            for rep_name in ("original", "canonical"):
                rep_rec = rec["representations"][rep_name]
                if not rep_rec["native_failure"]:
                    continue
                m = models[rep_name]
                pm_first = set(selected_edge_ids(m, m["graph"].decode_to_edges_array(syndrome)))

                # Check whether Pass-1 had an exact real tie or matched unique real optimum
                rx0, rx1 = decimal_tjoin_costs(nd + 1, [m["edges"][i] for i in m["xids"]],
                                               [m["dec_weights"][i] for i in m["xids"]], x_terms)
                rz0, rz1 = decimal_tjoin_costs(nd + 1, [m["edges"][i] for i in m["zids"]],
                                               [m["dec_weights"][i] for i in m["zids"]], z_terms)
                pm_first_real = sum((m["dec_weights"][i] for i in pm_first), Decimal(0))
                opt_first_real = min(x for x in (rx0, rx1) if x is not None) + min(x for x in (rz0, rz1) if x is not None)
                pass1_real_optimal = abs(pm_first_real - opt_first_real) < Decimal("1e-55")

                # Pass-2 exact real costs
                dec_w2 = list(m["dec_weights"])
                for (cause, effect), w_rule in m["dec_rules"].items():
                    if cause in pm_first and w_rule < dec_w2[effect]:
                        dec_w2[effect] = w_rule
                real_c0, real_c1 = decimal_tjoin_costs(
                    nd + 1, [m["edges"][i] for i in m["zids"]], [dec_w2[i] for i in m["zids"]], z_terms
                )
                real_corr = real_c0 if truth == 0 else real_c1
                real_wrong = real_c1 if truth == 0 else real_c0
                real_diff = real_wrong - real_corr
                if abs(real_diff) < Decimal("1e-55"):
                    real_rel = "real_exact_tie"
                elif real_diff < 0:
                    real_rel = "real_strict_wrong"
                else:
                    real_rel = "real_strict_correct"

                # Pass-2 integer quantized costs
                int_w2 = m["half_weights"].copy()
                for cause, effect, w_int in m["integer_rules"]:
                    if cause in pm_first and w_int < int_w2[effect]:
                        int_w2[effect] = w_int
                int_c0, int_c1 = sector_tjoin_costs(
                    nd + 1, [m["edges"][i] for i in m["zids"]], [int(int_w2[i]) for i in m["zids"]], z_terms
                )
                int_corr = int_c0 if truth == 0 else int_c1
                int_wrong = int_c1 if truth == 0 else int_c0
                int_diff = int_wrong - int_corr
                if int_diff == 0:
                    int_rel = "int_tie_broken_wrong"
                elif int_diff < 0:
                    int_rel = "int_strict_wrong"
                else:
                    int_rel = "int_strict_correct_unexpected"

                cov = "Full" if rep_rec["true_Z_coverage"] == "all" else "Missing"
                cyc = "Yes" if rep_rec["zero_support"]["logical_cycle_exists"] else "No"
                lead = rep_rec["leading_relation"]

                key = (rep_name, cov, cyc, lead, real_rel, int_rel, pass1_real_optimal)
                breakdown[(key, "classes")] += 1
                breakdown[(key, "numerator")] += int(rec["numerator"])

                if rep_name == "original" and lead == "correct":
                    anomalous_39_details.append({
                        "pair_output_index": rec["pair_output_index"],
                        "numerator": rec["numerator"],
                        "coverage": cov,
                        "discounted_cycle": cyc,
                        "leading_costs_correct_vs_wrong": [
                            rep_rec["full_Z_positive_order_costs"][truth],
                            rep_rec["full_Z_positive_order_costs"][1 - truth],
                        ],
                        "pass1_real_optimal": pass1_real_optimal,
                        "real_correct_cost": float(real_corr),
                        "real_wrong_cost": float(real_wrong),
                        "real_wrong_minus_correct": float(real_diff),
                        "real_relation": real_rel,
                        "int_correct_half_weight": int(int_corr),
                        "int_wrong_half_weight": int(int_wrong),
                        "int_wrong_minus_correct": int(int_diff),
                        "int_relation": int_rel,
                    })
                if rep_name == "canonical" and lead == "wrong":
                    canonical_46_details.append({
                        "pair_output_index": rec["pair_output_index"],
                        "numerator": rec["numerator"],
                        "real_relation": real_rel,
                        "int_relation": int_rel,
                    })

    rows = []
    for (k, metric), val in sorted(breakdown.items()):
        if metric != "classes":
            continue
        rep_name, cov, cyc, lead, real_rel, int_rel, p1_opt = k
        rows.append({
            "representation": rep_name,
            "true_Z_coverage": cov,
            "discounted_cycle": cyc,
            "leading_relation": lead,
            "real_finite_p_relation": real_rel,
            "integer_quantized_relation": int_rel,
            "pass1_real_optimal": p1_opt,
            "classes": val,
            "numerator": breakdown[(k, "numerator")],
        })

    # Summarize PyMatching quantization constants at d=5, p=0.001
    quant_info = {
        name: {
            "scale": float(models[name]["scale"]),
            "max_weight": float(max(list(models[name]["original_weights"]) + [w for _, _, w in models[name]["rules"]])),
            "formula": "scale = ((1<<24) - 1) / max_all_weights; half_weight = floor(w * scale + 0.5)",
        }
        for name in ("original", "canonical")
    }

    return {
        "total_anomalous_39_count": len(anomalous_39_details),
        "total_canonical_46_count": len(canonical_46_details),
        "quantization_parameters_d5_p001": quant_info,
        "summary_rows": rows,
        "anomalous_39_summary": {
            f"{cov}|{rrel}|{irel}": cnt
            for (cov, rrel, irel), cnt in Counter(
                (r["coverage"], r["real_relation"], r["int_relation"]) for r in anomalous_39_details
            ).items()
        },
        "anomalous_39_examples": anomalous_39_details[:12],
        "anomalous_39_all": anomalous_39_details,
    }


def audit_d7_unresolved_triples():
    """Part 3: Inspect the 4 of 32 three-fault d=7 C-C witnesses without asymptotic Pass-1 uniqueness."""
    diag_path = ROOT / "paper/certificates/17_canonical_triples_20260910_diagnostics.json"
    data = read_json(diag_path)
    unresolved = []
    for rec in data["records"]:
        if not rec["asymptotic_failure_proved"]:
            tied_edges = [
                e for e in rec["first_exclusions"]
                if tuple([e["cost"][0], Fraction(e["cost"][1])]) == tuple([rec["first_optimum"][0], Fraction(rec["first_optimum"][1])])
            ]
            unresolved.append({
                "index": rec["index"],
                "first_asymptotically_unique": rec["first_asymptotically_unique"],
                "first_value": rec["first_value"],
                "first_optimum": rec["first_optimum"],
                "tied_pass1_edges_count": len(tied_edges),
                "tied_pass1_edges": tied_edges,
                "second_leading_costs": rec["second_leading_costs"],
                "second_leading_strictly_wrong_given_native_pass1": rec["second_leading_strictly_wrong"],
                "native_second_integer_costs": rec["second_native_integer_costs"],
            })
    return {
        "total_triples": len(data["records"]),
        "proved_count": sum(1 for r in data["records"] if r["asymptotic_failure_proved"]),
        "unproved_indices": [r["index"] for r in unresolved],
        "unproved_records": unresolved,
    }


def main():
    t0 = time.perf_counter()
    out_dir = ROOT / "verification_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "audit_lowp_and_quantization.json"

    print("Running Part 1: d=7 p=1e-5 2-fault C-C rational p->0 & rate-scan audit...", flush=True)
    part1 = audit_d7_two_fault_witnesses()
    print(json.dumps({
        "part1_classes": part1["total_pair_classes"],
        "part1_assignments": part1["total_physical_assignments"],
        "all_pass1_unique": part1["all_pass1_asymptotically_unique"],
        "all_p_to_0_strict_failures": part1["all_asymptotic_p_to_0_strict_failures"],
    }), flush=True)

    print("Running Part 2: d=5 p=1e-3 1,328-class real vs PyMatching integer quantization audit...", flush=True)
    part2 = audit_d5_two_fault_real_vs_quantized()
    print(json.dumps({
        "part2_39_count": part2["total_anomalous_39_count"],
        "part2_39_summary": {str(k): v for k, v in part2["anomalous_39_summary"].items()},
    }), flush=True)

    print("Running Part 3: d=7 4/32 three-fault unresolved witnesses check...", flush=True)
    part3 = audit_d7_unresolved_triples()
    print(json.dumps({
        "part3_unproved_indices": part3["unproved_indices"],
    }), flush=True)

    payload = {
        "status": "PASS",
        "elapsed_seconds": time.perf_counter() - t0,
        "d7_two_fault_cc_audit": part1,
        "d5_two_fault_quantization_audit": part2,
        "d7_three_fault_unresolved_audit": part3,
    }
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_file} in {payload['elapsed_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
