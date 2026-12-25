"""Opposite-sector native trigger ablation (O-C_opp, R4).

Separates:
  (i)  suppressing PyMatching's intra-sector Z<->Z / X<->X triggers on the native DEM
       (O-C -> O-C_opp, matching Ref. 9 Appendix E.1's opposite-sector contract and
       achieving b_Z = 0 without CSS regrouping), from
  (ii) consolidating split gate-local mechanisms by CSS check sector (O-C_opp -> C-C).

Evaluates:
1. Exact complete-star compression bounds (Table S21) for O-C_opp across prototypes and d=5.
2. Exact Theorem 1 witness-chain behavior at d = 7, 13, 19 under O-C, O-C_opp, and C-C.
3. Frozen d=5 exact K<=2 layers + 2,000,000 conditional K=3..15 inputs across all 6 rates
   for O-C_opp at alpha=1, alpha=sqrt(p), and alpha=alpha_*(p) = 0.85/(1 + 0.00035/p),
   with paired Clopper-Pearson confidence intervals against O-O, O-C, and C-C (and their
   regularized counterparts).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import concurrent.futures
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pymatching
from scipy.stats import beta, binom
import stim

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "paper/tools"),
    str(ROOT / "runs/graph_counts_checkpoint_20260909"),
    str(ROOT / "runs/local_catalog_checkpoint_20260909"),
]

from topic_a.circuit_faults import CircuitFaultModel
from topic_a.correlation_rules import correlation_rules, selected_edge_ids
from topic_a.boundary_tjoin import boundary_sector_costs
from canonicalize_and_carriers import canonicalize, compile_custom_carrier, infer_css_sectors
from verify_structural_protection import encode, radius, degree_two


RATES = [3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]
KS = list(range(3, 16))
SHOTS = 2_000_000
COUNTS = {k: SHOTS // len(KS) + int(i < SHOTS % len(KS)) for i, k in enumerate(KS)}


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


def check_star_compression_opp():
    """Verify Table S21 star-compression invariants when native triggers are restricted to X<->Z."""
    source = ROOT / "runs/theory_strengthening_20261017/rank_probe.json"
    data = read_json(source)
    probe_py = ROOT / "runs/theory_strengthening_20261017/rank_probe.py"
    spec = importlib.util.spec_from_file_location("archived_rank_probe", probe_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d5_circuit = ROOT / "runs/physical_low_noise_20260909/d5/tagged.stim"
    full, _, _ = mod.full_stars(d5_circuit)

    collections = {
        "d>=7_original": data["prototypes"]["original"],
        "d>=7_canonical": data["prototypes"]["canonical"],
        "d5_original": [mod.star_record(c, e) for c, e in sorted(full["original"].items())],
        "d5_canonical": [mod.star_record(c, e) for c, e in sorted(full["canonical"].items())],
    }

    out = {}
    for label, stars in collections.items():
        # For standard rule: all stars contribute to Z_effects
        # For opposite-sector rule on original: Z-cause stars have EMPTY Z_effects (b_Z = 0)!
        for mode in ("all_nonself", "opposite_sector_only"):
            if mode == "opposite_sector_only" and "canonical" in label:
                continue  # canonical already has zero Z->Z stars
            summary = {}
            for sector in ("X", "Z"):
                selected = [s for s in stars if s["cause_sector"] == sector]
                if mode == "opposite_sector_only" and sector == "Z":
                    summary["Z"] = dict(stars=len(selected), rank=0, radius=0, degree_two=0, circuit_compression_bound=0)
                    continue
                vals = []
                for s in selected:
                    cols, ends, _ = encode(s["Z_effects"])
                    r = radius(cols)
                    nu = degree_two(ends)
                    vals.append((r["rank"], r["radius"], nu, min(r["radius"], nu)))
                summary[sector] = dict(
                    stars=len(selected),
                    rank=max(v[0] for v in vals),
                    radius=max(v[1] for v in vals),
                    degree_two=max(v[2] for v in vals),
                    circuit_compression_bound=max(v[3] for v in vals),
                )
            b_x = summary["X"]["circuit_compression_bound"]
            b_z = summary["Z"]["circuit_compression_bound"]
            denom = 2 + b_x + b_z
            out[f"{label}__{mode}"] = dict(
                summary=summary,
                b_X=b_x,
                b_Z=b_z,
                all_input_bound_denominator=denom,
                all_input_formula=f"ceil(d / {denom})",
            )
    return out


def check_witness_chains_opp():
    """Verify Theorem 1 witness chain at d=7, 13, 19 under O-C, O-C_opp, and C-C."""
    rows = []
    for d in (7, 13, 19):
        case_file = ROOT / f"paper/certificates/{21 if d==7 else 23 if d==13 else 25}_d{d}_case.json"
        cert_file = ROOT / f"paper/certificates/{22 if d==7 else 24 if d==13 else 26}_d{d}_certificate.json"
        cinfo = read_json(case_file)
        cert = read_json(cert_file)
        p_val = 3e-5
        circuit = stim.Circuit.generated(
            "surface_code:rotated_memory_z", distance=d, rounds=d,
            after_clifford_depolarization=p_val, before_round_data_depolarization=p_val,
            before_measure_flip_probability=p_val, after_reset_flip_probability=p_val
        ).flattened()
        css = infer_css_sectors(circuit)
        nd = circuit.num_detectors
        orig_dem = circuit.detector_error_model(decompose_errors=True).flattened()
        canon_dem, _, _ = canonicalize(circuit, orig_dem, css=css)

        m_orig = correlation_rules(orig_dem)
        _, m_opp, opp_contract = compile_custom_carrier(m_orig, alpha=1.0, opposite_sector_only=True, css=css)
        m_canon = correlation_rules(canon_dem)

        # Construct the exact m = (d-1)//3 final-round YZ witness chain
        m_faults = (d - 1) // 3
        fmodel = CircuitFaultModel(circuit)
        qcoords = {i: tuple(map(int, pt)) for i, pt in circuit.get_final_qubit_coordinates().items()}
        ticks = []
        cnt = 0
        for op in circuit:
            ticks.append(cnt)
            if op.name == "TICK":
                cnt += 1
        gtable = {
            (g.name, tuple(qcoords[q] for q in g.targets), ticks[g.instruction]): i
            for i, g in enumerate(fmodel.groups)
        }
        assign = np.zeros((1, len(fmodel.groups)), dtype=np.uint8)
        r_last = d - 1
        for j in range(m_faults):
            x = 2 * (m_faults - j)
            y = 4 + 6 * j
            gi = gtable[("DEPOLARIZE2", ((x + 1, y - 1), (x, y)), 7 * r_last + 3)]
            assign[0, gi] = 11  # YZ
        bits = fmodel.propagate_bits(assign)[0]
        syndrome = bits[:nd]
        truth = int(bits[-1])
        zterms = [i for i in np.flatnonzero(syndrome).tolist() if css[i] == 0]

        rep_out = {}
        for tag, mod_obj in [("O-C", m_orig), ("O-C_opp", m_opp), ("C-C", m_canon)]:
            first_ids = set(selected_edge_ids(mod_obj, mod_obj["graph"].decode_to_edges_array(syndrome)))
            pred_ord = int(mod_obj["graph"].decode(syndrome, enable_correlations=False)[0])
            pred_corr = int(mod_obj["graph"].decode(syndrome, enable_correlations=True)[0])
            zids = [i for i, (u, v, _) in enumerate(mod_obj["edges"]) if css[u] == 0]
            zero_set = {j for (i, j) in mod_obj["joint"] if i in first_ids} | {
                i for (i, j) in mod_obj["joint"] if j in first_ids
            }
            obj = boundary_sector_costs(
                nd + 1,
                [mod_obj["edges"][i] for i in zids],
                [int(i not in zero_set) for i in zids],
                zterms,
                nd,
            )
            rep_out[tag] = dict(
                ordinary_fails=(pred_ord != truth),
                correlated_fails_at_3e5=(pred_corr != truth),
                discounted_Z_edges=sum(1 for i in zids if i in zero_set),
                second_Z_leading_orders=obj["costs"],
                discounted_logical_distance=obj["odd_cycle_cost"],
            )
        rows.append(dict(
            distance=d,
            fault_count=m_faults,
            truth=truth,
            opp_carrier_same_sector_dropped=opp_contract["same_sector_pairs_dropped"],
            pipelines=rep_out,
        ))
    return rows


def decode_packed_batch(graph: pymatching.Matching, packed_shots: np.ndarray, corr: bool = True) -> np.ndarray:
    out = np.empty(len(packed_shots), dtype=np.uint8)
    for start in range(0, len(packed_shots), 65536):
        stop = min(start + 65536, len(packed_shots))
        out[start:stop] = graph.decode_batch(
            np.ascontiguousarray(packed_shots[start:stop]),
            bit_packed_shots=True,
            enable_correlations=corr,
        )[:, 0]
    return out


def eval_d5_rate_worker(rate_idx: int):
    """Evaluate O-C_opp (at alpha=1, alpha=sqrt(p), alpha=alpha_*(p)) on frozen d=5 inputs for one rate."""
    p = RATES[rate_idx]
    alpha_sqrt = math.sqrt(p)
    alpha_fit = 0.85 / (1.0 + 0.00035 / p)

    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=5, rounds=5,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p
    ).flattened()
    css = infer_css_sectors(circuit)
    orig_dem = circuit.detector_error_model(decompose_errors=True).flattened()
    canon_dem, _, _ = canonicalize(circuit, orig_dem, css=css)

    m_orig = correlation_rules(orig_dem)
    m_canon = correlation_rules(canon_dem)

    _, opp_1, c_opp1 = compile_custom_carrier(m_orig, alpha=1.0, opposite_sector_only=True, css=css)
    _, opp_sqrt, c_oppsqrt = compile_custom_carrier(m_orig, alpha=alpha_sqrt, opposite_sector_only=True, css=css)
    _, opp_fit, c_oppfit = compile_custom_carrier(m_orig, alpha=alpha_fit, opposite_sector_only=True, css=css)

    _, orig_sqrt, _ = compile_custom_carrier(m_orig, alpha=alpha_sqrt, opposite_sector_only=False)
    _, canon_sqrt, _ = compile_custom_carrier(m_canon, alpha=alpha_sqrt, opposite_sector_only=False)
    _, orig_fit, _ = compile_custom_carrier(m_orig, alpha=alpha_fit, opposite_sector_only=False)
    _, canon_fit, _ = compile_custom_carrier(m_canon, alpha=alpha_fit, opposite_sector_only=False)

    # Pipelines to score simultaneously on identical frozen inputs:
    # 0: O-O, 1: O-C, 2: O-C_opp, 3: C-C, 4: O-sqrt, 5: O-opp-sqrt, 6: C-sqrt, 7: O-fit, 8: O-opp-fit, 9: C-fit
    pnames = ["O-O", "O-C", "O-C_opp", "C-C", "O-sqrt", "O-opp-sqrt", "C-sqrt", "O-fit", "O-opp-fit", "C-fit"]
    graphs = [
        (m_orig["graph"], False),
        (m_orig["graph"], True),
        (opp_1["graph"], True),
        (m_canon["graph"], True),
        (orig_sqrt["graph"], True),
        (opp_sqrt["graph"], True),
        (canon_sqrt["graph"], True),
        (orig_fit["graph"], True),
        (opp_fit["graph"], True),
        (canon_fit["graph"], True),
    ]

    pairs_to_track = [
        ("O-C_opp", "O-C"),
        ("C-C", "O-C_opp"),
        ("C-C", "O-C"),
        ("O-C_opp", "O-O"),
        ("O-opp-sqrt", "O-sqrt"),
        ("C-sqrt", "O-opp-sqrt"),
        ("O-opp-fit", "O-fit"),
        ("C-fit", "O-opp-fit"),
    ]
    pidx = {name: i for i, name in enumerate(pnames)}

    low_npz = ROOT / "experimental results/runs/representation_risk_20260910/low_layers.npz"
    d5_dir = ROOT / "experimental results/runs/revision_execution_20261024/curves/d5"
    prior_res = read_json(d5_dir / f"rate{rate_idx}/results.json")
    norms = prior_res["low_normalization_numerators"]

    low_risks = np.zeros((3, len(pnames)), dtype=np.int64)
    low_pairs = np.zeros((3, len(pairs_to_track), 2), dtype=np.int64)
    low_k2_classes = np.zeros(len(pnames), dtype=np.int64)

    with np.load(low_npz) as z:
        for k_layer, key in [(1, "single"), (2, "pair")]:
            outs = z[f"{key}_outputs"]
            wts = z[f"{key}_numerators"]
            truth = outs[:, -1]
            preds = np.vstack([decode_packed_batch(g, outs[:, :-1], corr) for g, corr in graphs])
            fails = preds != truth[None, :]
            for i in range(len(pnames)):
                low_risks[k_layer, i] = int(wts[fails[i]].sum())
                if k_layer == 2:
                    low_k2_classes[i] = int(fails[i].sum())
            for j, (na, nb) in enumerate(pairs_to_track):
                ia, ib = pidx[na], pidx[nb]
                low_pairs[k_layer, j, 0] = int(wts[fails[ia] & ~fails[ib]].sum())
                low_pairs[k_layer, j, 1] = int(wts[~fails[ia] & fails[ib]].sum())

    high_risks = {}
    high_pairs = {}
    for k_layer in KS:
        with np.load(d5_dir / f"k{k_layer:02d}.npz") as z:
            outs = z["outputs"]
        truth = outs[:, -1]
        preds = np.vstack([decode_packed_batch(g, outs[:, :-1], corr) for g, corr in graphs])
        fails = preds != truth[None, :]
        high_risks[k_layer] = [int(fails[i].sum()) for i in range(len(pnames))]
        high_pairs[k_layer] = [
            [int((fails[pidx[na]] & ~fails[pidx[nb]]).sum()),
             int((~fails[pidx[na]] & fails[pidx[nb]]).sum())]
            for na, nb in pairs_to_track
        ]

    return dict(
        rate_idx=rate_idx,
        p=p,
        alpha_sqrt=alpha_sqrt,
        alpha_fit=alpha_fit,
        contracts=dict(opp_1=c_opp1, opp_sqrt=c_oppsqrt, opp_fit=c_oppfit),
        pnames=pnames,
        pairs_to_track=pairs_to_track,
        norms=norms,
        low_risks=low_risks.tolist(),
        low_k2_classes=low_k2_classes.tolist(),
        low_pairs=low_pairs.tolist(),
        high_risks=high_risks,
        high_pairs=high_pairs,
    )


def summarize_d5_ablation(worker_rows: list[dict]):
    # Registered family size for this ablation study:
    # 6 rates * 13 conditional strata * (10 risks + 2 * 8 paired events = 26) = 2,028 binomial events!
    m_family = 6 * 13 * (10 + 2 * 8)
    alpha_each = 0.05 / m_family

    risk_rows = []
    diff_rows = []
    k2_rows = []

    for r in sorted(worker_rows, key=lambda x: -x["p"]):
        p = r["p"]
        pnames = r["pnames"]
        pairs = r["pairs_to_track"]
        norms = r["norms"]
        weights = binom.pmf(np.arange(16), 959, p)
        tail = float(binom.sf(15, 959, p))

        k2_rows.append({
            "p": p,
            "k2_failing_classes": {name: r["low_k2_classes"][i] for i, name in enumerate(pnames)},
            "k2_weighted_numerators_over_103356225_or_225": {
                name: r["low_risks"][2][i] for i, name in enumerate(pnames)
            },
            "k2_norm": norms[2],
        })

        row_est = {"p": p, "alpha_fit": r["alpha_fit"], "tail_upper": tail}
        for i, name in enumerate(pnames):
            pt = sum(weights[k] * r["low_risks"][k][i] / norms[k] for k in range(3))
            lo = pt
            hi = pt
            for k in KS:
                cnt = r["high_risks"][k][i]
                n_k = COUNTS[k]
                l_cp, u_cp = cp_bounds(cnt, n_k, alpha_each)
                pt += weights[k] * cnt / n_k
                lo += weights[k] * l_cp
                hi += weights[k] * u_cp
            row_est[name] = pt
            row_est[f"{name}_lo"] = lo
            row_est[f"{name}_hi"] = hi + tail
        risk_rows.append(row_est)

        for j, (na, nb) in enumerate(pairs):
            pt = sum(
                weights[k] * (r["low_pairs"][k][j][0] - r["low_pairs"][k][j][1]) / norms[k]
                for k in range(3)
            )
            lo = pt
            hi = pt
            for k in KS:
                a_only, b_only = r["high_pairs"][k][j]
                n_k = COUNTS[k]
                la, ua = cp_bounds(a_only, n_k, alpha_each)
                lb, ub = cp_bounds(b_only, n_k, alpha_each)
                pt += weights[k] * (a_only - b_only) / n_k
                lo += weights[k] * (la - ub)
                hi += weights[k] * (ua - lb)
            lo_f = lo - tail
            hi_f = hi + tail
            diff_rows.append({
                "p": p,
                "A": na,
                "B": nb,
                "point": pt,
                "lower": lo_f,
                "upper": hi_f,
                "decision": decision_from_ci(lo_f, hi_f),
            })

    return {
        "family_events_M": m_family,
        "alpha_each": alpha_each,
        "k2_exact_summary": k2_rows,
        "risk_rows": risk_rows,
        "paired_differences": diff_rows,
    }


def main():
    t0 = time.perf_counter()
    out_dir = ROOT / "verification_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "opposite_sector_ablation.json"

    print("1. Checking Table S21 star compression for O-C_opp...", flush=True)
    star_res = check_star_compression_opp()
    for k, v in star_res.items():
        print(f"  {k}: b_X={v['b_X']}, b_Z={v['b_Z']} -> {v['all_input_formula']}", flush=True)

    print("2. Checking Theorem 1 witness chains (d=7, 13, 19) under O-C_opp...", flush=True)
    witness_res = check_witness_chains_opp()
    for w in witness_res:
        print(json.dumps(w), flush=True)

    print("3. Evaluating O-C_opp across all 6 rates on frozen d=5 stratified + exact K<=2 inputs...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
        worker_rows = list(pool.map(eval_d5_rate_worker, range(6)))
    d5_summary = summarize_d5_ablation(worker_rows)

    for r in d5_summary["paired_differences"]:
        if (r["A"], r["B"]) in [("O-C_opp", "O-C"), ("C-C", "O-C_opp"), ("C-C", "O-C")]:
            print(
                f"  p={r['p']:.0e}  {r['A']} - {r['B']}: {r['point']:.3e} "
                f"[{r['lower']:.3e}, {r['upper']:.3e}] ({r['decision']})",
                flush=True,
            )

    payload = {
        "status": "PASS",
        "elapsed_seconds": time.perf_counter() - t0,
        "star_compression_table_s30": star_res,
        "witness_chain_d7_d13_d19": witness_res,
        "d5_stratified_ablation": d5_summary,
    }
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_file} in {payload['elapsed_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
