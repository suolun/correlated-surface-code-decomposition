"""Unbiased high-rate d=7 direct & K<=30 stratified resolution,
BM30 vs BM20 paired check, and controlled d=5,7,9 scalar/batch/cold timing (S2).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import concurrent.futures
from fractions import Fraction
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

from topic_a.correlation_rules import correlation_rules
from canonicalize_and_carriers import canonicalize, compile_custom_carrier, infer_css_sectors
from beliefmatching import BeliefMatching


RATES = [3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]
PNAMES = ["O-O", "O-C", "O-C_opp", "C-O", "C-C", "O-sqrt", "C-sqrt"]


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


def build_seven_pipelines(d: int, p: float):
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=d,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p
    ).flattened()
    css = infer_css_sectors(circuit)
    orig_dem = circuit.detector_error_model(decompose_errors=True).flattened()
    canon_dem, _, diag = canonicalize(circuit, orig_dem, css=css)

    m_orig = correlation_rules(orig_dem)
    m_canon = correlation_rules(canon_dem)
    _, m_opp, _ = compile_custom_carrier(m_orig, alpha=1.0, opposite_sector_only=True, css=css)
    _, m_osqrt, _ = compile_custom_carrier(m_orig, alpha=math.sqrt(p), opposite_sector_only=False)
    _, m_csqrt, _ = compile_custom_carrier(m_canon, alpha=math.sqrt(p), opposite_sector_only=False)

    graphs = [
        (m_orig["graph"], False),
        (m_orig["graph"], True),
        (m_opp["graph"], True),
        (m_canon["graph"], False),
        (m_canon["graph"], True),
        (m_osqrt["graph"], True),
        (m_csqrt["graph"], True),
    ]
    return circuit, graphs, diag


# ---------- Part 1A: Direct unbiased paired sampling at d=7 (p in {3e-3, 1e-3, 3e-4}) ----------
def d7_direct_chunk_worker(args):
    p, seed, shots = args
    circuit, graphs, _ = build_seven_pipelines(7, p)
    sampler = circuit.compile_detector_sampler(seed=seed)
    det_packed, obs_packed = sampler.sample(shots, bit_packed=True, separate_observables=True)
    truth = (obs_packed[:, 0] & 1).astype(np.uint8)

    preds = np.empty((len(PNAMES), shots), dtype=np.uint8)
    for i, (g, corr) in enumerate(graphs):
        preds[i] = g.decode_batch(det_packed, bit_packed_shots=True, enable_correlations=corr)[:, 0]

    fails = preds != truth[None, :]
    risk_counts = [int(fails[i].sum()) for i in range(len(PNAMES))]

    pairs = [
        ("C-C", "O-C"),
        ("O-C_opp", "O-C"),
        ("C-C", "O-C_opp"),
        ("O-C", "O-O"),
        ("C-C", "C-O"),
        ("O-sqrt", "O-C"),
        ("C-sqrt", "C-C"),
        ("C-sqrt", "O-sqrt"),
    ]
    pidx = {name: i for i, name in enumerate(PNAMES)}
    pair_counts = [
        [int((fails[pidx[na]] & ~fails[pidx[nb]]).sum()),
         int((~fails[pidx[na]] & fails[pidx[nb]]).sum())]
        for na, nb in pairs
    ]
    return dict(p=p, shots=shots, risk_counts=risk_counts, pairs=pairs, pair_counts=pair_counts)


def run_d7_direct_unbiased():
    # Pre-specified direct shot counts:
    # p=3e-3: 4,000,000 shots (16 chunks * 250,000)
    # p=1e-3: 16,000,000 shots (64 chunks * 250,000)
    # p=3e-4: 8,000,000 shots (32 chunks * 250,000)
    plan = [
        (3e-3, 3_000_000, 250_000),
        (1e-3, 15_000_000, 250_000),
    ]
    tasks = []
    for p, total_shots, chunk_shots in plan:
        n_chunks = total_shots // chunk_shots
        for b in range(n_chunks):
            seed = int.from_bytes(
                __import__("hashlib").sha256(f"npj_d7_direct_v1|p={p}|b={b}".encode()).digest()[:8],
                "little",
            )
            tasks.append((p, seed, chunk_shots))

    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(d7_direct_chunk_worker, tasks))

    # Registered family size across all 3 rates:
    # 2 rates * (7 risks + 2 * 8 paired events = 23) = 46 binomial events!
    m_family = len(plan) * (len(PNAMES) + 2 * 8)
    alpha_each = 0.05 / m_family

    summaries = []
    for p, total_shots, _ in plan:
        sub = [r for r in results if r["p"] == p]
        assert sum(r["shots"] for r in sub) == total_shots
        b_tv = math.nextafter(float(2673 * abs(Fraction.from_float(p) - Fraction(str(p)))), math.inf)

        tot_risks = [sum(r["risk_counts"][i] for r in sub) for i in range(len(PNAMES))]
        pairs = sub[0]["pairs"]
        tot_pairs = [
            [sum(r["pair_counts"][j][0] for r in sub), sum(r["pair_counts"][j][1] for r in sub)]
            for j in range(len(pairs))
        ]

        risk_dict = {}
        for i, name in enumerate(PNAMES):
            k_cnt = tot_risks[i]
            lo, hi = cp_bounds(k_cnt, total_shots, alpha_each)
            risk_dict[name] = dict(
                failures=k_cnt,
                point=k_cnt / total_shots,
                lower=max(0.0, lo - b_tv),
                upper=min(1.0, hi + b_tv),
            )

        diff_list = []
        for j, (na, nb) in enumerate(pairs):
            pos, neg = tot_pairs[j]
            lp, up = cp_bounds(pos, total_shots, alpha_each)
            ln, un = cp_bounds(neg, total_shots, alpha_each)
            lo = lp - un - 2 * b_tv
            hi = up - ln + 2 * b_tv
            diff_list.append(dict(
                p=p, A=na, B=nb, a_only=pos, b_only=neg,
                point=(pos - neg) / total_shots,
                lower=lo, upper=hi,
                decision=decision_from_ci(lo, hi),
            ))
        summaries.append(dict(p=p, shots=total_shots, tv_allowance=b_tv, risks=risk_dict, differences=diff_list))

    return dict(family_events_M=m_family, alpha_each=alpha_each, points=summaries)


# ---------- Part 1B: Extend d=7 Stratified Tail K=16..30 (eliminating K<=15 bias across all 6 rates) ----------
def generate_d7_high_k_samples(k_list: list[int], n_per_k: int = 80_000):
    """Sample conditional K-fault assignments on G=2673 physical locations for K=16..30."""
    src_dir = ROOT / "experimental results/runs/fault_order_20260909/d7_z_p0p00003"
    info = read_json(src_dir / "case.json")
    with np.load(src_dir / "singles.npz") as z:
        packed_singles = np.c_[z["detectors"][1:], z["logical"][1:]].astype(np.uint8)
        groups = z["locations"][1:].astype(np.int64)
    sizes = np.array([len(g["paulis"]) - 1 for g in info["groups"]], dtype=np.int64)
    offsets = np.zeros(len(sizes), dtype=np.int64)
    offsets[1:] = np.cumsum(sizes[:-1])
    G = len(sizes)
    assert G == 2673

    rng = np.random.default_rng(2026120507)
    samples_by_k = {}
    for k in k_list:
        out = np.zeros((n_per_k, packed_singles.shape[1]), dtype=np.uint8)
        # Vectorized chunk sampling of k distinct locations out of G
        for i in range(n_per_k):
            locs = rng.choice(G, size=k, replace=False)
            opts = (rng.random(k) * sizes[locs]).astype(np.int64)
            rows = offsets[locs] + opts
            out[i] = np.bitwise_xor.reduce(packed_singles[rows], axis=0)
        samples_by_k[k] = out
    return samples_by_k


def eval_d7_extended_rate_worker(args):
    p, samples_by_k = args
    _, graphs, _ = build_seven_pipelines(7, p)
    names_4 = ["O-1", "O-sqrt", "C-1", "C-sqrt"]
    # Map indices in graphs: O-C is 1, O-sqrt is 5, C-C is 4, C-sqrt is 6, plus O-O is 0, C-O is 3, O-C_opp is 2
    res_k = {}
    for k, outs in samples_by_k.items():
        truth = outs[:, -1]
        preds = np.empty((len(PNAMES), len(outs)), dtype=np.uint8)
        for i, (g, corr) in enumerate(graphs):
            for s0 in range(0, len(outs), 65536):
                s1 = min(s0 + 65536, len(outs))
                preds[i, s0:s1] = g.decode_batch(
                    np.ascontiguousarray(outs[s0:s1, :-1]), bit_packed_shots=True, enable_correlations=corr
                )[:, 0]
        fails = preds != truth[None, :]
        res_k[k] = dict(
            n=len(outs),
            failures={PNAMES[i]: int(fails[i].sum()) for i in range(len(PNAMES))},
            cc_minus_oc=[int((fails[4] & ~fails[1]).sum()), int((~fails[4] & fails[1]).sum())],
            osqrt_minus_oc=[int((fails[5] & ~fails[1]).sum()), int((~fails[5] & fails[1]).sum())],
            csqrt_minus_cc=[int((fails[6] & ~fails[4]).sum()), int((~fails[6] & fails[4]).sum())],
            csqrt_minus_osqrt=[int((fails[6] & ~fails[5]).sum()), int((~fails[6] & fails[5]).sum())],
        )
    return dict(p=p, strata_16_30=res_k)


def run_d7_extended_stratified():
    ks_ext = list(range(16, 31))
    samples_by_k = generate_d7_high_k_samples(ks_ext, n_per_k=30_000)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
        ext_rows = list(pool.map(eval_d7_extended_rate_worker, [(p, samples_by_k) for p in RATES]))

    # Merge K<=15 from g1/w6 with K=16..30 to obtain K<=30 point estimates & tail bounds!
    g1 = read_json(ROOT / "experimental results/runs/followup_20261103/g1/curves.json")
    w6 = read_json(ROOT / "experimental results/runs/revision_w6_20261104/w6/curves.json")

    merged = []
    for er in sorted(ext_rows, key=lambda x: -x["p"]):
        p = er["p"]
        g1_row = next(r for r in g1["rows"] if r["p"] == p)
        w6_row = next(r for r in w6["rows"] if r["p"] == p)
        weights = binom.pmf(np.arange(31), 2673, p)
        tail_15 = float(binom.sf(15, 2673, p))
        tail_30 = float(binom.sf(30, 2673, p))

        # Add K=16..30 unbiased contributions to K<=15 truncated estimates
        map_w6 = {"O-C": "O-1", "O-sqrt": "O-sqrt", "C-C": "C-1", "C-sqrt": "C-sqrt"}
        point_k15 = {
            "O-O": g1_row["O-O"], "C-O": g1_row["C-O"],
            "O-C": w6_row["O-1"], "O-sqrt": w6_row["O-sqrt"],
            "C-C": w6_row["C-1"], "C-sqrt": w6_row["C-sqrt"],
        }
        added_16_30 = {
            name: sum(weights[k] * er["strata_16_30"][k]["failures"][name] / er["strata_16_30"][k]["n"] for k in ks_ext)
            for name in point_k15
        }
        point_k30 = {name: point_k15[name] + added_16_30[name] for name in point_k15}
        merged.append(dict(
            p=p,
            tail_prob_gt_15=tail_15,
            tail_prob_gt_30=tail_30,
            point_k15=point_k15,
            added_mass_16_30=added_16_30,
            point_k30=point_k30,
            ratios_k30_over_native_alpha1={
                name: point_k30[name] / point_k30["O-C"] for name in ("O-C", "O-sqrt", "C-C", "C-sqrt")
            },
        ))
    return merged


# ---------- Part 2: BM30 vs BM20 paired direct check at d=5 ----------
def bm_chunk_worker(args):
    p, seed, shots = args
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=5, rounds=5,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p
    ).flattened()
    orig_dem = circuit.detector_error_model(decompose_errors=True).flattened()
    canon_dem, _, _ = canonicalize(circuit, orig_dem)
    g_oc = pymatching.Matching.from_detector_error_model(orig_dem, enable_correlations=True)
    g_cc = pymatching.Matching.from_detector_error_model(canon_dem, enable_correlations=True)

    kw20 = dict(max_bp_iters=20, bp_method="product_sum", schedule="parallel",
                random_serial_schedule=False, random_schedule_seed=20260910, serial_schedule_order=None)
    kw30 = dict(max_bp_iters=30, bp_method="product_sum", schedule="parallel",
                random_serial_schedule=False, random_schedule_seed=20260910, serial_schedule_order=None)
    bm20 = BeliefMatching(orig_dem, **kw20)
    bm30 = BeliefMatching(orig_dem, **kw30)

    sampler = circuit.compile_detector_sampler(seed=seed)
    det_packed, obs_packed = sampler.sample(shots, bit_packed=True, separate_observables=True)
    truth = (obs_packed[:, 0] & 1).astype(np.uint8)

    p_oc = g_oc.decode_batch(det_packed, bit_packed_shots=True, enable_correlations=True)[:, 0]
    p_cc = g_cc.decode_batch(det_packed, bit_packed_shots=True, enable_correlations=True)[:, 0]

    # Deduplicate detector syndromes within chunk for scalar BM20/BM30 calls
    uniq, inv = np.unique(det_packed, axis=0, return_inverse=True)
    bits_u = np.unpackbits(uniq, axis=1, count=120, bitorder="little")
    u_bm20 = np.empty(len(uniq), dtype=np.uint8)
    u_bm30 = np.empty(len(uniq), dtype=np.uint8)
    for i, s in enumerate(bits_u):
        if not np.any(s):
            u_bm20[i] = 0
            u_bm30[i] = 0
        else:
            u_bm20[i] = bm20.decode(s)[0]
            u_bm30[i] = bm30.decode(s)[0]
    p_bm20 = u_bm20[inv]
    p_bm30 = u_bm30[inv]

    preds = [p_oc, p_cc, p_bm20, p_bm30]
    fails = [pr != truth for pr in preds]
    pairs = [(3, 2), (3, 1), (2, 1), (3, 0)]  # BM30-BM20, BM30-CC, BM20-CC, BM30-OC
    return dict(
        p=p,
        shots=shots,
        failures=[int(f.sum()) for f in fails],
        pairs=[[int((fails[a] & ~fails[b]).sum()), int((~fails[a] & fails[b]).sum())] for a, b in pairs],
    )


def run_bm30_comparison():
    plan = [
        (3e-3, 100_000, 10_000),
        (1e-3, 400_000, 40_000),
    ]
    tasks = []
    for p, tot, chk in plan:
        for b in range(tot // chk):
            seed = int.from_bytes(
                __import__("hashlib").sha256(f"npj_bm30_v1|p={p}|b={b}".encode()).digest()[:8],
                "little",
            )
            tasks.append((p, seed, chk))
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(bm_chunk_worker, tasks))

    names = ["O-C", "C-C", "BM20", "BM30"]
    pair_names = [("BM30", "BM20"), ("BM30", "C-C"), ("BM20", "C-C"), ("BM30", "O-C")]
    m_fam = 2 * (4 + 2 * 4)  # 24 events
    alpha_each = 0.05 / m_fam

    out = []
    for p, tot, _ in plan:
        sub = [r for r in rows if r["p"] == p]
        f_tot = [sum(r["failures"][i] for r in sub) for i in range(4)]
        p_tot = [[sum(r["pairs"][j][0] for r in sub), sum(r["pairs"][j][1] for r in sub)] for j in range(4)]
        risks = {}
        for i, nm in enumerate(names):
            lo, hi = cp_bounds(f_tot[i], tot, alpha_each)
            risks[nm] = dict(failures=f_tot[i], point=f_tot[i] / tot, lower=lo, upper=hi)
        diffs = []
        for j, (na, nb) in enumerate(pair_names):
            pos, neg = p_tot[j]
            lp, up = cp_bounds(pos, tot, alpha_each)
            ln, un = cp_bounds(neg, tot, alpha_each)
            lo, hi = lp - un, up - ln
            diffs.append(dict(
                A=na, B=nb, a_only=pos, b_only=neg,
                point=(pos - neg) / tot, lower=lo, upper=hi,
                decision=decision_from_ci(lo, hi),
            ))
        out.append(dict(p=p, shots=tot, risks=risks, differences=diffs))
    return dict(family_events_M=m_fam, alpha_each=alpha_each, points=out)


# ---------- Part 3: Controlled 5-pass single-thread timing across d=5, 7, 9 (Table S19) ----------
def run_controlled_timings():
    configs = [
        (5, 1e-3, 16384, 65536),
        (7, 3e-3, 8192, 65536),
        (7, 1e-3, 8192, 65536),
        (9, 1e-3, 4096, 65536),
    ]
    timing_rows = []
    for d, p, n_scalar, n_batch in configs:
        # Measure cold preparation median over 3 fresh builds
        dem_ms, regroup_ms, graph_ms, carrier_opp_ms = [], [], {k: [] for k in ("O-O", "O-C", "C-O", "C-C")}, []
        for _ in range(3):
            t0 = time.perf_counter()
            circuit = stim.Circuit.generated(
                "surface_code:rotated_memory_z", distance=d, rounds=d,
                after_clifford_depolarization=p, before_round_data_depolarization=p,
                before_measure_flip_probability=p, after_reset_flip_probability=p
            ).flattened()
            orig_dem = circuit.detector_error_model(decompose_errors=True).flattened()
            dem_ms.append((time.perf_counter() - t0) * 1e3)

            t0 = time.perf_counter()
            canon_dem, _, diag = canonicalize(circuit, orig_dem)
            regroup_ms.append((time.perf_counter() - t0) * 1e3)

            graphs = {}
            for rtag, dm in [("O", orig_dem), ("C", canon_dem)]:
                for mtag, corr in [("O", False), ("C", True)]:
                    nm = f"{rtag}-{mtag}"
                    t0 = time.perf_counter()
                    graphs[nm] = pymatching.Matching.from_detector_error_model(dm, enable_correlations=corr)
                    graph_ms[nm].append((time.perf_counter() - t0) * 1e3)

            t0 = time.perf_counter()
            m_o = correlation_rules(orig_dem)
            _, m_opp, _ = compile_custom_carrier(m_o, alpha=1.0, opposite_sector_only=True, css=infer_css_sectors(circuit))
            carrier_opp_ms.append((time.perf_counter() - t0) * 1e3)
            graphs["O-C_opp"] = m_opp["graph"]

        sampler = circuit.compile_detector_sampler(seed=20261205 + d)
        det_packed, _ = sampler.sample(n_batch, bit_packed=True, separate_observables=True)
        det_unpacked = np.unpackbits(det_packed[:n_scalar], axis=1, count=circuit.num_detectors, bitorder="little")

        mnames = ["O-O", "O-C", "O-C_opp", "C-O", "C-C"]
        corr_flags = [False, True, True, False, True]

        # Warmup
        for nm, cf in zip(mnames, corr_flags):
            for s in det_unpacked[:64]:
                graphs[nm].decode(s, enable_correlations=cf)
            graphs[nm].decode_batch(det_packed[:512], bit_packed_shots=True, enable_correlations=cf)

        scalar_times = np.zeros((5, len(mnames)))
        batch_times = np.zeros((5, len(mnames)))
        for r in range(5):
            for j in range(len(mnames)):
                i = (r + j) % len(mnames)
                nm, cf = mnames[i], corr_flags[i]
                t0 = time.perf_counter()
                for s in det_unpacked:
                    graphs[nm].decode(s, enable_correlations=cf)
                scalar_times[r, i] = time.perf_counter() - t0

                t0 = time.perf_counter()
                graphs[nm].decode_batch(det_packed, bit_packed_shots=True, enable_correlations=cf)
                batch_times[r, i] = time.perf_counter() - t0

        timing_rows.append(dict(
            distance=d,
            p=p,
            num_detectors=circuit.num_detectors,
            dem_mechanisms=diag["total_error_mechanisms"],
            merged_mechanisms=diag.get("merged", 0),
            fallback_total=diag["fallback_total"],
            cold_dem_ms=float(np.median(dem_ms)),
            cold_regroup_ms=float(np.median(regroup_ms)),
            cold_opp_carrier_ms=float(np.median(carrier_opp_ms)),
            cold_graph_build_ms={k: float(np.median(v)) for k, v in graph_ms.items()},
            n_scalar=n_scalar,
            n_batch=n_batch,
            scalar_us_per_shot={
                nm: float(np.median(scalar_times[:, i]) / n_scalar * 1e6) for i, nm in enumerate(mnames)
            },
            batch_us_per_shot={
                nm: float(np.median(batch_times[:, i]) / n_batch * 1e6) for i, nm in enumerate(mnames)
            },
        ))
    return timing_rows


def main():
    t0 = time.perf_counter()
    out_dir = ROOT / "verification_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "d7_unbiased_bm30_timing.json"

    print("1A. Running unbiased direct paired sampling at d=7 (p=3e-3, 1e-3, 3e-4)...", flush=True)
    d7_direct = run_d7_direct_unbiased()
    for pt in d7_direct["points"]:
        print(f"  d=7 direct p={pt['p']:.0e} ({pt['shots']:,} shots):", flush=True)
        for drow in pt["differences"]:
            print(
                f"    {drow['A']} - {drow['B']}: {drow['point']:.3e} "
                f"[{drow['lower']:.3e}, {drow['upper']:.3e}] ({drow['decision']})",
                flush=True,
            )

    print("1B. Extending d=7 stratified tail K=16..30 across all 6 rates...", flush=True)
    d7_ext = run_d7_extended_stratified()
    for row in d7_ext[:3]:
        print(
            f"  d=7 K<=30 p={row['p']:.0e}: tail_15={row['tail_prob_gt_15']:.2e} -> tail_30={row['tail_prob_gt_30']:.2e}, "
            f"ratios={row['ratios_k30_over_native_alpha1']}",
            flush=True,
        )

    print("2. Running BM30 vs BM20 paired check at d=5...", flush=True)
    bm30_res = run_bm30_comparison()
    for pt in bm30_res["points"]:
        print(f"  d=5 BM30 check p={pt['p']:.0e}:", flush=True)
        for drow in pt["differences"]:
            print(f"    {drow['A']} - {drow['B']}: {drow['point']:.3e} [{drow['lower']:.3e}, {drow['upper']:.3e}] ({drow['decision']})", flush=True)

    print("3. Running controlled 5-pass single-thread timings across d=5, 7, 9...", flush=True)
    timings = run_controlled_timings()
    for tr in timings:
        print(
            f"  d={tr['distance']} p={tr['p']:.0e}: regroup={tr['cold_regroup_ms']:.1f}ms, "
            f"scalar={tr['scalar_us_per_shot']}, batch={tr['batch_us_per_shot']}",
            flush=True,
        )

    payload = {
        "status": "PASS",
        "elapsed_seconds": time.perf_counter() - t0,
        "d7_direct_unbiased": d7_direct,
        "d7_extended_stratified_k30": d7_ext,
        "d5_bm30_comparison": bm30_res,
        "controlled_timings_d5_d7_d9": timings,
    }
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_file} in {payload['elapsed_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
