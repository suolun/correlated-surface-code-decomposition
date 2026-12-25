"""Multi-rate & d=7 SI1000 scaling, channel-weight dilution attribution,
spatial gate-rate inhomogeneity, and Pauli-Z-biased circuit controls.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import concurrent.futures
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pymatching
from scipy.stats import beta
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


PNAMES = ["O-O", "O-C", "O-C_opp", "C-O", "C-C", "O-sqrt", "C-sqrt"]
TRACKED_PAIRS = [
    ("C-C", "O-C"),
    ("O-C_opp", "O-C"),
    ("C-C", "O-C_opp"),
    ("O-C", "O-O"),
    ("C-C", "C-O"),
    ("O-sqrt", "O-C"),
    ("C-sqrt", "C-C"),
    ("C-sqrt", "O-sqrt"),
]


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


def rescale_pinned_d5_si1000(p: float) -> stim.Circuit:
    """Rescale the pinned upstream d=5, R=5 SI1000 circuit (base p0=0.001) to rate p."""
    src = ROOT / "circuits/si1000_d5_p0.001_pinned.stim"
    base = stim.Circuit.from_file(str(src)).flattened()
    ratio = p / 0.001
    out = stim.Circuit()
    for op in base:
        args = op.gate_args_copy()
        if op.name in {"DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "M"} and args:
            new_args = [a * ratio for a in args]
            out.append(op.name, op.targets_copy(), new_args)
        else:
            out.append(op)
    return out


def make_css_si1000_circuit(
    d: int,
    rounds: int,
    p_2q: float,
    p_1q: float,
    p_res_idle: float,
    p_reset: float,
    p_meas: float,
) -> stim.Circuit:
    """Apply SI1000 superconducting channel weights to Stim's rotated_memory_z schedule."""
    clean = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=0.0,
        before_round_data_depolarization=0.0,
        before_measure_flip_probability=0.0,
        after_reset_flip_probability=0.0,
    ).flattened()
    all_qubits = sorted({
        t.value for op in clean for t in op.targets_copy() if t.is_qubit_target
    })

    # Parse clean circuit into tick-delimited slices so we can inject exact SI1000 idle/gate/RO noise
    slices = [[]]
    for op in clean:
        if op.name == "TICK":
            slices.append([])
        else:
            slices[-1].append(op)

    noisy = stim.Circuit()
    for s_idx, ops in enumerate(slices):
        active_1q = []
        active_2q = []
        meas_targets = []
        reset_targets = []
        has_mr = False
        has_r_only = False

        for op in ops:
            if op.name in ("QUBIT_COORDS", "DETECTOR", "SHIFT_COORDS", "OBSERVABLE_INCLUDE"):
                noisy.append(op)
            elif op.name == "R":
                noisy.append(op)
                qs = [t.value for t in op.targets_copy()]
                reset_targets.extend(qs)
                has_r_only = True
            elif op.name == "RX":
                noisy.append(op)
            elif op.name == "H":
                noisy.append(op)
                active_1q.extend(t.value for t in op.targets_copy())
            elif op.name == "CX":
                noisy.append(op)
                active_2q.extend(t.value for t in op.targets_copy())
            elif op.name == "MR":
                qs = [t.value for t in op.targets_copy()]
                if p_meas > 0:
                    noisy.append("X_ERROR", qs, p_meas)
                noisy.append(op)
                if p_reset > 0:
                    noisy.append("X_ERROR", qs, p_reset)
                meas_targets.extend(qs)
                reset_targets.extend(qs)
                has_mr = True
            elif op.name == "M":
                qs = [t.value for t in op.targets_copy()]
                if p_meas > 0:
                    noisy.append("X_ERROR", qs, p_meas)
                noisy.append(op)
                meas_targets.extend(qs)
            else:
                noisy.append(op)

        # Post-gate / idle depolarization for this tick slice
        touched = set(active_1q) | set(active_2q) | set(meas_targets) | set(reset_targets)
        idle_qs = [q for q in all_qubits if q not in touched]

        if has_r_only and s_idx == 0:
            if p_reset > 0 and reset_targets:
                noisy.append("X_ERROR", reset_targets, p_reset)
        if active_2q and p_2q > 0:
            noisy.append("DEPOLARIZE2", active_2q, p_2q)
        if active_1q and p_1q > 0:
            noisy.append("DEPOLARIZE1", active_1q, p_1q)
        if idle_qs:
            if has_mr:
                # Resonator + 1Q idle on data qubits during ancilla measurement & reset
                if p_res_idle > 0:
                    noisy.append("DEPOLARIZE1", idle_qs, p_res_idle)
                if p_1q > 0:
                    noisy.append("DEPOLARIZE1", idle_qs, p_1q)
            elif active_1q or active_2q:
                if p_1q > 0:
                    noisy.append("DEPOLARIZE1", idle_qs, p_1q)

        if s_idx + 1 < len(slices):
            noisy.append("TICK")
    return noisy


def make_inhomogeneous_circuit(d: int, rounds: int, p_mean: float, sigma_ln: float, dev_seed: int) -> stim.Circuit:
    """Static device-calibrated spatial gate/readout inhomogeneity (log-normal multipliers)."""
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=rounds,
        after_clifford_depolarization=p_mean, before_round_data_depolarization=p_mean,
        before_measure_flip_probability=p_mean, after_reset_flip_probability=p_mean
    ).flattened()
    all_q = sorted({t.value for op in base for t in op.targets_copy() if t.is_qubit_target})
    rng = np.random.default_rng(dev_seed)

    # Static per-qubit and per-coupler multipliers normalized to mean 1.0
    raw_1q = np.clip(np.exp(rng.normal(-0.5 * sigma_ln**2, sigma_ln, size=max(all_q) + 1)), 0.25, 4.0)
    raw_1q /= raw_1q[all_q].mean()

    coupler_keys = set()
    for op in base:
        if op.name == "DEPOLARIZE2":
            ts = [t.value for t in op.targets_copy()]
            for i in range(0, len(ts), 2):
                coupler_keys.add((min(ts[i], ts[i + 1]), max(ts[i], ts[i + 1])))
    coupler_list = sorted(coupler_keys)
    raw_2q_vals = np.clip(np.exp(rng.normal(-0.5 * sigma_ln**2, sigma_ln, size=len(coupler_list))), 0.25, 4.0)
    raw_2q_vals /= raw_2q_vals.mean()
    coupler_mult = dict(zip(coupler_list, raw_2q_vals))

    out = stim.Circuit()
    for op in base:
        if op.name in ("DEPOLARIZE1", "X_ERROR"):
            for t in op.targets_copy():
                q = t.value
                out.append(op.name, [q], min(0.25, p_mean * float(raw_1q[q])))
        elif op.name == "DEPOLARIZE2":
            ts = [t.value for t in op.targets_copy()]
            for i in range(0, len(ts), 2):
                a, b = ts[i], ts[i + 1]
                m_ab = coupler_mult[(min(a, b), max(a, b))]
                out.append("DEPOLARIZE2", [a, b], min(0.25, p_mean * float(m_ab)))
        else:
            out.append(op)
    return out


def make_z_biased_circuit(d: int, rounds: int, p: float, eta_z: float = 10.0) -> stim.Circuit:
    """Pauli-Z-biased circuit noise on rotated_memory_z with bias ratio eta_Z."""
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=rounds,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p
    ).flattened()
    # 1Q channel: total error p, with P(Z) = eta/(eta+2)*p, P(X)=P(Y)=1/(eta+2)*p
    pz1 = p * eta_z / (eta_z + 2.0)
    px1 = p / (eta_z + 2.0)
    py1 = px1

    # 2Q channel (15 non-identity Paulis in Stim order: IX, IY, IZ, XI, XX, XY, XZ, YI, YX, YY, YZ, ZI, ZX, ZY, ZZ):
    # Pure-Z 2Q errors are IZ (idx 2), ZI (idx 11), ZZ (idx 14): 3 terms sharing eta/(eta+4)*p;
    # remaining 12 non-pure-Z terms share 4/(eta+4)*p equally.
    p_z_each = (p * eta_z / (eta_z + 4.0)) / 3.0
    p_other_each = (p * 4.0 / (eta_z + 4.0)) / 12.0
    probs_2q = [p_other_each] * 15
    for idx in (2, 11, 14):
        probs_2q[idx] = p_z_each

    out = stim.Circuit()
    for op in base:
        if op.name == "DEPOLARIZE1":
            out.append("PAULI_CHANNEL_1", op.targets_copy(), [px1, py1, pz1])
        elif op.name == "DEPOLARIZE2":
            out.append("PAULI_CHANNEL_2", op.targets_copy(), probs_2q)
        else:
            out.append(op)
    return out


def build_graphs_from_circuit(circuit: stim.Circuit, p_ref: float, use_pinned_decomp: bool = False):
    css = infer_css_sectors(circuit)
    needs_approx = any(op.name in ("PAULI_CHANNEL_1", "PAULI_CHANNEL_2") for op in circuit)
    orig_dem = circuit.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=needs_approx
    ).flattened()
    if use_pinned_decomp:
        decomp_path = ROOT / "circuits/decompose_errors.py"
        spec = importlib.util.spec_from_file_location("pinned_decomp", decomp_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        canon_dem = mod.decompose_errors_using_detector_assignment(
            orig_dem, lambda k: 0 if css[k] == 1 else 1, strip_undecomposable_errors=False
        ).flattened()
        diag = {"fallback_total": 0, "total_error_mechanisms": sum(1 for op in orig_dem if op.type == "error")}
    else:
        canon_dem, _, diag = canonicalize(circuit, orig_dem, css=css)

    m_orig = correlation_rules(orig_dem)
    m_canon = correlation_rules(canon_dem)
    _, m_opp, opp_c = compile_custom_carrier(m_orig, alpha=1.0, opposite_sector_only=True, css=css)
    _, m_osqrt, _ = compile_custom_carrier(m_orig, alpha=math.sqrt(p_ref), opposite_sector_only=False)
    _, m_csqrt, _ = compile_custom_carrier(m_canon, alpha=math.sqrt(p_ref), opposite_sector_only=False)

    graphs = [
        (m_orig["graph"], False),
        (m_orig["graph"], True),
        (m_opp["graph"], True),
        (m_canon["graph"], False),
        (m_canon["graph"], True),
        (m_osqrt["graph"], True),
        (m_csqrt["graph"], True),
    ]
    return graphs, css, diag, opp_c


def multi_chunk_eval_worker(args):
    tag, circuit_str, p_ref, use_pinned, seeds, chunk_shots, record_round_share = args
    circuit = stim.Circuit(circuit_str)
    graphs, css, _, _ = build_graphs_from_circuit(circuit, p_ref, use_pinned_decomp=use_pinned)
    pidx = {nm: i for i, nm in enumerate(PNAMES)}

    tot_shots = 0
    risk_counts = [0] * len(PNAMES)
    pair_counts = [[0, 0] for _ in TRACKED_PAIRS]

    if record_round_share:
        coords = circuit.get_detector_coordinates()
        nd = circuit.num_detectors
        max_t = max(c[2] for c in coords.values())
        final_mask_bool = np.array([coords[d][2] >= max_t - 1.0 for d in range(nd)], dtype=bool)
        x_mask_bool = np.array([css[d] == 1 for d in range(nd)], dtype=bool)
        round_attr = {
            "repairs": dict(shots=0, with_final_X_det=0, total_dets=0, final_dets=0, x_dets=0),
            "shared_failures": dict(shots=0, with_final_X_det=0, total_dets=0, final_dets=0, x_dets=0),
        }
    else:
        round_attr = None

    for seed in seeds:
        sampler = circuit.compile_detector_sampler(seed=seed)
        det_packed, obs_packed = sampler.sample(chunk_shots, bit_packed=True, separate_observables=True)
        truth = (obs_packed[:, 0] & 1).astype(np.uint8)

        preds = np.empty((len(PNAMES), chunk_shots), dtype=np.uint8)
        for i, (g, corr) in enumerate(graphs):
            preds[i] = g.decode_batch(det_packed, bit_packed_shots=True, enable_correlations=corr)[:, 0]

        fails = preds != truth[None, :]
        for i in range(len(PNAMES)):
            risk_counts[i] += int(fails[i].sum())
        for j, (na, nb) in enumerate(TRACKED_PAIRS):
            pair_counts[j][0] += int((fails[pidx[na]] & ~fails[pidx[nb]]).sum())
            pair_counts[j][1] += int((~fails[pidx[na]] & fails[pidx[nb]]).sum())
        tot_shots += chunk_shots

        if record_round_share:
            for kind, indices in (("repairs", np.flatnonzero(fails[1] & ~fails[4])),
                                  ("shared_failures", np.flatnonzero(fails[1] & fails[4]))):
                if len(indices) > 0:
                    unp = np.unpackbits(det_packed[indices], axis=1, count=nd, bitorder="little").astype(bool)
                    round_attr[kind]["shots"] += int(len(indices))
                    round_attr[kind]["with_final_X_det"] += int(np.any(unp[:, final_mask_bool & x_mask_bool], axis=1).sum())
                    round_attr[kind]["total_dets"] += int(unp.sum())
                    round_attr[kind]["final_dets"] += int(unp[:, final_mask_bool].sum())
                    round_attr[kind]["x_dets"] += int(unp[:, x_mask_bool].sum())

    return dict(tag=tag, shots=tot_shots, risk_counts=risk_counts, pair_counts=pair_counts, round_attr=round_attr)


def run_all_specs():
    specs = []

    # 1. Pinned upstream d=5, R=5 XZZX SI1000 across 4 error rates
    for p, shots in [(3e-3, 1_500_000), (1e-3, 6_000_000), (3e-4, 8_000_000), (1e-4, 8_000_000)]:
        circ = rescale_pinned_d5_si1000(p)
        specs.append((f"pinned_si1000_d5_p{p}", str(circ), p, True, shots, p == 1e-3,
                      dict(group="pinned_xzzx_si1000", d=5, p=p)))

    # 2. CSS rotated_memory_z SI1000 at d=5 (p=3e-3, 1e-3, 3e-4) and d=7 (p=3e-3, 1e-3)
    for d, p, shots in [
        (5, 3e-3, 1_500_000),
        (5, 1e-3, 6_000_000),
        (5, 3e-4, 8_000_000),
        (7, 3e-3, 2_000_000),
        (7, 1e-3, 6_000_000),
    ]:
        circ = make_css_si1000_circuit(d, d, p_2q=p, p_1q=0.1 * p, p_res_idle=2.0 * p, p_reset=2.0 * p, p_meas=5.0 * p)
        specs.append((f"css_si1000_d{d}_p{p}", str(circ), p, False, shots, (d == 5 and p == 1e-3),
                      dict(group="css_si1000", d=d, p=p)))

    # 3. Channel-dilution bridge at d=5, p=1e-3:
    #    (a) Uniform (CX=p, 1Q=p, res=p, reset=p, meas=p)
    #    (b) SI1000-gates + 1p readout/reset (CX=p, 1Q=0.1p, res=0, reset=p, meas=p)
    #    (c) SI1000-gates + 2p resonator idle + 1p readout/reset
    p0 = 1e-3
    c_unif = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=5, rounds=5,
        after_clifford_depolarization=p0, before_round_data_depolarization=p0,
        before_measure_flip_probability=p0, after_reset_flip_probability=p0
    ).flattened()
    specs.append(("bridge_uniform_d5_p0.001", str(c_unif), p0, False, 4_000_000, True,
                  dict(group="channel_dilution_bridge", variant="uniform_all_1p", d=5, p=p0)))

    c_1pro = make_css_si1000_circuit(5, 5, p_2q=p0, p_1q=0.1 * p0, p_res_idle=0.0, p_reset=p0, p_meas=p0)
    specs.append(("bridge_1p_ro_d5_p0.001", str(c_1pro), p0, False, 4_000_000, True,
                  dict(group="channel_dilution_bridge", variant="gate_si1000_ro_1p_no_res_idle", d=5, p=p0)))

    c_res = make_css_si1000_circuit(5, 5, p_2q=p0, p_1q=0.1 * p0, p_res_idle=2.0 * p0, p_reset=p0, p_meas=p0)
    specs.append(("bridge_res2p_ro1p_d5_p0.001", str(c_res), p0, False, 4_000_000, True,
                  dict(group="channel_dilution_bridge", variant="gate_si1000_res2p_ro1p", d=5, p=p0)))

    # 4. Hardware noise controls at d=5, p=1e-3:
    #    (a) Static log-normal spatial inhomogeneity (sigma_ln=0.5, 3 device seeds * 3M = 9M shots)
    for dev_seed in (101, 102, 103):
        c_inh = make_inhomogeneous_circuit(5, 5, p_mean=1e-3, sigma_ln=0.5, dev_seed=dev_seed)
        specs.append((f"inhomogeneous_seed{dev_seed}_d5_p0.001", str(c_inh), 1e-3, False, 2_500_000, False,
                      dict(group="spatial_inhomogeneity", sigma_ln=0.5, dev_seed=dev_seed, d=5, p=1e-3)))

    #    (b) Pauli-Z-biased noise (eta_Z = 10, 6M shots)
    c_bias = make_z_biased_circuit(5, 5, p=1e-3, eta_z=10.0)
    specs.append(("z_biased_eta10_d5_p0.001", str(c_bias), 1e-3, False, 6_000_000, False,
                  dict(group="pauli_z_bias", eta_z=10.0, d=5, p=1e-3)))

    # Group chunks into at most 2 batches per spec so each worker builds the 7 graphs once!
    chunk_size = 250_000
    tasks = []
    meta_by_tag = {}
    for tag, c_str, p_ref, use_pin, tot_shots, rec_rnd, meta in specs:
        meta_by_tag[tag] = dict(tot_shots=tot_shots, p_ref=p_ref, use_pinned=use_pin, **meta)
        n_chunks = tot_shots // chunk_size
        seeds = [
            int.from_bytes(hashlib.sha256(f"npj_r5_v1|{tag}|b={b}".encode()).digest()[:8], "little")
            for b in range(n_chunks)
        ]
        if len(seeds) >= 12:
            mid = len(seeds) // 2
            tasks.append((tag, c_str, p_ref, use_pin, seeds[:mid], chunk_size, rec_rnd))
            tasks.append((tag, c_str, p_ref, use_pin, seeds[mid:], chunk_size, rec_rnd))
        else:
            tasks.append((tag, c_str, p_ref, use_pin, seeds, chunk_size, rec_rnd))

    print(f"Dispatching {len(tasks)} grouped worker batches ({sum(len(t[4]) * t[5] for t in tasks):,} total shots) across 10 workers...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as pool:
        chunk_results = list(pool.map(multi_chunk_eval_worker, tasks))

    # Registered simultaneous family across all len(specs) configurations:
    # len(specs) * (7 risks + 2 * 8 paired events = 23) binomial events
    m_family = len(specs) * (len(PNAMES) + 2 * len(TRACKED_PAIRS))
    alpha_each = 0.05 / m_family

    grouped = {}
    for tag, _, _, _, tot_shots, rec_rnd, meta in specs:
        sub = [r for r in chunk_results if r["tag"] == tag]
        assert sum(r["shots"] for r in sub) == tot_shots
        tot_r = [sum(r["risk_counts"][i] for r in sub) for i in range(len(PNAMES))]
        tot_p = [
            [sum(r["pair_counts"][j][0] for r in sub), sum(r["pair_counts"][j][1] for r in sub)]
            for j in range(len(TRACKED_PAIRS))
        ]
        risks = {}
        for i, nm in enumerate(PNAMES):
            lo, hi = cp_bounds(tot_r[i], tot_shots, alpha_each)
            risks[nm] = dict(failures=tot_r[i], point=tot_r[i] / tot_shots, lower=lo, upper=hi)
        diffs = []
        for j, (na, nb) in enumerate(TRACKED_PAIRS):
            pos, neg = tot_p[j]
            lp, up = cp_bounds(pos, tot_shots, alpha_each)
            ln, un = cp_bounds(neg, tot_shots, alpha_each)
            lo, hi = lp - un, up - ln
            rel_red = ((risks[nb]["point"] - risks[na]["point"]) / risks[nb]["point"]
                       if risks[nb]["point"] > 0 else None)
            diffs.append(dict(
                A=na, B=nb, a_only=pos, b_only=neg,
                point=(pos - neg) / tot_shots,
                relative_reduction_vs_B=rel_red,
                lower=lo, upper=hi,
                decision=decision_from_ci(lo, hi),
            ))

        rnd_summary = None
        if rec_rnd:
            agg = {}
            for kind in ("repairs", "shared_failures"):
                s_tot = sum(r["round_attr"][kind]["shots"] for r in sub)
                fx = sum(r["round_attr"][kind]["with_final_X_det"] for r in sub)
                td = sum(r["round_attr"][kind]["total_dets"] for r in sub)
                fd = sum(r["round_attr"][kind]["final_dets"] for r in sub)
                xd = sum(r["round_attr"][kind]["x_dets"] for r in sub)
                agg[kind] = dict(
                    shots=s_tot,
                    with_final_X_det=fx,
                    share_with_final_X_det=(fx / s_tot if s_tot else None),
                    final_det_fraction=(fd / td if td else None),
                    x_det_fraction=(xd / td if td else None),
                )
            rnd_summary = agg

        grouped[tag] = dict(
            meta=meta,
            shots=tot_shots,
            risks=risks,
            differences=diffs,
            round_attribution=rnd_summary,
        )

    return dict(family_events_M=m_family, alpha_each=alpha_each, studies=grouped)


def main():
    t0 = time.perf_counter()
    out_dir = ROOT / "verification_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "si1000_and_noise_controls.json"

    res = run_all_specs()
    for tag, info in res["studies"].items():
        cc_oc = next(d for d in info["differences"] if (d["A"], d["B"]) == ("C-C", "O-C"))
        opp_oc = next(d for d in info["differences"] if (d["A"], d["B"]) == ("O-C_opp", "O-C"))
        rel_pct = (cc_oc["relative_reduction_vs_B"] * 100.0) if cc_oc["relative_reduction_vs_B"] is not None else 0.0
        print(
            f"  {tag}: C-C - O-C = {cc_oc['point']:.3e} ({rel_pct:+.2f}%, {cc_oc['decision']}), "
            f"O-C_opp - O-C = {opp_oc['point']:.3e} ({opp_oc['decision']})",
            flush=True,
        )

    payload = dict(status="PASS", elapsed_seconds=time.perf_counter() - t0, **res)
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_file} in {payload['elapsed_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
