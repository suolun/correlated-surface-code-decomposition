"""Multi-round memory duration scaling (R in {d, 2d, 4d}) and streaming
(W, C) sliding-window commit/buffer boundary evaluation.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import concurrent.futures
from collections import defaultdict
import hashlib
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
from canonicalize_and_carriers import canonicalize, compile_custom_carrier, event_parts, infer_css_sectors


PNAMES = ["O-O", "O-C", "O-C_opp", "C-O", "C-C"]
PAIRS = [("C-C", "O-C"), ("O-C_opp", "O-C"), ("C-C", "O-C_opp"), ("O-C", "O-O"), ("C-C", "C-O")]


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


def build_five_pipelines(d: int, rounds: int, p: float):
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=rounds,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p
    ).flattened()
    css = infer_css_sectors(circuit)
    orig_dem = circuit.detector_error_model(decompose_errors=True).flattened()
    canon_dem, _, diag = canonicalize(circuit, orig_dem, css=css)
    m_orig = correlation_rules(orig_dem)
    m_canon = correlation_rules(canon_dem)
    _, m_opp, _ = compile_custom_carrier(m_orig, alpha=1.0, opposite_sector_only=True, css=css)
    graphs = [
        (m_orig["graph"], False),
        (m_orig["graph"], True),
        (m_opp["graph"], True),
        (m_canon["graph"], False),
        (m_canon["graph"], True),
    ]
    return circuit, graphs, diag


# ---------- Part 1: Multi-round memory duration scaling R in {d, 2d, 4d} ----------
def duration_worker_multi_chunk(args):
    d, rounds, p, seeds, chunk_shots = args
    circuit, graphs, _ = build_five_pipelines(d, rounds, p)
    pidx = {nm: i for i, nm in enumerate(PNAMES)}
    tot_risks = [0] * len(PNAMES)
    tot_pairs = [[0, 0] for _ in PAIRS]
    tot_shots = 0
    for seed in seeds:
        sampler = circuit.compile_detector_sampler(seed=seed)
        det_packed, obs_packed = sampler.sample(chunk_shots, bit_packed=True, separate_observables=True)
        truth = (obs_packed[:, 0] & 1).astype(np.uint8)

        preds = np.empty((len(PNAMES), chunk_shots), dtype=np.uint8)
        for i, (g, corr) in enumerate(graphs):
            preds[i] = g.decode_batch(det_packed, bit_packed_shots=True, enable_correlations=corr)[:, 0]
        fails = preds != truth[None, :]
        for i in range(len(PNAMES)):
            tot_risks[i] += int(fails[i].sum())
        for j, (na, nb) in enumerate(PAIRS):
            tot_pairs[j][0] += int((fails[pidx[na]] & ~fails[pidx[nb]]).sum())
            tot_pairs[j][1] += int((~fails[pidx[na]] & fails[pidx[nb]]).sum())
        tot_shots += chunk_shots
    return dict(d=d, rounds=rounds, p=p, shots=tot_shots, risks=tot_risks, pairs=tot_pairs)


def run_duration_scaling():
    plan = [
        (5, 5, 1e-3, 5_000_000),
        (5, 10, 1e-3, 5_000_000),
        (5, 20, 1e-3, 5_000_000),
        (5, 5, 3e-4, 8_000_000),
        (5, 10, 3e-4, 8_000_000),
        (5, 20, 3e-4, 8_000_000),
    ]
    chunk_size = 250_000
    tasks = []
    for d, r_tot, p, shots in plan:
        all_seeds = [
            int.from_bytes(
                hashlib.sha256(f"npj_r3_dur_v1|d={d}|R={r_tot}|p={p}|b={b}".encode()).digest()[:8], "little"
            )
            for b in range(shots // chunk_size)
        ]
        # Split into 4 worker batches per (d, R, p) = 24 balanced tasks across 10 workers
        q = max(1, len(all_seeds) // 4)
        for s_idx in range(0, len(all_seeds), q):
            tasks.append((d, r_tot, p, all_seeds[s_idx:s_idx + q], chunk_size))

    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(duration_worker_multi_chunk, tasks))

    m_family = len(plan) * (len(PNAMES) + 2 * len(PAIRS))  # 6 * 15 = 90
    alpha_each = 0.05 / m_family

    out = []
    for d, r_tot, p, shots in plan:
        sub = [x for x in rows if (x["d"], x["rounds"], x["p"]) == (d, r_tot, p)]
        assert sum(x["shots"] for x in sub) == shots
        tot_r = [sum(x["risks"][i] for x in sub) for i in range(len(PNAMES))]
        tot_p = [[sum(x["pairs"][j][0] for x in sub), sum(x["pairs"][j][1] for x in sub)] for j in range(len(PAIRS))]

        risks = {}
        for i, nm in enumerate(PNAMES):
            lo, hi = cp_bounds(tot_r[i], shots, alpha_each)
            risks[nm] = dict(
                failures=tot_r[i],
                point=tot_r[i] / shots,
                per_round=(tot_r[i] / shots) / r_tot,
                lower=lo,
                upper=hi,
            )
        diffs = []
        for j, (na, nb) in enumerate(PAIRS):
            pos, neg = tot_p[j]
            lp, up = cp_bounds(pos, shots, alpha_each)
            ln, un = cp_bounds(neg, shots, alpha_each)
            lo, hi = lp - un, up - ln
            pt = (pos - neg) / shots
            rel_red = (risks[nb]["point"] - risks[na]["point"]) / risks[nb]["point"] if risks[nb]["point"] > 0 else None
            diffs.append(dict(
                A=na, B=nb, a_only=pos, b_only=neg,
                point=pt,
                per_round_point=pt / r_tot,
                per_round_lower=lo / r_tot,
                per_round_upper=hi / r_tot,
                relative_reduction_vs_B=rel_red,
                lower=lo, upper=hi,
                decision=decision_from_ci(lo, hi),
            ))
        out.append(dict(distance=d, rounds=r_tot, R_over_d=r_tot / d, p=p, shots=shots, risks=risks, differences=diffs))

    # Linear decomposition across R in {5, 10, 20}: Delta_3(R) ~ Delta_terminal + R * delta_bulk_per_round
    regressions = {}
    for p_val in (1e-3, 3e-4):
        pts = [x for x in out if x["p"] == p_val]
        rs = np.array([x["rounds"] for x in pts], dtype=float)
        ys = np.array([next(d["point"] for d in x["differences"] if (d["A"], d["B"]) == ("C-C", "O-C")) for x in pts])
        slope, intercept = np.polyfit(rs, ys, 1)
        regressions[str(p_val)] = dict(
            rounds=rs.tolist(),
            cc_minus_oc=ys.tolist(),
            cc_minus_oc_per_round=(ys / rs).tolist(),
            ols_terminal_intercept=float(intercept),
            ols_per_round_slope=float(slope),
            terminal_share_at_R5=float(intercept / ys[0]) if ys[0] != 0 else None,
            terminal_share_at_R20=float(intercept / ys[-1]) if ys[-1] != 0 else None,
        )

    return dict(family_events_M=m_family, alpha_each=alpha_each, points=out, linear_decomposition=regressions)


# ---------- Part 2: Open-boundary sliding-window DEM inspection & (W=5, C=2) streaming simulation ----------
def build_window_dem(
    full_dem: stim.DetectorErrorModel,
    active_dets: set[int],
    closed_past_dets: set[int] | None = None,
) -> tuple[stim.DetectorErrorModel, list]:
    """Restrict a full-circuit DEM to a temporal window `active_dets`:
    - `closed_past_dets` (already-committed rounds t < t0) are CLOSED: mechanisms
      flipping a detector in `closed_past_dets` cannot occur in the residual problem.
    - Detectors beyond the window (future uncommitted rounds t >= t1) are OPEN
      temporal boundaries (projected out, with observable labels stripped on edges
      that exit into future rounds because their logical effect is deferred).
    """
    closed_past = closed_past_dets or set()
    active_sorted = sorted(active_dets)
    local_map = {d: idx for idx, d in enumerate(active_sorted)}

    grouped_probs = defaultdict(list)
    for op in full_dem.flattened():
        if op.type != "error":
            continue
        p = op.args_copy()[0]
        parts = event_parts(op)
        if any(d in closed_past for ds, _ in parts for d in ds):
            continue
        local_parts = []
        for ds, ell in parts:
            in_win = tuple(sorted(local_map[d] for d in ds if d in local_map))
            out_future = [d for d in ds if d not in local_map]
            if not in_win:
                continue
            # If this component crosses into future uncommitted rounds, its boundary in wdem is
            # the open future temporal boundary (logical label 0), not a spatial boundary!
            ell_loc = 0 if out_future else ell
            local_parts.append((in_win, ell_loc))
        if not local_parts:
            continue
        # Note: if two components in one mechanism collapse to the same local edge, XOR them:
        cnt = defaultdict(int)
        l_map = defaultdict(int)
        for in_win, ell in local_parts:
            cnt[in_win] ^= 1
            l_map[in_win] ^= ell
        reduced = tuple(sorted((k, l_map[k]) for k, v in cnt.items() if v == 1 and (k or l_map[k])))
        if not reduced:
            continue
        # Ensure graphlike: no parallel local endpoints with conflicting logical labels inside one op,
        # and let Stim/PyMatching handle separate error lines cleanly (merge identical reduced keys):
        grouped_probs[reduced].append(p)

    # Also resolve parallel singletons (e.g., spatial boundary L0 vs future open boundary L=0 at corner t = t1 - 1)
    # so PyMatching 2.4.0 never raises a parallel-conflicting-observables error if any exists:
    edge_obs_best = {}
    for parts_key, ps in grouped_probs.items():
        p_comb = 0.5 * (1.0 - math.prod(1.0 - 2.0 * x for x in ps))
        for ds_loc, ell in parts_key:
            if ds_loc not in edge_obs_best or p_comb > edge_obs_best[ds_loc][0]:
                edge_obs_best[ds_loc] = (p_comb, ell)

    final_grouped = defaultdict(list)
    for parts_key, ps in grouped_probs.items():
        p_comb = 0.5 * (1.0 - math.prod(1.0 - 2.0 * x for x in ps))
        norm_key = tuple(sorted((ds_loc, edge_obs_best[ds_loc][1]) for ds_loc, _ in parts_key))
        # Deduplicate within norm_key by XOR
        c2 = defaultdict(int)
        for ds_loc, ell_n in norm_key:
            c2[(ds_loc, ell_n)] ^= 1
        clean_key = tuple(sorted(k for k, v in c2.items() if v == 1))
        if clean_key:
            final_grouped[clean_key].append(p_comb)

    lines = []
    for parts_key, ps in sorted(final_grouped.items()):
        p_comb = 0.5 * (1.0 - math.prod(1.0 - 2.0 * x for x in ps))
        segs = []
        for ds_loc, ell in parts_key:
            toks = [f"D{u}" for u in ds_loc] + (["L0"] if ell else [])
            segs.append(" ".join(toks))
        lines.append(f"error({float(p_comb)!r}) " + " ^ ".join(segs))
    if active_sorted:
        lines.append(f"detector D{len(active_sorted) - 1}")
    lines.append("logical_observable L0")
    return stim.DetectorErrorModel("\n".join(lines) + "\n"), active_sorted


def _build_streaming_decoder_from_dem(base_full_dem: stim.DetectorErrorModel, coords: dict, nd: int, win_specs: list):
    full_graph = pymatching.Matching.from_detector_error_model(base_full_dem, enable_correlations=True)
    global_edge_lookup = {}
    for u, v, data in full_graph.edges():
        u_i = int(u)
        v_i = nd if v is None else int(v)
        global_edge_lookup[tuple(sorted((u_i, v_i)))] = int(0 in data["fault_ids"])

    windows = []
    for t0, t1, t_com, is_last in win_specs:
        act = {u for u, c in coords.items() if t0 <= c[2] < (t1 + 0.5 if is_last else t1)}
        past_closed = {u for u, c in coords.items() if c[2] < t0}
        wdem, act_sorted = build_window_dem(base_full_dem, act, closed_past_dets=past_closed)
        wgraph_ord = pymatching.Matching.from_detector_error_model(wdem, enable_correlations=False)
        wgraph_corr = pymatching.Matching.from_detector_error_model(wdem, enable_correlations=True)
        windows.append(dict(
            t0=t0, t1=t1, t_com=t_com, is_last=is_last,
            act_sorted=act_sorted,
            wgraph_ord=wgraph_ord, wgraph_corr=wgraph_corr,
        ))
    return windows, global_edge_lookup


def _decode_stream_array(windows, glook, coords, nd: int, det_unpacked: np.ndarray, corr: bool) -> np.ndarray:
    n_shots = len(det_unpacked)
    work = det_unpacked.copy()
    logical_pred = np.zeros(n_shots, dtype=np.uint8)
    for w in windows:
        act_s = w["act_sorted"]
        t_com = w["t_com"]
        is_last = w["is_last"]
        wg = w["wgraph_corr"] if corr else w["wgraph_ord"]
        sub_syn = work[:, act_s]
        for s_i in range(n_shots):
            row_syn = sub_syn[s_i]
            if not np.any(row_syn):
                continue
            edges_sel = wg.decode_to_edges_array(row_syn, enable_correlations=corr)
            for lu, lv in edges_sel:
                gu = act_s[int(lu)]
                if lv == -1:
                    tu = coords[gu][2]
                    if is_last or tu < t_com:
                        work[s_i, gu] ^= 1
                        logical_pred[s_i] ^= glook[tuple(sorted((gu, nd)))]
                else:
                    gv = act_s[int(lv)]
                    tu = coords[gu][2]
                    tv = coords[gv][2]
                    if is_last or min(tu, tv) < t_com:
                        work[s_i, gu] ^= 1
                        work[s_i, gv] ^= 1
                        logical_pred[s_i] ^= glook[tuple(sorted((gu, gv)))]
    assert not np.any(work), "Residual uncommitted syndrome remained after final window!"
    return logical_pred


def _stream_chunk_worker(args):
    circuit_str, orig_dem_str, canon_dem_str, win_specs, seed, shots = args
    circuit = stim.Circuit(circuit_str)
    coords = circuit.get_detector_coordinates()
    nd = circuit.num_detectors
    orig_full = stim.DetectorErrorModel(orig_dem_str)
    canon_full = stim.DetectorErrorModel(canon_dem_str)

    win_orig, glook_orig = _build_streaming_decoder_from_dem(orig_full, coords, nd, win_specs)
    win_canon, glook_canon = _build_streaming_decoder_from_dem(canon_full, coords, nd, win_specs)

    g_full_oo = pymatching.Matching.from_detector_error_model(orig_full, enable_correlations=False)
    g_full_oc = pymatching.Matching.from_detector_error_model(orig_full, enable_correlations=True)
    g_full_co = pymatching.Matching.from_detector_error_model(canon_full, enable_correlations=False)
    g_full_cc = pymatching.Matching.from_detector_error_model(canon_full, enable_correlations=True)

    sampler = circuit.compile_detector_sampler(seed=seed)
    det_packed, obs_packed = sampler.sample(shots, bit_packed=True, separate_observables=True)
    det_unp = np.unpackbits(det_packed, axis=1, count=nd, bitorder="little")
    truth = (obs_packed[:, 0] & 1).astype(np.uint8)

    p_batch_oo = g_full_oo.decode_batch(det_packed, bit_packed_shots=True, enable_correlations=False)[:, 0]
    p_batch_oc = g_full_oc.decode_batch(det_packed, bit_packed_shots=True, enable_correlations=True)[:, 0]
    p_batch_co = g_full_co.decode_batch(det_packed, bit_packed_shots=True, enable_correlations=False)[:, 0]
    p_batch_cc = g_full_cc.decode_batch(det_packed, bit_packed_shots=True, enable_correlations=True)[:, 0]

    p_win_oo = _decode_stream_array(win_orig, glook_orig, coords, nd, det_unp, corr=False)
    p_win_oc = _decode_stream_array(win_orig, glook_orig, coords, nd, det_unp, corr=True)
    p_win_co = _decode_stream_array(win_canon, glook_canon, coords, nd, det_unp, corr=False)
    p_win_cc = _decode_stream_array(win_canon, glook_canon, coords, nd, det_unp, corr=True)

    f_win_oc = p_win_oc != truth
    f_win_cc = p_win_cc != truth
    f_bat_oc = p_batch_oc != truth
    f_bat_cc = p_batch_cc != truth
    return dict(
        shots=shots,
        batch=dict(
            OO=int((p_batch_oo != truth).sum()),
            OC=int(f_bat_oc.sum()),
            CO=int((p_batch_co != truth).sum()),
            CC=int(f_bat_cc.sum()),
            cc_only=int((f_bat_cc & ~f_bat_oc).sum()),
            oc_only=int((~f_bat_cc & f_bat_oc).sum()),
        ),
        win=dict(
            OO=int((p_win_oo != truth).sum()),
            OC=int(f_win_oc.sum()),
            CO=int((p_win_co != truth).sum()),
            CC=int(f_win_cc.sum()),
            cc_only=int((f_win_cc & ~f_win_oc).sum()),
            oc_only=int((~f_win_cc & f_win_oc).sum()),
        ),
    )


def audit_sliding_window_structure_and_simulation():
    """Analyze open-window DEM structure AND run a paired (W=5, C=2) streaming
    sliding-window decoder on R=11 rounds at d=5, p=1e-3 (1,000,000 paired shots).
    """
    d = 5
    R = 11
    W = 5
    C = 2
    p = 1e-3
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=R,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p
    ).flattened()
    coords = circuit.get_detector_coordinates()
    css = infer_css_sectors(circuit)
    nd = circuit.num_detectors

    orig_full = circuit.detector_error_model(decompose_errors=True).flattened()
    canon_full, _, _ = canonicalize(circuit, orig_full, css=css)

    # Check structural differences between projecting `orig_full` vs `canon_full` onto an
    # intermediate window [t_start=2, t_end=7) (no physical readout boundary inside window!):
    mid_dets = {u for u, c in coords.items() if 2.0 <= c[2] < 7.0}
    past_mid = {u for u, c in coords.items() if c[2] < 2.0}
    win_orig_from_full, _ = build_window_dem(orig_full, mid_dets, closed_past_dets=past_mid)
    win_canon_from_full, _ = build_window_dem(canon_full, mid_dets, closed_past_dets=past_mid)

    def count_multi_part_events(dem):
        tot = 0
        multi = 0
        for op in dem.flattened():
            if op.type == "error":
                tot += 1
                if len(event_parts(op)) >= 2:
                    multi += 1
        return tot, multi

    o_tot, o_multi = count_multi_part_events(win_orig_from_full)
    c_tot, c_multi = count_multi_part_events(win_canon_from_full)

    # Now check where `win_orig_from_full` and `win_canon_from_full` differ:
    # Specifically, do ANY interior-spatial mechanisms in [2, 7) differ, or ONLY spatial-boundary mechanisms?
    local_mid_sorted = sorted(mid_dets)
    o_events = {(round(op.args_copy()[0], 15), event_parts(op)) for op in win_orig_from_full if op.type == "error"}
    c_events = {(round(op.args_copy()[0], 15), event_parts(op)) for op in win_canon_from_full if op.type == "error"}
    diff_events = c_events - o_events
    interior_diff_events = 0
    for _, pts in diff_events:
        all_global_dets = [local_mid_sorted[u] for ds, _ in pts for u in ds]
        # Check if all detectors are in spatial bulk (4 <= x <= 6 and 4 <= y <= 6 at d=5)
        if all(4.0 <= coords[g][0] <= 2 * d - 4.0 and 4.0 <= coords[g][1] <= 2 * d - 4.0 for g in all_global_dets):
            interior_diff_events += 1

    # Also test a genuine (W=5, C=2) streaming sliding-window decoder over R=11 rounds!
    # Windows by detector time coordinate t in {0..11}:
    # Win 0: t in [0, 5), commit t < 2
    # Win 1: t in [2, 7), commit t < 4
    # Win 2: t in [4, 9), commit t < 6
    # Win 3 (final): t in [6, 12], commit all remaining!
    win_specs = [
        (0.0, 5.0, 2.0, False),
        (2.0, 7.0, 4.0, False),
        (4.0, 9.0, 6.0, False),
        (6.0, 12.0, 13.0, True),
    ]

    # Run 1,000,000 paired shots across 10 workers comparing batch (full R=11) vs streaming (W=5, C=2)
    n_stream = 1_000_000
    chk = 100_000
    stasks = [
        (
            str(circuit), str(orig_full), str(canon_full), win_specs,
            int.from_bytes(hashlib.sha256(f"npj_r3_win_v1|b={b}".encode()).digest()[:8], "little"),
            chk,
        )
        for b in range(n_stream // chk)
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as pool:
        srows = list(pool.map(_stream_chunk_worker, stasks))

    bat_tot = {k: sum(r["batch"][k] for r in srows) for k in ("OO", "OC", "CO", "CC", "cc_only", "oc_only")}
    win_tot = {k: sum(r["win"][k] for r in srows) for k in ("OO", "OC", "CO", "CC", "cc_only", "oc_only")}

    m_win = 12
    alpha_w = 0.05 / m_win
    pos_w, neg_w = win_tot["cc_only"], win_tot["oc_only"]
    lp_w, up_w = cp_bounds(pos_w, n_stream, alpha_w)
    ln_w, un_w = cp_bounds(neg_w, n_stream, alpha_w)

    pos_b, neg_b = bat_tot["cc_only"], bat_tot["oc_only"]
    lp_b, up_b = cp_bounds(pos_b, n_stream, alpha_w)
    ln_b, un_b = cp_bounds(neg_b, n_stream, alpha_w)

    return dict(
        d=d, R=R, W=W, C=C, p=p,
        intermediate_window_dem_audit=dict(
            window_t_range=[2, 7],
            orig_total_events=o_tot,
            orig_multipart_events=o_multi,
            canon_total_events=c_tot,
            canon_multipart_events=c_multi,
            differing_events_total=len(diff_events),
            differing_events_in_spatial_bulk=interior_diff_events,
            differing_events_on_spatial_boundary=len(diff_events) - interior_diff_events,
        ),
        streaming_simulation=dict(
            shots=n_stream,
            family_M=m_win,
            batch_failures={k: bat_tot[k] for k in ("OO", "OC", "CO", "CC")},
            sliding_window_failures={k: win_tot[k] for k in ("OO", "OC", "CO", "CC")},
            batch_cc_minus_oc=dict(
                cc_only=pos_b,
                oc_only=neg_b,
                point=(pos_b - neg_b) / n_stream,
                relative_reduction=(bat_tot["OC"] - bat_tot["CC"]) / bat_tot["OC"],
                lower=lp_b - un_b,
                upper=up_b - ln_b,
                decision=decision_from_ci(lp_b - un_b, up_b - ln_b),
            ),
            sliding_window_cc_minus_oc=dict(
                cc_only=pos_w,
                oc_only=neg_w,
                point=(pos_w - neg_w) / n_stream,
                relative_reduction=(win_tot["OC"] - win_tot["CC"]) / win_tot["OC"],
                lower=lp_w - un_w,
                upper=up_w - ln_w,
                decision=decision_from_ci(lp_w - un_w, up_w - ln_w),
            ),
        ),
    )


def main():
    t0 = time.perf_counter()
    out_dir = ROOT / "verification_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "multiround_and_window_controls.json"

    print("1. Running multi-round duration scaling R in {5, 10, 20} at d=5...", flush=True)
    dur = run_duration_scaling()
    for pt in dur["points"]:
        cc_oc = next(d for d in pt["differences"] if (d["A"], d["B"]) == ("C-C", "O-C"))
        rel = (cc_oc["relative_reduction_vs_B"] * 100.0) if cc_oc["relative_reduction_vs_B"] else 0.0
        print(
            f"  d=5 R={pt['rounds']:2d} p={pt['p']:.0e}: C-C - O-C = {cc_oc['point']:.3e} "
            f"(per-round {cc_oc['per_round_point']:.3e}, {rel:+.2f}%, {cc_oc['decision']})",
            flush=True,
        )
    print("  Linear decomposition:", json.dumps(dur["linear_decomposition"], indent=2), flush=True)

    print("2. Auditing intermediate sliding-window DEM & running (W=5, C=2) streaming simulation...", flush=True)
    win = audit_sliding_window_structure_and_simulation()
    print(json.dumps(win, indent=2), flush=True)

    payload = dict(
        status="PASS",
        elapsed_seconds=time.perf_counter() - t0,
        duration_scaling=dur,
        sliding_window=win,
    )
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_file} in {payload['elapsed_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
