"""Self-contained CSS DEM canonicalizer (with diagnostic logging) and
exact pair-event probability carrier compiler (supporting both alpha-regularization
and opposite-sector X<->Z trigger restriction).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import time
import warnings
import numpy as np
import stim

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code/src") not in sys.path:
    sys.path.insert(0, str(ROOT / "code/src"))
from topic_a.correlation_rules import correlation_rules


def event_parts(op: stim.DemInstruction):
    parts = [[]]
    for target in op.targets_copy():
        if target.is_separator():
            parts.append([])
        else:
            parts[-1].append(target)
    return tuple(
        (
            tuple(sorted(t.val for t in part if t.is_relative_detector_id())),
            sum(t.val == 0 for t in part if t.is_logical_observable_id()) % 2,
        )
        for part in parts
    )


def event_output(parts):
    detectors = set()
    logical = 0
    for ds, label in parts:
        detectors.symmetric_difference_update(ds)
        logical ^= label
    return tuple(sorted(detectors)), logical


def infer_css_sectors(circuit: stim.Circuit) -> dict[int, int]:
    """Infer detector CSS sector (0 for Z-check, 1 for X-check).

    Uses explicit DETECTOR tags (e.g. basis=X / basis=Z in SI1000 circuits) when
    present on all detectors, and falls back to Stim rotated_memory coordinate parity
    ((x // 2 - y // 2) % 2) otherwise.
    """
    tags = []
    for op in circuit.flattened():
        if op.name == "DETECTOR":
            tags.append(op.tag)
    if tags and all(t.endswith("=X") or t.endswith("=Z") or t in ("X", "Z") for t in tags):
        return {
            d: (1 if (t.endswith("=X") or t == "X") else 0)
            for d, t in enumerate(tags)
        }
    coords = circuit.get_detector_coordinates()
    return {d: (int(x[0]) // 2 - int(x[1]) // 2) % 2 for d, x in coords.items()}


def regroup_event(parts, support, css: dict[int, int]):
    sectors = defaultdict(list)
    for ds, logical in parts:
        types = {css[d] for d in ds}
        if len(types) != 1:
            return parts, "fallback_mixed_sector_component"
        sectors[next(iter(types))].append((ds, logical))
    merged = []
    for sector, group in sorted(sectors.items()):
        edge = event_output(group)
        if not edge[0] and edge[1] == 0:
            continue
        if len(edge[0]) not in (1, 2):
            return parts, "fallback_non_graphlike_projection"
        if edge not in support:
            return parts, "fallback_missing_static_support"
        merged.append(edge)
    if not merged:
        return parts, "fallback_empty_event_retained"
    result = tuple(sorted(merged))
    assert event_output(result) == event_output(parts)
    return result, "merged" if sorted(parts) != list(result) else "unchanged"


def canonicalize(
    circuit: stim.Circuit,
    dem: stim.DetectorErrorModel,
    css: dict[int, int] | None = None,
    warn_on_fallback: bool = False,
):
    """Consolidate decomposed DEM mechanisms by CSS check sector within static support.

    Returns (normalized_dem, event_records, diagnostics_dict).
    Any mechanism failing graphlike or static-support preconditions is explicitly
    counted in diagnostics_dict['fallback_counts'] (and optionally triggers a warning)
    rather than silently passing uncounted.
    """
    flat = dem.flattened()
    if css is None:
        css = infer_css_sectors(circuit)
    original = [(op.args_copy()[0], event_parts(op)) for op in flat if op.type == "error"]
    support = {edge for _, parts in original for edge in parts}
    text, events, counts = [], [], Counter()
    fallback_examples = []
    event_index = 0
    for op in flat:
        if op.type != "error":
            text.append(str(op))
            continue
        probability, parts = original[event_index]
        after, status = regroup_event(parts, support, css)
        body = " ^ ".join(
            " ".join([*(f"D{d}" for d in ds), *(["L0"] if logical else [])])
            for ds, logical in after
        )
        text.append(f"error({probability!r}) {body}")
        events.append(
            dict(
                index=event_index,
                probability=probability,
                original=parts,
                normalized=after,
                status=status,
            )
        )
        counts[status] += 1
        if status.startswith("fallback_") and len(fallback_examples) < 10:
            fallback_examples.append(
                dict(index=event_index, status=status, probability=probability, original=parts)
            )
        event_index += 1

    normalized = stim.DetectorErrorModel("\n".join(text) + "\n")
    back = [
        (op.args_copy()[0], event_parts(op))
        for op in normalized.flattened()
        if op.type == "error"
    ]
    assert len(back) == len(original)
    assert all(
        p == q and event_output(a) == event_output(b)
        for (p, a), (q, b) in zip(original, back)
    )
    assert normalized.num_detectors == dem.num_detectors
    assert normalized.num_observables == dem.num_observables == 1

    fallback_total = sum(v for k, v in counts.items() if k.startswith("fallback_"))
    if warn_on_fallback and fallback_total > 0:
        warnings.warn(
            f"CSS canonicalize retained {fallback_total}/{len(original)} native mechanisms "
            f"due to support/graphlike fallback: {dict(counts)}",
            RuntimeWarning,
        )
    diagnostics = dict(counts)
    diagnostics["total_error_mechanisms"] = len(original)
    diagnostics["fallback_total"] = fallback_total
    diagnostics["fallback_examples"] = fallback_examples
    return normalized, events, diagnostics


def edge_sector(edge: tuple[int, int, int], num_detectors: int, css: dict[int, int]) -> int:
    u, v, _ = edge
    su = css[u] if u < num_detectors else None
    sv = css[v] if v < num_detectors else None
    if su is not None and sv is not None and su != sv:
        return -1  # cross-sector single edge (unsupported in pure CSS static graph)
    return su if su is not None else sv


def compile_custom_carrier(
    model: dict,
    alpha: float = 1.0,
    opposite_sector_only: bool = False,
    css: dict[int, int] | None = None,
):
    """Compile an exact auxiliary pair-event DEM carrier for PyMatching 2.4.0.

    Preserves exact Pass-1 integer half-weights and reproduces the target Pass-2
    integer conditional-weight table under:
      - multiplicative regularization strength `alpha` in (0, 1], and/or
      - `opposite_sector_only=True` (retaining only X <-> Z opposite-sector pairs,
        setting same-sector X<->X and Z<->Z triggers to zero while keeping native
        Pass-1 weights unchanged).
    """
    started = time.perf_counter()
    n = model["detectors"]
    edges = model["edges"]
    marginal = model["marginal"]

    if opposite_sector_only and css is None:
        raise ValueError("css detector sector mapping required for opposite_sector_only=True")

    sec_of_edge = (
        [edge_sector(e, n, css) for e in edges]
        if opposite_sector_only
        else [None] * len(edges)
    )

    target_shared = {}
    same_sector_dropped = 0
    for (i, j), v in model["joint"].items():
        if opposite_sector_only and sec_of_edge[i] == sec_of_edge[j]:
            same_sector_dropped += 1
            continue
        target_shared[(i, j)] = alpha * v

    # Omit pairs with v <= Q_i * Q_j (no-op under min(w_j, w_rule)) so PyMatching's
    # max-weight scaling factor ((1<<24)-1)/max_w is never perturbed by >w_j rules.
    shared = {
        k: v for k, v in target_shared.items() if v > marginal[k[0]] * marginal[k[1]]
    }
    noop_dropped = len(target_shared) - len(shared)

    combined = np.zeros(len(edges))
    for (i, j), prob in sorted(shared.items()):
        assert 0 < prob < 0.5
        for k in (i, j):
            combined[k] = combined[k] * (1.0 - prob) + prob * (1.0 - combined[k])
    residual = (marginal - combined) / (1.0 - 2.0 * combined)
    if np.min(residual) < -1e-15 or np.max(residual) >= 0.5:
        raise ValueError(
            f"Auxiliary pair carrier residual out of [0, 0.5): "
            f"[{residual.min()}, {residual.max()}]"
        )
    residual = np.where(residual < 1e-16, 0.0, residual)

    def text_edge(j: int) -> str:
        u, v, ell = edges[j]
        return " ".join([f"D{u}", *([f"D{v}"] if v < n else []), *(["L0"] if ell else [])])

    lines = [
        f"error({float(s)!r}) {text_edge(j)}"
        for j, s in enumerate(residual)
        if s > 0.0
    ]
    lines += [
        f"error({float(prob)!r}) {text_edge(i)} ^ {text_edge(j)}"
        for (i, j), prob in sorted(shared.items())
    ]
    if n > 0:
        lines.append(f"detector D{n - 1}")
    lines.append("logical_observable L0")
    dem = stim.DetectorErrorModel("\n".join(lines) + "\n")
    compiled = correlation_rules(dem)

    assert compiled["detectors"] == n and len(compiled["edges"]) == len(edges)
    # Map each base edge j -> compiled edge index cj via sorted endpoint pair
    perm = [compiled["lookup"][tuple(sorted((u, v)))] for u, v, _ in edges]
    assert [compiled["edges"][cj] for cj in perm] == edges
    comp_marg_aligned = compiled["marginal"][perm]
    comp_half_aligned = compiled["half_weights"][perm]
    assert np.allclose(comp_marg_aligned, marginal, rtol=3e-13, atol=1e-18)
    assert np.array_equal(comp_half_aligned, model["half_weights"]), (
        "Pass-1 integer half-weights changed between base model and carrier!"
    )

    # Verify full effective Pass-2 integer rule table matches target (under edge alignment)
    inv_perm = {cj: j for j, cj in enumerate(perm)}
    expected = {}
    for (i, j), joint_val in sorted(target_shared.items()):
        for cause, effect in ((i, j), (j, i)):
            prob = min(0.5, joint_val / marginal[cause])
            w = math.log((1.0 - prob) / prob)
            expected[(cause, effect)] = min(
                int(model["half_weights"][effect]),
                math.floor(w * model["scale"] + 0.5),
            )
    actual = {
        (inv_perm[c_cj], inv_perm[e_cj]): min(int(compiled["half_weights"][e_cj]), w_int)
        for c_cj, e_cj, w_int in compiled["integer_rules"]
    }
    assert set(actual) <= set(expected)
    assert all(
        actual.get((c, e), int(model["half_weights"][e])) == w_exp
        for (c, e), w_exp in expected.items()
    ), "Effective Pass-2 integer rule table mismatch!"

    contract = dict(
        alpha=alpha,
        opposite_sector_only=opposite_sector_only,
        edges=len(edges),
        zero_residual_edges=int(np.sum(residual == 0.0)),
        original_joint_pairs=len(model["joint"]),
        same_sector_pairs_dropped=same_sector_dropped,
        retained_target_pairs=len(target_shared),
        active_carrier_pairs=len(shared),
        omitted_noop_pairs=noop_dropped,
        min_single_residual=float(residual.min()),
        max_single_residual=float(residual.max()),
        first_edge_order_identical=(perm == list(range(len(edges)))),
        first_half_weights_identical=True,
        full_effective_integer_rule_table_identical=True,
        scale=float(compiled["scale"]),
        seconds=time.perf_counter() - started,
    )
    return dem, compiled, contract
