"""Independent small check of zero-order logical ambiguity for canonical case 0.

Uses frozen raw single-fault outputs and a frozen native DEM as inputs; it does
not regenerate Clifford propagation or repeat complete fault-layer enumeration.
The GF(2) elimination and T-join objective implementation are local to this file.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from heapq import heappop, heappush
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pymatching
import stim

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def eliminate(columns):
    """Return independent columns and dependency witnesses, as Python bitsets."""
    pivots, dependencies = {}, []
    for index, value in enumerate(columns):
        witness = 1 << index
        while value:
            pivot = value.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = value, witness
                break
            reduced, combination = pivots[pivot]
            value ^= reduced
            witness ^= combination
        if not value:
            dependencies.append(witness)
    return len(pivots), dependencies


def support_check(edges, boundary):
    columns, labels = [], []
    for u, v, logical in edges:
        column = (0 if u == boundary else 1 << u) ^ (0 if v == boundary else 1 << v)
        columns.append(column)
        labels.append(logical)
    rank_h, dependencies = eliminate(columns)
    rank_hl, _ = eliminate([x | (l << boundary) for x, l in zip(columns, labels)])
    logical_mask = sum(l << i for i, l in enumerate(labels))
    witness = next((c for c in dependencies if (c & logical_mask).bit_count() % 2), None)
    assert (rank_hl > rank_h) == (witness is not None)
    if witness is not None:
        selected = [i for i in range(len(edges)) if witness >> i & 1]
        output = 0
        logical = 0
        for i in selected:
            output ^= columns[i]
            logical ^= labels[i]
        assert output == 0 and logical == 1
    else:
        selected = []
    return dict(rank_H=rank_h, rank_HL=rank_hl, logical_cycle_exists=witness is not None,
                witness_local_edge_ids=selected, witness_edges=[edges[i] for i in selected])


def logical_costs(edges, weights, terminals, boundary):
    """Full two-sheet shortest paths plus pairing and a boundary odd cycle."""
    adjacency = defaultdict(list)
    for (u, v, label), weight in zip(edges, weights):
        assert weight[0] > 0 or weight[1] >= 1
        for bit in (0, 1):
            a, b = 2 * u + bit, 2 * v + (bit ^ label)
            adjacency[a].append((b, weight))
            adjacency[b].append((a, weight))
    distances = {}
    identity = (0, Fraction(1))

    def add(a, b):
        return a[0] + b[0], a[1] * b[1]

    for source in set(terminals) | {boundary}:
        source_state = 2 * source
        ds = {source_state: identity}
        queue = [(identity, source_state)]
        while queue:
            current, u = heappop(queue)
            if ds.get(u) != current:
                continue
            for v, weight in adjacency[u]:
                candidate = add(current, weight)
                if v not in ds or candidate < ds[v]:
                    ds[v] = candidate
                    heappush(queue, (candidate, v))
        distances[source] = ds

    @lru_cache(None)
    def pair(remaining):
        if not remaining:
            return identity, None
        result = [None, None]
        u = remaining[0]
        for i in range(1, len(remaining)):
            v = remaining[i]
            rest = pair(remaining[1:i] + remaining[i + 1:])
            for parity in (0, 1):
                path = distances[u].get(2 * v + parity)
                for other in (0, 1):
                    if path is not None and rest[other] is not None:
                        candidate = add(path, rest[other])
                        label = parity ^ other
                        if result[label] is None or candidate < result[label]:
                            result[label] = candidate
        return tuple(result)

    raw = pair(tuple(sorted(terminals)))
    odd_cycle = distances[boundary].get(2 * boundary + 1)
    result = list(raw)
    if odd_cycle is not None:
        for parity in (0, 1):
            if raw[1 - parity] is not None:
                candidate = add(raw[1 - parity], odd_cycle)
                if result[parity] is None or candidate < result[parity]:
                    result[parity] = candidate
    return result


def main(output):
    start = time.perf_counter()
    old = ROOT / "runs/fault_order_20260909/d7_z_p0p00003"
    canonical = ROOT / "runs/representation_stability_20260910/d7/normalized.dem"
    diagnostics = ROOT / "runs/canonical_triples_20260910/diagnostics/case00.json"
    second_certificate = ROOT / "runs/canonical_triples_20260910/diagnostics/case00_second.json"
    inputs = [old / "circuit.stim", old / "case.json", old / "singles.npz", canonical,
              diagnostics, second_certificate]
    circuit = stim.Circuit((old / "circuit.stim").read_text(encoding="utf-8"))
    case = read(old / "case.json")
    native_record = read(diagnostics)
    archived_second = read(second_certificate)
    nd = circuit.num_detectors
    coords = circuit.get_detector_coordinates()
    sector = lambda u: (int(coords[u][0]) // 2 - int(coords[u][1]) // 2) % 2
    dem = stim.DetectorErrorModel(canonical.read_text(encoding="utf-8"))
    graph = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    edges = [(int(u), nd if v is None else int(v), int(0 in data["fault_ids"]))
             for u, v, data in graph.edges()]
    lookup = {tuple(sorted((u, v))): i for i, (u, v, _) in enumerate(edges)}
    with np.load(old / "singles.npz") as data:
        bits = np.unpackbits(data["detectors"], axis=1, bitorder="little")[:, :nd]
        logical = data["logical"].copy()
        locations = data["locations"].copy()
    coefficients = [0] * len(edges)
    shared = defaultdict(int)
    projected = []
    for row in range(len(bits)):
        parts = []
        for kind in (0, 1):
            ds = [int(u) for u in np.flatnonzero(bits[row]) if sector(int(u)) == kind]
            label = int(logical[row]) if kind == 0 else 0
            if not ds:
                assert label == 0
                continue
            assert len(ds) <= 2
            key = tuple(sorted(ds + ([nd] if len(ds) == 1 else [])))
            eid = lookup[key]
            assert edges[eid][2] == label
            parts.append(eid)
        projected.append(parts)
        if row:
            coefficient = 15 // (len(case["groups"][int(locations[row])]["paulis"]) - 1)
            for eid in parts:
                coefficients[eid] += coefficient
            if len(parts) == 2:
                shared[tuple(sorted(parts))] += coefficient
    rows = native_record["selection"]["single_rows"]
    syndrome = np.bitwise_xor.reduce(bits[rows], axis=0)
    truth = int(np.bitwise_xor.reduce(logical[rows]))
    first = {lookup[tuple(sorted((int(u), nd if v == -1 else int(v))))]
             for u, v in graph.decode_to_edges_array(syndrome)}
    assert first == set(native_record["first_edges"])
    assert int(graph.decode(syndrome)[0]) == truth
    assert int(graph.decode(syndrome, enable_correlations=True)[0]) != truth
    weights = [(1, Fraction(15, coefficient)) for coefficient in coefficients]
    for (u, v), coefficient in shared.items():
        for cause, effect in ((u, v), (v, u)):
            if cause in first:
                candidate = (0, max(Fraction(1), Fraction(coefficients[cause] - coefficient, coefficient)))
                weights[effect] = min(weights[effect], candidate)
    zids = [i for i, (u, v, label) in enumerate(edges) if sector(u) == 0]
    ze = [edges[i] for i in zids]
    zw = [weights[i] for i in zids]
    assert ze == [tuple(x) for x in archived_second["edges"]]
    assert zw == [(x[0], Fraction(x[1])) for x in archived_second["weights"]]
    true_edges = set()
    for row in rows:
        true_edges.symmetric_difference_update(projected[row])
    true_z = sorted(i for i in true_edges if sector(edges[i][0]) == 0)
    true_x = {i for i in true_edges if sector(edges[i][0]) == 1}
    assert true_x == {i for i in first if sector(edges[i][0]) == 1}
    assert all(weights[i][0] == 0 for i in true_z)
    zero_ids = [i for i in zids if weights[i][0] == 0]
    zero_check = support_check([edges[i] for i in zero_ids], nd)
    zero_check["witness_global_edge_ids"] = [zero_ids[i] for i in zero_check["witness_local_edge_ids"]]
    assert zero_check["logical_cycle_exists"]
    terms = [int(u) for u in np.flatnonzero(syndrome) if sector(int(u)) == 0]
    if len(terms) % 2:
        terms.append(nd)
    costs = logical_costs(ze, zw, terms, nd)
    assert costs == [(x[0], Fraction(x[1])) for x in archived_second["costs"]]
    assert costs[1 - truth] < costs[truth]
    # Label-one edges are not, by themselves, an obstruction: an acyclic edge
    # with one observed endpoint and one boundary has no closed logical subset.
    harmless = support_check([(0, 1, 1)], 1)
    assert not harmless["logical_cycle_exists"]
    # Conversely, two parallel endpoint edges with different labels do create
    # a zero-order logical cycle. This abstract check is not a physical DEM claim.
    ambiguous = support_check([(0, 1, 0), (0, 1, 1)], 1)
    assert ambiguous["logical_cycle_exists"]
    result = dict(
        status="PASS", script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), case_index=0, inputs={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        raw_single_rows=len(bits) - 1, full_Z_edges=len(zids), zero_Z_edges=len(zero_ids),
        truth=truth, first_X_equals_true_projection=True, true_Z_edges=true_z,
        true_Z_all_zero_order=True, zero_support=zero_check,
        full_sector_costs=[[a, str(r)] for a, r in costs],
        strict_wrong=True, abstract_single_label_one_edge=harmless,
        abstract_logical_cycle=ambiguous, elapsed_seconds=time.perf_counter() - start,
        scope="Independent coefficient reconstruction and GF(2)/objective implementation on frozen physical-response inputs; not independent Clifford propagation or all-layer replay. No uniform low-noise interval asserted.")
    with output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ("status", "raw_single_rows", "full_Z_edges", "zero_Z_edges", "full_sector_costs", "elapsed_seconds")}))
    print(json.dumps(zero_check))


if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New project-local JSON path; existing files are never overwritten.")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or output.relative_to(ROOT).parts[0] == "reference":
        parser.error("Output must be project-local and outside frozen reference/.")
    if output.exists():
        parser.error("Output already exists; choose a fresh path.")
    output.parent.mkdir(parents=True, exist_ok=True)
    main(output)
