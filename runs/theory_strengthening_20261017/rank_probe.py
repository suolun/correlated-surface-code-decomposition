"""Targeted original/canonical complete-star rank audit; no risk simulation.

The local path reuses the archived physical catalog and candidate-source boxes.
The second path compiles the complete archived d=5 and d=21 circuits with Stim,
then regroupings are implemented independently at the component-list level.
Finite checks do not by themselves prove the arbitrary-distance source mapping.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import stim

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs/graph_counts_checkpoint_20260909"))
from local_counts import LocalCounts, boundary_kind, edge_record


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def key(row):
    return tuple(map(tuple, row["detectors"])), int(row["logical"])


def sector(edge):
    assert edge[0], "Pure-logical components are outside this certificate"
    kinds = {boundary_kind(point) for point in edge[0]}
    assert len(kinds) == 1
    return next(iter(kinds))


def canonical(parts):
    """Group physical-catalog components, preserving each sector's full output."""
    detector_sets = [set(), set()]
    logical = [0, 0]
    for edge in parts:
        css = sector(edge)
        detector_sets[css].symmetric_difference_update(edge[0])
        logical[css] ^= int(edge[1])
    out = []
    for css in range(2):
        points = tuple(sorted(detector_sets[css]))
        assert len(points) <= 2
        if points:
            out.append((points, logical[css]))
        else:
            assert logical[css] == 0
    assert len(out) <= 2
    return tuple(sorted(out))


class CanonicalCounts(LocalCounts):
    def __init__(self, distance):
        super().__init__(distance)
        self.canonical_cache = {}

    def gate_events(self, gate, type_key):
        if gate not in self.canonical_cache:
            kind, original = super().gate_events(gate, type_key)
            regrouped = Counter()
            for parts, count in original.items():
                regrouped[canonical(parts)] += count
            self.canonical_cache[gate] = kind, regrouped
        return self.canonical_cache[gate]


def ranks(edges):
    """Two pivot orders on full detector--logical columns, not detectors only."""
    points = sorted({point for edge in edges for point in edge[0]})
    index = {point: j for j, point in enumerate(points)}
    columns = [sum(1 << index[p] for p in e[0]) ^ (int(e[1]) << len(points))
               for e in edges]
    high, low = {}, {}
    for value in columns:
        x = value
        while x:
            pivot = x.bit_length() - 1
            if pivot in high:
                x ^= high[pivot]
            else:
                high[pivot] = x
                break
        x = value
        while x:
            pivot = x & -x
            if pivot in low:
                x ^= low[pivot]
            else:
                low[pivot] = x
                break
    assert len(high) == len(low)
    return len(high)


def star_record(cause, effects):
    z = sorted(e for e in effects if sector(e) == 0)
    return dict(cause=edge_record(cause), cause_sector="Z" if sector(cause) == 0 else "X",
                effects=[edge_record(e) for e in sorted(effects)],
                Z_effects=[edge_record(e) for e in z], Z_rank=ranks(z))


def summarize(stars):
    result = {}
    for css, name in [(0, "Z"), (1, "X")]:
        selected = [(cause, effects) for cause, effects in sorted(stars.items())
                    if sector(cause) == css]
        values = [ranks([edge for edge in effects if sector(edge) == 0])
                  for _, effects in selected]
        maximum = max(values, default=0)
        achievers = [j for j, value in enumerate(values) if value == maximum]
        result[name] = dict(causes=len(selected), max_Z_rank=maximum,
                            histogram=dict(sorted(Counter(values).items())),
                            achieving_count=len(achievers),
                            achieving_star=star_record(*selected[achievers[0]]) if achievers else None)
    return result


def compact_summary(stars):
    return {name: {field: row[field] for field in ["causes", "max_Z_rank", "achieving_count"]}
            for name, row in summarize(stars).items()}


def local_stars(counts, centers):
    stars = {}
    for point in centers:
        data = counts.incident([point])
        for cause in data["marginal"]:
            assert point in cause[0]
            effects = {b if a == cause else a for a, b in data["shared"]
                       if a == cause or b == cause}
            assert cause not in effects
            if cause in stars:
                assert stars[cause] == effects
            else:
                stars[cause] = effects
    return stars


def full_stars(circuit_path):
    """Independent Stim event parsing and detector-ID sector regrouping."""
    circuit = stim.Circuit(circuit_path.read_text(encoding="utf-8"))
    coords = {i: tuple(map(int, p)) for i, p in circuit.get_detector_coordinates().items()}
    result = {"original": defaultdict(set), "canonical": defaultdict(set)}
    component_counts = {name: Counter() for name in result}
    atoms = 0
    for op in circuit.detector_error_model(decompose_errors=True).flattened():
        if op.type != "error":
            continue
        atoms += 1
        target_parts = [[]]
        for target in op.targets_copy():
            if target.is_separator():
                target_parts.append([])
            else:
                target_parts[-1].append(target)
        original = []
        can_detectors = [set(), set()]
        can_logical = [0, 0]
        for targets in target_parts:
            detectors = [t.val for t in targets if t.is_relative_detector_id()]
            logical = sum(t.val == 0 for t in targets if t.is_logical_observable_id()) % 2
            assert all(t.val == 0 for t in targets if t.is_logical_observable_id())
            if not detectors:
                assert logical == 0
                continue
            edge = tuple(sorted(coords[i] for i in detectors)), logical
            assert len(edge[0]) <= 2
            css = sector(edge)
            original.append(edge)
            for detector in detectors:
                if detector in can_detectors[css]:
                    can_detectors[css].remove(detector)
                else:
                    can_detectors[css].add(detector)
            can_logical[css] ^= logical
        canonical_parts = []
        for css in range(2):
            assert len(can_detectors[css]) <= 2
            if can_detectors[css]:
                canonical_parts.append((tuple(sorted(coords[i] for i in can_detectors[css])),
                                        can_logical[css]))
            else:
                assert not can_logical[css]
        assert len(original) == len(set(original))
        for name, parts in [("original", original), ("canonical", canonical_parts)]:
            component_counts[name][len(parts)] += 1
            for cause in parts:
                result[name][cause].update(effect for effect in parts if effect != cause)
    return result, dict(atoms=atoms, detectors=len(coords),
                        component_count_histograms={k: dict(v) for k, v in component_counts.items()}), coords


def center_map(point, distance):
    mapped = []
    for coordinate in point[:2]:
        if coordinate < 6:
            mapped.append(coordinate)
        elif 2 * distance - coordinate < 6:
            mapped.append(42 - (2 * distance - coordinate))
        else:
            mapped.append(6 if coordinate % 4 == 2 else 8)
    t = point[2]
    mapped.append(t if t < 4 else 21 - (distance - t) if t >= distance - 2 else 4)
    return tuple(mapped)


def translate(edge, shift):
    return tuple(sorted(tuple(point[i] + shift[i] for i in range(3)) for point in edge[0])), edge[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    assert output.is_relative_to(ROOT) and not output.exists(), output
    start = time.perf_counter()
    inputs = [Path(__file__), ROOT / "runs/graph_counts_checkpoint_20260909/local_counts.py",
              ROOT / "runs/local_catalog_checkpoint_20260909/catalog.py",
              ROOT / "runs/local_catalog_20260909/catalog.json",
              ROOT / "runs/reweighting_bound_20260910/stars.json",
              ROOT / "runs/physical_low_noise_20260909/d21/audit.npz"]
    with np.load(inputs[-1]) as archive:
        coords = np.asarray(archive["detector_coords"], dtype=int)
    axes, times = {0, 2, 4, 6, 8, 38, 40, 42}, {0, 1, 2, 3, 4, 19, 20, 21}
    centers = sorted(tuple(map(int, point)) for point in coords
                     if point[0] in axes and point[1] in axes and point[2] in times)
    assert len(centers) == 336
    prototypes = {}
    for name, cls in [("original", LocalCounts), ("canonical", CanonicalCounts)]:
        prototypes[name] = local_stars(cls(21), centers)
        print(json.dumps(dict(stage="prototypes", representation=name,
                              stars=len(prototypes[name]), summary=compact_summary(prototypes[name]))), flush=True)
    old_stars = {key(row["cause"]): {key(e) for e in row["effects"]}
                 for row in read(inputs[-2])["records"]}
    assert prototypes["original"] == old_stars
    assert len(prototypes["original"]) == 2036
    assert max(v["max_Z_rank"] for v in summarize(prototypes["original"]).values()) == 10
    assert set(prototypes["original"]) == set(prototypes["canonical"])
    assert summarize(prototypes["canonical"])["Z"]["max_Z_rank"] == 0

    full_checks = []
    for distance in [5, 21]:
        path = ROOT / f"runs/physical_low_noise_20260909/d{distance}/tagged.stim"
        inputs.append(path)
        stars, metadata, full_coords = full_stars(path)
        assert set(stars["original"]) == set(stars["canonical"])
        check = dict(distance=distance, metadata=metadata, representations={})
        for name, cls in [("original", LocalCounts), ("canonical", CanonicalCounts)]:
            if distance == 5:
                direct = local_stars(cls(5), sorted(full_coords.values()))
                assert direct == stars[name], (distance, name, "full local/source mismatch")
            else:
                for cause, effects in stars[name].items():
                    point = cause[0][0]
                    mapped = center_map(point, distance)
                    shift = tuple(a - b for a, b in zip(mapped, point))
                    translated = translate(cause, shift)
                    assert translated in prototypes[name], (name, cause, "missing prototype")
                    assert {translate(e, shift) for e in effects} == prototypes[name][translated], (name, cause)
            check["representations"][name] = summarize(stars[name])
            if name == "canonical":
                assert check["representations"][name]["Z"]["max_Z_rank"] == 0
        check["d5_complete_local_equal_full_dem"] = distance == 5
        check["all_full_stars_translate_to_prototypes"] = distance == 21
        full_checks.append(check)
        print(json.dumps(dict(stage="full_graph", distance=distance,
                              causes={name: len(value) for name, value in stars.items()})), flush=True)

    result = dict(status="PASS", elapsed_seconds=time.perf_counter() - start,
                  python=sys.version, stim_version=stim.__version__,
                  inputs_sha256={str(path.relative_to(ROOT)).replace("\\", "/"):
                                 hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
                  centers=[list(p) for p in centers],
                  summaries={name: summarize(value) for name, value in prototypes.items()},
                  prototypes={name: [star_record(cause, effects) for cause, effects in sorted(value.items())]
                              for name, value in prototypes.items()}, full_checks=full_checks,
                  original_archive_reproduced_exactly=True,
                  scope="Finite rank certificates and d5/d21 source-versus-DEM controls. Arbitrary odd distance additionally requires the inherited source-box/type-translation proof; no risk data or decoder algorithm guarantee is inferred from finite checks alone.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(status="PASS", seconds=result["elapsed_seconds"],
                          summary={name: compact_summary(value) for name, value in prototypes.items()},
                          output=str(output))), flush=True)


if __name__ == "__main__":
    main()
