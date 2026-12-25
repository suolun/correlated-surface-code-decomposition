"""Check the complete symbolic type domain and actual representative placement.

Adapted from runs/local_catalog_checkpoint_20260909/verify.py,
independent_domain() (lines 15--62), and placement_check.py. The type-domain
enumeration is unchanged in substance. Placement now finds instructions from
their g<ID> tags instead of importing the historical groups.json table, and
also checks noise kinds, ordered physical targets, and membership in the
adjacent ideal gate's ordered targets. Original scripts and
their byte hashes accompany the reviewer capsule as provenance only.

This finite check does not replace the analytic locality/type/source-box
arguments in Supplementary S2 and creates no physical samples.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
import time

import stim

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "paper/certificates/00_local_catalog_20260909_catalog.json"
CIRCUIT = ROOT / "runs/physical_low_noise_20260909/d21/tagged.stim"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_domain():
    axes, axis_cases = [], []
    for left, right, residue in product(range(5), range(5), range(4)):
        if left < 4 and right < 4:
            reason = "both exact requires N=left+right<=6<10"
        elif left < 4 and residue != left % 4:
            reason = "exact left residue inconsistent"
        elif right < 4 and residue != (2-right) % 4:
            reason = "exact right residue inconsistent with N mod4=2"
        else:
            reason = None
        axis_cases.append(dict(left=left, right=right, residue=residue,
                               feasible=reason is None, reason=reason))
        if reason is None:
            a = (left if left < 4 else 42-right if right < 4 else
                 next(a for a in range(4, 8) if a % 4 == residue))
            label = ("L"+str(left) if left < 4 else "R"+str(right)
                     if right < 4 else "B"+str(residue))
            axes.append((a, label))
    assert len(axes) == 12
    time_cases, times = [], []
    labels = {(0, 2): "first", (1, 2): "second", (2, 2): "bulk",
              (2, 1): "penultimate", (2, 0): "last"}
    for before, after in product(range(3), repeat=2):
        feasible = not (before < 2 and after < 2)
        time_cases.append(dict(before=before, after=after, feasible=feasible,
                               reason=None if feasible else
                               "R=before+after+1<=3<5"))
        if feasible:
            times.append((before if before < 2 else 20-after
                          if after < 2 else 2, labels[before, after]))
    assert len(times) == 5
    types = {}

    def add(phase, temporal, r, role, x, lx, y, ly, targets, kind):
        key = "|".join([phase, temporal, role, lx, ly])
        assert key not in types
        types[key] = dict(anchor=[x, y], round=r,
                          targets=[list(t) for t in targets], kind=kind)

    sites = Counter()
    for (x, lx), (y, ly) in product(axes, repeat=2):
        if x % 2 and y % 2:
            role = "D"
        elif not x % 2 and not y % 2:
            role = "X" if (x-y) % 4 == 2 else "Z"
            if ((role == "X" and x in [0, 42]) or
                    (role == "Z" and y in [0, 42])):
                continue
        else:
            continue
        sites[role] += 1
        add("initial_reset", "initial", 0, role, x, lx, y, ly, [(x, y)], 0)
        if role == "D":
            add("data_readout", "readout", 21, role, x, lx, y, ly, [(x, y)], 0)
            for r, temporal in times:
                add("data_idle", temporal, r, role, x, lx, y, ly, [(x, y)], 1)
        else:
            for r, temporal in times:
                for phase in ["pre_mr", "post_mr"]:
                    add(phase, temporal, r, role, x, lx, y, ly, [(x, y)], 0)
                if role == "X":
                    for phase in ["h_begin", "h_end"]:
                        add(phase, temporal, r, role, x, lx, y, ly, [(x, y)], 1)
                for layer in range(4):
                    u, v = 1-2*(layer % 2), 1-2*(layer//2)
                    dx, dy = (u, v) if role == "X" else (v, u)
                    q = (x+dx, y+dy)
                    if not (0 < q[0] < 42 and 0 < q[1] < 42):
                        continue
                    targets = [(x, y), q] if role == "X" else [q, (x, y)]
                    add("cx"+str(layer), temporal, r, role, x, lx, y, ly,
                        targets, 2)
    return types, dict(axis_descriptor_cases=axis_cases,
                       time_descriptor_cases=time_cases,
                       spatial_site_types=dict(sites))


def verify_placement(catalog):
    circuit = stim.Circuit(CIRCUIT.read_text(encoding="utf-8"))
    ops = list(circuit)
    coordinates = circuit.get_final_qubit_coordinates()
    noise = {"X_ERROR", "DEPOLARIZE1", "DEPOLARIZE2"}
    previous, ticks = [], []
    following = [None]*len(ops)
    tag_to_index = {}
    tick, last = 0, None
    for i, op in enumerate(ops):
        previous.append(last)
        ticks.append(tick)
        if op.name in noise:
            assert op.tag == "g"+str(len(tag_to_index)), (i, op.tag)
            assert op.tag not in tag_to_index
            tag_to_index[op.tag] = i
        else:
            last = i
        if op.name == "TICK":
            tick += 1
    last = None
    for i in range(len(ops)-1, -1, -1):
        following[i] = last
        if ops[i].name not in noise:
            last = i
    assert tick == 147
    records = []
    for item in catalog:
        tag = "g"+str(item["representative_group"])
        i = tag_to_index[tag]
        op, phase, r = ops[i], item["phase"], item["round"]
        expected = (0 if phase == "initial_reset" else
                    147 if phase == "data_readout" else
                    7*(r+1) if phase in ["pre_mr", "post_mr"] else
                    7*r+6 if phase == "h_end" else
                    7*r+int(phase[-1])+2 if phase.startswith("cx") else 7*r+1)
        assert ticks[i] == expected, item["key"]
        assert op.name == {0: "X_ERROR", 1: "DEPOLARIZE1", 2: "DEPOLARIZE2"}[item["kind"]]
        targets = [list(map(int, coordinates[t.value])) for t in op.targets_copy()]
        assert targets == item["targets"], (item["key"], targets)
        before = ops[previous[i]] if previous[i] is not None else None
        after = ops[following[i]] if following[i] is not None else None
        previous_name = before.name if before is not None else None
        following_name = after.name if after is not None else None
        parent = None
        if phase == "initial_reset":
            assert previous_name == "R"
            parent = before
        elif phase == "data_readout":
            assert following_name == "M"
            parent = after
        elif phase == "pre_mr":
            assert previous_name == "TICK" and following_name == "MR"
            parent = after
        elif phase == "post_mr":
            assert previous_name == "MR"
            parent = before
        elif phase in ["h_begin", "h_end"]:
            assert previous_name == "H"
            parent = before
        elif phase == "data_idle":
            assert previous_name == "TICK" and following_name == "H"
        else:
            assert phase.startswith("cx") and previous_name == "CX"
            parent = before
        if parent is not None:
            noise_qubits = [t.value for t in op.targets_copy()]
            gate_qubits = [t.value for t in parent.targets_copy()]
            if parent.name == "CX":
                assert len(gate_qubits) % 2 == 0
                present = len(noise_qubits) == 2 and any(
                    noise_qubits == gate_qubits[j:j+2]
                    for j in range(0, len(gate_qubits), 2))
            else:
                present = len(noise_qubits) == 1 and noise_qubits[0] in gate_qubits
            assert present, ("parent_gate_targets", item["key"], parent.name,
                             noise_qubits)
        records.append(dict(key=item["key"], group=item["representative_group"],
                            instruction=i, ticks=ticks[i],
                            previous_nonnoise=previous_name, next_nonnoise=following_name,
                            ordered_targets=targets,
                            parent_instruction=(previous[i] if parent is before else
                                                following[i]) if parent is not None else None,
                            parent_targets_match=True if parent is not None else None))
    return records, len(tag_to_index)


def main(output):
    started = time.perf_counter()
    if not __debug__:
        raise RuntimeError("Checks require assertions: do not run Python with -O.")
    if stim.__version__ != "1.16.0":
        raise RuntimeError("The representative circuit contract pins Stim 1.16.0.")
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    assert data["representative_distance"] == 21
    catalog = data["types"]
    domain, certificate = independent_domain()
    keys = [item["key"] for item in catalog]
    assert len(keys) == len(set(keys)) == len(domain) == 1036
    assert set(keys) == set(domain)
    for item in catalog:
        for field, value in domain[item["key"]].items():
            assert item[field] == value, (item["key"], field)
        assert item["key"].split("|")[:3] == [item["phase"], item["temporal"], item["role"]]
        assert len(item["rows"]) == {0: 2, 1: 4, 2: 16}[item["kind"]]
    options = sum(len(item["rows"])-1 for item in catalog)
    assert options == 7236
    records, locations = verify_placement(catalog)
    result = dict(status="PASS", python=platform.python_version(),
                  stim_version=stim.__version__, types=len(domain),
                  nonidentity_options=options, representative_placements=len(records),
                  actual_tagged_noise_locations=locations,
                  inputs={str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p)
                          for p in [CATALOG, CIRCUIT]},
                  script_sha256=sha256(Path(__file__)),
                  source_functions=["runs/local_catalog_checkpoint_20260909/verify.py:independent_domain",
                                    "runs/local_catalog_checkpoint_20260909/placement_check.py"],
                  coverage=certificate, placement=records,
                  seconds=time.perf_counter()-started,
                  scope="Finite symbolic domain and actual representative stage/target checks; "
                        "not an all-distance numerical proof or a physical risk experiment.")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k: result[k] for k in ["status", "types", "nonidentity_options",
                                           "representative_placements", "seconds"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if (not output.is_relative_to(ROOT) or output == ROOT or
            output.relative_to(ROOT).parts[0] == "reference"):
        parser.error("Output must be capsule/project-local and outside frozen reference/.")
    if output.exists():
        parser.error("Output already exists; choose a fresh path.")
    output.parent.mkdir(parents=True, exist_ok=True)
    main(output)
