"""R1 independent set-algebra and source-box checks; no project imports.

Raw catalog responses are checked by a fresh bit-parallel Pauli-frame propagation
on the archived representative circuit. Multi-distance checks below are finite
diagnostics; the all-distance conclusion needs the analytic type/source argument.
"""
from __future__ import annotations
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
import hashlib
import json
import time

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / 'paper/certificates/00_local_catalog_20260909_catalog.json'
DATA = json.loads(CATALOG.read_text(encoding='utf-8'))
TYPES = DATA['types']
BY_KEY = {item['key']: item for item in TYPES}
assert len(BY_KEY) == len(TYPES)


def sector(point):
    return ((point[0] - point[1]) // 2) % 2


def axis(a, n):
    if a < 4:
        return f'L{a}'
    if n - a < 4:
        return f'R{n-a}'
    return f'B{a%4}'


def role(x, y, n):
    if not (0 <= x <= n and 0 <= y <= n):
        return None
    if x % 2 and y % 2:
        return 'D'
    if x % 2 or y % 2:
        return None
    k = sector((x, y))
    if (k == 1 and x in (0, n)) or (k == 0 and y in (0, n)):
        return None
    return 'X' if k else 'Z'


def temporal(r, d):
    return ('first' if r == 0 else 'second' if r == 1 else
            'last' if r == d-1 else 'penultimate' if r == d-2 else 'bulk')


def edge(points, label=0):
    return (frozenset(map(tuple, points)), label)


def translate(output, x, y, r):
    points, label = output
    return edge(((a+x, b+y, t+r) for a, b, t in points), label)


def local_sources(d, cause):
    """Enumerate every location in spatial response-box intersection.

    Include deliberately broader temporal candidates and initial/readout menus,
    so the checks do not assume the manuscript's sharper time exclusions.
    """
    points, _ = cause
    xl = max(p[0]-2 for p in points)
    xr = min(p[0]+2 for p in points)
    yl = max(p[1]-2 for p in points)
    yr = min(p[1]+2 for p in points)
    tl = max(0, min(p[2] for p in points)-2)
    tr = min(d-1, max(p[2] for p in points))
    for x in range(max(0, xl), min(2*d, xr)+1):
        for y in range(max(0, yl), min(2*d, yr)+1):
            who = role(x, y, 2*d)
            if who is None:
                continue
            menus = []
            for r in range(tl, tr+1):
                for phase in ('data_idle', 'h_begin', 'h_end', 'pre_mr', 'post_mr',
                              'cx0', 'cx1', 'cx2', 'cx3'):
                    menus.append((phase, temporal(r, d), r))
            menus += [('initial_reset', 'initial', 0), ('data_readout', 'readout', d)]
            for phase, temp, r in menus:
                key = '|'.join((phase, temp, who, axis(x, 2*d), axis(y, 2*d)))
                item = BY_KEY.get(key)
                if item is None:
                    continue
                # Check validity of translated physical targets independently.
                ax, ay = item['anchor']
                targets = [(a-ax+x, b-ay+y) for a, b in item['targets']]
                assert all(role(a, b, 2*d) is not None for a, b in targets)
                for code, row in enumerate(item['rows'][1:], 1):
                    parts = tuple(translate(p, x, y, r) for p in row['parts'])
                    yield key, (x, y, r), code, parts, translate(row['raw'], x, y, r)


def effects(d, cause, canonical=False):
    output = set()
    source_count = 0
    source_types = set()
    for key, anchor, code, parts, raw in local_sources(d, cause):
        if canonical:
            pts, label = raw
            parts = tuple(edge([p for p in pts if sector(p) == k], label if k == 0 else 0)
                          for k in (0, 1))
            parts = tuple(p for p in parts if p[0] or p[1])
        if cause in parts:
            source_count += 1
            source_types.add(key)
            output.update(p for p in parts if p != cause)
    return output, source_count, source_types


def h(s, m):
    return s-sum(min(2, max(0, s-2-3*j)) for j in range(m))


def replay_split(raw):
    """Re-express the pinned C++ helper using sets and ordered candidate IDs."""
    singleton_ids = [i for i in range(1, len(raw)) if len(raw[i][0]) == 1]
    covered = frozenset().union(*(raw[i][0] for i in singleton_ids))
    pair_ids = [i for i in range(1, len(raw))
                if len(raw[i][0]) == 2 and raw[i][0]-covered]
    answer = []
    for i, (goal, label) in enumerate(raw):
        if not goal:
            assert label == 0
            answer.append(frozenset())
            continue
        if i in singleton_ids or i in pair_ids:
            answer.append(frozenset((raw[i],)))
            continue
        chosen = []
        if goal-covered:
            for j in pair_ids:
                if raw[j][0] <= goal and not goal-(covered | raw[j][0]):
                    chosen = [j]
                    break
            if not chosen:
                for j, k in combinations(pair_ids, 2):
                    if not raw[j][0] & raw[k][0] and not goal-(covered | raw[j][0] | raw[k][0]):
                        chosen = [j, k]
                        break
            assert chosen, ('unexpected hypergraph fallback', i)
        remain = set(goal)
        for j in chosen:
            remain.difference_update(raw[j][0])
        for j in singleton_ids:
            if raw[j][0] <= remain:
                chosen.append(j)
                remain.difference_update(raw[j][0])
        assert not remain
        answer.append(frozenset(raw[j] for j in chosen))
    return answer


def independent_forward_basis():
    """Fresh forward Clifford frame implementation, no project imports.

    Each bit in x/z is a separate deterministic single-basis injection. Ordinary
    stochastic noise is ignored; only the selected Pauli is injected per shot.
    """
    import stim
    circuit_path = ROOT/'runs/physical_low_noise_20260909/d21/tagged.stim'
    circuit = stim.Circuit(circuit_path.read_text(encoding='utf-8'))
    coordinates = circuit.get_final_qubit_coordinates()
    detector_id = {tuple(map(int, value)): key
                   for key, value in circuit.get_detector_coordinates().items()}
    expected = [0]*(circuit.num_detectors+1)
    injections = defaultdict(list)
    shot = 0
    for item in TYPES:
        count = {0: 1, 1: 2, 2: 4}[item['kind']]
        for basis in range(count):
            mask = 1 << shot
            slot = 0 if item['kind'] == 0 else basis//2
            pauli = 'X' if item['kind'] == 0 or basis%2 else 'Z'
            injections[item['representative_group']].append((slot, pauli, mask, item['targets']))
            pts, label = translate(item['rows'][1 << basis]['raw'], *item['anchor'], item['round'])
            for point in pts:
                expected[detector_id[point]] ^= mask
            if label:
                expected[-1] ^= mask
            shot += 1
    xs, zs = [0]*circuit.num_qubits, [0]*circuit.num_qubits
    records, observed = [], []
    logical = 0
    injections_applied = 0
    for operation in circuit:
        name = operation.name
        targets = operation.targets_copy()
        values = [t.value for t in targets]
        if name == 'H':
            for q in values:
                xs[q], zs[q] = zs[q], xs[q]
        elif name == 'CX':
            for control, target in zip(values[::2], values[1::2]):
                xs[target] ^= xs[control]
                zs[control] ^= zs[target]
        elif name == 'R':
            for q in values:
                xs[q] = zs[q] = 0
        elif name in ('MR', 'M'):
            for q in values:
                records.append(xs[q])
                xs[q] = zs[q] = 0
        elif name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
            value = 0
            for target in targets:
                assert target.is_measurement_record_target
                value ^= records[len(records)+target.value]
            if name == 'DETECTOR':
                observed.append(value)
            else:
                assert operation.gate_args_copy() == [0.0]
                logical ^= value
        elif name in ('X_ERROR', 'DEPOLARIZE1', 'DEPOLARIZE2'):
            assert operation.tag.startswith('g')
            group = int(operation.tag[1:])
            for slot, pauli, mask, requested_targets in injections.get(group, ()):
                assert [list(map(int, coordinates[q])) for q in values] == requested_targets
                if pauli == 'X':
                    xs[values[slot]] ^= mask
                else:
                    zs[values[slot]] ^= mask
                injections_applied += 1
        else:
            assert name in ('TICK', 'QUBIT_COORDS')
    observed.append(logical)
    assert observed == expected
    assert injections_applied == shot
    return dict(stim_version=stim.__version__, representative_types=len(TYPES),
                independent_basis_injections=shot, all_output_bits_equal=True,
                circuit_sha256=hashlib.sha256(circuit_path.read_bytes()).hexdigest())


def main(output):
    started = time.perf_counter()
    forward = independent_forward_basis()
    occurrences = options = 0
    stencils = [set(), set()]
    projected_spaces = defaultdict(int)
    same_anchor_parts = defaultdict(set)
    for item in TYPES:
        index = (tuple(item['anchor']), item['temporal'])
        for row in item['rows']:
            same_anchor_parts[index].update(edge(*p) for p in row['parts'])
    raw_z_classes = defaultdict(int)
    # Recompute every local identity directly from recorded vectors.
    for item in TYPES:
        x, y = item['anchor']
        r = item['round']
        rows = item['rows']
        assert len(rows) == {0: 2, 1: 4, 2: 16}[item['kind']]
        raw_table = [edge(*row['raw']) for row in rows]
        replayed = replay_split(raw_table)
        assert all(parts == frozenset(edge(*p) for p in row['parts'])
                   for parts, row in zip(replayed, rows))
        spaces = [set(), set()]
        all_responses = set()
        for code, row in enumerate(rows):
            raw, label = translate(row['raw'], x, y, r)
            parts = [translate(p, x, y, r) for p in row['parts']]
            assert len(set(parts)) == len(parts)
            joined, logical = set(), 0
            for pts, bit in parts:
                assert 1 <= len(pts) <= 2
                ks = {sector(p) for p in pts}
                assert len(ks) == 1
                k = next(iter(ks))
                assert not (k == 1 and bit)
                joined.symmetric_difference_update(pts)
                logical ^= bit
                if len(pts) == 2:
                    a, b = sorted(pts)
                    displacement = tuple(b[i]-a[i] for i in range(3))
                    stencils[k].add(displacement)
                    if k == 0:
                        assert abs(a[1]-b[1]) <= 2 and bit == 0
                elif k == 0:
                    a = next(iter(pts))
                    assert (a[1], bit) in ((2, 1), (40, 0))
                if code:
                    occurrences += 1
            assert joined == raw and logical == label
            assert raw or label == 0
            # Ordered binary basis is a checkable algebraic premise.
            basis_pts, basis_label = set(), 0
            for b in range((len(rows)-1).bit_length()):
                if code & (1 << b):
                    pts, bit = translate(rows[1 << b]['raw'], x, y, r)
                    basis_pts.symmetric_difference_update(pts)
                    basis_label ^= bit
            assert basis_pts == raw and basis_label == label
            all_responses.add(raw)
            if code:
                projected_z = edge([p for p in row['raw'][0]
                                    if sector((p[0]+x, p[1]+y)) == 0], label)
                if not projected_z[0]:
                    assert projected_z[1] == 0
                    raw_z_classes['empty'] += 1
                elif projected_z in {edge(*p) for p in row['parts']}:
                    raw_z_classes['own_single_edge'] += 1
                else:
                    assert projected_z in same_anchor_parts[(tuple(item['anchor']), item['temporal'])]
                    raw_z_classes['same_anchor_other_source'] += 1
            for k in (0, 1):
                projected = frozenset(p for p in raw if sector(p) == k)
                assert len(projected) <= 2
                spaces[k].add(projected)
            options += bool(code)
        if item['kind']:
            assert all(a | b in all_responses for a, b in product(*spaces))
        for k in (0, 1):
            projected_spaces[(k, len(spaces[k]))] += 1
    # Non-overlap source-box translations and cell algebra across finite examples.
    records = []
    for d in (7, 13, 19, 25, 31):
        m = (d-1)//3
        r = d-1
        cells = []
        zero = set()
        canonical_zero = set()
        for j in range(m):
            x, y = 2*(m-j), 4+6*j
            a, b, u, v = ((x+2, y-2, r), (x, y, r+1),
                          (x+2, y, r), (x, y+2, r))
            A, B, C, D, E = ((x-2, y+2, r), (x, y, r), (x+2, y+2, r-1),
                             (x, y, r+1), (x+2, y+2, r))
            F = None if j == m-1 else (x, y+4, r)
            G, H = a, (x+4, y, r)
            named = dict(A=A, B=B, C=C, D=D, E=E, F=F, G=G, H=H)
            def expected(names):
                return {edge([named[c] for c in n if named[c] is not None]) for n in names}
            nine = expected(('AB', 'AC', 'BD', 'BC', 'BE', 'DE', 'CF', 'EF', 'CE'))
            thirteen = nine | expected(('BG', 'DG', 'DH', 'EH'))
            raw_effects, source_count, _ = effects(d, edge((u, v)))
            can_effects, can_count, _ = effects(d, edge((u, v)), True)
            z_effects, z_count, _ = effects(d, edge((a, b)))
            assert raw_effects == nine, (d, j, raw_effects ^ nine)
            assert can_effects == thirteen, (d, j, can_effects ^ thirteen)
            assert z_effects == {edge((u,)), edge((v,))}, (d, j, z_effects)
            assert edge((a, b)) not in nine and edge((a, b)) in thirteen
            zero |= nine
            canonical_zero |= thirteen
            # Reconstruct the chain fault's raw YZ response (binary code 7).
            key = '|'.join(('cx1', 'last', 'Z', axis(x, 2*d), axis(y, 2*d)))
            assert translate(BY_KEY[key]['rows'][7]['raw'], x, y, r) == edge((a, b, u, v))
            cells.append(dict(index=j, original_source_options=source_count,
                              canonical_source_options=can_count, z_source_options=z_count))
        for pts, label in zero:
            heights = [h(p[1]//2, m) for p in pts]
            if len(pts) == 1:
                heights.append(h(d, m))
            assert len(set(heights)) == 1 and label == 0
        assert h(d, m)-h(0, m) == m+1
        # Monotone 1-Lipschitz height proves all other Z-stencil bounds globally.
        assert all(0 <= h(s+1, m)-h(s, m) <= 1 for s in range(d))
        terminals = [(2*(m-j)+2, 2+6*j, r) for j in range(m)]
        terminals += [(2*(m-j), 4+6*j, r+1) for j in range(m)]
        terminals += [(2*(m-j)+2, 4+6*j, r) for j in range(m)]
        terminals += [(2*(m-j), 6+6*j, r) for j in range(m)]
        induced = set()
        for aa, bb in combinations(terminals, 2):
            if sector(aa) != sector(bb):
                continue
            first, second = sorted((aa, bb))
            displacement = tuple(second[k]-first[k] for k in range(3))
            if displacement not in stencils[sector(aa)]:
                continue
            candidate = edge((aa, bb))
            if any(candidate in parts for _, _, _, parts, _ in local_sources(d, candidate)):
                induced.add(candidate)
        wanted = {edge((terminals[j], terminals[m+j])) for j in range(m)}
        wanted |= {edge((terminals[2*m+j], terminals[3*m+j])) for j in range(m)}
        assert induced == wanted
        records.append(dict(distance=d, m=m, cells=cells, initial_induced_edges=len(induced),
                            original_zero_edges=len(zero), canonical_zero_edges=len(canonical_zero)))
    result = dict(status='PASS', catalog_sha256=hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  types=len(TYPES), nonidentity_options=options, component_occurrences=occurrences,
                  raw_z_classes=dict(raw_z_classes),
                  independent_forward_basis=forward,
                  stencils={str(k): sorted(s) for k, s in enumerate(stencils)}, records=records,
                  seconds=time.perf_counter()-started,
                  scope='Fresh finite representative Clifford basis propagation plus independent '
                        'algebra/source-box checks; not an all-distance numerical proof, no risk sampling.')
    with output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ('status', 'types', 'nonidentity_options', 'component_occurrences', 'seconds')}))


if __name__ == '__main__':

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
