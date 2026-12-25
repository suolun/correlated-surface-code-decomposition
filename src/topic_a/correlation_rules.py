"""Selected PyMatching 2.4.0 rules and exact small-terminal graph objectives.

This audits nonnegative single-logical-bit DEM graphs; it is not a new decoder
or a physical categorical posterior. Integer costs are half internal weights.
"""
from functools import lru_cache
from heapq import heappop, heappush
import math
import numpy as np
import pymatching


def correlation_rules(dem):
    if pymatching.__version__ != '2.4.0' or dem.num_observables != 1:
        raise ValueError('This audit requires PyMatching 2.4.0 and one observable')
    graph = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    n = dem.num_detectors
    edge_data = graph.edges()
    edges = [(int(u), n if v is None else int(v), int(0 in data['fault_ids'])) for u, v, data in edge_data]
    lookup = {tuple(sorted((u, v))): j for j, (u, v, _) in enumerate(edges)}
    weights = np.array([data['weight'] for _, _, data in edge_data])
    if np.any(weights < 0):
        raise ValueError('Only nonnegative graph weights are supported')
    marginal = np.zeros(len(edges))
    joint = {}
    for instruction in dem.flattened():
        if instruction.type != 'error':
            continue
        p = instruction.args_copy()[0]
        if p == 0:
            continue
        segments = [[]]
        for target in instruction.targets_copy():
            if target.is_separator():
                segments.append([])
            else:
                segments[-1].append(target)
        ids = []
        for segment in segments:
            detectors = [t.val for t in segment if t.is_relative_detector_id()]
            if not detectors and len(segments) == 1:
                continue  # The library ignores a standalone undetectable event.
            if len(detectors) not in (1, 2):
                raise ValueError('Every decomposed component needs one or two detectors')
            key = tuple(sorted(detectors if len(detectors) == 2 else detectors + [n]))
            j = lookup[key]
            label = sum(t.val == 0 for t in segment if t.is_logical_observable_id()) % 2
            if label != edges[j][2]:
                raise ValueError('Parallel edges with conflicting logical labels are outside this audit')
            ids.append(j)
        if len(ids) != len(set(ids)):
            raise ValueError('Repeated component edges are outside this audit')
        for j in ids:
            marginal[j] = marginal[j] * (1-p) + p * (1-marginal[j])
        for k, j in enumerate(ids):
            for i in ids[k+1:]:
                key = (min(i, j), max(i, j))
                old = joint.get(key, 0.)
                joint[key] = old * (1-p) + p * (1-old)
    probabilities = np.array([data['error_probability'] for _, _, data in edge_data])
    if not np.allclose(marginal, probabilities, rtol=2e-13, atol=1e-16):
        raise ValueError('Rebuilt marginal probabilities do not match the library')
    rules = []
    for (i, j), value in sorted(joint.items()):
        for cause, effect in [(i, j), (j, i)]:
            probability = min(.5, value / marginal[cause])
            rules.append((cause, effect, math.log((1-probability)/probability)))
    all_weights = weights.tolist() + [w for _, _, w in rules]
    scale = 1. if all(w == round(w) for w in all_weights) else ((1 << 24)-1) / max(all_weights)
    half = np.floor(weights*scale + .5).astype(np.int64)
    integer_rules = [(i, j, math.floor(w*scale + .5)) for i, j, w in rules]
    return dict(graph=graph, detectors=n, edges=edges, lookup=lookup, original_weights=weights,
                marginal=marginal, joint=joint, rules=rules, scale=scale, half_weights=half, integer_rules=integer_rules)


def selected_edge_ids(model, selected):
    return [model['lookup'][tuple(sorted((int(u), model['detectors'] if v == -1 else int(v))))] for u, v in selected]


def apply_rules(model, selected_ids):
    result = model['half_weights'].copy()
    selected = set(selected_ids)
    for cause, effect, weight in model['integer_rules']:
        if cause in selected:
            result[effect] = min(result[effect], weight)
    return result


def integer_graph(model, half_weights):
    graph = pymatching.Matching()
    for (u, v, logical), weight in zip(model['edges'], half_weights):
        kwargs = dict(fault_ids={0} if logical else set(), weight=int(weight))
        if v == model['detectors']:
            graph.add_boundary_edge(u, **kwargs)
        else:
            graph.add_edge(u, v, **kwargs)
    graph.ensure_num_fault_ids(1)
    return graph


def sector_tjoin_costs(num_nodes, edges, weights, terminals):
    """Exact integer minimum T-join costs in both logical parities.

    Pair terminal paths on the two-sheet graph, and allow an odd logical cycle.
    Exponential only in the number of terminals; intended as an audit baseline.
    """
    if any(int(w) != w or w < 0 for w in weights):
        raise ValueError('Nonnegative integer weights required')
    terminals = tuple(sorted(terminals))
    if len(terminals) % 2 or len(set(terminals)) != len(terminals):
        raise ValueError('T must contain distinct vertices and have even size')
    adjacency = [[] for _ in range(2*num_nodes)]
    for (u, v, label), weight in zip(edges, weights):
        if label not in (0, 1):
            raise ValueError('A single logical parity is required')
        for bit in (0, 1):
            a, b = 2*u+bit, 2*v+(bit ^ label)
            adjacency[a].append((b, int(weight)))
            adjacency[b].append((a, int(weight)))
    distances = {}
    odd_cycle = math.inf
    for u in range(num_nodes):
        dist = [math.inf] * (2*num_nodes)
        dist[2*u] = 0
        queue = [(0, 2*u)]
        while queue:
            value, a = heappop(queue)
            if value != dist[a]:
                continue
            for b, weight in adjacency[a]:
                candidate = value + weight
                if candidate < dist[b]:
                    dist[b] = candidate
                    heappush(queue, (candidate, b))
        odd_cycle = min(odd_cycle, dist[2*u+1])
        if u in terminals:
            distances[u] = dist
    @lru_cache(None)
    def paired(mask):
        if mask == 0:
            return (0, math.inf)
        i = (mask & -mask).bit_length()-1
        left = mask ^ (1 << i)
        result = [math.inf, math.inf]
        for j in range(i+1, len(terminals)):
            if left & (1 << j):
                rest = paired(left ^ (1 << j))
                for bit in (0, 1):
                    path = distances[terminals[i]][2*terminals[j]+bit]
                    for parity in (0, 1):
                        result[parity ^ bit] = min(result[parity ^ bit], rest[parity] + path)
        return tuple(result)
    value = paired((1 << len(terminals))-1)
    return tuple(None if math.isinf(x) else int(x) for x in (min(value[0], value[1]+odd_cycle), min(value[1], value[0]+odd_cycle)))
