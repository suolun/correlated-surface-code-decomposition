"""Exact finite DEM representation contracts; not a physical fault decoder.

Separators split suggested graph components of ONE Bernoulli event. Fractions
refer to the input double exactly, unless an explicit rational model is supplied.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import reduce
from operator import xor
import math
import stim


def full_mask(components):
    return reduce(xor, components, 0)


def read_events(dem):
    events = []
    for op in dem.flattened():
        if op.type != 'error':
            continue
        parts = [0]
        for t in op.targets_copy():
            if t.is_separator():
                parts.append(0)
            elif t.is_relative_detector_id():
                parts[-1] ^= 1 << t.val
            elif t.is_logical_observable_id():
                parts[-1] ^= 1 << (dem.num_detectors+t.val)
        events.append((F.from_float(op.args_copy()[0]), tuple(sorted(parts))))
    return events


def aggregate_events(events, mode):
    if mode not in ('same_decomposition', 'full_shortest', 'full_longest'):
        raise ValueError('Unknown representation')
    groups = defaultdict(list)
    for p, parts in events:
        key = tuple(sorted(parts)) if mode == 'same_decomposition' else full_mask(parts)
        if mode != 'same_decomposition' and key == 0:
            continue  # An invisible whole event has no effect on the output law.
        groups[key].append((p, tuple(sorted(parts))))
    result = []
    for _, rows in sorted(groups.items()):
        p = (1-math.prod(1-2*r[0] for r in rows))/2
        choices = sorted(set(r[1] for r in rows), key=lambda c:(len(c), c))
        parts = choices[-1] if mode == 'full_longest' else choices[0]
        result.append((p, parts))
    return result


def serialize_events(events, detectors, observables):
    lines = []; error = F(0)
    for p, parts in events:
        if not 0 <= p <= 1:
            raise ValueError('Each whole-event probability must be normalized')
        segments = []
        for mask in parts:
            if mask < 0 or mask >> (detectors+observables):
                raise ValueError('Output mask outside declared dimensions')
            segments.append(' '.join('D'+str(i) if i < detectors else 'L'+str(i-detectors)
                for i in range(detectors+observables) if (mask >> i)&1))
        q = float(p); error += abs(p-F.from_float(q))
        lines.append('error('+repr(q)+') '+' ^ '.join(segments))
    if detectors:
        lines.append('detector D'+str(detectors-1))
    if observables:
        lines.append('logical_observable L'+str(observables-1))
    return stim.DetectorErrorModel('\n'.join(lines)), error


def precise_dem_text(dem):
    """Preserve every probability double; Stim's str() can shorten decimals."""
    lines = []
    for op in dem.flattened():
        if op.type == 'error':
            lines.append('error('+repr(op.args_copy()[0])+') '+' '.join(map(str,op.targets_copy())))
        else:
            lines.append(str(op))
    return '\n'.join(lines)+'\n'


def exact_output_law(events, bits):
    """Small-output rational convolution; exponential in output dimension."""
    law = [F(0)]*(1 << bits); law[0] = F(1)
    for p, parts in events:
        mask = full_mask(parts)
        if not 0 <= p <= 1 or mask < 0 or mask >= len(law):
            raise ValueError('Invalid probability or output mask')
        law = [(1-p)*law[j]+p*law[j ^ mask] for j in range(len(law))]
    return law


def component_probabilities(events):
    """Parity marginals of graph components and shared-event parity masses.

The pair statistic matches the library's shared-mechanism aggregation; it is
not the complete probability that both edge parity variables equal one.
"""
    singles = defaultdict(list); pairs = defaultdict(list)
    for p, parts in events:
        if len(parts) != len(set(parts)):
            raise ValueError('Repeated component masks are outside this audit')
        for i, a in enumerate(parts):
            singles[a].append(p)
            for b in parts[i+1:]:
                pairs[tuple(sorted((a, b)))].append(p)
    parity = lambda ps:(1-math.prod(1-2*p for p in ps))/2
    return ({k:parity(v) for k,v in singles.items()}, {k:parity(v) for k,v in pairs.items()})
