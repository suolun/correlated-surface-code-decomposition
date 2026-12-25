"""Categorical Pauli faults in a restricted Clifford memory-circuit backend.

Independent gate locations, mutually exclusive outcomes within each location.
The DEM is a decoder input only, never the density of physical assignments.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
import hashlib
import json
import numpy as np
import stim

NOISE = {'X_ERROR','Y_ERROR','Z_ERROR','DEPOLARIZE1','DEPOLARIZE2','PAULI_CHANNEL_1'}
IDEAL = {'R','RX','M','MX','MR','MRX','H','CX','TICK','QUBIT_COORDS','DETECTOR','OBSERVABLE_INCLUDE'}


@dataclass(frozen=True)
class GateFault:
    instruction: int
    name: str
    targets: tuple[int, ...]
    paulis: tuple[str, ...]
    probabilities: tuple[F, ...]

    def record(self):
        return dict(instruction=self.instruction, name=self.name, targets=list(self.targets),
            paulis=list(self.paulis), probabilities=list(map(str,self.probabilities)))


class CircuitFaultModel:
    def __init__(self, circuit):
        self.circuit = circuit.flattened()
        self.instructions = list(self.circuit)
        self.groups = []
        for number, instruction in enumerate(self.instructions):
            name = instruction.name
            if name not in NOISE | IDEAL:
                raise ValueError(f'Unsupported memory-circuit operation: {name}')
            args = instruction.gate_args_copy()
            if name in {'M','MX','MR','MRX'} and any(args):
                raise ValueError('Inline measurement noise must be made explicit')
            if name not in NOISE:
                continue
            targets = instruction.targets_copy()
            if not all(t.is_qubit_target for t in targets):
                raise ValueError('Noise targets must be physical qubits')
            width = 2 if name == 'DEPOLARIZE2' else 1
            values = tuple(F(str(x)) for x in args)
            if name == 'PAULI_CHANNEL_1':
                probs = (1-sum(values),)+values
                paulis = ('I','X','Y','Z')
            elif name.startswith('DEPOLARIZE'):
                paulis = tuple(''.join(p) for p in product('IXYZ', repeat=width))
                probs = (1-values[0],)+(values[0]/(4**width-1),)*(4**width-1)
            else:
                paulis = ('I',name[0])
                probs = (1-values[0],values[0])
            if len(targets) % width or any(p <= 0 for p in probs) or sum(probs) != 1:
                raise ValueError('Strictly positive normalized categorical locations required')
            for start in range(0,len(targets),width):
                self.groups.append(GateFault(number,name,tuple(t.value for t in targets[start:start+width]),paulis,probs))
        serialized = json.dumps([g.record() for g in self.groups], sort_keys=True)
        self.proposal_version = hashlib.sha256((str(self.circuit)+serialized).encode()).hexdigest()

    def validate(self, assignments):
        values = np.asarray(assignments)
        if values.ndim != 2 or values.shape[1] != len(self.groups) or values.dtype.kind not in 'iu':
            raise ValueError('Assignments must be an integer shot-by-location matrix')
        for j,g in enumerate(self.groups):
            if np.any(values[:,j] >= len(g.paulis)) or np.any(values[:,j] < 0):
                raise ValueError('Invalid categorical outcome')
        return values

    def log_probability(self, assignments):
        values = self.validate(assignments)
        result = np.zeros(len(values))
        for j,g in enumerate(self.groups):
            result += np.log(np.array(list(map(float,g.probabilities))))[values[:,j]]
        return result

    def sample(self, shots, seed):
        rng = np.random.default_rng(seed)
        values = np.column_stack([rng.choice(len(g.paulis),shots,p=list(map(float,g.probabilities)))
            for g in self.groups]).astype(np.uint8)
        logp = self.log_probability(values)
        return dict(assignments=values, log_p=logp, log_q=logp.copy(), proposal_version=self.proposal_version)

    def propagate(self, assignments):
        """Legacy scalar-mask interface; wide circuits use propagate_bits."""
        if self.circuit.num_detectors+self.circuit.num_observables > 63:
            raise ValueError('Scalar masks support at most 63 output bits; use propagate_bits')
        bits = self.propagate_bits(assignments)
        return (bits.astype(np.uint64)*(np.uint64(1) << np.arange(bits.shape[1],dtype=np.uint64))).sum(axis=1,dtype=np.uint64)

    def propagate_bits(self, assignments):
        """Pauli frame propagation to detector/observable bits without a word cap."""
        values = self.validate(assignments)
        x = np.zeros((len(values),self.circuit.num_qubits), dtype=np.uint8)
        z = np.zeros_like(x)
        measured = []
        detectors = []
        logical = np.zeros((len(values),self.circuit.num_observables), dtype=np.uint8)
        by_instruction = {}
        for j,g in enumerate(self.groups):
            by_instruction.setdefault(g.instruction,[]).append((j,g))
        for number, op in enumerate(self.instructions):
            name = op.name
            targets = op.targets_copy()
            if name in NOISE:
                for j,g in by_instruction[number]:
                    for k,q in enumerate(g.targets):
                        xs = np.array([p[k] in 'XY' for p in g.paulis],dtype=np.uint8)
                        zs = np.array([p[k] in 'ZY' for p in g.paulis],dtype=np.uint8)
                        x[:,q] ^= xs[values[:,j]]
                        z[:,q] ^= zs[values[:,j]]
            elif name == 'H':
                for t in targets:
                    q = t.value
                    x[:,q],z[:,q] = z[:,q].copy(),x[:,q].copy()
            elif name == 'CX':
                for a,b in zip(targets[::2],targets[1::2]):
                    if not a.is_qubit_target or not b.is_qubit_target:
                        raise ValueError('Feedback CX is outside this memory backend')
                    x[:,b.value] ^= x[:,a.value]
                    z[:,a.value] ^= z[:,b.value]
            elif name in {'M','MX','MR','MRX','R','RX'}:
                for t in targets:
                    q = t.value
                    if name.startswith('M'):
                        measured.append((z if name.endswith('X') else x)[:,q].copy())
                    if name in {'R','RX','MR','MRX'}:
                        x[:,q] = z[:,q] = 0
            elif name in {'DETECTOR','OBSERVABLE_INCLUDE'}:
                parity = np.zeros(len(values),dtype=np.uint8)
                for target in targets:
                    if not target.is_measurement_record_target:
                        raise ValueError('Only measurement record observables supported')
                    parity ^= measured[target.value]
                if name == 'DETECTOR':
                    detectors.append(parity)
                else:
                    logical[:,int(op.gate_args_copy()[0])] ^= parity
        return np.column_stack(detectors+[logical[:,j] for j in range(logical.shape[1])])

    def response_tables(self):
        """One row per physical option, retaining all indistinguishable options."""
        total = 1+sum(len(g.paulis)-1 for g in self.groups)
        assignments = np.zeros((total,len(self.groups)),dtype=np.uint8)
        at = 1
        for j,g in enumerate(self.groups):
            assignments[at:at+len(g.paulis)-1,j] = np.arange(1,len(g.paulis))
            at += len(g.paulis)-1
        responses = self.propagate(assignments)
        assert responses[0] == 0
        tables,at = [],1
        for g in self.groups:
            tables.append(np.r_[np.uint64(0),responses[at:at+len(g.paulis)-1]])
            at += len(g.paulis)-1
        return tables,assignments,responses

    def map_assignments(self, assignments, tables):
        values = self.validate(assignments)
        out = np.zeros(len(values),dtype=np.uint64)
        for j,table in enumerate(tables):
            out ^= table[values[:,j]]
        return out


def output_bits(masks, width):
    return ((masks[:,None] >> np.arange(width,dtype=np.uint64)) & 1).astype(np.uint8)


def mismatched_circuit(circuit):
    """Frozen diagnostic: inflate reset/readout flips 10x, deflate Pauli gates .1x."""
    out = stim.Circuit()
    for op in circuit.flattened():
        if op.name in NOISE:
            scale = 10 if op.name.endswith('_ERROR') else .1
            out.append(op.name, op.targets_copy(), [v*scale for v in op.gate_args_copy()])
        else:
            out.append(op)
    return out
