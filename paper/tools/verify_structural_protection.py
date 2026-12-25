"""Exact finite support certificates; no physical risk sampling.

Read the frozen complete-star catalog. Recompute output representation radii
by Cayley BFS and independent 0/1 subset dynamic programming. Bound simple
logical-circuit occupancy by exact degree-at-most-two subgraph size, checked
by both finite recursion and integer optimization. Historical inputs are read-only.
"""
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path
import argparse, hashlib, importlib.util, json, time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'runs/theory_strengthening_20261017/rank_probe.json'

def encode(edges):
    points=sorted({tuple(p) for e in edges for p in e['detectors']})
    index={p:i for i,p in enumerate(points)}
    columns=tuple(sorted(sum(1<<index[tuple(p)] for p in e['detectors'])
                         ^ (int(e['logical'])<<len(points)) for e in edges))
    # The collapsed software boundary is a vertex for circuit decomposition.
    endpoints=[]
    for e in edges:
        ends=[index[tuple(p)] for p in e['detectors']]
        if len(ends)==1:ends.append(len(points))
        if not ends:ends=[len(points),len(points)]
        assert len(ends)==2
        endpoints.append(tuple(sorted(ends)))
    return columns,tuple(sorted(endpoints)),points

@lru_cache(None)
def radius(columns):
    dist={0:0}; queue=deque([0])
    while queue:
        u=queue.popleft()
        for c in columns:
            v=u^c
            if v not in dist:dist[v]=dist[u]+1;queue.append(v)
    # Each actual column is used at most once. The two constructions have
    # different state transitions; equality verifies every output, not just max.
    subset={0:0}
    for c in reversed(columns):
        updated=dict(subset)
        for u,k in subset.items():updated[u^c]=min(updated.get(u^c,10**9),k+1)
        subset=updated
    assert subset==dist
    r=(len(dist)-1).bit_length();assert len(dist)==1<<r
    rho=max(dist.values())
    witness=min(u for u,k in dist.items() if k==rho)
    return dict(rank=r,radius=rho,states=len(dist),maximizing_output=witness,
                distance_histogram=dict(sorted(Counter(dist.values()).items())))

@lru_cache(None)
def degree_two(endpoints):
    if not endpoints:return 0
    nv=1+max(max(e) for e in endpoints)
    @lru_cache(None)
    def solve(i,degree):
        if i==len(endpoints):return 0
        best=solve(i+1,degree)
        a,b=endpoints[i];d=list(degree);d[a]+=1;d[b]+=1
        if max(d)<=2:best=max(best,1+solve(i+1,tuple(d)))
        return best
    exact=solve(0,(0,)*nv)
    matrix=np.zeros((nv,len(endpoints)))
    for j,(a,b) in enumerate(endpoints):matrix[a,j]+=1;matrix[b,j]+=1
    result=milp(-np.ones(len(endpoints)),integrality=np.ones(len(endpoints)),
                bounds=Bounds(0,1),constraints=LinearConstraint(matrix,0,2),
                options={'mip_rel_gap':0.0})
    assert result.success and abs(result.fun+exact)<1e-7
    x=np.rint(result.x).astype(int)
    assert x.sum()==exact and max(matrix@x)<=2
    return exact

def controls():
    # Triangle: rank two but every nonzero output has a one-edge representative.
    assert radius((3,5,6))['radius']==1
    # Star: rank/radius grow, one simple circuit uses at most two incident edges.
    assert radius((3,5,9,17,33))['radius']==5
    assert degree_two(((0,1),(0,2),(0,3),(0,4),(0,5)))==2
    assert degree_two(((0,0),(0,1)))==1  # Loop consumes degree two.
    assert degree_two(((0,1),(0,1),(0,1)))==2  # Parallel edges retained.
    # Single edge trigger sets can jointly contain an odd logical circuit.
    columns=(3,5,14)
    assert all(radius((c,))['rank']==1 for c in columns)
    assert columns[0]^columns[1]^columns[2]==8
    return dict(triangle_radius=1,star_radius=5,star_degree_two=2,
                loop_parallel_and_noncomposable_kernel_controls=True)

def main(output):
    assert output.resolve().is_relative_to(ROOT) and not output.exists()
    started=time.perf_counter();data=json.loads(SOURCE.read_text(encoding='utf-8'))
    result=dict(status='RUNNING',controls=controls(),representations={})
    # d=5 source windows overlap: it is not covered by the d>=7 type map.
    # Recompile its full event list and recompute the new invariants separately.
    probe=ROOT/'runs/theory_strengthening_20261017/rank_probe.py'
    spec=importlib.util.spec_from_file_location('archived_rank_probe',probe)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    circuit=ROOT/'runs/physical_low_noise_20260909/d5/tagged.stim'
    full,_,_=module.full_stars(circuit)
    collections=dict(data['prototypes'])
    collections.update({f'd5_{name}':[module.star_record(c,e) for c,e in sorted(stars.items())]
                        for name,stars in full.items()})
    for name,stars in collections.items():
        records=[]
        for i,star in enumerate(stars):
            columns,ends,points=encode(star['Z_effects'])
            row=radius(columns);assert row['rank']==star['Z_rank']
            nu=degree_two(ends)
            records.append(dict(index=i,cause=star['cause'],cause_sector=star['cause_sector'],
                edges=len(columns),points=points,columns=columns,**row,
                degree_two=nu,circuit_compression_bound=min(row['radius'],nu)))
        summary={}
        for sector in ['X','Z']:
            selected=[r for r in records if r['cause_sector']==sector]
            summary[sector]={metric:max(r[metric] for r in selected)
                             for metric in ['rank','radius','degree_two','circuit_compression_bound']}
            summary[sector]['achievers']={metric:next(r['index'] for r in selected
                if r[metric]==summary[sector][metric]) for metric in ['rank','radius','degree_two','circuit_compression_bound']}
        result['representations'][name]=dict(summary=summary,records=records)
        print(json.dumps(dict(representation=name,summary=summary)),flush=True)
    result.update(status='PASS',seconds=time.perf_counter()-started,
        input_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        distinct_column_sets=radius.cache_info().currsize,
        distinct_endpoint_sets=degree_two.cache_info().currsize,
        additional_inputs_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [probe,circuit]},
        scope='Exact complete-star properties, prototypes and separate full d5. All-distance transfer needs the inherited d>=7 source bijection. Degree-two size and min(radius,degree_two) are upper bounds, not exact longest logical circuit or exact circuit-restricted radius. No new physical samples.')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','seconds','distinct_column_sets','distinct_endpoint_sets']}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
