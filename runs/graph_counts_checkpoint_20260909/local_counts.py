"""Exact local physical-channel multiplicities from the complete finite catalog."""
import json,sys
from collections import Counter
from fractions import Fraction as F
from itertools import combinations,product
from pathlib import Path
HERE=Path(__file__).parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'runs/local_catalog_checkpoint_20260909'))
from catalog import key_of,role_at,time_label
PHASES=['initial_reset','data_readout','data_idle','h_begin','h_end','cx0','cx1','cx2','cx3','pre_mr','post_mr']
def coefficient(v):return F(v[0])+F(v[1],3)+F(v[2],15)
def edge_record(edge):return dict(detectors=[list(p) for p in edge[0]],logical=edge[1])
def edge_key(record):return (tuple(tuple(p) for p in record['detectors']),record['logical'])
def boundary_kind(point):return (point[0]//2-point[1]//2)%2

class LocalCounts:
    def __init__(self,distance):
        self.d=int(distance);assert distance==self.d and self.d>=5 and self.d%2
        self.types={t['key']:t for t in json.loads((ROOT/'runs/local_catalog_20260909/catalog.json').read_text(encoding='utf-8'))['types']}
        self.events_cache={}
        for t in self.types.values():
            for row in t['rows']:
                for points,l in row['parts']:
                    assert points and all(abs(x)<=2 and abs(y)<=2 and 0<=r<=2 for x,y,r in points)

    def candidate_gates(self,nodes):
        d=self.d;n=2*d;gates={}
        for tx,ty,tt in nodes:
            for x,y,r in product(range(max(0,tx-2),min(n,tx+2)+1),range(max(0,ty-2),min(n,ty+2)+1),range(tt-2,tt+1)):
                role=role_at(x,y,n)
                if role is None:continue
                for phase in PHASES:
                    if phase=='initial_reset':
                        if r!=0:continue
                        temporal='initial'
                    elif phase=='data_readout':
                        if r!=d:continue
                        temporal='readout'
                    else:
                        if not 0<=r<d:continue
                        temporal=time_label(r,d)
                    key=key_of(phase,temporal,role,x,y,n)
                    if key in self.types:gates[(phase,x,y,r)]=key
        return gates

    def gate_events(self,gate,key):
        if gate in self.events_cache:return self.events_cache[gate]
        phase,x,y,r=gate;spec=self.types[key];events=Counter()
        for row in spec['rows'][1:]:
            if not row['parts']:continue
            parts=tuple(sorted((tuple(sorted((x+dx,y+dy,r+dt) for dx,dy,dt in points)),l) for points,l in row['parts']))
            assert len(parts)==len(set(parts))
            events[parts]+=1
        result=(spec['kind'],events);self.events_cache[gate]=result;return result

    def incident(self,nodes):
        nodes=set(map(tuple,nodes));gates=self.candidate_gates(nodes);events={};options=0
        for gate,key in gates.items():
            kind,local=self.gate_events(gate,key)
            for parts,count in local.items():
                if not any(nodes.intersection(edge[0]) for edge in parts):continue
                events.setdefault(parts,[0,0,0])[kind]+=count;options+=count
        marginal={};shared={}
        for parts,counts in events.items():
            incident={e for e in parts if nodes.intersection(e[0])}
            for e in incident:
                acc=marginal.setdefault(e,[0,0,0])
                for k in range(3):acc[k]+=counts[k]
            for a,b in combinations(parts,2):
                if a not in incident and b not in incident:continue
                acc=shared.setdefault((a,b),[0,0,0])
                for k in range(3):acc[k]+=counts[k]
        return dict(nodes=sorted(nodes),marginal=marginal,shared=shared,events=events,stats=dict(nodes=len(nodes),candidate_gates=len(gates),nonzero_channel_options=options,canonical_events=len(events)))

def vertices(edge):
    points,l=edge
    return points if len(points)==2 else (points[0],('B',boundary_kind(points[0])))

def vertex_order(v):return str(v)

def forced_matching(terminals,edges):
    remaining=set(terminals);selected=[];trace=[]
    while remaining:
        adjacency={v:[] for v in remaining}
        for e in edges:
            u,v=vertices(e)
            if u in remaining and v in remaining:adjacency[u].append((v,e));adjacency[v].append((u,e))
        leaves=sorted((v for v in remaining if len(adjacency[v])==1),key=vertex_order)
        if not leaves:raise ValueError('No complete degree-one certificate')
        u=leaves[0];v,e=adjacency[u][0];selected.append(e);trace.append(dict(vertex=list(u),partner=list(v),edge=edge_record(e)))
        remaining-={u,v}
    return selected,trace
