"""Exact audit baseline when every logical-labelled edge meets one vertex.

This is a standard T-join decomposition with a restricted odd-cycle search,
not a new decoder or a polynomial algorithm in the number of terminals.
"""
from functools import lru_cache
from heapq import heappop,heappush
import math


def boundary_sector_costs(num_nodes,edges,weights,terminals,boundary):
    if not 0<=boundary<num_nodes:raise ValueError('Invalid boundary vertex')
    if len(edges)!=len(weights):raise ValueError('Edge/weight length mismatch')
    terminals=tuple(sorted(terminals))
    if len(terminals)%2 or len(set(terminals))!=len(terminals) or any(not 0<=v<num_nodes for v in terminals):
        raise ValueError('Expected an even set of distinct valid terminals')
    adjacency=[[] for _ in range(2*num_nodes)]
    for (u,v,label),weight in zip(edges,weights):
        if not (0<=u<num_nodes and 0<=v<num_nodes) or label not in (0,1):raise ValueError('Invalid edge')
        if label and boundary not in (u,v):raise ValueError('Every logical edge must meet the boundary')
        if not math.isfinite(weight) or int(weight)!=weight or weight<0:raise ValueError('Expected nonnegative integer weights')
        for bit in (0,1):
            a,b=2*int(u)+bit,2*int(v)+(bit^int(label))
            adjacency[a].append((b,int(weight)));adjacency[b].append((a,int(weight)))
    distances={}
    for u in set(terminals)|{boundary}:
        dist=[math.inf]*(2*num_nodes);dist[2*u]=0;queue=[(0,2*u)]
        while queue:
            value,a=heappop(queue)
            if value!=dist[a]:continue
            for b,w in adjacency[a]:
                candidate=value+w
                if candidate<dist[b]:dist[b]=candidate;heappush(queue,(candidate,b))
        distances[u]=dist
    odd_cycle=distances[boundary][2*boundary+1]
    @lru_cache(None)
    def paired(mask):
        if not mask:return (0,math.inf)
        i=(mask&-mask).bit_length()-1;left=mask^(1<<i);result=[math.inf,math.inf]
        for j in range(i+1,len(terminals)):
            if left&(1<<j):
                rest=paired(left^(1<<j))
                for bit in (0,1):
                    path=distances[terminals[i]][2*terminals[j]+bit]
                    for parity in (0,1):result[parity^bit]=min(result[parity^bit],rest[parity]+path)
        return tuple(result)
    value=paired((1<<len(terminals))-1)
    costs=[min(value[0],value[1]+odd_cycle),min(value[1],value[0]+odd_cycle)]
    return dict(costs=[None if math.isinf(v) else int(v) for v in costs],
        odd_cycle_cost=None if math.isinf(odd_cycle) else int(odd_cycle),
        dijkstra_sources=len(distances),pair_states=paired.cache_info().currsize)
