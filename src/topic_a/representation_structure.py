"""Global structural predictions for one updated matching objective.

This is an offline diagnostic, not a decoder or a routing policy. It combines
standard balanced signed-graph contraction and an endpoint-count bound. Truth
and the second-pass solution are deliberately absent from its interface.
"""
from collections import deque
import networkx as nx


def analyze_structure(num_detectors, edges, triggered, syndrome, weights=None):
    """Predict a unique leading-order logical label, or abstain.

    Vertices 0..n-1 are constrained detectors; vertex n is the common boundary.
    Edges are (u,v,logical), including parallel edges with their labels intact.
    Triggered edges have leading cost zero, others one. Optional nonnegative
    integer weights support a strict finite-weight check using one lifted
    witness, never an optimization over the two logical classes.
    """
    n = int(num_detectors)
    edges = [tuple(map(int,e)) for e in edges]
    T = set(map(int,triggered))
    d = [int(x) for x in syndrome]
    if len(d)!=n or any(x not in (0,1) for x in d):
        raise ValueError('One binary syndrome value per actual detector required')
    if any(not (0<=u<=n and 0<=v<=n and l in (0,1)) for u,v,l in edges):
        raise ValueError('Invalid graph endpoint or logical label')
    if not T.issubset(range(len(edges))):raise ValueError('Invalid triggered edge')
    if weights is not None:
        weights=list(weights)
        if len(weights)!=len(edges) or any(w<0 or int(w)!=w for w in weights):
            raise ValueError('Finite check requires nonnegative integer weights')
        weights=list(map(int,weights))
    result=dict(status='unresolved',predicted_label=-1,k=None,positive_residual=False,
                triggered_count=len(T),witness_edges=[],finite_valid=False,
                witness_weight=None,min_untriggered=None,finite_margin=None)
    # A spanning forest also supplies the lift after a quotient matching.
    adj=[[] for _ in range(n+1)]
    for j in sorted(T):
        u,v,l=edges[j];adj[u].append((v,l,j));adj[v].append((u,l,j))
    comp=[-1]*(n+1);pot=[0]*(n+1);parent=[-1]*(n+1);parent_edge=[-1]*(n+1)
    roots=[];order=[]
    for root in [n]+list(range(n)):
        if comp[root]>=0:continue
        c=len(roots);roots.append(root);comp[root]=c;queue=deque([root])
        while queue:
            u=queue.popleft();order.append(u)
            for v,l,j in adj[u]:
                if comp[v]<0:
                    comp[v]=c;pot[v]=pot[u]^l;parent[v]=u;parent_edge[v]=j;queue.append(v)
                elif pot[v]!=(pot[u]^l):
                    result['status']='trigger_ambiguous';return result
    # Boundary parity follows from the detector syndrome; it is not an extra
    # physical measurement. Its potential is zero by the rooted construction.
    extended=d+[sum(d)%2];charges=[0]*len(roots)
    for v,b in enumerate(extended):charges[comp[v]]^=b
    terminals={c for c,b in enumerate(charges) if b}
    assert len(terminals)%2==0
    k=len(terminals)//2
    result.update(k=k,positive_residual=k>0)
    kadj={c:[] for c in terminals};pairs={}
    for j,(u,v,l) in enumerate(edges):
        if j in T:continue
        a,b=comp[u],comp[v]
        if a!=b and a in terminals and b in terminals:
            label=l^pot[u]^pot[v]
            kadj[a].append((b,label));kadj[b].append((a,label))
            pairs.setdefault(tuple(sorted((a,b))),j)
    z={}
    for root in sorted(terminals):
        if root in z:continue
        z[root]=0;queue=deque([root])
        while queue:
            a=queue.popleft()
            for b,l in kadj[a]:
                if b not in z:z[b]=z[a]^l;queue.append(b)
                elif z[b]!=(z[a]^l):
                    result['status']='terminal_ambiguous';return result
    graph=nx.Graph();graph.add_nodes_from(sorted(terminals));graph.add_edges_from(sorted(pairs))
    matching=nx.max_weight_matching(graph,maxcardinality=True)
    if len(matching)!=k:
        result['status']='no_perfect_matching';return result
    predicted=0
    for v,b in enumerate(extended):predicted^=pot[v]&b
    for c in terminals:predicted^=z[c]
    witness={pairs[tuple(sorted(pair))] for pair in matching}
    residual=extended.copy()
    for j in witness:
        u,v,_=edges[j];residual[u]^=1;residual[v]^=1
    for v in reversed(order):
        if parent[v]>=0 and residual[v]:
            witness.add(parent_edge[v]);residual[parent[v]]^=1;residual[v]=0
    assert not any(residual), 'Quotient matching must admit a forest lift'
    actual=[0]*(n+1);label=0
    for j in witness:
        u,v,l=edges[j];actual[u]^=1;actual[v]^=1;label^=l
    assert actual==extended and label==predicted and len(witness-T)==k
    result.update(status='predicted',predicted_label=predicted,witness_edges=sorted(witness))
    if weights is not None:
        upper=sum(weights[j] for j in witness)
        positive=[weights[j] for j in range(len(edges)) if j not in T]
        lower=min(positive) if positive else None
        margin=(k+1)*lower-upper if lower is not None else None
        valid=not positive or (lower>0 and margin>0)
        result.update(witness_weight=upper,min_untriggered=lower,finite_margin=margin,finite_valid=valid)
    return result
