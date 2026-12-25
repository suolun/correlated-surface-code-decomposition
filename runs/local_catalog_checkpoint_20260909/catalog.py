"""Finite local types of the pinned integer rotated-memory-Z schedule."""
import json
from itertools import product
NOISE={'X_ERROR','DEPOLARIZE1','DEPOLARIZE2'}
TIMES=['first','second','bulk','penultimate','last']
DX={'X':[(1,1),(-1,1),(1,-1),(-1,-1)],'Z':[(1,1),(1,-1),(-1,1),(-1,-1)]}

def axis_label(a,n):
    assert 0<=a<=n and n>=10 and n%4==2
    return f'L{a}' if a<4 else f'R{n-a}' if n-a<4 else f'B{a%4}'

def axis_representative(label,n=42):
    h=int(label[1:]);return h if label[0]=='L' else n-h if label[0]=='R' else 4+h

def role_at(x,y,n):
    if x%2 and y%2:return 'D' if 1<=x<n and 1<=y<n else None
    if x%2 or y%2:return None
    role='X' if (x//2-y//2)%2 else 'Z'
    if role=='X' and x in [0,n] or role=='Z' and y in [0,n]:return None
    return role

def time_label(r,d):
    assert 0<=r<d
    return 'first' if r==0 else 'second' if r==1 else 'last' if r==d-1 else 'penultimate' if r==d-2 else 'bulk'

def key_of(phase,temporal,role,x,y,n):
    return '|'.join([phase,temporal,role,axis_label(x,n),axis_label(y,n)])

def symbolic_types():
    n=42;d=21;labels=[s+str(h) for s in 'LRB' for h in range(4)];out={}
    def add(phase,temporal,role,x,y,targets,kind):
        r=0 if temporal=='initial' else d if temporal=='readout' else dict(zip(TIMES,[0,1,2,d-2,d-1]))[temporal]
        key=key_of(phase,temporal,role,x,y,n);assert key not in out
        out[key]=dict(key=key,phase=phase,temporal=temporal,role=role,anchor=[x,y],round=r,targets=[list(q) for q in targets],kind=kind)
    for lx,ly in product(labels,repeat=2):
        x=axis_representative(lx);y=axis_representative(ly);role=role_at(x,y,n)
        if role is None:continue
        add('initial_reset','initial',role,x,y,[(x,y)],0)
        if role=='D':
            add('data_readout','readout',role,x,y,[(x,y)],0)
            for temporal in TIMES:add('data_idle',temporal,role,x,y,[(x,y)],1)
        else:
            for temporal in TIMES:
                for phase in ['pre_mr','post_mr']:add(phase,temporal,role,x,y,[(x,y)],0)
                if role=='X':
                    for phase in ['h_begin','h_end']:add(phase,temporal,role,x,y,[(x,y)],1)
                for layer,(dx,dy) in enumerate(DX[role]):
                    data=(x+dx,y+dy)
                    if role_at(*data,n)!='D':continue
                    targets=[(x,y),data] if role=='X' else [data,(x,y)]
                    add('cx'+str(layer),temporal,role,x,y,targets,2)
    return out

def annotate(c,groups,d):
    n=2*d;ticks=0;last=None;at=0;out=[]
    for i,op in enumerate(c):
        if op.name not in NOISE:
            last=op.name
            if op.name=='TICK':ticks+=1
            continue
        g=groups[at];assert g['instruction']==i and g['ticks']==ticks and g['name']==op.name
        assert op.tag=='g'+str(at)
        coords=[tuple(map(int,q)) for q in g['coords']]
        anchor=next(q for q in coords if q[0]%2==0) if g['kind']==2 else coords[0]
        role=role_at(*anchor,n);assert role is not None
        if op.name=='X_ERROR':
            if ticks==0:assert last=='R';phase='initial_reset';r=0;temporal='initial'
            elif role=='D':phase='data_readout';r=d;temporal='readout';assert ticks==7*d
            else:
                assert ticks%7==0 and last in ['TICK','MR'];phase='post_mr' if last=='MR' else 'pre_mr';r=ticks//7-1;temporal=time_label(r,d)
        else:
            r=ticks//7;temporal=time_label(r,d)
            if op.name=='DEPOLARIZE2':assert 2<=ticks%7<=5;phase='cx'+str(ticks%7-2)
            elif role=='D':assert ticks%7==1;phase='data_idle'
            else:assert role=='X' and ticks%7 in [1,6];phase='h_begin' if ticks%7==1 else 'h_end'
        out.append(dict(group=at,phase=phase,temporal=temporal,role=role,anchor=list(anchor),round=r,
            key=key_of(phase,temporal,role,*anchor,n),targets=[list(q) for q in coords],kind=g['kind']))
        at+=1
    assert at==len(groups) and ticks==7*d
    return out

def table(a,gi,anchor,r):
    coords=a['detector_coords'];ax,ay=anchor
    def output(ptr,ds,ls,k):
        points=sorted([int(coords[j,0])-ax,int(coords[j,1])-ay,int(coords[j,2])-r] for j in ds[ptr[k]:ptr[k+1]])
        return [points,int(ls[k])]
    rows=[]
    for pos in range(int(a['group_ptr'][gi]),int(a['group_ptr'][gi+1])):
        raw=output(a['raw_ptr'],a['raw_detectors'],a['raw_logical'],pos)
        parts=sorted(output(a['component_detector_ptr'],a['component_detectors'],a['component_logical'],ci)
            for ci in range(int(a['event_component_ptr'][pos]),int(a['event_component_ptr'][pos+1])))
        rows.append(dict(raw=raw,parts=parts))
    return rows

def check_table(rows,anchor,kind):
    assert len(rows)==(16 if kind==2 else 4 if kind==1 else 2)
    ax,ay=anchor
    css=lambda t:((t[0]+ax)//2-(t[1]+ay)//2)%2
    for code,row in enumerate(rows):
        ds,l=row['raw'];assert ds or l==0
        assert all(sum(css(t)==k for t in ds)<=2 for k in [0,1])
        px=set();pl=0
        for j in range(len(rows).bit_length()-1):
            if code&(1<<j):
                bd,bl=rows[1<<j]['raw'];assert len({css(t) for t in bd})<=1
                px.symmetric_difference_update(map(tuple,bd));pl^=bl
        assert (sorted(map(list,px)),pl)==(ds,l)
        joined=set();jl=0
        for cd,cl in row['parts']:
            assert 1<=len(cd)<=2 and len({css(t) for t in cd})==1
            joined.symmetric_difference_update(map(tuple,cd));jl^=cl
        assert (sorted(map(list,joined)),jl)==(ds,l)
    return True
