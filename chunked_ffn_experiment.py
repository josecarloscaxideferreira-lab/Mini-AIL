import numpy as np, tracemalloc, time
B,H,I=8,1024,16384
rng=np.random.default_rng(0)
f=lambda *s: rng.standard_normal(s,dtype=np.float32)*0.02
x,up,gate,down=f(B,H),f(H,I),f(H,I),f(I,H)
def rn(x): return x/np.sqrt((x*x).mean(-1,keepdims=True)+np.float32(1e-5))
def silu(z): return z/(1+np.exp(-z))
def keep_all():
    n0=rn(x);n1=n0@up;n2=n0@gate;n3=silu(n2);n4=n1*n3;n5=n4@down;n6=x+n5;return n6
def chunked(c):
    n0=rn(x);acc=x.copy()
    for i in range(0,up.shape[1],c):
        a=n0@up[:,i:i+c]; a*=silu(n0@gate[:,i:i+c]); acc+=a@down[i:i+c]; del a
    return acc
def meas(fn):
    tracemalloc.start(); r=fn(); p=tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    ts=[]
    for _ in range(7):
        t=time.perf_counter(); fn(); ts.append(time.perf_counter()-t)
    return r,p,np.median(ts)*1000
# predicted activation bytes, keeping every intermediate as mini-AIL run() does
kept=4*(3*B*H+4*B*I)
ref,p,t=meas(keep_all); print("keep_all pred",kept,"meas",p,"ms",round(t,2))
for c in (16384,4096,1024,256):
    r,p,t=meas(lambda:chunked(c))
    print(c,"meas",p,"ms",round(t,2),"maxabs",float(np.abs(r-ref).max()),"rel",float(np.abs(r-ref).max()/np.abs(ref).max()),"bitequal",np.array_equal(r,ref))
# canonical shapes
B,H,I=8,8192,28672
print("canon params",4*3*H*I,"acts keep-all",4*(3*B*H+4*B*I))
sizes={'n0':B*H,'n1':B*I,'n2':B*I,'n3':B*I,'n4':B*I,'n5':B*H,'n6':B*H}
args={'n0':[],'n1':['n0'],'n2':['n0'],'n3':['n2'],'n4':['n1','n3'],'n5':['n4'],'n6':['n5']}
order=list(sizes);live=set();pk=0
for k,n in enumerate(order):
    live.add(n); pk=max(pk,sum(4*sizes[v] for v in live))
    live={v for v in live if v=='n6' or any(v in args[m] for m in order[k+1:])}
print("canon liveness peak (excluding input)",pk)

# held-out check of peak = 4*max(2BH+4Bc, 3BH+Bc)
for B,H,I,cs in [(3,768,6144,(6144,512,64)),(16,2048,8192,(2048,128)),(1,4096,12288,(3072,96))]:
    x,up,gate,down=f(B,H),f(H,I),f(H,I),f(I,H)
    for c in cs:
        tracemalloc.start(); chunked(c); p=tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
        pred=4*max(2*B*H+4*B*c, 3*B*H+B*c); print(B,H,I,c,"pred",pred,"meas",p,"diff",p-pred)
