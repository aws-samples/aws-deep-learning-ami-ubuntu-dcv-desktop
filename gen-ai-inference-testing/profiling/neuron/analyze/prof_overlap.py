# prof_overlap.py <parquet-dir> <execution_index>: slice one execution into 1 us bins; for each kernel family
# (by instruction nki_source_location) report active time, exclusive time (only that family running), and
# share-weighted time (each busy bin split equally among active families); plus fully idle time.
# Kernels pipeline into each other, so spans and unions overlap; exclusive time is the cleanest critical-path signal.
import duckdb, sys, numpy as np, collections
d = sys.argv[1].rstrip('/') + '/'; ex = int(sys.argv[2]); BIN = 1000
c = duckdb.connect()
df = c.execute(f"""select start_ts s, end_ts e, opcode, coalesce(nki_source_location,'') src from '{d}Instruction.parquet' where execution_index={ex}""").df()
def fam(src, op):
    if not src: return 'SEM-wait' if op=='EVENT_SEMAPHORE' else 'compiler'
    for k,pats in [('MoE',['/moe/','router_topk','moe_block']),('attention',['atten','qkv','output_projection','rope']),('norm',['norm']),
                   ('sampling',['sampling','rotational_topk','/rng/','cumsum']),('collective',['_functional_collectives']),('interleave/shuffle',['interleave_copy','stream_shuffle'])]:
        if any(p in src for p in pats): return k
    return 'other:'+src.rsplit('/',1)[-1].split(':')[0]
df['fam'] = [fam(s,o) for s,o in zip(df.src, df.opcode)]
t0=df.s.min(); n=int((df.e.max()-t0)//BIN)+1
fams = list(df.fam.value_counts().index)
act={}
for f in fams:
    a=np.zeros(n+1,np.int32); x=df[df.fam==f]
    np.add.at(a,((x.s-t0)//BIN).astype(int).values,1); np.add.at(a,((x.e-t0)//BIN).astype(int).values+1,-1); act[f]=np.cumsum(a)[:n]>0
M=np.stack([act[f] for f in fams]); k=M.sum(0)
print(f"exec {ex}: step {n/1e3:.2f} ms; idle {np.sum(k==0)/1e3:.2f} ms")
print(f"{'family':24s} {'active':>7s} {'exclusive':>9s} {'share-weighted':>14s}  instrs")
for j,f in enumerate(fams):
    w = np.sum(M[j]/np.maximum(k,1))  # each busy bin split equally among active families
    print(f"{f:24s} {act[f].sum()/1e3:7.2f} {np.sum(M[j]&(k==1))/1e3:9.2f} {w/1e3:14.2f}  {np.sum(df.fam==f)}")
