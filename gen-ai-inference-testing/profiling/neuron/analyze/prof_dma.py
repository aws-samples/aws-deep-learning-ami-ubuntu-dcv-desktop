# prof_dma.py <parquet-dir> <execution_index>: overlap of compute instructions with DMA packets (DmaPacket table).
# Reports compute-idle time split into "DMA in flight" vs "nothing running", DMA-only time, DMA queue concurrency,
# and the packet-size histogram. Small packets (a few hundred bytes) mean descriptor-bound DMA.
# The Instruction table only has engine instructions: a DMA trigger is ~1 us, the transfer itself is only in DmaPacket.
import duckdb, sys, numpy as np
d = sys.argv[1].rstrip('/') + '/'; ex = int(sys.argv[2]); BIN = 1000
c = duckdb.connect()
s0, e0 = c.execute(f"select min(start_ts), max(end_ts) from '{d}Instruction.parquet' where execution_index={ex}").fetchone()
n = int((e0 - s0)//BIN) + 1
def mask_q(sql):
    a = np.zeros(n+1, np.int64)
    for s, e in c.execute(sql).fetchall():
        a[int(s)] += 1; a[int(e)+1] -= 1
    return np.cumsum(a)[:n] > 0
bins = lambda col: f"least(greatest(({col}-{s0})//{BIN},0),{n-1})"
ins = mask_q(f"select {bins('start_ts')}, {bins('end_ts')} from '{d}Instruction.parquet' where execution_index={ex}")
# DMA packets: aggregate per (bin start, bin end) to keep it small
dmap = f"from '{d}DmaPacket.parquet' where end_ts>={s0} and start_ts<={e0}"
dm = mask_q(f"select sb, eb from (select {bins('start_ts')} sb, {bins('end_ts')} eb {dmap}) group by 1,2")
tot = c.execute(f"select count(*), sum(transfer_bytes)/1e9, sum(case when is_host_device_dma then transfer_bytes else 0 end)/1e9 {dmap}").fetchone()
idle = ~ins
print(f"exec {ex}: step {n/1e3:.2f} ms | packets {tot[0]:,} {tot[1]:.3f} GB (host<->device {tot[2]:.4f} GB) | DMA active {dm.sum()/1e3:.2f} ms")
print(f"  compute-idle {idle.sum()/1e3:.2f} ms: DMA in flight {np.sum(idle&dm)/1e3:.2f} ms, nothing at all {np.sum(idle&~dm)/1e3:.2f} ms")
print(f"  DMA-only time (DMA active, no compute) {np.sum(dm&~ins)/1e3:.2f} ms; compute-only {np.sum(ins&~dm)/1e3:.2f} ms; both {np.sum(ins&dm)/1e3:.2f} ms")
c.execute(f"create temp table p as select pcore_idx, queue_name q, start_ts s, end_ts e, transfer_bytes, transfer_bytes b, duration_ns dur from '{d}DmaPacket.parquet' where end_ts>={s0} and start_ts<={e0}")
print(c.execute("select count(distinct q) queues, count(distinct pcore_idx) pcores, round(avg(b)) avg_pkt_bytes, round(median(dur)) med_pkt_ns, round(sum(b)/sum(dur),2) bytes_per_ns_per_pkt from p").df().to_string())
# concurrency: number of distinct queues active per 1us bin
q = c.execute(f"select pcore_idx, q, least(greatest((s-{s0})//{BIN},0),{n-1}) sb, least(greatest((e-{s0})//{BIN},0),{n-1}) eb from p group by all").df()
act = {}
for (pc, qq), g in q.groupby(['pcore_idx','q']):
    a = np.zeros(n+1, np.int32); np.add.at(a, g.sb.values, 1); np.add.at(a, g.eb.values+1, -1); act[(pc,qq)] = np.cumsum(a)[:n] > 0
for pc in sorted(set(k[0] for k in act)):
    m = np.stack([v for k, v in act.items() if k[0]==pc]).sum(0); busy = m>0
    print(f"pcore {pc}: queues {sum(1 for k in act if k[0]==pc)}, DMA-busy {busy.sum()/1e3:.2f} ms, mean active queues when busy {m[busy].mean():.1f}, p90 {np.percentile(m[busy],90):.0f}, max {m.max()}")
print(c.execute("select regexp_replace(q,'[0-9]+','#','g') qq, count(distinct q) n_q, round(sum(b)/1e6,1) mb from p group by 1 order by mb desc limit 8").df().to_string())
print(c.execute(f"select transfer_bytes bytes, count(*) pkts, round(sum(transfer_bytes)/1e6,1) mb, round(sum(transfer_bytes)*100.0/sum(sum(transfer_bytes)) over (),1) pct_bytes from p group by 1 order by mb desc limit 10").df().to_string())
