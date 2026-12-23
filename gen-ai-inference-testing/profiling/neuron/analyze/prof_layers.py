import duckdb, sys
# prof_layers.py <parquet-dir> <execution_index> [MIN_MB]: collectives (CcOp) inside one execution, and the busy
# time (interval union) of custom-calls reading > MIN_MB (default 5) of HBM.
d = sys.argv[1].rstrip('/') + '/'; ex = int(sys.argv[2])
MIN_MB = float(sys.argv[3]) if len(sys.argv) > 3 else 5
con = duckdb.connect(); q = lambda s: con.execute(s.replace('@', d).replace('EX', str(ex))).df()
w = q("select min(start_ts) s, max(end_ts) e from '@Instruction.parquet' where execution_index=EX").iloc[0]
cc = q(f"select operation, count(*) n, round(sum(duration_ns)/1e6,3) ms, round(avg(duration_ns)/1e3,1) avg_us, round(avg(input_size)/1e3,1) avg_kb from '@CcOp.parquet' where start_ts>={w.s} and end_ts<={w.e} group by 1 order by ms desc")
print(f"step window {(w.e-w.s)/1e6:.2f} ms"); print(cc.to_string())
# Large-kernel occupancy: union of intervals of instructions whose hlo reads > 5 MB in this step.
# NOTE: this catches the attention kernels (6-10 MB) as well as MoE; use prof_kernels.py for a per-family split.
moe = q(f"""with h as (select hlo_name from '@Instruction.parquet' where execution_index=EX and hlo_name<>'' group by 1 having sum(coalesce(hbm_read_bytes,0))>{MIN_MB*1e6}),
 i as (select start_ts, end_ts from '@Instruction.parquet' where execution_index=EX and hlo_name in (select hlo_name from h)),
 o as (select *, max(end_ts) over (order by start_ts rows between unbounded preceding and 1 preceding) pe from i),
 g as (select *, sum(case when pe is null or start_ts>pe then 1 else 0 end) over (order by start_ts) grp from o)
 select count(distinct grp) segs, sum(e-s)/1e6 ms from (select grp, min(start_ts) s, max(end_ts) e from g group by grp)""")
print(f"large custom-calls (hlo with >{MIN_MB:g} MB reads; for a MoE model, the MoE AND attention kernels, see prof_kernels.py): union busy", round(moe.ms[0],2), "ms in", moe.segs[0], "segments")
