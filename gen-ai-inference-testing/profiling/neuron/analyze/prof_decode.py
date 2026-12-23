# prof_decode.py <parquet-dir> <execution_index>: one execution: per-engine busy time (interval union),
# top opcodes on the first physical core, top kernels/HLOs by time and HBM read.
import duckdb, sys
d = sys.argv[1].rstrip('/') + '/'; ex = int(sys.argv[2]) if len(sys.argv) > 2 else 1
con = duckdb.connect(); q = lambda s: con.execute(s.replace('@', d).replace('EX', str(ex))).df()
span = q("select (max(end_ts)-min(start_ts))/1e6 s from '@Instruction.parquet' where execution_index=EX").s[0]
print(f"execution {ex}: span {span:.2f} ms")
# union of busy intervals per engine per physical core (instructions can overlap in the trace)
print(q("""
with i as (select engine, pcore_idx, start_ts, end_ts from '@Instruction.parquet' where execution_index=EX),
o as (select *, max(end_ts) over (partition by engine, pcore_idx order by start_ts rows between unbounded preceding and 1 preceding) prev_end from i),
g as (select *, sum(case when prev_end is null or start_ts > prev_end then 1 else 0 end) over (partition by engine, pcore_idx order by start_ts) grp from o)
select engine, pcore_idx, round(sum(e-s)/1e6,2) busy_ms from (select engine, pcore_idx, grp, min(start_ts) s, max(end_ts) e from g group by 1,2,3) group by 1,2 order by 1,2""").to_string())
print()
print(q("select engine, opcode, count(*) n, round(sum(duration_ns)/1e6,2) ms, round(avg(duration_ns),0) avg_ns from '@Instruction.parquet' where execution_index=EX and pcore_idx=(select min(pcore_idx) from '@Instruction.parquet' where execution_index=EX) group by 1,2 order by ms desc limit 15").to_string())
print()
print(q("select coalesce(nullif(kernel_instruction_name,''), nullif(hlo_name,''), '?') k, count(*) n, round(sum(duration_ns)/1e6,2) ms, round(sum(coalesce(hbm_read_bytes,0))/1e9,3) rd_gb from '@Instruction.parquet' where execution_index=EX group by 1 order by ms desc limit 25").to_string())
