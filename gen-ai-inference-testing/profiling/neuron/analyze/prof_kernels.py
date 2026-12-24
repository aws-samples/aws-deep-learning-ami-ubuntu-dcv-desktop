# prof_kernels.py <parquet-dir> <execution_index>: group HLOs into kernel families by their NKI source file
# (nkilib .../moe/ -> moe, attention, rmsnorm; no NKI source -> compiler-generated) and report, per family,
# HBM bytes read and busy time as the union of instruction intervals (instructions overlap, so sums overstate).
import duckdb, sys
d = sys.argv[1].rstrip('/') + '/'; ex = int(sys.argv[2])
c = duckdb.connect()
fam = """case when src like '%/moe/%' then 'moe' when src like '%attention%' or src like '%atten%' then 'attention'
              when src like '%rmsnorm%' then 'rmsnorm' when src is null or src = '' then 'compiler-generated (no NKI source)' else regexp_extract(src, 'nkilib/(.*)\\.py', 1) end"""
base = f"""with h as (select hlo_name, string_agg(distinct regexp_extract(nki_source_location, 'site-packages/nkilib/[a-z_/]+', 0), ',') src_all,
   sum(coalesce(hbm_read_bytes,0)) rd from '{d}Instruction.parquet' where execution_index={ex} and hlo_name<>'' group by 1),
 f as (select hlo_name, rd, src_all as src from h)"""
print(c.execute(base + f"""
 select {fam} fam, count(*) n_hlo, round(sum(rd)/1e9,3) rd_gb from f group by 1 order by rd_gb desc""").df().to_string())
# interval union per family
print(c.execute(base + f""",
 i as (select {fam} fam, start_ts, end_ts from '{d}Instruction.parquet' x join f using (hlo_name) where execution_index={ex}),
 o as (select *, max(end_ts) over (partition by fam order by start_ts rows between unbounded preceding and 1 preceding) pe from i),
 g as (select *, sum(case when pe is null or start_ts>pe then 1 else 0 end) over (partition by fam order by start_ts) grp from o)
 select fam, round(sum(e-s)/1e6,2) union_ms from (select fam, grp, min(start_ts) s, max(end_ts) e from g group by 1,2) group by 1 order by union_ms desc""").df().to_string())
