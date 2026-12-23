# prof_query.py <parquet-dir>: one row per execution (graph run): instructions, device span, HBM GB read.
# Prefill is the long, high-HBM execution; decode is the repeated short one. Pick indices for report.sh here.
import duckdb, sys
d = sys.argv[1].rstrip('/') + '/'
con = duckdb.connect()
q = lambda s: con.execute(s.replace('@', d)).df()
print(q("select execution_index, count(*) n, (max(end_ts)-min(start_ts))/1e6 span_ms, sum(hbm_read_bytes)/1e9 hbm_rd_gb from '@Instruction.parquet' group by 1 order by 1").to_string())
