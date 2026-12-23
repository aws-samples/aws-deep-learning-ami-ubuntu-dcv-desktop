import duckdb, sys
# prof_spans.py <parquet-dir> <execution_index> [MIN_MB]: custom-calls reading > MIN_MB (default 50) of HBM in one
# execution (the expert kernels of a MoE model), their span and effective GB/s. Per-HLO spans overlap, so the sum
# overstates time; prof_kernels.py and prof_overlap.py give the union and exclusive time.
d = sys.argv[1].rstrip('/') + '/'; ex = int(sys.argv[2]) if len(sys.argv) > 2 else 1
MIN_MB = float(sys.argv[3]) if len(sys.argv) > 3 else 50
con = duckdb.connect(); q = lambda s: con.execute(s.replace('@', d).replace('EX', str(ex))).df()
df = q("""select regexp_extract(hlo_name, '^(%[a-z\\-]+)', 1) kind, hlo_name, min(start_ts) s, max(end_ts) e, count(*) n,
          sum(coalesce(hbm_read_bytes,0)) rd from '@Instruction.parquet' where execution_index=EX and hlo_name is not null and hlo_name<>'' group by 1,2""")
df['span_ms'] = (df.e - df.s) / 1e6
df['rd_mb'] = df.rd / 1e6
moe = df[df.rd_mb > MIN_MB]
if moe.empty:
    print(f"no custom-call reads > {MIN_MB:g} MB in this execution (largest {df.rd_mb.max():.1f} MB); pass a lower MIN_MB")
    sys.exit(0)
print(f"large-read custom-calls (>{MIN_MB:g} MB HBM read): {len(moe)}, total span {moe.span_ms.sum():.2f} ms, mean {moe.span_ms.mean():.3f} ms, "
      f"read {moe.rd_mb.sum()/1e3:.2f} GB -> {moe.rd_mb.sum()/1e3/(moe.span_ms.sum()/1e3):.0f} GB/s inside the kernel")
rest = df[df.rd_mb <= MIN_MB].sort_values('span_ms', ascending=False)
print("largest other ops:"); print(rest[['kind','hlo_name','span_ms','n','rd_mb']].head(12).to_string(max_colwidth=90))
tot = q("select (max(end_ts)-min(start_ts))/1e6 s from '@Instruction.parquet' where execution_index=EX").s[0]
print(f"step span {tot:.2f} ms; large-read share {moe.span_ms.sum()/tot*100:.0f}%")
