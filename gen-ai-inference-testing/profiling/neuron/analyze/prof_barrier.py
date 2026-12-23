# prof_barrier.py <parquet-dir> <first_exec> <last_exec>: per execution, device span and time in the BARRIER
# collective. The barrier at step start absorbs rank skew (ranks submitting the graph at different times);
# span - barrier is the device work.
import duckdb, sys, statistics as st
d = sys.argv[1].rstrip('/') + '/'; a, b = int(sys.argv[2]), int(sys.argv[3]); c = duckdb.connect(); rows = []
for ex in range(a, b + 1):
    w = c.execute(f"select min(start_ts), max(end_ts) from '{d}Instruction.parquet' where execution_index={ex}").fetchone()
    br = c.execute(f"select coalesce(sum(duration_ns),0) from '{d}CcOp.parquet' where start_ts>={w[0]} and end_ts<={w[1]} and operation='BARRIER'").fetchone()[0]
    rows.append(((w[1]-w[0])/1e6, br/1e6)); print(f"exec {ex:3d} span {rows[-1][0]:7.2f} ms  barrier {rows[-1][1]:5.2f} ms  work {rows[-1][0]-rows[-1][1]:7.2f} ms")
print(f"mean span {st.mean(r[0] for r in rows):.2f}  barrier {st.mean(r[1] for r in rows):.2f}  work {st.mean(r[0]-r[1] for r in rows):.2f} ms")
