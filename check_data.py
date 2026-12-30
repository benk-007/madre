"""Data-quality check of the raw trace (see Huye et al., ICPE '24), and partial graphs.

1. rpcid conflicts : how many (traceid, rpcid) are shared by DIFFERENT calls? build_features.py
                     keeps one row per rpcid, so these calls are merged.
2. missing parents : calls whose parent rpcid is absent from the trace.
3. roots           : what is the smallest rpcid of the requests that have no call '0'?
4. timestamps      : do they vary inside a request? If not, partial graphs are meaningless.

Also writes data/flags_<tag>.parquet (1 row = 1 labelled request): quality flags, and the graph
visible T ms after the start of the request, used by experiments.py.

Usage: python check_data.py 0 1 2        (after build_features.py 0 1 2)
"""
import json, sys
from pathlib import Path
import duckdb

ids = sys.argv[1:] or ["0", "1", "2"]
tag = "-".join(ids)
CUTS = [10, 25, 50]          # ms after the root call
src = "[" + ", ".join(f"'MSCallGraph/MSCallGraph_{i}.csv'" for i in ids) + "]"
RES = Path("results"); RES.mkdir(exist_ok=True)

con = duckdb.connect()
con.execute("SET memory_limit='4GB'")
con.execute(f"""
CREATE TABLE raw AS
SELECT traceid, CAST(timestamp AS BIGINT) AS ts, rpcid, rpctype,
       CASE WHEN dm IN ('', '(?)', 'UNKNOWN', 'NAN') THEN NULL ELSE dm END AS dm
FROM read_csv({src}, header=true, all_varchar=true)
""")
# two rows of one rpcid that name two different known callees cannot be the two sides of one call
con.execute("""
CREATE TABLE calls AS
SELECT traceid, rpcid, count(*) AS n_rows, count(DISTINCT dm) AS n_dm,
       min(ts) AS ts, min(dm) AS dm, min(rpctype) AS rpctype,
       length(rpcid) - length(replace(rpcid, '.', '')) AS depth,
       CASE WHEN contains(rpcid, '.') THEN regexp_replace(rpcid, '\\.[^.]*$', '') END AS parent
FROM raw GROUP BY traceid, rpcid
""")
con.execute("""
CREATE TABLE q AS
SELECT c.traceid,
       bool_or(c.n_dm > 1)                                   AS has_conflict,
       bool_or(c.parent IS NOT NULL AND p.rpcid IS NULL)     AS has_missing_parent,
       bool_or(c.rpcid = '0')                                AS has_root,
       max(c.ts) - min(c.ts)                                 AS ts_span
FROM calls c LEFT JOIN calls p ON p.traceid = c.traceid AND p.rpcid = c.parent
GROUP BY c.traceid
""")
con.execute(f"CREATE TABLE req AS SELECT traceid, latency_ms FROM 'data/requests_{tag}.parquet'")

one = lambda s: con.execute(s).fetchone()
out = {}
out["share_rpcid_conflict"], out["share_rpcid_more_than_2_rows"] = one(
    "SELECT avg((n_dm > 1)::INT), avg((n_rows > 2)::INT) FROM calls")
for name, where in [("all_requests", ""), ("labelled_requests", "SEMI JOIN req USING (traceid)")]:
    n, a, b, c, d = one(f"""SELECT count(*), avg(has_conflict::INT), avg(has_missing_parent::INT),
        avg((NOT has_conflict AND NOT has_missing_parent)::INT), avg((ts_span > 0)::INT) FROM q {where}""")
    out[name] = dict(n=n, share_with_conflict=a, share_with_missing_parent=b, share_clean=c,
                     share_with_varying_timestamps=d)
con.execute("""CREATE TABLE firsts AS
SELECT traceid, arg_min(rpcid, depth * 1000000 + length(rpcid)) AS first_rpcid
FROM calls SEMI JOIN (SELECT traceid FROM q WHERE NOT has_root) USING (traceid) GROUP BY traceid""")
out["smallest_rpcid_when_no_root"] = {k: v for k, v in con.execute(
    "SELECT first_rpcid, count(*) / (SELECT count(*) FROM firsts) FROM firsts GROUP BY 1 ORDER BY 2 DESC LIMIT 8").fetchall()}

# Partial graphs: keep only the rows logged in the first T ms, THEN group them by call. Grouping first would let a
# row logged after T complete the name or the type of a call that started before T.
for t in CUTS:
    con.execute(f"""CREATE TABLE p{t} AS
    SELECT traceid, count(*) AS t{t}_calls, max(depth) AS t{t}_depth, count(DISTINCT dm) AS t{t}_services,
           count(*) FILTER (WHERE rpctype = 'rpc') AS t{t}_rpc, count(*) FILTER (WHERE rpctype IN ('mc','db')) AS t{t}_stateful
    FROM (SELECT a.traceid, a.rpcid, min(a.dm) AS dm, min(a.rpctype) AS rpctype,
                 length(a.rpcid) - length(replace(a.rpcid, '.', '')) AS depth
          FROM raw a JOIN calls r0 ON r0.traceid = a.traceid AND r0.rpcid = '0' SEMI JOIN req ON req.traceid = a.traceid
          WHERE a.ts BETWEEN r0.ts AND r0.ts + {t} GROUP BY a.traceid, a.rpcid)
    GROUP BY traceid""")
con.execute(f"""COPY (
SELECT * FROM (SELECT traceid, has_conflict, has_missing_parent, ts_span FROM q SEMI JOIN req USING (traceid))
{" ".join(f"JOIN p{t} USING (traceid)" for t in CUTS)}
) TO 'data/flags_{tag}.parquet' (FORMAT parquet)""")

print(json.dumps(out, indent=2))
(RES / f"data_quality_{tag}.json").write_text(json.dumps(out, indent=2))
print(f"\n-> results/data_quality_{tag}.json, data/flags_{tag}.parquet")
