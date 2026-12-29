"""Step 1: from raw calls to one row of features per request.

Input  : MSCallGraph/MSCallGraph_<i>.csv   (1 row = 1 call)
Output : data/requests_<i>-<j>-....parquet  (1 row = 1 request)

Usage  : python build_features.py 0        (one trace file)
         python build_features.py 0 1 2    (several files read TOGETHER, so a request
                                            spanning two files is not cut in two)
"""
import sys
import time
from pathlib import Path

import duckdb

ids = sys.argv[1:] or ["0"]
src = "[" + ", ".join(f"'MSCallGraph/MSCallGraph_{i}.csv'" for i in ids) + "]"
i = "-".join(ids)
out = Path("data") / f"requests_{i}.parquet"
out.parent.mkdir(exist_ok=True)

SLOW_Q = 0.95          # "slow" = among the 5 % slowest requests of its service
MIN_REQ = 100          # keep services with at least 100 requests

t0 = time.time()
con = duckdb.connect()
con.execute("SET memory_limit='4GB'")

# 1) Read everything as text (otherwise rpcid '0.1' would be parsed as a number)
con.execute(f"""
CREATE TABLE raw AS
SELECT traceid, CAST(timestamp AS BIGINT) AS ts, rpcid, um, dm, rpctype,
       interface, ABS(TRY_CAST(rt AS DOUBLE)) AS rt
FROM read_csv({src}, header=true, all_varchar=true)
""")
n_raw = con.execute("SELECT count(*) FROM raw").fetchone()[0]

# 2) Cleaning: a call can be logged twice (client side and server side, with rt of
#    opposite signs) -> keep one row per (traceid, rpcid)
con.execute("""
CREATE TABLE calls AS
SELECT traceid, rpcid,
       min(ts) AS ts, any_value(dm) AS dm, any_value(rpctype) AS rpctype,
       any_value(interface) AS interface, max(rt) AS rt,
       length(rpcid) - length(replace(rpcid, '.', '')) AS depth,
       CASE WHEN rpcid = '0' THEN NULL
            ELSE regexp_replace(rpcid, '\\.[^.]*$', '') END AS parent
FROM raw GROUP BY traceid, rpcid
""")
n_calls = con.execute("SELECT count(*) FROM calls").fetchone()[0]

# 3) Shared ("hot") microservices: the 1 % of microservices that appear in the
#    largest number of distinct requests
con.execute("""
CREATE TABLE hot AS
WITH s AS (SELECT dm, count(DISTINCT traceid) AS n FROM calls
           WHERE dm IS NOT NULL AND dm NOT IN ('', '(?)', 'UNKNOWN') GROUP BY dm)
SELECT dm FROM s WHERE n >= (SELECT quantile_cont(n, 0.99) FROM s)
""")

# 4) Root = call '0': it gives the online service and the end-to-end latency.
#    97 % of the roots go through the same gateway (dm), so the "online service"
#    is defined as (entry microservice, called interface)
con.execute("""
CREATE TABLE roots AS
SELECT traceid, any_value(dm) || ':' || any_value(interface) AS service,
       any_value(interface) AS interface,
       max(rt) AS latency_ms, min(ts) AS ts
FROM calls WHERE rpcid = '0' GROUP BY traceid
""")

# 5) STRUCTURAL features only (no response time is used)
con.execute("""
CREATE TABLE fanout AS
SELECT traceid, max(k) AS max_fanout, avg(k) AS mean_fanout
FROM (SELECT traceid, parent, count(*) AS k FROM calls
      WHERE parent IS NOT NULL GROUP BY 1, 2) GROUP BY 1
""")
con.execute("""
CREATE TABLE feat AS
SELECT c.traceid,
       count(*)                                   AS n_calls,
       max(depth)                                 AS depth,
       count(DISTINCT dm)                         AS n_services,
       count(*) FILTER (WHERE rpctype = 'rpc')    AS n_rpc,
       count(*) FILTER (WHERE rpctype = 'mc')     AS n_mc,
       count(*) FILTER (WHERE rpctype = 'db')     AS n_db,
       count(*) FILTER (WHERE rpctype = 'mq')     AS n_mq,
       count(*) FILTER (WHERE rpctype = 'http')   AS n_http,
       count(*) FILTER (WHERE rpctype = 'userDefined') AS n_user,
       count(*) FILTER (WHERE rpctype IN ('mc', 'db')) AS n_stateful,
       count(*) FILTER (WHERE c.dm IN (SELECT dm FROM hot)) AS n_hot_calls,
       count(DISTINCT c.dm) FILTER (WHERE c.dm IN (SELECT dm FROM hot)) AS n_hot_services,
       avg(CASE WHEN c.dm IS NULL OR c.dm IN ('', '(?)', 'UNKNOWN')
                THEN 1.0 ELSE 0.0 END)            AS frac_missing_name
FROM calls c GROUP BY c.traceid
""")

# 5b) EARLY features: only the calls of the first two tiers (rpcid '0.x' and '0.x.y':
#     the gateway and the first microservice). They are issued at the very start,
#     long BEFORE the request ends -> early prediction. (Tier 1 alone is missing in
#     about 50 % of the traces because of sampling, hence two tiers.)
con.execute("""
CREATE TABLE early AS
SELECT traceid,
       count(*)                                         AS e_calls,
       count(DISTINCT dm)                               AS e_services,
       count(*) FILTER (WHERE rpctype = 'rpc')          AS e_rpc,
       count(*) FILTER (WHERE rpctype IN ('mc', 'db'))  AS e_stateful,
       count(*) FILTER (WHERE rpctype = 'mq')           AS e_mq,
       count(*) FILTER (WHERE rpctype = 'http')         AS e_http,
       count(*) FILTER (WHERE dm IN (SELECT dm FROM hot)) AS e_hot
FROM calls WHERE depth BETWEEN 1 AND 2 GROUP BY traceid
""")

# 6) "Slow" label per service, then export
con.execute(f"""
CREATE TABLE req AS
WITH base AS (
  SELECT r.traceid, r.ts, r.service, r.interface, r.latency_ms, f.*
         EXCLUDE (traceid), fo.max_fanout, fo.mean_fanout,
         coalesce(e.e_calls, 0) AS e_calls, coalesce(e.e_services, 0) AS e_services,
         coalesce(e.e_rpc, 0) AS e_rpc, coalesce(e.e_stateful, 0) AS e_stateful,
         coalesce(e.e_mq, 0) AS e_mq, coalesce(e.e_http, 0) AS e_http,
         coalesce(e.e_hot, 0) AS e_hot
  FROM roots r JOIN feat f USING (traceid)
  LEFT JOIN fanout fo USING (traceid)
  LEFT JOIN early e USING (traceid)
  WHERE r.service IS NOT NULL
), big AS (
  SELECT service FROM base GROUP BY service HAVING count(*) >= {MIN_REQ}
), thr AS (
  SELECT service, quantile_cont(latency_ms, {SLOW_Q}) AS p95
  FROM base WHERE service IN (SELECT service FROM big) GROUP BY service
)
SELECT b.*, coalesce(b.max_fanout, 0) AS max_fanout_, t.p95 AS service_p95,
       (b.latency_ms > t.p95)::INT AS slow
FROM base b JOIN thr t USING (service)
""")
con.execute("ALTER TABLE req DROP COLUMN max_fanout")
con.execute("ALTER TABLE req RENAME COLUMN max_fanout_ TO max_fanout")
con.execute("UPDATE req SET mean_fanout = coalesce(mean_fanout, 0)")
con.execute(f"COPY req TO '{out}' (FORMAT parquet)")

# 7) Summary (for the report: how many rows are kept at each step)
n_traces = con.execute("SELECT count(DISTINCT traceid) FROM calls").fetchone()[0]
n_roots = con.execute("SELECT count(*) FROM roots").fetchone()[0]
n_req, n_slow, n_serv = con.execute(
    "SELECT count(*), sum(slow), count(DISTINCT service) FROM req").fetchone()
print(f"raw calls              : {n_raw:>10,}")
print(f"calls after dedup      : {n_calls:>10,}  (-{n_raw - n_calls:,} duplicates)")
print(f"requests (traceid)     : {n_traces:>10,}")
print(f"  with a root call     : {n_roots:>10,}  ({n_roots / n_traces:.0%})")
print(f"  kept (service >= {MIN_REQ} req.) : {n_req:,}, {n_serv} services")
print(f"  slow                 : {n_slow:>10,}  ({n_slow / n_req:.1%})")
print(con.execute("SELECT round(avg(n_calls),1) calls, round(avg(depth),1) depth, "
              "round(avg(max_fanout),1) fanout, round(median(latency_ms)) p50_ms "
              "FROM req").df().to_string(index=False))
print(f"-> {out}  ({time.time() - t0:.0f} s)")
