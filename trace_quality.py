"""Data-quality check: how much do the known errors of the trace affect our requests?

Huye et al. (ICPE '24) showed that the 2021 call-graph tables contain missing rows and
"context propagation errors": several different calls logged under the same rpcid.
Our pipeline keeps one row per (traceid, rpcid), so we measure here:
  1. how many (traceid, rpcid) groups mix several different callee microservices (dm),
     i.e. distinct calls that our de-duplication merges;
  2. how many of our KEPT requests contain at least one such group;
  3. for requests without a '0' root, how many start at another rpcid (e.g. '0.1').
Then train.py can be rerun without these requests: python train.py 0-1-2 0.95 clean

Usage: python trace_quality.py 0 1 2
"""
import json, sys
from pathlib import Path
import duckdb

ids = sys.argv[1:] or ["0"]
tag = "-".join(ids)
src = "[" + ", ".join(f"'MSCallGraph/MSCallGraph_{i}.csv'" for i in ids) + "]"
con = duckdb.connect()
con.execute("SET memory_limit='3GB'")
con.execute("SET preserve_insertion_order=false")

con.execute(f"""
CREATE TABLE g AS
SELECT traceid, rpcid, count(*) AS n_rows,
       count(DISTINCT CASE WHEN dm NOT IN ('', '(?)', 'UNKNOWN') THEN dm END) AS n_dm
FROM read_csv({src}, header=true, all_varchar=true)
GROUP BY traceid, rpcid
""")
q = lambda s: con.execute(s).fetchone()
groups, conflict = q("SELECT count(*), sum((n_dm > 1)::INT) FROM g")
traces, bad_traces = q("SELECT count(DISTINCT traceid), count(DISTINCT CASE WHEN n_dm > 1 THEN traceid END) FROM g")

# requests kept by build_features.py
con.execute(f"CREATE TABLE kept AS SELECT traceid FROM read_parquet('data/requests_{tag}.parquet')")
kept, kept_bad = q("""
SELECT count(*), sum(bad::INT) FROM (
  SELECT k.traceid, coalesce(max(g.n_dm > 1), false) AS bad
  FROM kept k LEFT JOIN g USING (traceid) GROUP BY k.traceid)""")
con.execute("""COPY (SELECT DISTINCT g.traceid FROM g JOIN kept USING (traceid) WHERE n_dm > 1)
               TO 'data/conflict_traces_""" + tag + """.parquet' (FORMAT parquet)""")

# rootless requests: where do they start?
rootless, start_01 = q("""
WITH t AS (SELECT traceid, bool_or(rpcid = '0') AS has_root,
                  bool_or(rpcid = '0.1') AS has_01, min(length(rpcid) - length(replace(rpcid, '.', ''))) AS min_depth
           FROM g GROUP BY traceid)
SELECT sum((NOT has_root)::INT), sum((NOT has_root AND min_depth = 1 AND has_01)::INT) FROM t""")

out = dict(rpcid_groups=groups, groups_with_several_dm=conflict,
           share_groups_with_several_dm=conflict / groups,
           requests=traces, requests_with_conflict=bad_traces, share_requests_with_conflict=bad_traces / traces,
           kept_requests=kept, kept_with_conflict=kept_bad, share_kept_with_conflict=kept_bad / kept,
           rootless_requests=rootless, rootless_starting_at_0_1=start_01,
           share_rootless_starting_at_0_1=start_01 / rootless)
for k, v in out.items():
    print(f"{k:32s} {v:.4f}" if isinstance(v, float) else f"{k:32s} {v}")
Path("results").mkdir(exist_ok=True)
Path(f"results/trace_quality_{tag}.json").write_text(json.dumps(out, indent=2))
