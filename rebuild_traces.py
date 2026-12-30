"""Repair the call graphs with CASPER, then compute the same features on the repaired graphs.

CASPER (Huye et al., ICPE 2024) uses the duplicated rows of the trace to split calls that share one
rpcid and to add the missing parents. We run its "rebuild" mode on the requests we kept, with one
correction: the original code finds the descendants of a call with startswith("0.1"), which also
matches its siblings "0.10", "0.11"... and drops them. We ask for "0.1." instead.
Its code has no licence, so it is not copied in this repository. Download it first:

  mkdir -p casper && curl -L -o casper/trace_builder.py \
      https://raw.githubusercontent.com/docc-lab/casper/main/trace_builder.py

Usage: python rebuild_traces.py 0-1-2 [--procs 4] [--sample 0]
Output: data/requests_<tag>r.parquet : same requests, same latency and service, repaired features.
        It works directly with train.py:  python train.py <tag>r 0.95
The run is long (hours) but it can be stopped and restarted: finished chunks are kept.
"""
import argparse, contextlib, io, json, os, sys, tempfile, time, warnings
from multiprocessing import Pool
from pathlib import Path
import duckdb

warnings.filterwarnings("ignore")
CHUNK = 100                        # requests per file: CASPER scans its whole file for each request


def without_descendants(self, rpcids, trace, rpcid):
    """Replaces delete_downstream_rpcids: remove a call and its descendants, but keep its siblings."""
    return [r for r in rpcids if r != rpcid and not r.startswith(rpcid + ".")]


def rebuild(job):
    """Run CASPER on one chunk of requests, in a temporary folder. Keep the repaired calls."""
    c, work = job
    out = work / f"{c:05d}.parquet"
    if out.exists():
        return
    sys.path.insert(0, "casper"); warnings.filterwarnings("ignore")
    import trace_builder
    trace_builder.AlibabaTraceBuilder.delete_downstream_rpcids = without_descendants
    t, log, con = time.time(), io.StringIO(), duckdb.connect(config=dict(threads=1, memory_limit="500MB"))
    with tempfile.TemporaryDirectory() as tmp:
        # same columns as the original files (CASPER writes its added rows with an "Unnamed: 0" column)
        con.execute(f"""COPY (SELECT 0 AS "Unnamed: 0", * EXCLUDE (chunk) FROM '{work}/raw.parquet' WHERE chunk = {c})
                        TO '{tmp}/in.csv.gz' (HEADER, COMPRESSION gzip)""")
        with contextlib.redirect_stdout(log):
            b = trace_builder.AlibabaTraceBuilder(mode=["rebuild"], **{"output-mode": ["csv"]})
            b.set_year("2021"); b.set_trace_files([f"{tmp}/in.csv.gz"]); b.set_thread_counter(0)
            b.init_file_counter(0); b.set_output_dir(f"{tmp}/"); b.build_traces()
        # one row per repaired rpcid; a missing parent is added once per child, hence the GROUP BY
        con.execute(f"""COPY (SELECT traceid, rpcid, any_value(dm) AS dm, any_value(rpctype) AS rpctype,
                {b.n_cp_affected_traces} AS n_cp, {b.n_dl_affected_traces} AS n_dl, {b.n_unaffected_traces} AS n_ok,
                {b.n_traces} AS n_traces, {log.getvalue().count("cannot build span")} AS n_lost, {time.time() - t}::DOUBLE AS seconds
            FROM read_csv('{tmp}/output-rebuild/*.csv', header=true, delim=',', all_varchar=true, union_by_name=true)
            GROUP BY traceid, rpcid) TO '{out}.tmp' (FORMAT parquet)""")
    os.replace(f"{out}.tmp", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag"); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--sample", type=int, default=0, help="only the first N chunks (speed test)")
    a = ap.parse_args()
    work = Path(f"data/casper_{a.tag}"); work.mkdir(parents=True, exist_ok=True)
    files = "[" + ", ".join(f"'MSCallGraph/MSCallGraph_{i}.csv'" for i in a.tag.split("-")) + "]"
    con = duckdb.connect(config=dict(memory_limit="3GB"))

    # 1) CASPER needs all the raw rows of a request together: sort the kept requests by (random) chunk
    raw = work / "raw.parquet"
    if not raw.exists():
        con.execute(f"""CREATE TABLE req AS SELECT traceid, (row_number() OVER (ORDER BY hash(traceid)) - 1) // {CHUNK} AS chunk
                        FROM 'data/requests_{a.tag}.parquet'""")
        con.execute(f"""COPY (SELECT chunk, traceid, timestamp, rpcid, coalesce(nullif(um, ''), '(?)') AS um, rpctype,
                               coalesce(nullif(dm, ''), '(?)') AS dm, coalesce(nullif(interface, ''), '(?)') AS interface, rt
                        FROM read_csv({files}, header=true, all_varchar=true) JOIN req USING (traceid)
                        ORDER BY chunk, traceid) TO '{raw}.tmp' (FORMAT parquet, ROW_GROUP_SIZE 20000)""")
        os.replace(f"{raw}.tmp", raw)
    n = con.execute(f"SELECT max(chunk) + 1 FROM '{raw}'").fetchone()[0]
    jobs = [(c, work) for c in range(a.sample or n)]

    # 2) CASPER
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, _ in enumerate(pool.imap_unordered(rebuild, jobs), 1):
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if a.sample:
        sys.exit()

    # 3) Same features as build_features.py, on the repaired calls. Labels (service, latency) do not change.
    chunks = f"read_parquet('{work}/[0-9]*.parquet')"
    con.execute(f"""CREATE TABLE calls AS SELECT traceid, rpcid, dm, rpctype,
               length(rpcid) - length(replace(rpcid, '.', '')) AS depth,
               CASE WHEN contains(rpcid, '.') THEN regexp_replace(rpcid, '\\.[^.]*$', '') END AS parent
        FROM {chunks}""")
    con.execute("""CREATE TABLE hot AS WITH s AS (SELECT dm, count(DISTINCT traceid) AS n FROM calls
                   WHERE dm NOT IN ('', '(?)', 'UNKNOWN') GROUP BY dm)
                   SELECT dm FROM s WHERE n >= (SELECT quantile_cont(n, 0.99) FROM s)""")
    con.execute("""CREATE TABLE fan AS SELECT traceid, max(k) AS max_fanout, avg(k) AS mean_fanout FROM
                   (SELECT traceid, parent, count(*) AS k FROM calls WHERE parent IS NOT NULL GROUP BY 1, 2) GROUP BY 1""")
    con.execute("""CREATE TABLE feat AS SELECT traceid, count(*) AS n_calls, max(depth) AS depth,
            count(DISTINCT dm) AS n_services, count(*) FILTER (rpctype = 'rpc') AS n_rpc,
            count(*) FILTER (rpctype = 'mc') AS n_mc, count(*) FILTER (rpctype = 'db') AS n_db,
            count(*) FILTER (rpctype = 'mq') AS n_mq, count(*) FILTER (rpctype = 'http') AS n_http,
            count(*) FILTER (rpctype = 'userDefined') AS n_user,
            count(*) FILTER (rpctype IN ('mc', 'db')) AS n_stateful,
            count(*) FILTER (dm IN (SELECT dm FROM hot)) AS n_hot_calls,
            count(DISTINCT dm) FILTER (dm IN (SELECT dm FROM hot)) AS n_hot_services,
            avg((dm IS NULL OR dm IN ('', '(?)', 'UNKNOWN'))::INT) AS frac_missing_name
        FROM calls GROUP BY traceid""")
    keep = "traceid, ts, service, interface, latency_ms, service_p95, slow, e_calls, e_services, e_rpc, e_stateful, e_mq, e_http, e_hot"
    con.execute(f"""COPY (SELECT q.*, f.* EXCLUDE (traceid), coalesce(max_fanout, 0) AS max_fanout, coalesce(mean_fanout, 0) AS mean_fanout
        FROM (SELECT {keep} FROM 'data/requests_{a.tag}.parquet') q JOIN feat f USING (traceid) LEFT JOIN fan USING (traceid))
        TO 'data/requests_{a.tag}r.parquet.tmp' (FORMAT parquet)""")
    os.replace(f"data/requests_{a.tag}r.parquet.tmp", f"data/requests_{a.tag}r.parquet")
    s = con.execute(f"""SELECT count(*) AS requests, avg(o.n_calls) AS calls_before, avg(r.n_calls) AS calls_after,
            median(o.n_calls) AS median_before, median(r.n_calls) AS median_after, avg(o.depth) AS depth_before,
            avg(r.depth) AS depth_after, avg(o.max_fanout) AS fanout_before, avg(r.max_fanout) AS fanout_after,
            avg((o.n_calls <> r.n_calls)::INT) AS share_changed, avg((r.n_calls > o.n_calls)::INT) AS share_with_added_calls,
            avg((r.n_calls < o.n_calls)::INT) AS share_with_fewer_calls, avg((r.n_calls < 0.5 * o.n_calls)::INT) AS share_losing_half
        FROM 'data/requests_{a.tag}.parquet' o JOIN 'data/requests_{a.tag}r.parquet' r USING (traceid)""").df().iloc[0].to_dict()
    s.update(con.execute(f"""SELECT sum(n_cp) / sum(n_traces) AS share_shared_rpcid, sum(n_dl) / sum(n_traces) AS share_missing_parent,
            sum(n_ok) / sum(n_traces) AS share_no_error, sum(n_lost) AS build_errors, sum(seconds) / 3600 AS cpu_hours
        FROM (SELECT DISTINCT filename, n_cp, n_dl, n_ok, n_traces, n_lost, seconds
              FROM read_parquet('{work}/[0-9]*.parquet', filename=true, union_by_name=true))""").df().iloc[0].to_dict())
    Path(f"results/casper_{a.tag}.json").write_text(json.dumps(s, indent=2, default=float))
    print(json.dumps(s, indent=2, default=float))
