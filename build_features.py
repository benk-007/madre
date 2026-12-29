"""Étape 1 du projet MADRE : des appels bruts aux features par requête.

Entrée  : MSCallGraph/MSCallGraph_<i>.csv  (1 ligne = 1 appel)
Sortie  : data/requests_<i>.parquet       (1 ligne = 1 requête)

Usage   : python build_features.py 0        (numéro du fichier de trace)
"""
import sys
import time
from pathlib import Path

import duckdb

# Usage : python build_features.py 0      (un fichier)
#         python build_features.py 0 1 2  (plusieurs fichiers lus ENSEMBLE : une requête
#                                          à cheval sur deux fichiers n'est pas coupée)
ids = sys.argv[1:] or ["0"]
src = "[" + ", ".join(f"'MSCallGraph/MSCallGraph_{i}.csv'" for i in ids) + "]"
i = "-".join(ids)
out = Path("data") / f"requests_{i}.parquet"
out.parent.mkdir(exist_ok=True)

SLOW_Q = 0.95          # « lent » = dans les 5 % les plus lents de son service
MIN_REQ = 100          # on garde les services qui ont au moins 100 requêtes

t0 = time.time()
con = duckdb.connect()
con.execute("SET memory_limit='4GB'")

# 1) Lecture : tout en texte (sinon '0.1' serait lu comme un nombre)
con.execute(f"""
CREATE TABLE raw AS
SELECT traceid, CAST(timestamp AS BIGINT) AS ts, rpcid, um, dm, rpctype,
       interface, ABS(TRY_CAST(rt AS DOUBLE)) AS rt
FROM read_csv({src}, header=true, all_varchar=true)
""")
n_raw = con.execute("SELECT count(*) FROM raw").fetchone()[0]

# 2) Nettoyage : un appel peut être enregistré 2 fois (côté client et côté
#    serveur, rt de signe opposé) -> une seule ligne par (traceid, rpcid)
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

# 3) Microservices « partagés » (hot spots) : le 1 % des microservices qui
#    apparaissent dans le plus de requêtes différentes
con.execute("""
CREATE TABLE hot AS
WITH s AS (SELECT dm, count(DISTINCT traceid) AS n FROM calls
           WHERE dm IS NOT NULL AND dm NOT IN ('', '(?)', 'UNKNOWN') GROUP BY dm)
SELECT dm FROM s WHERE n >= (SELECT quantile_cont(n, 0.99) FROM s)
""")

# 4) Racine = appel '0' : donne le service en ligne et la latence de bout en bout.
#    97 % des racines passent par la même passerelle (dm), donc le « service
#    en ligne » = (microservice d'entrée, interface appelée)
con.execute("""
CREATE TABLE roots AS
SELECT traceid, any_value(dm) || ':' || any_value(interface) AS service,
       any_value(interface) AS interface,
       max(rt) AS latency_ms, min(ts) AS ts
FROM calls WHERE rpcid = '0' GROUP BY traceid
""")

# 5) Features de STRUCTURE seulement (aucun temps de réponse dedans)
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

# 5b) Features PRÉCOCES : seulement les appels des 2 premiers niveaux (rpcid '0.x' et '0.x.y' :
#     la passerelle et le 1er microservice). Ils sont lancés au tout début,
#     bien AVANT la fin de la requête -> prédiction « à l'avance ». (Le niveau 1 seul
#     manque dans ~50 % des traces à cause de l'échantillonnage, d'où 2 niveaux.)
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

# 6) Étiquette « lent » par service, puis export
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

# 7) Résumé (pour le rapport : combien on garde à chaque étape)
n_traces = con.execute("SELECT count(DISTINCT traceid) FROM calls").fetchone()[0]
n_roots = con.execute("SELECT count(*) FROM roots").fetchone()[0]
n_req, n_slow, n_serv = con.execute(
    "SELECT count(*), sum(slow), count(DISTINCT service) FROM req").fetchone()
print(f"appels bruts           : {n_raw:>10,}")
print(f"appels après dédoublon : {n_calls:>10,}  (-{n_raw - n_calls:,} doublons)")
print(f"requêtes (traceid)     : {n_traces:>10,}")
print(f"  avec appel racine    : {n_roots:>10,}  ({n_roots / n_traces:.0%})")
print(f"  gardées (service >= {MIN_REQ} req.) : {n_req:,}, {n_serv} services")
print(f"  lentes               : {n_slow:>10,}  ({n_slow / n_req:.1%})")
print(con.execute("SELECT round(avg(n_calls),1) calls, round(avg(depth),1) depth, "
              "round(avg(max_fanout),1) fanout, round(median(latency_ms)) p50_ms "
              "FROM req").df().to_string(index=False))
print(f"-> {out}  ({time.time() - t0:.0f} s)")
