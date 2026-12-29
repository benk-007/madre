import duckdb
f = "MSCallGraph/MSCallGraph_0.csv"
t = f"read_csv_auto('{f}')"
print(duckdb.sql(f"SELECT * FROM {t} LIMIT 5"))
print(duckdb.sql(f"SELECT COUNT(*) AS lignes, COUNT(DISTINCT traceid) AS traces FROM {t}"))
print(duckdb.sql(f"SELECT COUNT(DISTINCT traceid) AS traces_avec_racine FROM {t} WHERE CAST(rpcid AS VARCHAR) = '0'"))
print(duckdb.sql(f"""SELECT
  ROUND(COUNT(*) FILTER (WHERE um IS NULL OR um IN ('(?)','','NAN'))*100.0/COUNT(*),2) AS pct_um_manquant,
  ROUND(COUNT(*) FILTER (WHERE dm IS NULL OR dm IN ('(?)','','NAN'))*100.0/COUNT(*),2) AS pct_dm_manquant
FROM {t}"""))
