"""Per-connection catalogue scope for the PCFBench reference-product picklist."""
def apply_product_scope(connection, products, table="records"):
    if products is None:
        return connection
    column = {"records": "product", "features": "reference_product"}[table]
    connection.create_function("in_pcf_picklist", 1,
        lambda name: (name or "").strip().lower() in products, deterministic=True)
    query_only = connection.execute("PRAGMA query_only").fetchone()[0]
    try:
        connection.execute("PRAGMA query_only=OFF")
        connection.execute(f"CREATE TEMP VIEW {table} AS SELECT * FROM main.{table} WHERE in_pcf_picklist({column})")
    finally:
        connection.execute(f"PRAGMA query_only={int(query_only)}")
    return connection
