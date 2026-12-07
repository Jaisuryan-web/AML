import sqlite3

p = r"code\business_entity_resolution\blocker_test.sqlite.building"

c = sqlite3.connect(p)

print("TABLES:")
print(c.execute(
    "SELECT name FROM sqlite_master "
    "WHERE type='table' ORDER BY name"
).fetchall())

print("\nMETADATA:")
for row in c.execute("SELECT key, value FROM metadata ORDER BY key"):
    print(row)

print("\nCOUNTS:")
print("RECORDS:", c.execute("SELECT COUNT(*) FROM records").fetchone()[0])
print("POSTINGS:", c.execute("SELECT COUNT(*) FROM postings").fetchone()[0])
print("BLOCK_SIZES:", c.execute("SELECT COUNT(*) FROM block_sizes").fetchone()[0])

c.close()
