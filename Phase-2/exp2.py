import time
from sentence_transformers import SentenceTransformer
from db import get_connection

connection = get_connection()

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
q_vec = model.encode(f"Represent this sentence for searching relevant passages: high protein meal",normalize_embeddings=True)

start = time.perf_counter()
plan_before = connection.execute("""
    EXPLAIN ANALYZE
    SELECT dish_name, price_inr FROM menu_items
    ORDER BY embedding <=> %s LIMIT 5;
""",(q_vec,)).fetchall()

ms_before = (time.perf_counter()-start)*1000

print(f"--- BEFORE HNSW INDEX ({ms_before:.1f} ms round-trip) ---")
for line in plan_before[:4]:
    print(line[0])


print("\n Building HSNW index on 25,000 vectors")
connection.execute("CREATE INDEX IF NOT EXISTS idx_menu_hnsw ON menu_items USING hnsw (embedding vector_cosine_ops);")

connection.commit()

start = time.perf_counter()
plan_after =  connection.execute("""
    EXPLAIN ANALYZE
    SELECT dish_name, price_inr FROM menu_items
    ORDER BY embedding <=> %s LIMIT 5;
""",(q_vec,)).fetchall()

ms_after = (time.perf_counter()-start)*1000

print(f"\n--- AFTER HNSW INDEX ({ms_after:.1f} ms round-trip) ---")
for line in plan_after[:4]:
    print(line[0])

connection.close()


