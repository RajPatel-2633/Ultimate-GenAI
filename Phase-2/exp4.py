from sentence_transformers import SentenceTransformer
from db import get_connection

connection = get_connection()

query = "order delayed late delivery refund compensation"
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
q_vec = model.encode(f"Represent this sentence for searching relevant passages: {query}", normalize_embeddings=True)

print("--- WITHOUT FILTER ---")

rows_wo_filter = connection.execute("""
    SELECT policy_code, policy_year, is_active, chunk_text
    FROM support_policies
    ORDER BY embedding <=> %s
    LIMIT 3;
""", (q_vec,)).fetchall()

for r in rows_wo_filter:
    print(r)


print("\n--- WITH FILTER (is_active = TRUE) ---")
rows_with_filter = connection.execute("""
    SELECT policy_code, policy_year, is_active, chunk_text
    FROM support_policies
    WHERE is_active = TRUE
    ORDER BY embedding <=> %s
    LIMIT 3;
""", (q_vec,)).fetchall()

for row in rows_with_filter:
    print(row)

connection.close()




