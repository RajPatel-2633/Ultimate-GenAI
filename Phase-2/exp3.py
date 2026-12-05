from sentence_transformers import SentenceTransformer
from db import get_connection

connection = get_connection()

query = "high protein vegetarian meal"
kw_query = " OR ".join(query.split())

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
q_vec = model.encode(f"Represent this sentence for searching relevant passages: {query}",normalize_embeddings=True)

with connection.transaction():
    connection.execute("SET LOCAL hnsw.iterative_scan = relaxed_order;")
    rows = connection.execute("""
    WITH semantic AS (
        SELECT id, dish_name, dietary_tag, price_inr,
        ROW_NUMBER() OVER (ORDER BY embedding<=>%s) AS vec_rank
        FROM menu_items
        WHERE city='Ahmedabad'
        AND dietary_tag IN ('high-protein-veg','veg','vegan')
        AND price_inr <= 250
        AND is_available = True
        LIMIT 20
    ),
    keyword AS(
        SELECT id, dish_name, dietary_tag, price_inr,
        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english',%s)) DESC) AS kw_rank
        FROM menu_items
        WHERE city='Ahmedabad'
        AND dietary_tag IN ('high-protein-veg','veg','vegan')
        AND price_inr <= 250
        AND is_available = True
        AND search_tsv @@ websearch_to_tsquery('english', %s)
        LIMIT 20
    )
    SELECT COALESCE (s.dish_name,k.dish_name) AS dish,
           COALESCE (s.dietary_tag,k.dietary_tag) AS tag,
           COALESCE (s.price_inr,k.price_inr) AS price,
           s.vec_rank,
           k.kw_rank,
           ROUND ((COALESCE(1.0 / (60 + s.vec_rank),0) + COALESCE(1.0 / (60 + k.kw_rank),0))::numeric, 5) AS rrf_score
           FROM semantic s
           FULL OUTER JOIN keyword k ON s.id = k.id
           ORDER BY rrf_score DESC
           LIMIT 5;
""", (q_vec, kw_query, kw_query)).fetchall()


print("--- 3-WAY HYBRID SEARCH (SQL + VECTOR + KEYWORD RRF) ---")
for r in rows:
    print(r)

connection.close()


