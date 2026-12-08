from sentence_transformers import SentenceTransformer,CrossEncoder
from db import get_connection
from queryRewriter import rewrite_query

connection = get_connection()

query = "spicy gravy dish with rich tomato and butter flavor"
kw_query = " OR ".join(query.split())


bi_encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("BAAI/bge-reranker-base")

q_vec = bi_encoder.encode(
    f"Represent this sentence for searching relevant passages: {query}",
    normalize_embeddings=True
)

with connection.transaction():
    connection.execute("SET LOCAL hnsw.iterative_scan = relaxed_order;")
    candidates = connection.execute("""
    WITH semantic AS (
        SELECT id, dish_name, description, price_inr,
               ROW_NUMBER() OVER (ORDER BY embedding <=> %s) AS vec_rank
        FROM menu_items
        WHERE city = 'Ahmedabad'
          AND dietary_tag IN ('high-protein-veg', 'veg', 'vegan')
          AND price_inr <= 350
          AND is_available = TRUE
        LIMIT 20
    ),
    keyword AS (
        SELECT id, dish_name, description, price_inr,
               ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) DESC) AS kw_rank
        FROM menu_items
        WHERE city = 'Ahmedabad'
          AND dietary_tag IN ('high-protein-veg', 'veg', 'vegan')
          AND price_inr <= 350
          AND is_available = TRUE
          AND search_tsv @@ websearch_to_tsquery('english', %s)
        LIMIT 20
    )
    SELECT COALESCE(s.dish_name, k.dish_name) AS dish_name,
           COALESCE(s.description, k.description) AS description,
           COALESCE(s.price_inr, k.price_inr) AS price_inr,
           (COALESCE(1.0 / (60 + s.vec_rank), 0) + COALESCE(1.0 / (60 + k.kw_rank), 0)) AS rrf_score
    FROM semantic s
    FULL OUTER JOIN keyword k ON s.id = k.id
    ORDER BY rrf_score DESC
    LIMIT 15;
    """, (q_vec, kw_query, kw_query)).fetchall()


connection.close()

print("--- STAGE 1 TOP 5 (BEFORE RE-RANKING) ---")
for row in candidates[:5]:
    print(row[0], row[2])


pairs = []
for row in candidates:
    dish_text = row[0] + " - " + row[1]
    pairs.append((query, dish_text))

scores = reranker.predict(pairs)

scored_results = []
for i in range(len(candidates)):
    scored_results.append((scores[i], candidates[i]))

scored_results.sort(reverse=True)


print("\n--- STAGE 2 TOP 5 (AFTER RE-RANKING) ---")
for score, row in scored_results[:5]:
    print(round(float(score), 2), row[0], row[2])