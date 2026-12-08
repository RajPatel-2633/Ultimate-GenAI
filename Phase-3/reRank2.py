from sentence_transformers import SentenceTransformer,CrossEncoder
from db import get_connection
from queryRewriter import rewrite_query

bi_encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("BAAI/bge-reranker-base")

def search_menu(user_query):
    plan = rewrite_query(user_query)
    print("Extracted Filters:",plan)

    city = plan["city"]
    max_price = plan["max_price"]
    tags = plan["dietary_tags"] if len(plan["dietary_tags"])>0 else None
    positive_query = plan["positive_query"]
    kw_query = plan["keywords"]

    exclude_patterns = ["%" + w + "%" for w in plan["exclude_words"]]
    exclude_param = exclude_patterns if len(exclude_patterns) > 0 else None

    q_vec = bi_encoder.encode(
        f"Represent this sentence for searching relevant passages: {positive_query}",
        normalize_embeddings=True
    )

    connection = get_connection()
    with connection.transaction():
        connection.execute("SET LOCAL hnsw.iterative_scan=relaxed_order;")
        candidates = connection.execute("""
        WITH semantic AS (
            SELECT id, dish_name, description, price_inr,
                   ROW_NUMBER() OVER (ORDER BY embedding <=> %s) AS vec_rank
            FROM menu_items
            WHERE is_available = TRUE
              AND (%s::text IS NULL OR city = %s)
              AND (%s::int IS NULL OR price_inr <= %s)
              AND (%s::text[] IS NULL OR dietary_tag = ANY(%s))
              AND (%s::text[] IS NULL OR NOT (dish_name ILIKE ANY(%s) OR description ILIKE ANY(%s)))
            LIMIT 20
        ),
        keyword AS (
            SELECT id, dish_name, description, price_inr,
                   ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) DESC) AS kw_rank
            FROM menu_items
            WHERE is_available = TRUE
              AND (%s::text IS NULL OR city = %s)
              AND (%s::int IS NULL OR price_inr <= %s)
              AND (%s::text[] IS NULL OR dietary_tag = ANY(%s))
              AND (%s::text[] IS NULL OR NOT (dish_name ILIKE ANY(%s) OR description ILIKE ANY(%s)))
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
        LIMIT 20;
        """,(
            q_vec, city, city, max_price, max_price, tags, tags,exclude_param, exclude_param, exclude_param,
            kw_query, city, city, max_price, max_price, tags, tags,exclude_param, exclude_param, exclude_param, kw_query
        )).fetchall()

    connection.close()

    if not candidates:
        print("\nNo matching dishes found.")
        return

    clean_candiates = []
    for row in candidates:
        full_text = (row[0] + " " + row[1]).lower()
        has_excluded = False
        for word in plan["exclude_words"]:
            if word.lower() in full_text:
                has_excluded = True
                break
        if not has_excluded:
            clean_candiates.append(row)

    pairs = []
    for row in clean_candiates:
        pairs.append((positive_query,row[0]+ " - " + row[1]))

    scores = reranker.predict(pairs)

    scored_results = []

    for i in range(len(clean_candiates)):
        scored_results.append((scores[i],clean_candiates[i]))

    scored_results.sort(reverse=True)

    print("\n--- FINAL TOP 5 RESULTS ---")
    for score, row in scored_results[:5]:
        print(round(float(score), 2), "|", row[0], "| ₹", row[2])

if __name__ == "__main__":
    search_menu("High protein veg meal in Ahmedabad under 250 without paneer or soya")