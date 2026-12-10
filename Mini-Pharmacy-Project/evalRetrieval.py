import json
import math
from sentence_transformers import SentenceTransformer,CrossEncoder
from db import get_connection
from searchMeds import rewrite_query

bi_encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("BAAI/bge-reranker-base")


def search_vector_only(user_query,top_k=5):
    q_vec = bi_encoder.encode(
        f"Represent this sentence for searching relevant passages : {user_query}",
        normalize_embeddings=True
    )
    connection = get_connection()
    rows = connection.execute("""
    SELECT brand_name FROM medications
    ORDER BY embedding <=>%s
    LIMIT %s;
    """,(q_vec,top_k)).fetchall()

    connection.close()

    brands = []
    for row in rows:
        brands.append(row[0])

    return brands

def search_hybrid_only(user_query,top_k=5):
    q_vec = bi_encoder.encode(f"Represent this sentence for searching relevant passages: {user_query}",
    normalize_embeddings=True
    )

    kw_query = " OR ".join(user_query.split())

    connection = get_connection()

    with connection.transaction():
        connection.execute("SET LOCAL hnsw.iterative_scan=relaxed_order;")
        rows = connection.execute("""
        WITH semantic AS(
        SELECT id,brand_name,
        ROW_NUMBER() OVER (ORDER BY embedding <=> %s) AS vec_rank
        FROM medications
        LIMIT 20 
        ),
        keyword AS (
        SELECT id,brand_name,
        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_tsv,websearch_to_tsquery('english',%s))DESC) AS kw_rank
        FROM medications
        WHERE search_tsv @@websearch_to_tsquery('english',%s)
        LIMIT 20
        )
        SELECT COALESCE(s.brand_name,k.brand_name) AS brand_name,
        (COALESCE(1.0/(60 + s.vec_rank),0) + COALESCE(1.0/ (60 + k.kw_rank),0)) AS rrf_score
        FROM semantic s
        FULL OUTER JOIN keyword k on s.id = k.id
        ORDER BY rrf_score DESC 
        LIMIT %s;
        """,(q_vec,kw_query,kw_query,top_k)).fetchall()

    connection.close()

    brands = []
    for row in rows:
        brands.append(row[0])

    return brands


def search_medications(user_query,top_k=5):
    plan = rewrite_query(user_query)
    print("Extracted Plan:",json.dumps(plan,indent=2))
    otc_only = plan.get("otc_only")
    exclude_classes = plan.get("exclude_classes",[]) 
    positive_query = plan["positive_query"]
    kw_query = " OR ".join(positive_query.split())

    exclude_classes_param = exclude_classes if len(exclude_classes)>0 else None

    exclude_contradiction = ["%" + w + "%" for w in plan.get("exclude_contraindications", [])]
    exclude_contradiction_param = exclude_contradiction if len (exclude_contradiction)>0 else None

    exclude_words = ["%" + w + "%" for w in plan.get("exclude_words", [])]
    exclude_words_param = exclude_words if len(exclude_words)>0 else None

    q_vec = bi_encoder.encode(
        f"Represent this sentence for searching relevant passages: {positive_query}",
        normalize_embeddings=True
    )
    connection = get_connection()

    with connection.transaction():
        connection.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        candidates = connection.execute("""
        WITH semantic AS (
            SELECT id,brand_name, generic_salt, drug_class, indications, contraindications, otc_available,
            ROW_NUMBER() OVER (ORDER BY embedding <=> %s)AS vec_rank
            FROM medications
            WHERE is_approved = TRUE
            AND(%s::boolean IS NULL OR otc_available = %s)
            AND(%s::text[] IS NULL OR NOT (drug_class = ANY(%s)))
            AND(%s::text[] IS NULL OR NOT (contraindications ILIKE ANY(%s)))
            AND(%s::text[] IS NULL OR NOT (brand_name ILIKE ANY(%s) OR generic_salt ILIKE ANY(%s)))
            LIMIT 20
        ),
        keyword AS (
        SELECT id,brand_name, generic_salt, drug_class, indications, contraindications, otc_available,
        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english',%s))DESC) AS kw_rank
        FROM medications
        WHERE is_approved = TRUE
        AND(%s::boolean IS NULL OR otc_available = %s)
        AND(%s::text[] IS NULL OR NOT (drug_class = ANY(%s)))
        AND(%s::text[] IS NULL OR NOT (contraindications ILIKE ANY(%s)))
        AND(%s::text[] IS NULL OR NOT (brand_name ILIKE ANY(%s) OR generic_salt ILIKE ANY(%s)))
        AND search_tsv @@ websearch_to_tsquery('english',%s)
        LIMIT 20
        )
        SELECT COALESCE(s.id, k.id) AS id,
        COALESCE(s.brand_name,k.brand_name) AS brand_name,
        COALESCE(s.generic_salt,k.generic_salt) AS generic_salt,
        COALESCE(s.drug_class, k.drug_class) AS drug_class,
        COALESCE(s.indications, k.indications) AS indications,
        COALESCE(s.contraindications, k.contraindications) AS contraindications,
        COALESCE(s.otc_available, k.otc_available) AS otc_available,
        (COALESCE(1.0/(60 + s.vec_rank),0)+ COALESCE(1.0/(60 + k.kw_rank),0)) AS rrf_score
        FROM semantic s
        FULL OUTER JOIN keyword k ON s.id = k.id
        ORDER BY rrf_score DESC
        LIMIT 15;
         """,(
             q_vec, otc_only, otc_only, exclude_classes_param, exclude_classes_param,exclude_contradiction_param, exclude_contradiction_param,exclude_words_param,exclude_words_param,exclude_words_param,
             kw_query, otc_only, otc_only,exclude_classes_param, exclude_classes_param,exclude_contradiction_param,exclude_contradiction_param,exclude_words_param,exclude_words_param,exclude_words_param,kw_query
         )).fetchall()

    connection.close()

    if not candidates:
        return []
    pairs = []
    for row in candidates:
        med_text = f"{row[1]} ({row[2]}) - {row[3]}: {row[4]}"
        pairs.append((positive_query,med_text))

    scores = reranker.predict(pairs)

    scored_result = []
    for i in range(len(candidates)):
        scored_result.append((scores[i],candidates[i][1]))
    scored_result.sort(reverse=True)

    top_brands = []
    for score,brand in scored_result[:top_k]:
        top_brands.append(brand)

    return top_brands


def compute_metrics(predicted_brands,expected_brands,k=5):
    top_k = predicted_brands[:k]


    if len(expected_brands)==0:
        if len(top_k)==0:
            return 1.0, 1.0, 1.0
        else:
            return 0.0, 0.0, 0.0

    #Recall@K
    hits = 0
    for brand in expected_brands:
        if brand in top_k:
            hits+=1
    recall = hits/len(expected_brands)

    # Reciprocal Rank (For MRR)
    rr = 0.0
    for index in range(len(top_k)):
        if top_k[index] in expected_brands:
            rr = 1.0 / (index+1)
            break

    # nDCG@K
    dcg = 0.0
    for index in range(len(top_k)):
        if top_k[index] in expected_brands:
            dcg+= 1.0/ math.log2(index+2)

    ideal_hits =  min(len(expected_brands),k)
    idcg = 0.0
    for index in range(ideal_hits):
        idcg+= 1.0/math.log2(index+2)

    ndcg = dcg/idcg if idcg>0 else 0.0

    return recall,rr,ndcg



def run_benchmark():
    with open("golden_dataset.json","r") as f:
        dataset = json.load(f)

    stages = {
        "1. Vector Only (HNSW)": search_vector_only,
        "2. Hybrid RRF (HNSW+GIN)": search_hybrid_only,
        "3. Full 3-Stage Pipeline": search_medications
    }

    print(f"Running evaluation across {len(dataset)} golden queries...\n")

    for stage_name,search_fn in stages.items():
        total_recall = 0.0
        total_mrr = 0.0
        total_ndcg = 0.0
        misses = []

        for item in dataset:
            query = item["query"]
            expected = item["expected_brands"]
            predicted = search_fn(query,top_k=5)

            recall,rr, ndcg = compute_metrics(predicted,expected,k=5)
            total_recall+=recall
            total_mrr+=rr
            total_ndcg+=ndcg

            if recall < 1.0 or rr< 0.5:
                misses.append((item["id"],query, expected,predicted[:3]))

        n = len(dataset)
        print(f"=== {stage_name} ===")
        print(f"Recall@5 : {round(total_recall / n, 3)}")
        print(f"MRR      : {round(total_mrr / n, 3)}")
        print(f"nDCG@5   : {round(total_ndcg / n, 3)}")
        print(f"Weak/Missed Queries ({len(misses)}):")
        for qid, qtext, exp, pred in misses:
            print(f"   [{qid}] '{qtext}' -> Expected: {exp} | Got Top 3: {pred}")
        print("-" * 60)


if __name__ == "__main__":
    run_benchmark()


    