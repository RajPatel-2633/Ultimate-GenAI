import os
import psycopg
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer,CrossEncoder
from db import get_connection
from groq import Groq
import json

load_dotenv()

client = Groq(api_key=os.environ["GROQ_API_KEY"])

bi_encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("BAAI/bge-reranker-base")

SYSTEM_PROMPT = """
You translate a user's pharmacy or symptom search query into clean JSON filters.
Return ONLY valid JSON with these exact 6 keys:
- "otc_only": boolean or null (true if user asks for "over the counter" or "without prescription", otherwise null)
- "exclude_classes": list of drug classes to exclude (e.g., ["NSAID", "NSAID-Combination", "Antibiotic-Penicillin"]). Empty list [] if none.
- "exclude_contraindications": list of risk words to exclude from warnings (e.g., ["ulcer", "drowsiness", "sedation", "kidney", "liver"]). Empty list [] if none.
- "exclude_words": list of specific salts or brands to exclude (e.g., ["ibuprofen", "aspirin"]). Empty list [] if none.
- "positive_query": clean symptom, condition, or medicine search intent without exclusions or OTC constraints.
- "keywords": important medical/symptom words joined with OR (e.g., "fever OR headache OR paracetamol").
"""

def rewrite_query(user_query):
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role":"system","content":SYSTEM_PROMPT},
            {"role":"user","content":user_query}
        ],
        response_format={"type":"json_object"},
        temperature=0
    )

    return json.loads(response.choices[0].message.content)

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
        print("\nNo safe matching medications found.")
        return []
    pairs = []
    for row in candidates:
        med_text = f"{row[1]} ({row[2]}) - {row[3]}: {row[4]}"
        pairs.append((positive_query,med_text))

    scores = reranker.predict(pairs)

    scored_result = []
    for i in range(len(candidates)):
        scored_result.append((scores[i],candidates[i]))
    scored_result.sort(reverse=True)

    print("\n--- FINAL TOP RESULTS ---")
    for score,row in scored_result[:top_k]:
        if row[6] == True:
            otc_label = "OTC"
        else:
            otc_label = "Rx"
        print(round(float(score),2),"|",row[1],"|",row[2],"|",otc_label)
        print(" Treats:",row[4])

    return scored_result[:top_k]

if __name__ == "__main__":
    print("=== TEST 1: Ulcer-Safe OTC Fever & Headache ===")
    search_medications("Over the counter fever and headache relief safe for stomach ulcer patients, no NSAIDs")

    print("\n=== TEST 2: Non-Drowsy Allergy Relief ===")
    search_medications("Over the counter medicine for seasonal sneezing and hay fever without drowsiness")

    
        



