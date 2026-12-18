import os
import json
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer,CrossEncoder
from groq import Groq
from db import get_connection
from searchMeds import rewrite_query

load_dotenv()

client = Groq(api_key=os.environ["GROQ_API_KEY"])
bi_encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("BAAI/bge-reranker-base")


ANSWER_PROMPT = """
You are a clinical pharamcy assistant. Answer the user's query using ONLY the retrieved medications provided below.

Strict Rules:
1. ONLY mention medications, active salts, uses, OTC/Rx status, and warnings explicitly present in the Retrieved Medications.
2. Never invent dosage schedules (e.g. Do not say "take twice daily after meals" unless stated in the context.)
3. If no medications were retrieved, clearly state that no approved matching medication was found in the database and advise consulting a doctor.
4. Always note whether each recommended option is Over-the-Counter (OTC) or Prescription-only (Rx) and mention any relevant warnings from the record.
"""


def retrieve_context(user_query,top_k=3):
    plan = rewrite_query(user_query)
    otc_only = plan.get("otc_only")
    exclude_classes = plan.get("exclude_classes",[])
    positive_query = plan["positive_query"]
    kw_query = " OR ".join(positive_query.split())

    exclude_classes_param = exclude_classes if len(exclude_classes) > 0 else None

    exclude_contra = []
    for w in plan.get("exclude_contraindications", []):
        exclude_contra.append("%" + w + "%")
    exclude_contra_param = exclude_contra if len(exclude_contra) > 0 else None

    exclude_words = []
    for w in plan.get("exclude_words", []):
        exclude_words.append("%" + w + "%")

    exclude_words_param = exclude_words if len(exclude_words) > 0 else None

    q_vec = bi_encoder.encode(f"Represent this sentence for searching relevant passages: {positive_query}",
    normalize_embeddings=True)

    connection = get_connection()
    with connection.transaction():
        connection.execute("SET LOCAL hsnw.iterative_scan = relaxed_order")
        candidates = connection.execute("""
        WITH semantic AS (
            SELECT id, brand_name, generic_salt, drug_class, indications, contraindications, otc_available,
                   ROW_NUMBER() OVER (ORDER BY embedding <=> %s) AS vec_rank
            FROM medications
            WHERE is_approved = TRUE
              AND (%s::boolean IS NULL OR otc_available = %s)
              AND (%s::text[] IS NULL OR NOT (drug_class = ANY(%s)))
              AND (%s::text[] IS NULL OR NOT (contraindications ILIKE ANY(%s)))
              AND (%s::text[] IS NULL OR NOT (brand_name ILIKE ANY(%s) OR generic_salt ILIKE ANY(%s)))
            LIMIT 20
        ),
        keyword AS (
            SELECT id, brand_name, generic_salt, drug_class, indications, contraindications, otc_available,
                   ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) DESC) AS kw_rank
            FROM medications
            WHERE is_approved = TRUE
              AND (%s::boolean IS NULL OR otc_available = %s)
              AND (%s::text[] IS NULL OR NOT (drug_class = ANY(%s)))
              AND (%s::text[] IS NULL OR NOT (contraindications ILIKE ANY(%s)))
              AND (%s::text[] IS NULL OR NOT (brand_name ILIKE ANY(%s) OR generic_salt ILIKE ANY(%s)))
              AND search_tsv @@ websearch_to_tsquery('english', %s)
            LIMIT 20
        )
        SELECT COALESCE(s.id, k.id) AS id,
               COALESCE(s.brand_name, k.brand_name) AS brand_name,
               COALESCE(s.generic_salt, k.generic_salt) AS generic_salt,
               COALESCE(s.drug_class, k.drug_class) AS drug_class,
               COALESCE(s.indications, k.indications) AS indications,
               COALESCE(s.contraindications, k.contraindications) AS contraindications,
               COALESCE(s.otc_available, k.otc_available) AS otc_available,
               (COALESCE(1.0 / (60 + s.vec_rank), 0) + COALESCE(1.0 / (60 + k.kw_rank), 0)) AS rrf_score
        FROM semantic s
        FULL OUTER JOIN keyword k ON s.id = k.id
        ORDER BY rrf_score DESC
        LIMIT 15;
        """,(
           q_vec, otc_only, otc_only, exclude_classes_param, exclude_classes_param,
            exclude_contra_param, exclude_contra_param, exclude_words_param, exclude_words_param, exclude_words_param,
            kw_query, otc_only, otc_only, exclude_classes_param, exclude_classes_param,
            exclude_contra_param, exclude_contra_param, exclude_words_param, exclude_words_param, exclude_words_param, kw_query
        )).fetchall()

        connection.close()

        if len(candidates)==0:
            return []
        pairs = []
    for row in candidates:
        med_text = f"{row[1]} ({row[2]}) - {row[3]}: {row[4]}"
        pairs.append((positive_query, med_text))

    scores = reranker.predict(pairs)

    scored = []
    for i in range(len(candidates)):
        scored.append((scores[i], candidates[i]))
    scored.sort(reverse=True)

    contexts = []
    for score, row in scored[:top_k]:
        status = "Over-the-Counter (OTC)" if row[6] else "Prescription-only (Rx)"
        doc = (
            f"Brand: {row[1]} | Generic Salt: {row[2]} | Class: {row[3]} | "
            f"Availability: {status} | Indications: {row[4]} | Warnings: {row[5]}"
        )
        contexts.append(doc)

    return contexts


def ask_pharmacy(user_query):
    contexts = retrieve_context(user_query,top_k=3)

    if len(contexts)==0:
        context_block = "NO APPROVED MEDICATIONS FOUND."
    else:
        context_block = "\n".join(contexts)

    user_message = f"User Query: {user_query}\n\nRetrieved Medications:\n{context_block}"

    completions = client.chat.completions.create(
        model = "openai/gpt-oss-120b",
        messages=[
            {"role":"system","content":ANSWER_PROMPT},
            {"role":"user","content":user_message}
        ],
        temperature=0
    )

    answer = completions.choices[0].message.content
    return {
        "user_input": user_query,
        "retrieved_contexts": contexts,
        "response": answer
    }


if __name__ == "__main__":
    result = ask_pharmacy("Over the counter medicine for seasonal sneezing without drowsiness")
    print("=== RETRIEVED CONTEXTS ===")
    for c in result["retrieved_contexts"]:
        print("-",c)
    print("=== FINAL LLM ANSWER ===")
    print(result["response"])




