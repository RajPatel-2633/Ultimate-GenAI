import os
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

query = "High Protien Vegeterian Meal Under 250 rupees"
q_vec = model.encode(f"Represent this sentence for searching relevant passages: {query}",normalize_embeddings =True)

connection = psycopg.connect(os.environ["DATABASE_URL"].replace("-pooler.","."))
register_vector(connection)

print("--- 1. NAIVE VECTOR SEARCH (No SQL Filters) ---")
rows = connection.execute("""
    SELECT dish_name, city, dietary_tag, price_inr, is_available
    FROM menu_items
    ORDER BY embedding <=> %s
    LIMIT 5;
""", (q_vec,)).fetchall()

for r in rows:
    print(r)


print("\n--- 2. HYBRID SQL + VECTOR SEARCH (Production Way) ---")
rows = connection.execute("""
    SELECT dish_name, city, dietary_tag, price_inr, is_available
    FROM menu_items
    WHERE city = 'Ahmedabad'
      AND dietary_tag IN ('high-protein-veg', 'veg', 'vegan')
      AND price_inr <= 250
      AND is_available = TRUE
    ORDER BY embedding <=> %s
    LIMIT 5;
""", (q_vec,)).fetchall()

for r in rows:
    print(r)

connection.close()
