import os
import psycopg
from dotenv import load_dotenv

load_dotenv()

connection = psycopg.connect(os.environ["DATABASE_URL"])

connection.execute("CREATE EXTENSION IF NOT EXISTS vector;")

connection.execute("DROP TABLE IF EXISTS medications;")

connection.execute("""
CREATE TABLE medications (
    id SERIAL PRIMARY KEY,
    brand_name TEXT NOT NULL,
    generic_salt TEXT NOT NULL,
    drug_class TEXT NOT NULL,          -- e.g., 'Analgesic', 'NSAID', 'PPI', 'Antihistamine', 'Antidiabetic'
    indications TEXT NOT NULL,         -- what symptoms/conditions it treats
    contraindications TEXT NOT NULL,   -- warnings, allergies, ulcer/kidney risks
    otc_available BOOLEAN NOT NULL,    -- TRUE = over-the-counter, FALSE = prescription required
    is_approved BOOLEAN DEFAULT TRUE,  -- lifecycle guardrail (recalled/banned drugs = FALSE)
    embedding VECTOR(384),
    search_tsv TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(brand_name, '') || ' ' || coalesce(generic_salt, '') || ' ' || coalesce(drug_class, '') || ' ' || coalesce(indications, ''))
    ) STORED
);

CREATE INDEX idx_meds_hnsw ON medications USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_meds_gin ON medications USING gin (search_tsv);
""")

connection.commit()
connection.close()

print("Connected to Neon and created medications table with pgvector")