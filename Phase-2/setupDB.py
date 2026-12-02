import os
import psycopg
from dotenv import load_dotenv

load_dotenv()

connection = psycopg.connect(os.environ["DATABASE_URL"])

connection.execute("CREATE EXTENSION IF NOT EXISTS vector;")

connection.execute("DROP TABLE IF EXISTS menu_items, orders, support_policies;")

connection.execute("""
CREATE TABLE IF NOT EXISTS menu_items (
    id SERIAL PRIMARY KEY,
    restaurant_name TEXT NOT NULL,
    city TEXT NOT NULL,
    dish_name TEXT NOT NULL,
    description TEXT,
    category TEXT NOT NULL,
    dietary_tag TEXT NOT NULL,
    price_inr INTEGER NOT NULL,
    prep_time_mins INTEGER NOT NULL,
    is_available BOOLEAN NOT NULL,
    rating NUMERIC(2,1),
    embedding vector(384)
);
""")

connection.execute("""
CREATE TABLE IF NOT EXISTS orders (
    order_id SERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    restaurant_name TEXT NOT NULL,
    dish_name TEXT NOT NULL,
    total_inr INTEGER NOT NULL,
    delivery_mins INTEGER NOT NULL,
    status TEXT NOT NULL,
    ordered_at TIMESTAMP NOT NULL
);
""")

connection.execute("""
CREATE TABLE IF NOT EXISTS support_policies (
    policy_id SERIAL PRIMARY KEY,
    policy_code TEXT NOT NULL,
    topic TEXT NOT NULL,
    policy_year INTEGER NOT NULL,
    is_active BOOLEAN NOT NULL,
    chunk_text TEXT NOT NULL,
    embedding vector(384)
);
""")

connection.commit()
connection.close()

print("Connected to Neon and created menu_items table with pgvector")