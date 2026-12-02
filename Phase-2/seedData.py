import os
import time
import random
from datetime import datetime, timedelta
from decimal import Decimal
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()
random.seed(42)

CITIES = [
    "Mumbai", "Pune", "Bengaluru", "Delhi", "Ahmedabad", "Hyderabad",
    "Jaipur", "Chennai", "Kolkata", "Surat", "Indore", "Chandigarh"
]

RESTAURANT_PREFIXES = [
    "Urban Bowl", "Deccan Spice", "Green Harvest", "Tandoor Tales", "Dosa Express",
    "FitMeal Kitchen", "Nawab Biryani", "Wok & Roll", "The Salad Bar", "Ghar Ka Khana",
    "Street Bites", "Sweet Truths", "Saffron Pot", "Millet & Co", "Curry Leaf",
    "Protein Factory", "Royal Thali", "Chaat Junction", "Bakehouse", "Coastal Kitchen"
]

DISH_TEMPLATES = [
    ("Paneer Tikka Protein Bowl", "Grilled cottage cheese cubes with brown rice, roasted veggies and mint yogurt", "Healthy Bowls", "high-protein-veg", 310, 20),
    ("Sprouted Moong & Tofu Salad", "Light steamed green gram sprouts with firm tofu and lemon herb dressing", "Salads", "vegan", 240, 12),
    ("Chicken Breast Quinoa Meal", "Herb grilled chicken breast served with quinoa and steamed broccoli", "Healthy Bowls", "high-protein-nonveg", 360, 22),
    ("Hyderabadi Chicken Dum Biryani", "Slow cooked aromatic basmati rice with spiced chicken, saffron and raita", "Biryani", "non-veg", 340, 30),
    ("Paneer Makhani Thali", "Creamy tomato cottage cheese gravy with 3 rotis, dal tadka and jeera rice", "North Indian", "veg", 290, 25),
    ("Masala Dosa & Sambar", "Crispy fermented rice crepe stuffed with spiced potato mash and coconut chutney", "South Indian", "veg", 150, 15),
    ("Egg White Bhurji Wrap", "Scrambled egg whites with onions, tomatoes and spices in whole wheat roti", "Rolls & Wraps", "high-protein-nonveg", 190, 14),
    ("Soya Chunk Keema Pav", "High protein minced soya granules cooked in spicy masala with buttered buns", "Street Food", "high-protein-veg", 180, 16),
    ("Double Cheese Burst Pizza", "Heavy loaded mozzarella and cheddar pizza with oregano and chili flakes", "Pizza", "veg", 450, 28),
    ("Dark Chocolate Walnut Brownie", "Warm fudgy cocoa brownie topped with roasted walnuts", "Desserts", "veg", 170, 10),
    ("Keto Cauliflower Fried Rice", "Low carb riced cauliflower stir fried with bell peppers, soy sauce and tofu", "Healthy Bowls", "keto-veg", 270, 18),
    ("Mutton Rogan Josh", "Traditional Kashmiri slow braised lamb curry in rich aromatic gravy", "North Indian", "non-veg", 520, 35),
    ("Jain Dal Khichdi Bowl", "No onion no garlic yellow moong dal and rice cooked with pure ghee", "Comfort Food", "jain", 210, 15),
    ("Ragi Millet Idli Platter", "Steamed finger millet idlis served with drumstick sambar and peanut chutney", "South Indian", "gluten-free-veg", 140, 12),
    ("Greek Yogurt Berry Parfait", "Thick strained curd layered with chia seeds, honey and fresh seasonal berries", "Desserts", "high-protein-veg", 220, 8),
    ("Tandoori Soya Chaap Platter", "Chargrilled marinated soya chaap skewers with pickled onions and green chutney", "Starters", "high-protein-veg", 280, 20),
    ("Dal Makhani & Garlic Naan", "Overnight slow simmered black lentils finished with cream and butter naan", "North Indian", "veg", 310, 25),
    ("Grilled Fish & Herb Veggies", "Pan seared river sole fillet with lemon butter, asparagus and baby potatoes", "Healthy Bowls", "high-protein-nonveg", 420, 24),
]

SPICE_NOTES = ["mildly spiced", "extra spicy", "homestyle", "chef special", "low oil", "roasted"]

def build_menu_rows(n: int = 25000):
    rows = []
    for _ in range(n):
        city = random.choice(CITIES)
        restaurant = f"{random.choice(RESTAURANT_PREFIXES)} ({city})"
        dish, desc, cat, tag, base_price, prep = random.choice(DISH_TEMPLATES)
        style = random.choice(SPICE_NOTES)
        price = max(70, base_price + random.randint(-40, 110))
        prep_time = max(8, prep + random.randint(-4, 12))
        is_available = random.random() < 0.85
        final_desc = None if random.random() < 0.10 else f"{desc} - {style} preparation"
        rating = Decimal(str(round(random.uniform(3.1, 4.9), 1)))
        rows.append((restaurant, city, dish, final_desc, cat, tag, price, prep_time, is_available, rating))
    return rows

def build_order_rows(n: int = 5000):
    statuses = ["delivered", "delivered", "delivered", "delayed", "cancelled", "refunded"]
    now = datetime(2026, 12, 2, 18, 0)
    rows = []
    for _ in range(n):
        user_id = f"user_{random.randint(101, 500)}"
        city = random.choice(CITIES)
        restaurant = f"{random.choice(RESTAURANT_PREFIXES)} ({city})"
        dish, _, _, _, base_price, _ = random.choice(DISH_TEMPLATES)
        total = base_price + random.randint(20, 90)
        status = random.choice(statuses)
        delivery_mins = random.randint(52, 85) if status == "delayed" else random.randint(20, 44)
        ordered_at = now - timedelta(days=random.randint(0, 60), minutes=random.randint(0, 1440))
        rows.append((user_id, restaurant, dish, total, delivery_mins, status, ordered_at))
    return rows

def build_policy_rows():
    base_policies = [
        ("POL-101", "late-delivery", 2026, True, "Late Delivery SLA (2026): If an order takes more than 45 minutes from confirmation to doorstep, the customer qualifies for an automatic 50% wallet cashback up to INR 150."),
        ("POL-101-OLD", "late-delivery", 2024, False, "DEPRECATED Late Delivery Policy (2024): Orders delayed beyond 30 minutes receive a 100% full refund. Superseded in 2026."),
        ("POL-102", "cancellation", 2026, True, "Cancellation Fee Rule (2026): Cancelling within 60 seconds of placing an order incurs zero fee. Once restaurant preparation begins, 100% cancellation fee applies."),
        ("POL-103", "missing-item", 2026, True, "Missing or Spilled Item Policy (2026): Customers reporting missing items within 2 hours with a photo receive an instant refund for that item's billed value."),
        ("POL-104", "cold-food", 2026, True, "Food Quality & Temperature Policy (2026): Cold food complaints require order delivery time verification; if transit exceeded 40 minutes, a 40% coupon is issued."),
        ("POL-105", "upi-refund", 2026, True, "Refund Settlement Timeline (2026): Wallet credits settle instantly. UPI refunds settle within 24 hours. Credit/debit card refunds take 5 to 7 business days."),
        ("POL-105-OLD", "upi-refund", 2024, False, "DEPRECATED Refund Timeline (2024): All UPI and card refunds take 10 to 14 business days. No longer valid."),
    ]
    rows = []
    for city in ["All-India"] + CITIES:
        for tier in ["Regular", "Gold-Member", "Corporate"]:
            for code, topic, year, active, text in base_policies:
                chunk = f"[{tier} Tier | Region: {city}] {text}"
                rows.append((f"{code}-{tier[:3].upper()}", topic, year, active, chunk))
    return rows

menu_rows = build_menu_rows(25000)
order_rows = build_order_rows(5000)
policy_rows = build_policy_rows()

CACHE_FILE = "cached_embeddings.npz"
if os.path.exists(CACHE_FILE):
    print("Found cached_embeddings.npz! Skipping CPU embedding step...")
    data = np.load(CACHE_FILE)
    menu_embeddings = data["menu"]
    policy_embeddings = data["policy"]
else:
    print("1/4 Loading BAAI/bge-small-en-v1.5 (already downloaded on disk)...")
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    menu_texts = [f"{r[2]} | {r[4]} | Tag: {r[5]} | {r[3] or 'No description'}" for r in menu_rows]
    policy_texts = [r[4] for r in policy_rows]

    print("2/4 Embedding 25,000 menu items...")
    menu_embeddings = model.encode(menu_texts, batch_size=256, show_progress_bar=True, normalize_embeddings=True)
    print("3/4 Embedding policy chunks...")
    policy_embeddings = model.encode(policy_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)

    np.savez_compressed(CACHE_FILE, menu=menu_embeddings, policy=policy_embeddings)
    print(f"Saved embeddings to {CACHE_FILE} so you never have to recompute them!")

# Use direct connection (without -pooler) for fast bulk COPY and retry if DNS hiccups
db_url = os.environ["DATABASE_URL"].replace("-pooler.", ".")

conn = None
for attempt in range(1, 5):
    try:
        print(f"4/4 Connecting to Neon (attempt {attempt}/4)...")
        conn = psycopg.connect(db_url, connect_timeout=15)
        break
    except Exception as e:
        print(f"Connection hiccup: {e} — retrying in 3s...")
        time.sleep(3)

if conn is None:
    raise RuntimeError("Could not connect after 4 attempts. Run 'ipconfig /flushdns' and re-run python seedData.py (embeddings are already cached!).")

register_vector(conn)
with conn.cursor() as cur:
    with cur.copy("""
        COPY menu_items (
            restaurant_name, city, dish_name, description, category,
            dietary_tag, price_inr, prep_time_mins, is_available, rating, embedding
        ) FROM STDIN WITH (FORMAT BINARY)
    """) as copy:
        copy.set_types(["text", "text", "text", "text", "text", "text", "int4", "int4", "bool", "numeric", "vector"])
        for row, emb in zip(menu_rows, menu_embeddings):
            copy.write_row((*row, emb.tolist()))

    with cur.copy("""
        COPY orders (
            user_id, restaurant_name, dish_name, total_inr, delivery_mins, status, ordered_at
        ) FROM STDIN WITH (FORMAT BINARY)
    """) as copy:
        copy.set_types(["text", "text", "text", "int4", "int4", "text", "timestamp"])
        for row in order_rows:
            copy.write_row(row)

    with cur.copy("""
        COPY support_policies (
            policy_code, topic, policy_year, is_active, chunk_text, embedding
        ) FROM STDIN WITH (FORMAT BINARY)
    """) as copy:
        copy.set_types(["text", "text", "int4", "bool", "text", "vector"])
        for row, emb in zip(policy_rows, policy_embeddings):
            copy.write_row((*row, emb.tolist()))

conn.commit()
conn.close()
print("Success! 25,000 menu_items + 5,000 orders + 273 support_policies are live in Neon.")