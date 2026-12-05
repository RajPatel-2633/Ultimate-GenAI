import os
from dotenv import load_dotenv
import psycopg
from pgvector.psycopg import register_vector
import time

load_dotenv()

NEON_IP = "54.255.3.74"

def get_connection():
    db_url = os.environ["DATABASE_URL"].replace("-pooler.",".")
    for attempt in range(3):
        try:
            conn = psycopg.connect(db_url,hostaddr=NEON_IP,connect_timeout=10 )
            register_vector(conn)
            return conn
        except psycopg.OperationalError:
            if attempt==2:
                raise
            time.sleep(2)
