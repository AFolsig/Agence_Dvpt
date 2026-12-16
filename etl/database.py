import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL absente du fichier .env")

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=300,
)


def init_db():

    with engine.begin() as conn:

        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS processed_batches (
            batch_name TEXT PRIMARY KEY,
            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """))

def batch_already_loaded(batch_name):

    with engine.begin() as conn:

        result = conn.execute(
            text("""
            SELECT COUNT(*)
            FROM processed_batches
            WHERE batch_name = :name
            """),
            {"name": batch_name}
        )

        return result.scalar() > 0

def mark_batch_loaded(batch_name):

    with engine.begin() as conn:

        conn.execute(
            text("""
            INSERT INTO processed_batches(batch_name)
            VALUES(:name)
            """),
            {"name": batch_name}
        )


def load_batch(df, batch_name):

    with engine.begin() as conn:

        result = conn.execute(
            text("""
                INSERT INTO processed_batches(batch_name)
                VALUES (:name)
                ON CONFLICT (batch_name) DO NOTHING
            """),
            {"name": batch_name}
        )

        if result.rowcount == 0:
            print(f"Lot déjà chargé : {batch_name}")
            return

        df.to_sql(
            "apd_data",
            conn,
            if_exists="append",
            index=False
        )

    print(f"Lot chargé avec succès : {batch_name}")

