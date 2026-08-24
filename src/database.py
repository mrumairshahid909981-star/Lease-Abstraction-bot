import json
import os
import sqlite3
import uuid
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "leases.db")


def _connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = _connect()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS leases (
            lease_id TEXT PRIMARY KEY,
            filename TEXT,
            tenant_name TEXT,
            property_address TEXT,
            created_at TEXT,
            updated_at TEXT,
            abstraction_json TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_lease(abstraction: dict, lease_id: str = None) -> str:
    conn = _connect()
    lease_id = lease_id or str(uuid.uuid4())
    now = datetime.utcnow().isoformat()
    abstraction["lease_id"] = lease_id

    existing = conn.execute("SELECT lease_id FROM leases WHERE lease_id = ?", (lease_id,)).fetchone()

    tenant_name = abstraction.get("parties", {}).get("tenant_legal_name", "")
    address = abstraction.get("property", {}).get("address", "")

    if existing:
        conn.execute("""
            UPDATE leases SET filename=?, tenant_name=?, property_address=?,
                updated_at=?, abstraction_json=?
            WHERE lease_id=?
        """, (abstraction.get("source_filename", ""), tenant_name, address,
              now, json.dumps(abstraction), lease_id))
    else:
        conn.execute("""
            INSERT INTO leases (lease_id, filename, tenant_name, property_address,
                created_at, updated_at, abstraction_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (lease_id, abstraction.get("source_filename", ""), tenant_name, address,
              now, now, json.dumps(abstraction)))

    conn.commit()
    conn.close()
    return lease_id


def get_lease(lease_id: str) -> dict | None:
    conn = _connect()
    row = conn.execute("SELECT abstraction_json FROM leases WHERE lease_id=?", (lease_id,)).fetchone()
    conn.close()
    return json.loads(row["abstraction_json"]) if row else None


def list_leases() -> list[dict]:
    conn = _connect()
    rows = conn.execute("""
        SELECT lease_id, filename, tenant_name, property_address, created_at, updated_at
        FROM leases ORDER BY updated_at DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_lease(lease_id: str):
    conn = _connect()
    conn.execute("DELETE FROM leases WHERE lease_id=?", (lease_id,))
    conn.commit()
    conn.close()
