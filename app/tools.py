"""Tools the agent can use: look up an order, and create a support ticket for a human."""

import json
import sqlite3
from datetime import datetime, timezone
from urllib.parse import quote

from app.config import ORDERS_FILE, TICKETS_DB, get_settings


def get_order_status(order_id: str) -> dict | None:
    """Return the order with this ID, or None if there is no such order."""
    orders = json.loads(ORDERS_FILE.read_text(encoding="utf-8"))["orders"]
    wanted = order_id.strip().upper()
    return next((order for order in orders if order["order_id"] == wanted), None)


def create_support_ticket(name: str | None, contact: str | None, issue: str, session_id: str | None = None) -> str:
    """Save a ticket in SQLite and return its ticket number, e.g. 'QT-0007'."""
    TICKETS_DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(TICKETS_DB)
    try:
        with db:  # commits the transaction, or rolls it back on error
            db.execute(
                """CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    name TEXT,
                    contact TEXT,
                    issue TEXT NOT NULL,
                    session_id TEXT,
                    status TEXT NOT NULL DEFAULT 'open'
                )"""
            )
            cursor = db.execute(
                "INSERT INTO tickets (created_at, name, contact, issue, session_id) VALUES (?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), name, contact, issue, session_id),
            )
        return f"QT-{cursor.lastrowid:04d}"
    finally:
        db.close()


def whatsapp_link(ticket: str) -> str:
    """A wa.me link that opens WhatsApp chat with Qamru support, with the ticket number pre-typed."""
    message = f"Hi Qamru support, my ticket number is {ticket}."
    return f"https://wa.me/{get_settings().support_whatsapp}?text={quote(message)}"
