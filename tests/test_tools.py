import json
import sqlite3
from contextlib import closing

from app import tools
from app.config import ORDERS_FILE


def test_finds_an_order_ignoring_case_and_spaces():
    order = tools.get_order_status("  qm-test-1002 ")
    assert order is not None
    assert order["status"] == "Shipped"


def test_unknown_order_returns_none():
    assert tools.get_order_status("QM-TEST-9999") is None


def test_test_orders_are_obviously_fake():
    orders = json.loads(ORDERS_FILE.read_text(encoding="utf-8"))["orders"]
    assert orders
    assert all(order["order_id"].startswith("QM-TEST-") for order in orders)


def test_ticket_numbers_go_up_and_tickets_are_saved():
    first = tools.create_support_ticket("Ali", "03xx-test", "Damaged parcel", session_id="s1")
    second = tools.create_support_ticket(None, None, "Question about rates")

    assert (first, second) == ("QT-0001", "QT-0002")
    with closing(sqlite3.connect(tools.TICKETS_DB)) as db:
        row = db.execute("SELECT name, contact, issue, session_id, status FROM tickets WHERE id = 1").fetchone()
    assert row == ("Ali", "03xx-test", "Damaged parcel", "s1", "open")


def test_whatsapp_link_uses_the_number_from_settings_and_encodes_the_message(whatsapp_number):
    link = tools.whatsapp_link("QT-0007")
    assert link.startswith(f"https://wa.me/{whatsapp_number}?text=")
    assert "QT-0007" in link
    assert " " not in link  # spaces must be URL-encoded
