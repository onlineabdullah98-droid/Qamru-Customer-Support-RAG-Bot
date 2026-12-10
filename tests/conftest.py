"""Shared test setup.

The tests need no API key, no internet and no embedding model: Claude and the vector
search are replaced with small fakes, so they are fast, free and give the same result every time.
"""

import pytest

from app import llm, tools

FAKE_WHATSAPP = "920000000000"


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPORT_WHATSAPP", FAKE_WHATSAPP)
    monkeypatch.setattr(tools, "TICKETS_DB", tmp_path / "tickets.db")  # never touch the real tickets DB

    def no_real_api_calls():
        pytest.fail("A test tried to call the real Anthropic API. Replace ask_for_json with a fake.")

    monkeypatch.setattr(llm, "get_client", no_real_api_calls)


@pytest.fixture
def whatsapp_number():
    return FAKE_WHATSAPP
