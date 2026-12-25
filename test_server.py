import asyncio
import time

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

import server


def row(rank: int, cost: float | None) -> dict:
    return {"rank": rank, "name": f"Model {rank}", "index": 90.0 - rank, "cost_per_task": cost}


BOARD = {
    "as_of": "2026-01-01",
    "picks_rules": "rules",
    "picks": {"frontier": row(1, 9.0), "default": row(2, 3.0), "cheap": None},
    "models": [row(1, 9.0), row(2, 3.0), row(3, None)],
}


def section(kind: str, day: str, key: str, text: str, **extra: object) -> dict:
    return {
        "id": f"{kind}/{day}/{key}",
        "type": kind,
        "date": day,
        "language": "en",
        "title": key.title(),
        "text": text,
        "url": "https://example.com/",
        **extra,
    }


SECTIONS = {
    "as_of": "2026-01-10",
    "sections": [
        section("brief", "2026-01-10", "overview", "All of it."),
        section(
            "brief",
            "2026-01-10",
            "checks",
            "Fast models run each guardrail. " + "More about something else. " * 20,
            sources=[{"title": "Source", "url": "https://example.com/source"}],
        ),
        section(
            "podcast",
            "2026-01-10",
            "overview",
            "All of it.",
            contents=[{"id": "podcast/2026-01-10/checks", "title": "Checks"}],
        ),
        section(
            "podcast",
            "2026-01-10",
            "checks",
            "Maya: Good morning to you all. " * 9 + "Theo: A guardrail is a check. Guardrails!",
            start_seconds=60,
            correction="We were wrong.",
            related="brief/2026-01-10/checks",
        ),
        section("brief", "2026-01-03", "overview", "All of it."),
    ],
}


def call(tool: str, arguments: dict | None = None) -> dict:
    async def run() -> dict:
        async with Client(server.mcp) as client:
            result = await client.call_tool(tool, arguments or {})
            assert result.structured_content is not None
            return result.structured_content

    return asyncio.run(run())


@pytest.fixture
def data(monkeypatch: pytest.MonkeyPatch) -> None:
    cached = {server.LEADERBOARD_URL: BOARD, server.SECTIONS_URL: SECTIONS}
    now = time.monotonic()
    monkeypatch.setattr(server, "_cache", {url: (now, data) for url, data in cached.items()})


@pytest.mark.usefixtures("data")
def test_picks_allow_a_missing_pick():
    picks = call("get_model_picks")
    assert picks["frontier"]["name"] == "Model 1"
    assert picks["cheap"] is None


@pytest.mark.usefixtures("data")
def test_budget_leaves_out_expensive_and_unknown_costs():
    assert len(call("list_models")["models"]) == 3
    cheap = call("list_models", {"max_cost_per_task_usd": 5})["models"]
    assert [model["name"] for model in cheap] == ["Model 2"]


def test_names_the_user_says_are_where_the_ai_app_looks():
    async def descriptions() -> dict[str, str]:
        async with Client(server.mcp) as client:
            return {tool.name: tool.description or "" for tool in await client.list_tools()}

    texts = asyncio.run(descriptions())
    names = {
        "Dombot Index": ("get_model_picks", "list_models"),
        "Agentic AI Trends": ("search_trends", "get_section"),
        "This Week in Agentic AI": ("search_trends", "get_section"),
    }
    assert len(texts) == 4
    for name, tools in names.items():
        assert name in (server.mcp.instructions or "")
        assert all(name in texts[tool] for tool in tools)


@pytest.mark.usefixtures("data")
def test_search_puts_the_best_match_first_and_shows_where_it_matched():
    found = call("search_trends", {"query": "What did they say about guardrails?"})
    assert [hit["id"] for hit in found["hits"]] == [
        "podcast/2026-01-10/checks",
        "brief/2026-01-10/checks",
    ]
    assert "guardrail" in found["hits"][0]["snippet"]


@pytest.mark.usefixtures("data")
def test_search_without_a_query_lists_the_newest():
    found = call("search_trends")
    assert found["newest"] == "2026-01-10"
    assert [hit["id"] for hit in found["hits"]] == [
        "brief/2026-01-10/overview",
        "podcast/2026-01-10/overview",
        "brief/2026-01-03/overview",
    ]


@pytest.mark.usefixtures("data")
def test_search_filters_and_limits():
    old = call("search_trends", {"until": "2026-01-05"})
    assert [hit["date"] for hit in old["hits"]] == ["2026-01-03"]
    podcast = call("search_trends", {"type": "podcast", "limit": 1})
    assert [hit["type"] for hit in podcast["hits"]] == ["podcast"]
    assert call("search_trends", {"query": "the zebra"})["hits"] == []
    assert call("search_trends", {"query": "the"})["hits"] == []


@pytest.mark.usefixtures("data")
def test_podcast_story_comes_with_its_brief_entry_and_correction():
    story = call("get_section", {"id": "podcast/2026-01-10/checks"})
    assert story["start_seconds"] == 60
    assert story["correction"] == "We were wrong."
    assert story["brief"]["sources"][0]["url"] == "https://example.com/source"
    assert call("get_section", {"id": "brief/2026-01-10/checks"})["brief"] is None


@pytest.mark.usefixtures("data")
def test_overview_lists_its_sections():
    overview = call("get_section", {"id": "podcast/2026-01-10/overview"})
    assert overview["contents"] == [{"id": "podcast/2026-01-10/checks", "title": "Checks"}]


@pytest.mark.usefixtures("data")
def test_unknown_section_says_what_to_do():
    with pytest.raises(ToolError, match="search_trends"):
        call("get_section", {"id": "podcast/1999-01-01/none"})


def test_unreachable_source_gives_a_clear_error(monkeypatch: pytest.MonkeyPatch):
    async def fail(*args: object, **kwargs: object) -> None:
        raise httpx.ConnectError("secret detail")

    monkeypatch.setattr(server, "_cache", {})
    monkeypatch.setattr(httpx.AsyncClient, "get", fail)
    with pytest.raises(ToolError, match="cannot be reached") as error:
        call("get_model_picks")
    assert "secret detail" not in str(error.value)
