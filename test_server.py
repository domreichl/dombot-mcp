import asyncio
import time

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

import server


def row(rank: int, cost: float | None, **extra: object) -> dict:
    return {
        "rank": rank,
        "name": f"Model {rank}",
        "index": 90.0 - rank,
        "cost_per_task": cost,
        **extra,
    }


def metric(label: str, weight: float, active: bool = True) -> dict:
    return {"label": label, "bucket": "Agents", "weight": weight, "active": active}


TESTED = {
    "name": "Claude Opus 5.6",
    "index": 80.0,
    "band": [80.0, 80.0],
    "lab": "anthropic",
    "price": [4.0, 20.0],
    "metrics": {"small": 50.0, "large": 90.0, "old": 1.0},
    "z": {"small": -0.8, "large": 1.333333, "old": 4.0},
}
UNTESTED = {
    "name": "Claude Opus 5.5",
    "index": 73.0,
    "band": [73.0, 76.0],
    "provisional": True,
    "lab": "anthropic",
    "price": None,
    "metrics": {"small": 60.0, "large": None},
    "z": {"small": 0.4},
}


BOARD = {
    "as_of": "2026-01-01",
    "picks_rules": "rules",
    "picks": {
        "frontier": row(1, 9.0),
        "frontier_alt": row(2, 3.0),
        "default": row(2, 3.0),
        "cheap": None,
    },
    "metrics": {
        "small": metric("Small", 0.25),
        "large": metric("Large", 0.75),
        "old": metric("Old", 0.0, active=False),
    },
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
    assert picks["frontier_runner_up"]["name"] == "Model 2"
    assert picks["cheap"] is None
    assert picks["cheap_runner_up"] is None


@pytest.mark.usefixtures("data")
def test_budget_leaves_out_expensive_and_unknown_costs():
    assert len(call("list_models")["models"]) == 3
    cheap = call("list_models", {"max_cost_per_task_usd": 5})["models"]
    assert [model["name"] for model in cheap] == ["Model 2"]


@pytest.fixture
def details(monkeypatch: pytest.MonkeyPatch) -> None:
    board = {**BOARD, "models": [row(1, 9.0, **TESTED), row(2, None, **UNTESTED)]}
    monkeypatch.setattr(server, "_cache", {server.LEADERBOARD_URL: (time.monotonic(), board)})


@pytest.mark.usefixtures("details")
def test_points_add_up_to_the_score_and_inactive_benchmarks_are_left_out():
    found = call("get_model_details", {"names": ["claude opus 5.6"]})
    [model] = found["models"]
    assert [(b["name"], b["points"]) for b in model["benchmarks"]] == [
        ("Large", 10.0),
        ("Small", -2.0),
    ]
    assert found["base_score"] + sum(b["points"] for b in model["benchmarks"]) == model["score"]
    assert (model["input_price_usd"], model["output_price_usd"]) == (4.0, 20.0)
    assert model["score_without_missing"] is None


@pytest.mark.usefixtures("details")
def test_a_missing_benchmark_is_neutral_and_says_so():
    [model] = call("get_model_details", {"names": ["Opus 5.5"]})["models"]
    large = next(b for b in model["benchmarks"] if b["name"] == "Large")
    assert (large["result"], large["points"]) == (None, 0.0)
    assert model["score_without_missing"] == 76.0
    assert model["input_price_usd"] is None


@pytest.mark.usefixtures("details")
def test_part_of_a_name_finds_all_but_never_another_version():
    both = call("get_model_details", {"names": ["opus", "Claude Opus 5.6"]})
    assert [m["name"] for m in both["models"]] == ["Claude Opus 5.6", "Claude Opus 5.5"]
    assert both["available"] == []
    wrong = call("get_model_details", {"names": ["Opus 5", "Opus 6"]})
    assert wrong["models"] == []
    assert wrong["not_found"] == ["Opus 5", "Opus 6"]
    assert "Claude Opus 5.6" in wrong["available"]


def test_names_the_user_says_are_where_the_ai_app_looks():
    async def descriptions() -> dict[str, str]:
        async with Client(server.mcp) as client:
            return {tool.name: tool.description or "" for tool in await client.list_tools()}

    texts = asyncio.run(descriptions())
    names = {
        "Dombot Index": ("get_model_picks", "list_models", "get_model_details"),
        "Agentic AI Trends": ("search_trends", "get_section"),
        "This Week in Agentic AI": ("search_trends", "get_section"),
        "Guides to building with AI": ("get_guide",),
    }
    assert len(texts) == 6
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


def choice(name: str) -> dict:
    texts = dict.fromkeys(("summary", "goes_with", "first_step", "details"), "Text.")
    return {"name": name, **texts}


GUIDE = {
    "slug": "what-to-build",
    "title": "What should I build?",
    "description": "A map.",
    "url": "https://example.com/",
    "checked": "2026-01-10",
    "principle": "Keep it simple.",
    "questions": [
        {"about": "Code", "kind": "option", "question": "Rules?", "help": "", "only_after": []},
        {
            "about": "Skill",
            "kind": "addition",
            "question": "?",
            "help": "",
            "only_after": ["Agent"],
        },
    ],
    "fallback": "Agent",
    "options": [choice("Code"), choice("Agent")],
    "additions": [choice("Skill")],
    "examples": {"title": "Mail", "cases": [{"situation": "A", "answer": "Code", "why": "B"}]},
    "more": "## Sources",
}


@pytest.fixture
def guides(monkeypatch: pytest.MonkeyPatch) -> None:
    data = {"as_of": "2026-01-10", "guides": [GUIDE]}
    monkeypatch.setattr(server, "_cache", {server.GUIDES_URL: (time.monotonic(), data)})


@pytest.mark.usefixtures("guides")
def test_a_guide_comes_whole_and_without_a_slug_only_the_list():
    assert call("get_guide", {"slug": " What-to-build "})["guide"] == GUIDE
    everything = call("get_guide")
    assert everything["guide"] is None
    assert everything["available"] == [
        {key: GUIDE[key] for key in ("slug", "title", "description")}
    ]


@pytest.mark.usefixtures("guides")
def test_an_unknown_guide_names_the_existing_ones():
    with pytest.raises(ToolError, match="what-to-build"):
        call("get_guide", {"slug": "cooking"})
