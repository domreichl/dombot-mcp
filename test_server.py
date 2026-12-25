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


def call(tool: str, arguments: dict | None = None) -> dict:
    async def run() -> dict:
        async with Client(server.mcp) as client:
            result = await client.call_tool(tool, arguments or {})
            assert result.structured_content is not None
            return result.structured_content

    return asyncio.run(run())


@pytest.fixture
def board(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_cache", (time.monotonic(), BOARD))


@pytest.mark.usefixtures("board")
def test_picks_allow_a_missing_pick():
    picks = call("get_model_picks")
    assert picks["frontier"]["name"] == "Model 1"
    assert picks["cheap"] is None


@pytest.mark.usefixtures("board")
def test_budget_leaves_out_expensive_and_unknown_costs():
    assert len(call("list_models")["models"]) == 3
    cheap = call("list_models", {"max_cost_per_task_usd": 5})["models"]
    assert [model["name"] for model in cheap] == ["Model 2"]


def test_dombot_index_is_named_where_claude_looks():
    async def descriptions() -> list[str]:
        async with Client(server.mcp) as client:
            return [tool.description or "" for tool in await client.list_tools()]

    texts = [server.mcp.instructions or "", *asyncio.run(descriptions())]
    assert len(texts) == 3
    assert all("Dombot Index" in text for text in texts)


def test_unreachable_source_gives_a_clear_error(monkeypatch: pytest.MonkeyPatch):
    async def fail(*args: object, **kwargs: object) -> None:
        raise httpx.ConnectError("secret detail")

    monkeypatch.setattr(server, "_cache", None)
    monkeypatch.setattr(httpx.AsyncClient, "get", fail)
    with pytest.raises(ToolError, match="cannot be reached") as error:
        call("get_model_picks")
    assert "secret detail" not in str(error.value)
