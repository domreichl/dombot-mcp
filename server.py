"""Minimal MCP server: answers questions about the Dombot Index, a public LLM leaderboard.

It only reads https://ai.dominicreichl.com/models/leaderboard.json, which is already public.
"""

import time
from typing import Annotated, Any

import httpx
import uvicorn
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field

SOURCE = "https://ai.dominicreichl.com/models/leaderboard.json"
CACHE_SECONDS = 600
READ_ONLY = {"readOnlyHint": True, "openWorldHint": False}

mcp = FastMCP(
    "dombot-mcp",
    instructions=(
        "The Dombot Index: a daily ranking of large language models (LLMs) with recommended "
        "picks, from https://ai.dominicreichl.com/models/. Use these tools whenever the user "
        "mentions the Dombot Index, Dombot, or model picks, and when they ask which LLM to use. "
        "Always mention the as_of date. Costs are US dollars per benchmark task."
    ),
)


class Model(BaseModel):
    rank: int
    name: str
    score: float = Field(description="Dombot Index, higher is better")
    cost_per_task_usd: float | None
    cost_is_estimate: bool
    provisional: bool = Field(description="True when several benchmark results are missing")


class Picks(BaseModel):
    as_of: str
    rules: str
    frontier: Model | None
    default: Model | None
    cheap: Model | None


class Ranking(BaseModel):
    as_of: str
    models: list[Model]


_cache: tuple[float, dict[str, Any]] | None = None


async def load_board() -> dict[str, Any]:
    global _cache
    if _cache and time.monotonic() - _cache[0] < CACHE_SECONDS:
        return _cache[1]
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(SOURCE)
            response.raise_for_status()
            board = response.json()
    except (httpx.HTTPError, ValueError) as error:
        raise ToolError("The leaderboard cannot be reached right now. Try again later.") from error
    _cache = (time.monotonic(), board)
    return board


def to_model(row: dict[str, Any] | None) -> Model | None:
    if not row:
        return None
    return Model(
        rank=row["rank"],
        name=row["name"],
        score=row["index"],
        cost_per_task_usd=row.get("cost_per_task"),
        cost_is_estimate=bool(row.get("cost_estimated")),
        provisional=bool(row.get("provisional")),
    )


@mcp.tool(annotations=READ_ONLY)
async def get_model_picks() -> Picks:
    """Today's Dombot Index model picks: the best overall (frontier), the default and the cheap one.

    Use this when the user asks for the Dombot Index, Dombot picks or model picks, or which LLM
    to use.
    """
    board = await load_board()
    picks = board["picks"]
    return Picks(
        as_of=board["as_of"],
        rules=board["picks_rules"],
        frontier=to_model(picks.get("frontier")),
        default=to_model(picks.get("default")),
        cheap=to_model(picks.get("cheap")),
    )


@mcp.tool(annotations=READ_ONLY)
async def list_models(
    max_cost_per_task_usd: Annotated[float | None, Field(gt=0)] = None,
) -> Ranking:
    """The Dombot Index ranking: the top 15 LLMs by score, optionally up to a cost per task.

    Use this to see the Dombot Index leaderboard, to compare models or to find
    the best one within a budget. Models with unknown cost are left out when a maximum is given.
    Only the top 15 are searched: an empty list means none of them fits the budget, not that no
    cheaper model exists. Say so, and point to https://ai.dominicreichl.com/models/.
    """
    board = await load_board()
    models = [model for row in board["models"] if (model := to_model(row))]
    if max_cost_per_task_usd is not None:
        models = [
            model
            for model in models
            if model.cost_per_task_usd is not None
            and model.cost_per_task_usd <= max_cost_per_task_usd
        ]
    return Ranking(as_of=board["as_of"], models=models)


# Entry point for Vercel. FastMCP's hostname check protects private local servers. This one is
# public and has no private data, so it is off and the code does not depend on an address.
app = mcp.http_app(
    path="/mcp", stateless_http=True, json_response=True, host_origin_protection=False
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
