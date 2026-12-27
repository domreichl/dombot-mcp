"""Minimal MCP server for the public data of https://ai.dominicreichl.com.

It answers questions about the Dombot Index (an LLM leaderboard), the weekly Agentic AI Trends
briefs, the scripts of the podcast This Week in Agentic AI and the guides to building with AI. It
only reads three public JSON files.
"""

import math
import re
import time
from datetime import date
from typing import Annotated, Any, Literal

import httpx
import uvicorn
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field

LEADERBOARD_URL = "https://ai.dominicreichl.com/models/leaderboard.json"
SECTIONS_URL = "https://ai.dominicreichl.com/trends/search.json"
GUIDES_URL = "https://ai.dominicreichl.com/guides/guides.json"
CACHE_SECONDS = 600
BASE_SCORE, POINTS_PER_Z = 72, 10  # the Dombot Index is 72 + 10 * weighted mean z-score
READ_ONLY = {"readOnlyHint": True, "openWorldHint": False}

mcp = FastMCP(
    "dombot-mcp",
    instructions=(
        "Public data from https://ai.dominicreichl.com by Dominic Reichl.\n"
        "1. The Dombot Index: a daily ranking of large language models (LLMs) with recommended "
        "picks. Use get_model_picks, list_models and get_model_details whenever the user "
        "mentions the Dombot Index, Dombot, or model picks, and when they ask which LLM to use. "
        "Always mention the as_of date. Costs are US dollars per benchmark task.\n"
        "2. The weekly Agentic AI Trends brief and its podcast, This Week in Agentic AI. Use "
        "search_trends and get_section when the user mentions the brief, the podcast, an episode "
        "or something they heard in it, and for news about AI agents. Give the date of what you "
        "quote and link its sources.\n"
        "3. The Guides to building with AI: lasting advice, not news. Use get_guide when the user "
        "mentions a guide, and when they decide whether to build an agent, which agentic pattern "
        "fits, how AI should find their documents and data, what an agent should remember, what it "
        "may do without approval, how to test it, how to get better results, or whether it is "
        "worth it."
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
    frontier_runner_up: Model | None
    default: Model | None
    default_runner_up: Model | None
    cheap: Model | None
    cheap_runner_up: Model | None


class Ranking(BaseModel):
    as_of: str
    models: list[Model]


class Benchmark(BaseModel):
    name: str
    group: str
    weight: float = Field(description="Share of the Dombot Index, from 0 to 1")
    result: float | None = Field(description="On the benchmark's own scale. None: not tested yet")
    points: float = Field(description="What it adds to or takes from the base score")


class ModelDetails(Model):
    lab: str
    released: str | None
    input_price_usd: float | None = Field(description="Per million tokens")
    output_price_usd: float | None = Field(description="Per million tokens")
    score_without_missing: float | None = Field(
        description="Provisional models: the score if missing benchmarks are left out, not neutral"
    )
    benchmarks: list[Benchmark] = Field(description="Largest effect on the score first")


class Details(BaseModel):
    as_of: str
    base_score: float = Field(description="Typical top model. Base plus all points is the score")
    models: list[ModelDetails]
    not_found: list[str] = Field(description="Names that match no model in the top 15")
    available: list[str] = Field(description="The valid names, if a name was not found")


class Hit(BaseModel):
    id: str = Field(description="Pass this to get_section to read the whole section")
    type: Literal["brief", "podcast"]
    date: str
    language: str
    title: str
    episode: str | None = Field(default=None, description="Podcast only: number and title")
    snippet: str
    url: str


class Hits(BaseModel):
    newest: str = Field(description="Date of the newest brief or episode")
    total: int = Field(description="Sections with at least one of the words")
    hits: list[Hit]


class Source(BaseModel):
    title: str = ""
    url: str
    evidence: str | None = Field(default=None, description="Kind of source, such as vendor")
    detail: str | None = None


class Entry(BaseModel):
    id: str
    title: str


class Section(BaseModel):
    id: str
    type: Literal["brief", "podcast"]
    date: str
    language: str
    title: str
    episode: str | None = None
    correction: str | None = Field(
        default=None, description="A mistake in this episode. Tell the user if it matters here."
    )
    text: str
    contents: list[Entry] = Field(default=[], description="Overviews only: all sections")
    sources: list[Source] = []
    url: str
    start_seconds: int | None = Field(default=None, description="Where it starts in the audio")
    listen_url: str | None = Field(default=None, description="Audio link that starts there")


class SectionWithBrief(Section):
    brief: Section | None = Field(
        default=None,
        description="Podcast only: the brief entry behind the story, with details and sources",
    )


class GuideEntry(BaseModel):
    slug: str = Field(description="Pass this to get_guide to read the guide")
    title: str
    description: str


class Question(BaseModel):
    about: str = Field(description="The option or addition that a yes selects")
    kind: Literal["option", "addition"]
    question: str
    help: str
    only_after: list[str] = Field(description="Ask only if one of these options won. Empty: always")


class Choice(BaseModel):
    name: str
    summary: str
    goes_with: str
    first_step: str
    details: str = Field(description="When to use and avoid it, how it goes wrong, an example")


class Case(BaseModel):
    situation: str
    answer: str
    why: str


class Examples(BaseModel):
    title: str
    cases: list[Case]


class Guide(GuideEntry):
    url: str
    checked: str = Field(description="When the advice and its sources were last checked")
    principle: str
    questions: list[Question] = Field(description="In the order in which to ask them")
    fallback: str = Field(description="The option that is left when every option got a no")
    options: list[Choice] = Field(description="The user needs one of these")
    additions: list[Choice] = Field(description="Any number of these can come on top")
    examples: Examples
    more: str = Field(description="Common mix-ups, an example, the sources and the limits")


class Guides(BaseModel):
    guide: Guide | None = Field(default=None, description="The guide you asked for")
    available: list[GuideEntry] = Field(description="All guides")


_cache: dict[str, tuple[float, dict[str, Any]]] = {}


async def load(url: str) -> dict[str, Any]:
    if url in _cache and time.monotonic() - _cache[url][0] < CACHE_SECONDS:
        return _cache[url][1]
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(url)
            response.raise_for_status()
            data = response.json()
    except (httpx.HTTPError, ValueError) as error:
        raise ToolError("The data cannot be reached right now. Try again later.") from error
    _cache[url] = (time.monotonic(), data)
    return data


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
    """Today's Dombot Index model picks: the best overall (frontier), the default and the cheap one,
    each with its runner-up.

    Use this when the user asks for the Dombot Index, Dombot picks or model picks, or which LLM
    to use.
    """
    board = await load(LEADERBOARD_URL)
    picks = board["picks"]
    return Picks(
        as_of=board["as_of"],
        rules=board["picks_rules"],
        frontier=to_model(picks.get("frontier")),
        frontier_runner_up=to_model(picks.get("frontier_alt")),
        default=to_model(picks.get("default")),
        default_runner_up=to_model(picks.get("default_alt")),
        cheap=to_model(picks.get("cheap")),
        cheap_runner_up=to_model(picks.get("cheap_alt")),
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
    board = await load(LEADERBOARD_URL)
    models = [model for row in board["models"] if (model := to_model(row))]
    if max_cost_per_task_usd is not None:
        models = [
            model
            for model in models
            if model.cost_per_task_usd is not None
            and model.cost_per_task_usd <= max_cost_per_task_usd
        ]
    return Ranking(as_of=board["as_of"], models=models)


TITLE_WEIGHT = 4


def words(text: str) -> list[str]:
    """Lower-case words without a plural s, so that "guardrails" also finds "guardrail"."""
    return [
        word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
        for word in re.findall(r"\w+", text.casefold())
    ]


def name_parts(name: str) -> set[str]:
    """Version numbers stay whole, so that "Opus 5" does not find "Opus 5.6"."""
    return set(re.split(r"[\s_-]+", name.casefold().strip()))


def find_models(rows: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """The model with exactly this name, or else all whose name has every part of it."""
    parts = name_parts(name)
    exact = [row for row in rows if name_parts(row["name"]) == parts]
    return exact or [row for row in rows if parts <= name_parts(row["name"])]


def to_details(row: dict[str, Any], metrics: dict[str, Any]) -> ModelDetails:
    benchmarks = [
        Benchmark(
            name=metric["label"],
            group=metric["bucket"],
            weight=round(metric["weight"], 4),
            result=row["metrics"].get(key),
            points=round(POINTS_PER_Z * metric["weight"] * (row["z"].get(key) or 0), 2),
        )
        for key, metric in metrics.items()
        if metric["active"]
    ]
    input_price, output_price = row.get("price") or (None, None)
    other_scores = [score for score in row["band"] if score != row["index"]]
    model = to_model(row)
    assert model is not None
    return ModelDetails(
        **model.model_dump(),
        lab=row["lab"],
        released=row.get("released"),
        input_price_usd=input_price,
        output_price_usd=output_price,
        score_without_missing=other_scores[0] if other_scores else None,
        benchmarks=sorted(benchmarks, key=lambda benchmark: -abs(benchmark.points)),
    )


@mcp.tool(annotations=READ_ONLY)
async def get_model_details(
    names: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=80)]],
        Field(min_length=1, max_length=5, description='Such as ["Claude Opus 5.6"]'),
    ],
) -> Details:
    """Why models have their place on the Dombot Index: results, weights and points per benchmark.

    Use this when the user asks why a model ranks where it does, how it does on a benchmark, or
    what it costs per token. To explain why one model is above another, pass both names and compare
    their points: the differences add up to the gap in score. Part of a name finds all models that
    match. Only the top 15 are covered.
    """
    board = await load(LEADERBOARD_URL)
    rows: dict[str, dict[str, Any]] = {}
    not_found = []
    for name in names:
        found = find_models(board["models"], name)
        rows.update({row["name"]: row for row in found})
        if not found:
            not_found.append(name)
    return Details(
        as_of=board["as_of"],
        base_score=BASE_SCORE,
        models=[to_details(row, board["metrics"]) for row in rows.values()],
        not_found=not_found,
        available=[row["name"] for row in board["models"]] if not_found else [],
    )


# Words that say nothing about the topic, in the two languages of the podcast.
STOPWORDS = frozenset(
    words(
        "a about an and are as at be by can did do does for from how i in is it its me of on or "
        "said say tell that the their there this to was were what when which who why will with "
        "auf aus das dem den der des die ein eine einen für im ist mit oder sie sind über und von "
        "war was wie wird zu zum zur"
    )
)


def rank(sections: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    """Sections with at least one query word, best first (BM25, with extra weight on titles)."""
    terms = {term for term in words(query) if term not in STOPWORDS}
    if not terms:
        return []
    texts = [
        words(section["title"]) * TITLE_WEIGHT
        + words(section.get("episode", ""))
        + words(section["text"])
        for section in sections
    ]
    average = sum(map(len, texts)) / max(len(texts), 1)
    counts = [{term: text.count(term) for term in terms} for text in texts]
    scores = [0.0] * len(sections)
    for term in terms:
        found = sum(1 for count in counts if count[term])
        rarity = math.log(1 + (len(sections) - found + 0.5) / (found + 0.5))
        for i, count in enumerate(counts):
            length = 0.25 + 0.75 * len(texts[i]) / average
            scores[i] += rarity * count[term] * 2.2 / (count[term] + 1.2 * length)
    order = sorted(range(len(sections)), key=lambda i: -scores[i])
    return [sections[i] for i in order if scores[i] > 0]


def snippet(text: str, query: str, size: int = 240) -> str:
    """The part of the text that has the most query words."""
    terms = {term for term in words(query) if term not in STOPWORDS}
    text = " ".join(text.split())
    starts = [0, *(match.end() for match in re.finditer(r"[.?!:] ", text))]
    best = max(starts, key=lambda start: len(terms & set(words(text[start : start + size]))))
    part = text[best : best + size]
    return ("…" if best else "") + part + ("…" if best + size < len(text) else "")


@mcp.tool(annotations=READ_ONLY)
async def search_trends(
    query: Annotated[
        str, Field(description="A few keywords. Leave empty to list the newest.", max_length=200)
    ] = "",
    type: Annotated[
        Literal["brief", "podcast"] | None, Field(description="Leave out to search both")
    ] = None,
    since: Annotated[date | None, Field(description="First date, YYYY-MM-DD")] = None,
    until: Annotated[date | None, Field(description="Last date, YYYY-MM-DD")] = None,
    limit: Annotated[int, Field(ge=1, le=20)] = 8,
) -> Hits:
    """Search the weekly Agentic AI Trends briefs and the podcast This Week in Agentic AI.

    Without a query it lists the newest briefs and episodes: use that for "the latest episode".
    The hits are only snippets, so read the best ones with get_section before you answer. It
    matches words, not meaning: if nothing fits, try other words. German episodes are in German.
    For past weekly steps and whether they held up, read "brief/past-steps" with get_section.
    """
    data = await load(SECTIONS_URL)
    sections = [
        section
        for section in data["sections"]
        if (type is None or section["type"] == type)
        and (since is None or section["date"] >= since.isoformat())
        and (until is None or section["date"] <= until.isoformat())
    ]
    if query.strip():
        found = rank(sections, query)
    else:
        found = [section for section in sections if section["id"].endswith("/overview")]
    return Hits(
        newest=data["as_of"],
        total=len(found),
        hits=[
            Hit.model_validate({**section, "snippet": snippet(section["text"], query)})
            for section in found[:limit]
        ],
    )


@mcp.tool(annotations=READ_ONLY)
async def get_section(
    id: Annotated[str, Field(description="An id from search_trends or from an overview")],
) -> SectionWithBrief:
    """Read one section of an Agentic AI Trends brief or a This Week in Agentic AI episode.

    Use this when the user wants to know more about a podcast story or a trend. A podcast story
    comes with its script, its start time and the brief entry it was made from, which has more
    detail and the sources. An id that ends in /overview gives a summary and lists all sections.
    """
    sections = {section["id"]: section for section in (await load(SECTIONS_URL))["sections"]}
    section = sections.get(id.strip())
    if section is None:
        raise ToolError("There is no section with this id. Get a valid one from search_trends.")
    return SectionWithBrief.model_validate(
        {**section, "brief": sections.get(section.get("related", ""))}
    )


@mcp.tool(annotations=READ_ONLY)
async def get_guide(
    slug: Annotated[
        str, Field(description='Such as "what-to-build". Leave empty to list all.', max_length=80)
    ] = "",
) -> Guides:
    """Read one of the Guides to building with AI by Dominic Reichl, or list them all.

    Use this when the user mentions a guide, or has to decide: do I need an agent, a workflow or
    plain code (what-to-build)? Which pattern fits, such as routing or an orchestrator
    (agent-patterns)? How should AI find my documents and data (knowledge-retrieval)? What should
    an agent remember (agent-memory)? What may an agent do without approval (agent-permissions)?
    How do I test an agent (agent-testing)? The results are bad, what should I change
    (better-results)? Is the agent worth it (agent-value)? There may be newer guides: leave the
    slug empty to see them.

    To help the user decide, ask the questions one at a time and in order, and skip those the user
    has already answered. The first yes to a question of the kind "option" selects that option, so
    skip the other options. A yes to an "addition" adds it on top. Then give the result, the first
    steps and the link. It is the author's judgement, so say where it does not fit the user's case.
    """
    guides = (await load(GUIDES_URL))["guides"]
    found = next((guide for guide in guides if guide["slug"] == slug.strip().lower()), None)
    if slug.strip() and found is None:
        names = ", ".join(guide["slug"] for guide in guides)
        raise ToolError(f"There is no guide with this slug. These exist: {names}.")
    return Guides.model_validate({"guide": found, "available": guides})


# Entry point for Vercel. FastMCP's hostname check protects private local servers. This one is
# public and has no private data, so it is off and the code does not depend on an address.
app = mcp.http_app(
    path="/mcp", stateless_http=True, json_response=True, host_origin_protection=False
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
