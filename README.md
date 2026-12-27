# dombot-mcp

A minimal remote MCP server with six read-only tools for the public data of https://ai.dominicreichl.com. Built with [FastMCP](https://gofastmcp.com), works in the Claude mobile app.

The Dombot Index, an [LLM leaderboard](https://ai.dominicreichl.com/models/):

- `get_model_picks`: today's frontier, default and cheap pick, each with its runner-up
- `list_models`: the top 15, optionally up to a cost per task
- `get_model_details`: why a model ranks where it does, benchmark by benchmark

The weekly [Agentic AI Trends](https://ai.dominicreichl.com/trends/) briefs and the scripts of the podcast [This Week in Agentic AI](https://ai.dominicreichl.com/podcast/):

- `search_trends`: find a topic, or list the newest briefs and episodes
- `get_section`: one podcast story or brief entry in full, with its sources

The [Guides to building with AI](https://ai.dominicreichl.com/guides/):

- `get_guide`: one guide in full, with its questions, options, examples and sources

It has no sign-in, because all its data is already public.

## Use it

Add this address as a custom connector in Claude, or in any other app that supports remote MCP servers:

```
https://mcp.dominicreichl.com/mcp
```

Setup steps: https://ai.dominicreichl.com/mcp/

## Run locally

```bash
uv run python server.py      # http://127.0.0.1:8765/mcp
```

## Deploy

Vercel finds `app` in `server.py` by itself. Import the repository; no settings are needed. The server then answers at `https://<your domain>/mcp`.

## Checks

```bash
uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest
```

## Licence

[MIT](LICENSE)
