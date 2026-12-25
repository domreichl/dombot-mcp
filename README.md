# dombot-mcp

A minimal remote MCP server with two read-only tools over the Dombot Index, the public LLM leaderboard at https://ai.dominicreichl.com/models/. Built with [FastMCP](https://gofastmcp.com), works in the Claude mobile app.

- `get_model_picks`: today's frontier, default and cheap pick
- `list_models`: the top 15, optionally up to a cost per task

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
