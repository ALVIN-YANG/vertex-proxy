# Vertex Proxy

[![Bun](https://img.shields.io/badge/runtime-Bun-f9f1e1?logo=bun)](https://bun.sh/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A lightweight proxy that exposes Google Vertex AI models (Gemini & Claude) through an **OpenAI-compatible API**. Drop-in replacement for any client that speaks the OpenAI Chat Completions protocol.

## Features

- **OpenAI-compatible** `/v1/chat/completions` — streaming (SSE) & non-streaming
- **Gemini models** — full format conversion with function calling, JSON mode, thinking/reasoning
- **Claude models** — Anthropic Messages API conversion with tool use & extended thinking
- **Image generation** — `/v1/images/generations` via Imagen 4.0 / 3.0
- **Video generation** — `/v1/videos/generations` via Veo 3.1 / 3.0 / 2.0
- **Auto max tokens** — sets optimal `maxOutputTokens` per model when client omits it
- **Thought signature injection** — automatic bypass for Vertex AI thinking model requirements
- **Hallucinated tool call filtering** — drops invalid function calls the model invents
- **Admin dashboard** — live stats, request counts, error log at `/`
- **API key auth & rate limiting** — protect your endpoint in production
- Google Service Account JWT auth with automatic token refresh

## Quick Start

### Prerequisites

- [Bun](https://bun.sh/) ≥ 1.0
- A Google Cloud [Service Account](https://cloud.google.com/iam/docs/service-accounts-create) JSON key with Vertex AI permissions

### Install & Run

```bash
git clone https://github.com/YOUR_USERNAME/vertex-proxy.git
cd vertex-proxy
bun install

# Copy and fill in your service account key
cp key.example.json key.json

# Start the proxy
bun run start
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `3000` | Server port |
| `KEY_PATH` | `./key.json` | Path to Service Account JSON key |
| `VERTEX_REGION` | `global` | Vertex AI region for Gemini models |
| `CLAUDE_REGION` | `us-east5` | Vertex AI region for Claude models |
| `API_KEYS` | — | Comma-separated API keys for auth (disabled if empty) |
| `RATE_LIMIT` | `60` | Max requests per IP per minute |
| `ADMIN_PASSWORD` | — | Password for admin dashboard |

### Example: Use with any OpenAI client

```bash
curl http://localhost:3000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-3.1-pro-preview",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

Works with [OpenCode](https://opencode.ai), [Cursor](https://cursor.sh), [Continue](https://continue.dev), and any OpenAI-compatible client.

## Supported Models

### Chat

| Provider | Models |
|----------|--------|
| Google Gemini | `gemini-3.1-pro-preview`, `gemini-2.5-pro-preview-05-06`, `gemini-2.5-flash-preview-04-17`, `gemini-2.0-flash`, `gemini-2.0-flash-lite` |
| Anthropic Claude | `claude-opus-4-6`, `claude-sonnet-4-6`, `claude-sonnet-4-5@20250929`, `claude-opus-4-5@20251101`, `claude-opus-4-1@20250805`, `claude-sonnet-4@20250514`, `claude-3-7-sonnet@20250219`, `claude-haiku-4-5@20251001`, `claude-3-5-haiku@20241022` |

### Media

| Type | Models |
|------|--------|
| Image | `imagen-4.0-generate-001`, `imagen-4.0-fast-generate-001`, `imagen-4.0-ultra-generate-001`, `imagen-3.0-generate-002` |
| Video | `veo-3.1-generate-001`, `veo-3.1-fast-generate-001`, `veo-3.0-generate-001`, `veo-3.0-fast-generate-001`, `veo-2.0-generate-001` |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/v1/chat/completions` | Chat completions (auto-routes Gemini / Claude) |
| `POST` | `/v1/images/generations` | Image generation via Imagen |
| `POST` | `/v1/videos/generations` | Video generation via Veo |
| `POST` | `/v1/videos/status` | Check video generation status |
| `GET` | `/v1/models` | List available models |
| `GET` | `/` | Admin dashboard |

## Architecture

```
vertex-proxy/
├── src/
│   ├── index.ts        # HTTP server, routing, streaming handler
│   ├── auth.ts         # Service Account JWT & token management
│   ├── converter.ts    # OpenAI ↔ Gemini format conversion
│   ├── claude.ts       # OpenAI ↔ Anthropic Claude conversion
│   ├── media.ts        # Imagen & Veo generation handlers
│   ├── guard.ts        # API key auth, rate limiting, stats
│   └── admin.ts        # Admin dashboard & stats API
├── key.example.json    # Service account key template
├── package.json
└── tsconfig.json
```

## Format Conversion

The proxy transparently converts between OpenAI and provider-native formats:

**Gemini**: `system` → `systemInstruction`, `tool_calls` → `functionCall`, `reasoning_effort` → `thinkingConfig`, JSON Schema cleanup with `$ref` inlining and Gemini field whitelist.

**Claude**: `system` → top-level `system` field, `tool_calls` → `tool_use` blocks, `reasoning_effort` → `thinking.budget_tokens`.

Both providers: automatic `finish_reason` mapping (`tool_calls` / `stop` / `length`), `reasoning_content` passthrough for thinking models, multimodal input support (base64 & URL images).

## License

MIT
