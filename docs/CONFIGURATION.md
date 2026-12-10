# Configuration reference

Copy `.env.example` to `.env`; `.env` is ignored by Git. Environment variables
can also be set in the shell or deployment environment. Never place real API
keys in source control. The application remains usable for deterministic
database, analytics, and retrieval features when no provider is configured.

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `none` in the example; key autodetection if omitted | `openai` for OpenAI-compatible endpoints, `anthropic`, `ollama`, or `none`. `ollama` uses the OpenAI-compatible request format with the local default endpoint. |
| `LLM_MODEL` | Provider-specific default | Model identifier sent to the selected provider. |
| `OPENAI_API_KEY` | Empty | Key for OpenAI or an OpenAI-compatible provider. Ollama on localhost normally needs no key. |
| `LLM_API_KEY` | Empty | Generic key fallback for either provider family. |
| `LLM_BASE_URL` | Provider default | OpenAI-compatible API base URL. Examples: OpenAI `https://api.openai.com/v1`, OpenRouter `https://openrouter.ai/api/v1`, Groq `https://api.groq.com/openai/v1`, Ollama `http://localhost:11434`. |
| `ANTHROPIC_API_KEY` | Empty | Anthropic API key. |
| `ANTHROPIC_BASE_URL` | `https://api.anthropic.com` | Anthropic API base URL. |
| `LLM_MAX_TOKENS` | `1800` | Maximum output tokens requested from providers. |
| `LLM_REQUEST_TIMEOUT_SECONDS` | `30` | Provider request timeout. |
| `GUARDRAILS_ENABLED` | `true` | Enables shared guardrail behavior. |
| `MASK_PII_FOR_LOCAL` | `true` | Also masks PII for local models; external providers are masked regardless. |
| `MAX_CONTEXT_CHARS` | `20000` | Maximum bounded context size accepted by guarded LLM paths. |
| `MAX_MESSAGE_CHARS` | `8000` | Maximum message length in guarded LLM paths. |
| `RATE_LIMIT_PER_MIN` | `20` | Per-session/request-source guardrail limit per minute. |
| `RAG_MIN_SIMILARITY` | `0.15` | Retrieval similarity threshold used to determine whether evidence is weak. |
| `PII_EXTRA_REGEXES` | `[]` | JSON array of extra regex patterns to mask. |

## Provider examples

Use one configuration at a time in `.env`.

### OpenAI

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=your-key-in-local-env-only
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
```

### Anthropic

```dotenv
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-key-in-local-env-only
LLM_MODEL=claude-3-5-haiku-latest
ANTHROPIC_BASE_URL=https://api.anthropic.com
```

### OpenRouter

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=your-openrouter-key-in-local-env-only
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=openai/gpt-4o-mini
```

### Groq

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=your-groq-key-in-local-env-only
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=llama-3.3-70b-versatile
```

### Local Ollama

Start Ollama and pull the selected model first. When the application runs on
the same host as Ollama:

```dotenv
LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434
LLM_MODEL=llama3.1
```

The provider layer sends requests to Ollama's OpenAI-compatible chat endpoint.
When running in a container, `localhost` refers to that container, so configure
the host-reachable Ollama URL in `LLM_BASE_URL`.

## No-provider configuration

```dotenv
LLM_PROVIDER=none
```

Or leave provider keys unset. The API starts and deterministic features remain
available. Generated text features report that AI mode is unavailable instead
of claiming an LLM response was produced.
