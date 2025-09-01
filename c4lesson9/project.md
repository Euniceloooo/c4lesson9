This project is a minimal Streamlit application in Python that validates a system prompt, optional context, and a user question using Pydantic AI, then sends the structured request to OpenRouter for a streaming completion rendered progressively in the UI; Langfuse is optionally initialized (when `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST` are present) to capture traces and prompt/response metadata for observability. Configure `OPENROUTER_API_KEY` (and `OPENROUTER_BASE_URL` if needed), install dependencies (`streamlit`, `pydantic`, `httpx`, `langfuse`), and run with `streamlit run main.py`. This stack—Python + Pydantic AI + Streamlit + OpenRouter + Langfuse—ensures typed inputs, responsive token streaming, and production-grade monitoring without adding complexity to the core flow.

## Implementation checklist (lean, aligned with Pydantic v2 + OpenRouter)
- [ ] Dependencies: `streamlit`, `pydantic>=2`, `openai>=1.40` (using OpenRouter base URL); optional `python-dotenv`.
- [ ] Config: read `OPENROUTER_API_KEY`; configure OpenAI client with `base_url="https://openrouter.ai/api/v1"` and recommended headers.
- [ ] Pydantic schema: `PromptInput` with `system: str`, `context: str | None`, `question: str`, `model: str`, `temperature: float | None`, `max_tokens: int | None`, `top_p: float | None`.
- [ ] Message builder: combine `system`, optional `context` block, and `question` into OpenAI-compatible `messages`.
- [ ] Streaming call: `client.chat.completions.create(..., stream=True)`; iterate chunks and extract `delta.content`.
- [ ] Streamlit wiring: on Send, validate with `PromptInput`, then stream tokens into a container via `st.write_stream`.
- [ ] UX validation: guard for missing API key and empty `question`; show inline `st.error` messages.
- [ ] Request preview: show a compact, redacted JSON payload in the expander.
- [ ] Disable Send while streaming; restore after completion or error.
- [ ] Test basic flow with at least one model (e.g., `openrouter/auto`).

Out of scope for now (can be added later without breaking UI): Langfuse instrumentation, penalties/seed/advanced knobs beyond `temperature` and `top_p`, and any custom `httpx`/SSE parsing.