import os
import asyncio
from typing import AsyncGenerator, List, Optional

from pydantic import BaseModel, Field, ValidationError
from openai import OpenAI
import streamlit as st


st.set_page_config(
    page_title="Pydantic AI + OpenRouter Streaming Demo",
    layout="wide",
)


with st.sidebar:
    st.header("API & Observability")
    api_key_input = st.text_input(
        "OPENROUTER_API_KEY",
        type="password",
        help="Enter your key here or set the env var OPENROUTER_API_KEY",
    )
    st.text_input(
        "LANGFUSE_PUBLIC_KEY (optional)",
        help="UI mockup only — value not used",
    )
    st.text_input(
        "LANGFUSE_SECRET_KEY (optional)",
        type="password",
        help="UI mockup only — value not used",
    )
    st.text_input(
        "LANGFUSE_HOST (optional)",
        help="UI mockup only — value not used",
    )

    st.header("Generation Settings")
    model = st.selectbox(
        "Model",
        options=[
            "openrouter/auto",
            "meta-llama/llama-3.1-8b-instruct",
            "meta-llama/llama-3.1-70b-instruct",
            "anthropic/claude-3.5-sonnet",
            "openai/gpt-4o-mini",
        ],
        index=0,
        help="Choose a valid OpenRouter model ID (default auto).",
    )
    temperature = st.slider("Temperature", min_value=0.0, max_value=2.0, value=1.0, step=0.1)
    max_tokens = st.number_input("Max tokens", min_value=1, max_value=128000, value=512, step=1)
    stream_enabled = st.checkbox("Stream responses", value=True)

    with st.expander("Advanced"):
        st.number_input("Seed", min_value=0, value=0, step=1, help="Not used in minimal implementation")
        top_p = st.slider("top_p", min_value=0.0, max_value=1.0, value=1.0, step=0.01)
        st.number_input(
            "Presence penalty",
            min_value=-2.0,
            max_value=2.0,
            value=0.0,
            step=0.1,
        )
        st.number_input(
            "Frequency penalty",
            min_value=-2.0,
            max_value=2.0,
            value=0.0,
            step=0.1,
        )
        st.text_area("Metadata/Tags (comma-separated)", placeholder="e.g., demo, v1, test")


st.title("Pydantic AI + OpenRouter Streaming Demo")
st.caption("UI mockup only — no API calls or processing are performed.")

st.subheader("Inputs")
system_prompt = st.text_area("System Prompt", height=120, placeholder="You are a helpful assistant…")
context_text = st.text_area("Context (optional)", height=120, placeholder="Paste relevant context here…")
question_text = st.text_area("Question", height=100, placeholder="Ask your question…")

cols = st.columns([1, 6])
with cols[0]:
    send_clicked = st.button("Send", type="primary")

st.markdown("""
---
""")

st.subheader("Streaming response")
output_container = st.empty()

with st.expander("Request preview (optional)", expanded=False):
    pass

st.caption("This is a UI mockup. No processing or API calls are executed.")


# --- Functional implementation (lean) ---

class PromptInput(BaseModel):
    system: str = Field(min_length=1)
    context: Optional[str] = None
    question: str = Field(min_length=1)
    model: str
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    stream: bool = True


def build_messages(system: str, context: Optional[str], question: str) -> List[dict]:
    if context and context.strip():
        user_content = f"Context:\n{context.strip()}\n\nQuestion:\n{question.strip()}"
    else:
        user_content = question.strip()
    return [
        {"role": "system", "content": system.strip()},
        {"role": "user", "content": user_content},
    ]


def get_client(api_key_override: Optional[str] = None) -> OpenAI:
    api_key = (api_key_override or "").strip() or os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError("Missing OPENROUTER_API_KEY. Enter it in the sidebar or set the environment variable.")
    return OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://localhost",  # set your domain in production
            "X-Title": "Streamlit OpenRouter Demo",
        },
    )


async def stream_completion(
    *,
    client: OpenAI,
    payload: PromptInput,
) -> AsyncGenerator[str, None]:
    stream = client.chat.completions.create(
        model=payload.model,
        messages=build_messages(payload.system, payload.context, payload.question),
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        top_p=payload.top_p,
        stream=payload.stream,
    )
    for chunk in stream:
        try:
            delta = chunk.choices[0].delta
            if delta and getattr(delta, "content", None):
                yield delta.content
        except Exception:
            # If SDK shape changes or chunk is malformed, skip safely
            continue


def render_request_preview(data: PromptInput) -> None:
    preview = {
        "model": data.model,
        "temperature": data.temperature,
        "max_tokens": data.max_tokens,
        "top_p": data.top_p,
        "messages": [
            {"role": "system", "content": "[system]"},
            {"role": "user", "content": "[user message redacted]"},
        ],
        "stream": data.stream,
    }
    with st.expander("Request preview (optional)", expanded=False):
        st.code(preview, language="json")


def on_send() -> None:
    try:
        data = PromptInput(
            system=system_prompt,
            context=context_text or None,
            question=question_text,
            model=model,
            temperature=temperature,
            max_tokens=int(max_tokens) if max_tokens else None,
            top_p=top_p,
            stream=stream_enabled,
        )
    except ValidationError as ve:
        st.error("Please fill in the required fields: system prompt and question.")
        st.json(ve.errors())
        return

    try:
        client = get_client(api_key_input)
    except RuntimeError as e:
        st.error(str(e))
        return

    render_request_preview(data)

    async def runner():
        text = ""
        try:
            async for token in stream_completion(client=client, payload=data):
                text += token
                output_container.markdown(text)
        except Exception as exc:
            st.error("Streaming failed. Check your model ID and API key.")

    asyncio.run(runner())


if send_clicked:
    on_send()


