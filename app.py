"""Gradio web app for the AI Company Brochure Generator.

The app only connects the pipeline steps to a user interface. All the real
work happens in the brochure package, which has its own tests.

Keys: on Hugging Face Spaces every visitor must enter their own key, and the
app never falls back to a stored one. Locally, an empty key field uses .env.
"""

import os

import gradio as gr
from dotenv import load_dotenv

from brochure.display import safe_markdown
from brochure.llm_client import LLMClient, LLMError
from brochure.pipeline import (
    build_context,
    fetch_selected_pages,
    guess_company_name,
    normalize_url,
    select_links,
    stream_brochure,
)
from brochure.prompts import AUDIENCES
from brochure.scraper import fetch_page

load_dotenv(override=False)  # for local development; real environment variables win

ON_SPACES = os.getenv("SPACE_ID") is not None  # Hugging Face Spaces sets this

PROVIDER_LABELS = {
    "OpenAI": "openai",
    "Hugging Face (Inference Providers)": "hf",
}
if not ON_SPACES:
    PROVIDER_LABELS["Ollama (local, slow on CPU)"] = "ollama"

DEFAULT_MODELS = {
    "openai": os.getenv("OPENAI_MODEL") or "not set",
    "hf": os.getenv("HF_MODEL") or "not set",
    "ollama": os.getenv("OLLAMA_MODEL") or "not set",
}

KEY_NOTE = """\
**About keys:** your key is used only for this request. It is not stored or logged.
OpenAI needs an API key. Hugging Face needs a token with the *Inference Providers*
permission and credits on your account (hosted models are a paid service).
"""

LOCAL_MODELS_NOTE = """\
**Run an open-source model on your own PC (with Ollama):**
1. Download a model from Hugging Face (GGUF format only):
   `ollama pull hf.co/{username}/{repository}`
2. For long prompts, create a version with an 8k context window
   (see `ollama/Modelfile` and the README).
3. Choose **Ollama** above and enter the model name in *Advanced*.
"""

SPACES_MODELS_NOTE = """\
**Prefer free, private, open-source models?** You can run this app on your own PC
with Ollama and any GGUF model from Hugging Face. See the README for the steps.
"""

MODEL_NOTE = "\n".join(
    ["Leave empty to use the default. Current defaults:"]
    + [f"- {label}: `{DEFAULT_MODELS[key]}`" for label, key in PROVIDER_LABELS.items()]
)


def clean_key(api_key: str) -> str | None:
    """Remove spaces and quotes that often come along when a key is copied."""
    key = (api_key or "").strip().strip("\"'").strip()
    return key or None


def make_client(provider: str, api_key: str, model: str) -> LLMClient:
    """Create the client. On Spaces, a key from the visitor is required."""
    key = clean_key(api_key)
    model = (model or "").strip() or None
    if ON_SPACES and provider != "ollama" and not key:
        raise LLMError("Please enter your own API key or token. This demo never uses a stored key.")
    return LLMClient(provider, model=model, api_key=key)


def format_report(selection, ctx) -> str:
    """Describe what went into the brochure, as Markdown."""
    lines = [
        f"**Links chosen by:** {selection.method} (attempts: {selection.attempts})",
        f"**Context size:** about {ctx.tokens} tokens",
    ]
    if selection.error:
        lines.append(f"**Note:** {selection.error}")

    lines += ["", "| Page | Tokens | Cut |", "|---|---:|---|"]
    for page in ctx.pages:
        lines.append(f"| {page.url} | {page.tokens} | {'yes' if page.truncated else 'no'} |")

    notes = [f"- Skipped {url}: {reason}" for url, reason in ctx.skipped]
    notes += [f"- Failed {url}: {error[:120]}" for url, error in ctx.failed]
    if notes:
        lines += [""] + notes
    return "\n".join(lines)


def generate(*inputs):
    """What the button runs: every text is made safe before the browser shows it."""
    for output in run_pipeline(*inputs):
        yield tuple(safe_markdown(text) for text in output)


def run_pipeline(url, provider_label, api_key, model, audience, company_name):
    """Run the whole pipeline and stream (status, brochure, report)."""
    brochure, report = "", ""
    try:
        url = normalize_url(url)
        provider = PROVIDER_LABELS.get(provider_label)
        if provider is None:
            raise ValueError("This provider is not available here.")
        client = make_client(provider, api_key, model)

        yield f"Reading the homepage... (model: {client.model})", brochure, report
        home = fetch_page(url)
        if not home.ok:
            yield f"⚠️ Could not read the homepage. {home.error[:200]}", brochure, report
            return

        yield "Choosing the most useful pages...", brochure, report
        selection = select_links(home, client)

        yield f"Reading {len(selection.links)} linked pages...", brochure, report
        pages, failed = fetch_selected_pages(selection.links)
        ctx = build_context(home, pages, failed)
        report = format_report(selection, ctx)

        name = (company_name or "").strip() or guess_company_name(home)
        wait = " This can take several minutes on a CPU." if provider == "ollama" else ""
        yield f"Writing the brochure for {name}...{wait}", brochure, report

        for piece in stream_brochure(ctx, client, name, audience):
            brochure += piece
            yield f"Writing the brochure for {name}...", brochure, report

        if client.answer_was_cut:
            yield ("⚠️ The answer was cut off at the model's length limit, "
                   "so the brochure is incomplete."), brochure, report
        else:
            yield "✅ Done.", brochure, report

    except (ValueError, LLMError) as e:
        # Keep any brochure text that was already written, and show the problem.
        yield f"⚠️ {e}", brochure, report


with gr.Blocks(title="AI Company Brochure Generator") as demo:
    gr.Markdown(
        "# AI Company Brochure Generator\n"
        "Enter a company website. The app reads the homepage and the most useful "
        "linked pages, then writes a short brochure using only facts from those pages."
    )
    with gr.Row():
        with gr.Column(scale=1):
            url_box = gr.Textbox(label="Company website", placeholder="https://www.example.com")
            provider_box = gr.Radio(list(PROVIDER_LABELS), value="OpenAI", label="Model provider")
            key_box = gr.Textbox(
                label="Your API key or token" + ("" if ON_SPACES else " (optional locally, uses .env)"),
                type="password",
            )
            audience_box = gr.Dropdown(list(AUDIENCES), value="professional", label="Audience")
            company_box = gr.Textbox(label="Company name (optional)")
            with gr.Accordion("Advanced: choose a model", open=False):
                model_box = gr.Textbox(label="Model name (optional)")
                gr.Markdown(MODEL_NOTE)
            button = gr.Button("Generate brochure", variant="primary")
            gr.Markdown(KEY_NOTE)
            gr.Markdown(SPACES_MODELS_NOTE if ON_SPACES else LOCAL_MODELS_NOTE)
        with gr.Column(scale=2):
            status_box = gr.Markdown()
            brochure_box = gr.Markdown()
            with gr.Accordion("What went into this brochure", open=False):
                report_box = gr.Markdown()

    button.click(
        generate,
        inputs=[url_box, provider_box, key_box, model_box, audience_box, company_box],
        outputs=[status_box, brochure_box, report_box],
    )


if __name__ == "__main__":
    demo.launch()