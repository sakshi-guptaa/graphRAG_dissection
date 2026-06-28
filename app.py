"""Gradio showcase: one question, three architectures, side by side.

Left to right: plain top-k RAG (baseline) | GraphRAG global | GraphRAG local.
Each panel shows the answer plus an expandable "what got retrieved" trace --
the lecture's "make retrieval observable" rule, made visual. The contrast is the
point: ask a sensemaking question and watch plain RAG flail while global search
answers it.

Run:
    python app.py
"""

from __future__ import annotations

import gradio as gr

from harness.ab import run_route

EXAMPLES = [
    # (label, query) -- chosen to exercise each pitfall
    "What are the main themes and storylines across this news corpus?",  # global / sensemaking
    "What are the biggest narratives in AI this period and who are the key players?",  # global
    "Who is Sam Bankman-Fried and what is he connected to?",  # local / entity-centric
    "How is OpenAI connected to other companies and people in the news?",  # local
    "Which companies are mentioned alongside both layoffs and AI investments?",  # multi-hop-ish
    "What did the CEO of Acme Robotics say about quarterly earnings?",  # null / should abstain
]

ROUTE_TITLES = {
    "plain": "🔎 Plain top-k RAG (baseline)",
    "graphrag_global": "🌐 GraphRAG — Global search",
    "graphrag_local": "📍 GraphRAG — Local search",
}

LOADING = "_Running..._"


def _format_trace(out) -> str:
    if out.error:
        return f"**⚠️ {out.error}**\n\n(Has the index been built? See README.)"
    return out.trace or "_(no trace)_"


def run_plain(query: str):
    out = run_route("plain", query)
    answer = out.response or "_(no response)_"
    return answer, _format_trace(out)


def run_global(query: str):
    out = run_route("graphrag_global", query)
    answer = out.response or "_(no response)_"
    return answer, _format_trace(out)


def run_local(query: str):
    out = run_route("graphrag_local", query)
    answer = out.response or "_(no response)_"
    return answer, _format_trace(out)


def set_loading():
    """Return loading placeholders for all 6 output slots (ans + trace × 3)."""
    return (
        LOADING, "_retrieving..._",
        LOADING, "_retrieving..._",
        LOADING, "_retrieving..._",
    )


with gr.Blocks(title="GraphRAG News Lab") as demo:
    gr.Markdown(
        "# GraphRAG News Lab\n"
        "One question → **three architectures**, side by side, on the MultiHop-RAG "
        "news corpus. Plain top-k RAG is the control; GraphRAG global handles "
        "*sensemaking* (themes across the corpus), GraphRAG local handles "
        "*entity-centric* questions (one-hop neighbourhood). Watch where the "
        "baseline breaks.\n\n"
        "> **Note:** Each route calls the OpenAI API — allow 20–60 seconds for all three panels to populate."
    )

    query = gr.Textbox(
        label="Ask the corpus",
        placeholder="e.g. What are the main themes across this news corpus?",
        lines=2,
    )
    gr.Examples(examples=[[e] for e in EXAMPLES], inputs=query, label="Try these")
    run_btn = gr.Button("Run all three", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.Markdown(f"### {ROUTE_TITLES['plain']}")
            plain_ans = gr.Markdown(value="")
            with gr.Accordion("Retrieval trace", open=False):
                plain_trace = gr.Markdown()

        with gr.Column():
            gr.Markdown(f"### {ROUTE_TITLES['graphrag_global']}")
            global_ans = gr.Markdown(value="")
            with gr.Accordion("Retrieval trace", open=False):
                global_trace = gr.Markdown()

        with gr.Column():
            gr.Markdown(f"### {ROUTE_TITLES['graphrag_local']}")
            local_ans = gr.Markdown(value="")
            with gr.Accordion("Retrieval trace", open=False):
                local_trace = gr.Markdown()

    all_outputs = [plain_ans, plain_trace, global_ans, global_trace, local_ans, local_trace]

    # Step 1: immediately show loading state in all panels
    # Step 2-4: run each route and update its panel as it finishes
    (
        run_btn.click(
            fn=set_loading,
            inputs=None,
            outputs=all_outputs,
        )
        .then(fn=run_plain, inputs=query, outputs=[plain_ans, plain_trace])
        .then(fn=run_global, inputs=query, outputs=[global_ans, global_trace])
        .then(fn=run_local, inputs=query, outputs=[local_ans, local_trace])
    )
    (
        query.submit(
            fn=set_loading,
            inputs=None,
            outputs=all_outputs,
        )
        .then(fn=run_plain, inputs=query, outputs=[plain_ans, plain_trace])
        .then(fn=run_global, inputs=query, outputs=[global_ans, global_trace])
        .then(fn=run_local, inputs=query, outputs=[local_ans, local_trace])
    )


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
