"""Retrieve -> Rerank -> Compress RAG demo.  Run with: streamlit run app.py"""
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st
import tiktoken
import torch
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from sentence_transformers import CrossEncoder

LLM_MODEL = "gpt-4o-mini"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
DEFAULT_QUERY = "If I am a confirmed employee and resign, how many days is my notice period?"
EXTRACT_PROMPT = (
    "Extract ONLY the exact sentences from the text that directly answer the "
    "user's question. Do not rephrase or add anything."
)

NAIVE = "A. Naive (all chunks)"
LLM_COMPRESS = "B. Rerank + LLM compress"
LOCAL_COMPRESS = "C. Rerank + local compress"

HR_CHUNKS = [
    "Section 1 - Leave Policy: Full-time employees accrue 20 days of paid annual leave per calendar year. Unused leave up to 5 days may be carried forward to Q1 of the next year with manager approval.",
    "Section 2 - Sick Leave: Employees are entitled to 12 days of paid sick leave annually. A medical certificate is mandatory for absences exceeding three consecutive working days.",
    "Section 3 - Work Hours & Attendance: Standard office hours are 9:30 AM to 6:30 PM IST, Monday through Friday. Core collaboration hours are 11:00 AM to 4:00 PM IST.",
    "Section 4 - Remote Work: Hybrid employees must work from the office at least three days a week. Fully remote arrangements require VP-level sign-off and quarterly travel to headquarters.",
    "Section 5 - Dress Code: Business casual attire is expected on weekdays. Formal business attire is required when meeting external clients or representing the company at conferences.",
    "Section 6 - Travel & Expense Reimbursement: Meal expenses during domestic business travel are capped at ₹1,500 per day. All receipts must be uploaded to the finance portal within 15 days.",
    "Section 7 - Probation Period: All new hires undergo a 6-month probation period. During probation, performance reviews occur at 60, 120, and 180 days before confirmation.",
    "Section 8 - Performance Appraisals: Annual compensation reviews take place every April. Mid-year check-ins in October focus strictly on career development and OKR alignment.",
    "Section 9 - Health Insurance: Comprehensive medical coverage of ₹5,00,000 is provided for the employee, spouse, and up to two dependent children from day one of joining.",
    "Section 10 - Parental Leave: Primary caregivers receive 26 weeks of fully paid maternity leave. Secondary caregivers are eligible for 4 weeks of paid paternity leave within six months of childbirth.",
    "Section 11 - Learning & Development: Each employee has an annual learning stipend of ₹40,000 for certifications, workshops, or technical books approved by their reporting manager.",
    "Section 12 - Resignation & Exit Process: To initiate separation, an employee must submit a formal resignation email to HR and their manager. Confirmed employees are required to serve a mandatory 60-day notice period. During probation, the notice period is 15 days. Buyout of notice period is subject to project handover completion and business approval. All company assets, including laptops and ID badges, must be returned on the final working day.",
    "Section 13 - Code of Conduct: Employees must maintain strict confidentiality regarding proprietary source code, client lists, and internal financial metrics during and after employment.",
    "Section 14 - IT & Security Policy: Company-issued laptops must have disk encryption enabled at all times. Installing unauthorized third-party software or using unapproved USB drives is prohibited.",
    "Section 15 - Grievance Redressal: Any workplace harassment or ethics complaints can be reported anonymously via the ethics hotline or directly to the Internal Complaints Committee.",
]


# ---------- Cached resources: loaded once per server, not on every rerun ----------
@st.cache_resource(show_spinner="Loading reranker (the first run downloads it)...")
def get_reranker() -> CrossEncoder:
    model = CrossEncoder(RERANK_MODEL)
    model.predict([("warm", "up")])  # keeps first-call overhead out of the timings
    return model


@st.cache_resource
def get_encoding():
    return tiktoken.encoding_for_model(LLM_MODEL)


# ---------- Local steps ----------
def score(model, query: str, texts: list[str]) -> list[float]:
    """Relevance of each text to the query, from 0 to 1."""
    pairs = [(query, t) for t in texts]
    return [float(s) for s in model.predict(pairs, activation_fn=torch.nn.Sigmoid())]


def rerank(model, query: str, chunks: list[str]) -> list[dict]:
    rows = [
        {"id": i, "text": text, "score": s}
        for i, (text, s) in enumerate(zip(chunks, score(model, query, chunks)), start=1)
    ]
    return sorted(rows, key=lambda r: r["score"], reverse=True)


def compress_locally(model, query, chunks, max_sentences, threshold) -> str:
    """Keep the best sentences, in document order. Never returns an empty context."""
    sentences = [
        s.strip() for c in chunks for s in re.split(r"(?<=[.!?])\s+", c) if s.strip()
    ]
    scores = score(model, query, sentences)
    best = sorted(range(len(sentences)), key=scores.__getitem__, reverse=True)[:max_sentences]
    kept = [i for i in best if scores[i] >= threshold]
    if not kept:  # nothing is confident enough: send the full chunks instead
        return "\n\n".join(chunks)
    return " ".join(sentences[i] for i in sorted(kept))


# ---------- LLM steps ----------
def build_prompt(context: str, query: str) -> str:
    return (
        "Answer the question using only the context below.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )


def chat(client, messages) -> dict:
    start = time.perf_counter()
    r = client.chat.completions.create(model=LLM_MODEL, temperature=0, messages=messages)
    return {
        "text": (r.choices[0].message.content or "").strip(),
        "ms": (time.perf_counter() - start) * 1000,
        "input": r.usage.prompt_tokens,
        "output": r.usage.completion_tokens,
    }


def answer(client, query, context, local_ms=0.0, prior_call=None) -> dict:
    """Final LLM call, with totals that include any earlier call and local work."""
    final = chat(client, [{"role": "user", "content": build_prompt(context, query)}])
    calls = [c for c in (prior_call, final) if c]
    return {
        "answer": final["text"],
        "context": context,
        "calls": len(calls),
        "input": sum(c["input"] for c in calls),
        "output": sum(c["output"] for c in calls),
        "local_ms": local_ms,
        "api_ms": sum(c["ms"] for c in calls),
    }


def answer_with_llm_compression(client, query, reranked_context, rerank_ms) -> dict:
    extracted = chat(client, [
        {"role": "system", "content": EXTRACT_PROMPT},
        {"role": "user", "content": f"Question: {query}\n\nText:\n{reranked_context}"},
    ])
    return answer(client, query, extracted["text"] or reranked_context, rerank_ms, extracted)


def run(client, query, top_k, max_sentences, threshold, compare) -> dict:
    model = get_reranker()

    start = time.perf_counter()
    ranked = rerank(model, query, HR_CHUNKS)
    rerank_ms = (time.perf_counter() - start) * 1000

    top_chunks = [r["text"] for r in ranked[:top_k]]
    start = time.perf_counter()
    compressed = compress_locally(model, query, top_chunks, max_sentences, threshold)
    compress_ms = (time.perf_counter() - start) * 1000

    # All local CPU work is finished, so the API calls can overlap without skewing timings.
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {}
        if compare:
            jobs[NAIVE] = pool.submit(answer, client, query, "\n\n".join(HR_CHUNKS))
            jobs[LLM_COMPRESS] = pool.submit(
                answer_with_llm_compression, client, query, "\n\n".join(top_chunks), rerank_ms
            )
        jobs[LOCAL_COMPRESS] = pool.submit(
            answer, client, query, compressed, rerank_ms + compress_ms
        )
        results = {name: job.result() for name, job in jobs.items()}

    enc = get_encoding()
    return {
        "query": query,
        "ranked": ranked,
        "top_k": top_k,
        "results": results,
        "naive_prompt": len(enc.encode(build_prompt("\n\n".join(HR_CHUNKS), query))),
        "final_prompt": len(enc.encode(build_prompt(compressed, query))),
    }


# ---------- UI ----------
def show(out: dict) -> None:
    main = out["results"][LOCAL_COMPRESS]
    st.subheader("Answer")
    st.caption(out["query"])
    st.success(main["answer"])

    saved = 100 * (1 - out["final_prompt"] / out["naive_prompt"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Prompt tokens", out["final_prompt"])
    c2.metric("Saved vs all chunks", f"{saved:.1f}%", help=f"All chunks: {out['naive_prompt']} tokens")
    c3.metric("Total time", f"{main['local_ms'] + main['api_ms']:,.0f} ms")

    if len(out["results"]) > 1:
        st.subheader("Comparison")
        st.dataframe(
            [
                {
                    "Approach": name,
                    "API calls": r["calls"],
                    "Input tokens": r["input"],
                    "Output tokens": r["output"],
                    "Local ms": round(r["local_ms"]),
                    "API ms": round(r["api_ms"]),
                    "Total ms": round(r["local_ms"] + r["api_ms"]),
                }
                for name, r in out["results"].items()
            ],
            hide_index=True,
        )
        st.caption("Tokens are as billed by OpenAI, added up over every call each approach makes.")
        for name, r in out["results"].items():
            with st.expander(f"{name}: answer and context"):
                st.write(r["answer"])
                st.text(r["context"])
    else:
        with st.expander("Compressed context sent to the LLM"):
            st.text(main["context"])

    with st.expander("Reranked chunks"):
        st.dataframe(
            [
                {
                    "Chunk": r["id"],
                    "Score": round(r["score"], 4),
                    "Used": i < out["top_k"],
                    "Text": r["text"],
                }
                for i, r in enumerate(out["ranked"])
            ],
            hide_index=True,
        )


def main() -> None:
    st.set_page_config(page_title="RAG: Rerank + Compress", page_icon="🔎", layout="wide")
    load_dotenv()
    st.title("RAG: Retrieve → Rerank → Compress")

    with st.sidebar:
        st.header("Settings")
        api_key = os.getenv("OPENAI_API_KEY") or st.text_input("OpenAI API key", type="password")
        top_k = st.slider("Chunks kept after reranking", 1, 5, 2)
        max_sentences = st.slider("Max sentences kept", 1, 5, 2)
        threshold = st.slider("Minimum sentence relevance", 0.0, 1.0, 0.5, 0.05)
        st.caption("Changes apply the next time you press Ask.")

    with st.form("ask"):
        query = st.text_input("Question about the HR policy", DEFAULT_QUERY)
        compare = st.toggle("Compare all three approaches (4 API calls instead of 1)")
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted:
        st.session_state.pop("out", None)
        if not api_key:
            st.error("Add OPENAI_API_KEY to your .env file, or enter it in the sidebar.")
        elif not query.strip():
            st.warning("Enter a question first.")
        else:
            try:
                with st.spinner("Reranking, compressing and answering..."):
                    st.session_state["out"] = run(
                        OpenAI(api_key=api_key), query.strip(),
                        top_k, max_sentences, threshold, compare,
                    )
            except OpenAIError as e:
                st.error(f"OpenAI request failed: {e}")

    # Kept in session state, so moving a slider never triggers new API calls.
    if "out" in st.session_state:
        show(st.session_state["out"])

    with st.expander(f"HR policy document ({len(HR_CHUNKS)} chunks)"):
        for chunk in HR_CHUNKS:
            st.text(chunk)


if __name__ == "__main__":
    main()
