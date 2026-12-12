from pathlib import Path
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import streamlit as st

st.set_page_config(
    page_title="10-K Financial Hybrid RAG Assistant",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Financial Q&A (10-K) — Hybrid RAG Assistant")
st.caption(
    "Hybrid retrieval combining BM25 (keyword) and Dense Embeddings"
    " (semantic search) with source citations."
)
st.info(
    "**Disclaimer:** This assistant retrieves passages from 10-K filing"
    " snippets for educational and research reference only—not financial or"
    " investment advice."
)

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_rag_resources():
  chunks = pd.read_parquet(BASE_DIR / "chunks_10k.parquet")
  embeddings = np.load(BASE_DIR / "chunk_embeddings.npy")
  tokenized = [text.lower().split() for text in chunks["text"]]
  bm25_index = BM25Okapi(tokenized)
  model = SentenceTransformer("all-MiniLM-L6-v2")
  return chunks, embeddings, bm25_index, model


def minmax_norm(scores):
  scores = np.array(scores, dtype=float)
  if scores.max() - scores.min() == 0:
    return np.zeros_like(scores)
  return (scores - scores.min()) / (scores.max() - scores.min())


chunks_df, chunk_embeddings, bm25, embed_model = load_rag_resources()

with st.sidebar:
  st.header("Retrieval Settings")
  alpha = st.slider(
      "Hybrid Weight (alpha)",
      min_value=0.0,
      max_value=1.0,
      value=0.5,
      step=0.1,
      help=(
          "0.0 = Pure BM25 (Keyword), 1.0 = Pure Vector (Semantic), 0.5 = 50/50"
          " Hybrid"
      ),
  )
  top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=4)

  tickers = ["All"] + sorted(chunks_df["ticker"].dropna().unique().tolist())
  selected_ticker = st.selectbox("Filter by Company (Ticker)", tickers)

  filings = ["All"] + sorted(chunks_df["filing"].dropna().unique().tolist())
  selected_filing = st.selectbox("Filter by Filing", filings)

  st.markdown("---")
  st.markdown("**Evaluation Benchmark (200 Qs):**")
  st.markdown("- BM25 only (`alpha=0.0`): **63.50%**")
  st.markdown("- Hybrid (`alpha=0.5`): **76.00%**")

default_q = (
    "What area did NVIDIA initially focus on before expanding to other"
    " computationally intensive fields?"
)
query = st.text_input("Ask a question about 10-K filings:", value=default_q)

if st.button("Search Filings", type="primary") and query.strip():
  mask = pd.Series(True, index=chunks_df.index)
  if selected_ticker != "All":
    mask &= chunks_df["ticker"] == selected_ticker
  if selected_filing != "All":
    mask &= chunks_df["filing"] == selected_filing
  mask = mask.values

  sub_df = chunks_df[mask].reset_index(drop=True)
  sub_emb = chunk_embeddings[mask]

  if len(sub_df) == 0:
    st.warning("No passages found for the selected filter.")
  else:
    if selected_ticker == "All" and selected_filing == "All":
      sub_bm25 = bm25
    else:
      sub_bm25 = BM25Okapi([t.lower().split() for t in sub_df["text"]])

    bm25_scores = sub_bm25.get_scores(query.lower().split())
    bm25_norm = minmax_norm(bm25_scores)

    q_emb = embed_model.encode([query], normalize_embeddings=True)[0]
    vec_scores = np.dot(sub_emb, q_emb)
    vec_norm = minmax_norm(vec_scores)

    combined = alpha * vec_norm + (1 - alpha) * bm25_norm
    k = min(top_k, len(sub_df))
    top_idx = np.argsort(combined)[::-1][:k]

    st.subheader("Top Retrieved Passages & Citations")
    for rank, idx in enumerate(top_idx, start=1):
      row = sub_df.iloc[idx]
      citation = f"[{row['ticker']} | {row['filing']} | {row['chunk_id']}]"
      with st.expander(
          f"#{rank} — {citation} | Hybrid Score: {combined[idx]:.4f}",
          expanded=(rank == 1),
      ):
        st.write(row["text"])
        st.caption(
            f"Vector Score: {vec_norm[idx]:.4f} | BM25 Score:"
            f" {bm25_norm[idx]:.4f} | Doc ID: {row['doc_id']}"
        )

    st.subheader("Hybrid Score Comparison")
    chart_df = pd.DataFrame({
        "Chunk": [
            f"#{i} ({sub_df.iloc[idx]['chunk_id']})"
            for i, idx in enumerate(top_idx, start=1)
        ],
        "Hybrid Score": [round(float(combined[idx]), 4) for idx in top_idx],
    }).set_index("Chunk")
    st.bar_chart(chart_df)