# Finance & Banking Hybrid RAG Retrieval System (10-K Filings)

An interactive Streamlit retrieval assistant for financial Q&A over SEC 10-K filing passages, combining lexical search (**BM25**) and dense semantic embeddings (**`all-MiniLM-L6-v2`**) with metadata citations, company/filing filters, and score visualization.

## Overview
- **Dataset:** `yousefsaeedian/financial-q-and-a-10k` (7,000 raw rows; cleaned into 6,744 unique passages and 6,751 chunks with `ticker`, `filing`, `doc_id`, and `chunk_id` metadata).
- **Hybrid Retrieval:** Min-max normalized combination of `BM25Okapi` keyword scores and cosine similarity scores from `sentence-transformers/all-MiniLM-L6-v2`, tunable via an interactive `alpha` weight slider (`0.0` = pure BM25, `1.0` = pure dense vector, `0.5` = balanced hybrid).
- **Interactive UI (`app.py`):** Filter by `ticker` and `filing`, adjust `alpha` and `Top-K`, inspect expandable retrieved passages with `[TICKER | FILING | chunk_id]` citations and individual component scores, and view a Top-K score bar chart.

## Evaluation Benchmark
Evaluated Top-3 retrieval hit rate on a 200-question sample from the cleaned Q&A set:
- **Pure BM25 (`alpha = 0.0`):** `63.50%`
- **Hybrid (`alpha = 0.5`):** `76.00%`
- **Pure Vector (`alpha = 1.0`):** `76.00%`

## Project Structure
```text
finance-hybrid-rag-10k/
├── app.py                  # Streamlit application
├── chunks_10k.parquet      # Pre-processed 10-K chunks and metadata
├── chunk_embeddings.npy    # Pre-computed normalized embeddings
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
