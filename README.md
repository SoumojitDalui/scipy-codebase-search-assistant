# RAG Over A Large Codebase

I built this project to test how retrieval quality changes when a system searches documentation, source code, or both at once. The main focus is embedding-based search over a large technical codebase and the ranking tradeoffs between different retrieval strategies.

## ML Focus

- retrieval-augmented generation foundations
- vector search with FAISS
- source-code and documentation embeddings
- qualitative and quantitative retrieval evaluation
- reciprocal-rank fusion for hybrid ranking

## Included

- Streamlit app: `app.py`
- app dependencies: `requirements.txt`
- cleaned notebook: `notebooks/rag_over_large_codebase.ipynb`
- searchable demo corpus in `data/`
- representative retrieval outputs in `artifacts/`

## Excluded

The vendored `scipy-main` source tree is intentionally omitted. The repository keeps the retrieval logic and evaluation artifacts without bundling a large third-party code dump.

## Run The App

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Recruiter Angle

This is one of the strongest projects here for applied LLM, search, and ML platform roles because it shows retrieval design and evaluation rather than just chatbot prompting.
