# SciPy Codebase Search Assistant

Streamlit app for semantic search over a curated SciPy documentation and source-code corpus, with simple and advanced retrieval views across docs, code, and hybrid ranking.

Live demo: [soumojitdalui-scipy-codebase-search-assistant-app-6r2myg.streamlit.app](https://soumojitdalui-scipy-codebase-search-assistant-app-6r2myg.streamlit.app/)

## Overview

This project explores retrieval over a large technical codebase by indexing both documentation chunks and source-code chunks, then exposing them through a searchable interface.

The app supports:

- `Simple` mode for a cleaner product-style search experience
- `Advanced` mode for separate `Docs`, `Code`, and `Hybrid` retrieval views
- hybrid ranking with reciprocal rank fusion
- result inspection at the chunk level

## Why This Project

Large libraries like SciPy are difficult to navigate through keyword search alone. This project focuses on a more useful developer-search workflow:

- search for APIs, usage examples, and concepts in natural language
- retrieve grounded context from docs and source code
- compare documentation-only, code-only, and fused retrieval behavior

## Repository Structure

- [app.py](app.py): Streamlit app
- [requirements.txt](requirements.txt): Python dependencies
- [data](data): curated docs and code chunk corpus used by the app
- [notebooks/rag_over_large_codebase.ipynb](notebooks/rag_over_large_codebase.ipynb): notebook version of the project workflow
- [artifacts](artifacts): saved retrieval outputs

## Tech Stack

- Python
- Streamlit
- scikit-learn
- pandas
- NumPy

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes

- The app uses a curated corpus derived from SciPy documentation and source code.
- The full vendored SciPy repository is not included in this GitHub-ready project copy.
