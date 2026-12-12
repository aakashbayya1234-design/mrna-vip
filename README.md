# mRNA-VIP — Clinical Safety & Dosage Intelligence Platform

An end-to-end educational AI engineering case study implementing the five modules in the supplied PRD: tabular ML, NumPy self-attention, local RAG, schema-validated report generation, and a three-panel dashboard.

> **Important safety boundary:** This is a student engineering demonstration, not a clinical product. The supplied Moderna-labelled reference guide explicitly says not to present it as real clinical or regulatory guidance. The dataset is synthetic and lacks essential clinical information. Nothing in this application determines real vaccine eligibility, prescribes a dose, or replaces a qualified clinician or current official product information. The report deliberately sets `Eligible_For_Vaccine=false` and `Recommended_Dose_mg=0.0` (meaning no dose recommendation).

## What's included

- `data/patient_records.csv` — your uploaded 500-row, seven-column dataset.
- `data/mrna_safety_guidelines.txt` — text extracted from your uploaded guideline DOCX for RAG ingestion.
- `src/risk_model.py` — required-column validation, imputation inside a leakage-safe sklearn pipeline, scaling, one-hot encoding, stratified 80/20 split, Logistic Regression vs Random Forest, F1 selection, metrics and saved model.
- `src/attention.py` — validated A/C/G/U sequence encoding and scaled dot-product attention implemented with NumPy.
- `src/rag_index.py` — overlapping overlapping chunks, Sentence-Transformers embeddings (MPNet, 512-token capacity) and persistent ChromaDB retrieval with latency logging. The whitespace chunker uses 330-word windows with 50-word overlap as a practical approximation; validate tokenization against your chosen model if strict tokenizer-level chunk limits are required.
- `src/report_generator.py` and `src/schemas.py` — Pydantic report, optional OpenAI generation, one schema-validation retry, conservative post-generation guardrails, JSON/Markdown persistence.
- `src/dashboard.py` — exactly three panels: ROC curve, attention heatmap and retrieval-vs-LLM latency.
- `app.py` — Streamlit interface for the modules.
- `tests/` — core unit tests.

## Dataset inspection note

The PRD describes approximately 3.5% missing values in `Prior_Reaction_History`. The actual uploaded CSV contains **308 missing values out of 500 (61.6%)** in that column, plus 20 missing `Biomarker_Level` values (4%). This implementation uses the required most-frequent categorical imputation and median numeric imputation, but fits imputers within the training pipeline to avoid test-data leakage. `patient_records_clean.csv` is exported for inspection. The discrepancy is retained as a data-quality finding rather than hidden.

## Setup (Windows PowerShell)

Python 3.10+ is recommended.

```powershell
cd mrna-vip
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For optional OpenAI report generation, copy `.env.example` to `.env` and add your own key:

```text
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
```

Never commit `.env`. If no key is configured, the app generates a deterministic source-grounded template report instead of pretending an LLM was used.

## Run the project in order

From the repository root:

```powershell
python -m src.risk_model
python -m src.attention
python -m src.rag_index --build
python -m src.rag_index --query "What happens if a cold-chain deviation lasts longer than one hour?"
python -m src.report_generator
```

The report module can also be run through the Streamlit UI. To run the full pipeline in one command after dependencies are installed:

```powershell
python -m src.run_pipeline
```

Launch the interactive interface:

```powershell
streamlit run app.py
```

Run tests:

```powershell
pytest -q
```

## Outputs

- `outputs/risk_model.joblib`, `outputs/risk_metrics.json`, `outputs/roc_data.npz`
- `data/patient_records_clean.csv`
- `outputs/figures/` — EDA charts, confusion matrices, attention heatmap and `dashboard.png` (180 DPI)
- `outputs/chroma_store/` — persistent local ChromaDB index
- `outputs/retrieval_log.jsonl` — per-query retrieval latency
- `outputs/reports/` — validated JSON and Markdown report pairs

## Architecture

```text
patient_records.csv
       |
       v
[1. Cleaning + ML classifier] ----> risk label + probability + ROC metrics
       |
       v
[2. NumPy self-attention] --------> attention weights + heatmap
       |
       v
[3. ChromaDB RAG] ----------------> relevant guideline excerpts + latency
       |
       v
[4. Pydantic report generator] ---> validated JSON + Markdown
       |
       v
[5. Dashboard] -------------------> ROC | Attention | Latency
```

## Design decisions and limitations

1. **Risk score is not eligibility.** `Reaction_Score` is the only supervised target. It cannot establish allergy history, current illness, product suitability or clinical eligibility.
2. **Dose units:** the source guideline discusses micrograms, while the PRD schema names its field `Recommended_Dose_mg`. To avoid unsafe unit ambiguity, the platform does not recommend a dose and stores `0.0` as an explicit no-recommendation sentinel.
3. **Reference status:** the uploaded guide is a project teaching document and not an official label or regulator publication. Retrieval citations are source excerpts, not authoritative clinical instructions.
4. **Small synthetic dataset:** 500 rows are insufficient to establish clinical validity or generalization.
5. **RAG quality:** the source is short; chunk boundaries and embedding-model behavior can affect retrieval. Manually review retrieved passages.
6. **LLM variability:** optional LLM output is schema-checked and guarded, but an LLM must never be treated as a clinical authority.
7. **No production controls:** authentication, audit logging, access control, validated data governance, regulatory review and clinical validation are out of scope.

## PRD acceptance mapping

| PRD module | Implementation evidence |
|---|---|
| Module 1 | `risk_model.py`, clean CSV, two model reports, F1 model selection, serialized model |
| Module 2 | `attention.py`, strict sequence validation, Q/K/V, row-normalized weights, heatmap |
| Module 3 | `rag_index.py`, sentence embeddings, persistent ChromaDB, top-k search, latency log |
| Module 4 | `schemas.py`, `report_generator.py`, one retry for invalid LLM JSON, guardrails, JSON/MD pairs |
| Module 5 | `dashboard.py`, three data-derived panels, 180 DPI output |

## License and attribution

Created as a learning project from the user-provided mRNA-VIP PRD, patient-record CSV and safety reference DOCX. The Moderna name is used only to identify the supplied case-study context; this is not an official Moderna product or endorsement.
