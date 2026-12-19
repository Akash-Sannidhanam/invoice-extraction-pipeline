
# 🧾 Invoice Extraction Pipeline

An AI-powered document extraction dashboard that pulls structured data from invoice images, validates the results with deterministic checks, and automatically corrects its own mistakes using a self-correcting QA agent.

Built with OpenAI GPT-4o-mini, Streamlit, and Pydantic.

![Demo](demo-invoice.gif)


🔗 **[Try the live demo →](https://invoice-extraction-pipeline.streamlit.app/)**


## ✨ Features

| Feature | Description |
|---------|-------------|
| **AI Extraction** | GPT-4o-mini extracts vendor, line items, totals from invoice images |
| **Deterministic Validation** | Math checks, missing field detection, line item verification |
| **Self-Correcting QA Agent** | Automatically re-prompts the model with specific error feedback |
| **Streamlit Dashboard** | Drag-and-drop UI with two tabs: Single Invoice + Batch Processor |
| **PDF Support** | Multi-page PDFs split into individual pages for extraction |
| **Confidence Indicators** | 🟢🟡🔴 per-field confidence badges and bar charts |
| **Adjustable Threshold** | Sidebar slider to tune approval strictness in real time |
| **Processing Timer** | Shows extraction time per invoice |
| **CSV Export** | Download extracted data as a spreadsheet-ready CSV |
| **Markdown Reports** | Downloadable batch reports with review queues |
| **Batch Processing** | Process entire folders of invoices with aggregate metrics |

## 📊 Evaluation

Measured on hand-labeled invoices with a reproducible eval suite in [`evals/`](evals/). Every number below comes from one command, and cached predictions can be re-scored without any API calls.

**Datasets**

| Set | Invoices | Source |
|-----|----------|--------|
| Public | 50 | Held-out test + validation splits of [katanaml-org/invoices-donut-data-v1](https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1) (MIT), seed 42 — see [SOURCE.md](evals/data/public/SOURCE.md) |
| Local | 5 | This repo's [`invoices/`](invoices/) samples, hand-labeled from the images ([labels](evals/data/local/labels/)) |

The public invoices are clean, computer-generated documents. The local set is small but messier: real-world templates, including one low-resolution scan.

### Field accuracy

| Field | Public (N) | Local (N) |
|-------|-----------|-----------|
| Invoice number | 98.0% (50) | 100% (2) |
| Invoice date | 100% (50) | 100% (3) |
| Subtotal | 100% (50) | 80.0% (5) |
| Tax amount | 100% (50) | 50.0% (4) |
| Total amount | 98.0% (50) | 80.0% (5) |
| Currency | 87.2% (47) | 100% (5) |
| Vendor name / address | — | 100% (3) / 100% (3) |
| Customer name | — | 100% (2) |
| Due date | — | 100% (4) |
| **All labeled scalar fields correct** | **86.0%** | **60.0%** |

"—" means the dataset doesn't label that field. Unlabeled fields are excluded from scoring rather than counted as wrong.

### Line items

| | Public | Local |
|--|--------|-------|
| Rows found (precision / recall) | 100% / 100% (228 rows) | 100% / 100% (9 rows) |
| Quantity accuracy | 100% | 100% |
| Unit price accuracy | 99.6% | 100% |
| Amount accuracy | 85.0% | 100% |

### Does the QA agent help?

| | Public | Local |
|--|--------|-------|
| Invoices sent for correction | 29 / 50 | 4 / 5 |
| Field accuracy, before → after | 96.3% → 97.3% | 83.3% → 88.9% |
| Line-item amount accuracy, before → after | 39.6% → 85.0% | 87.5% → 100% |
| Fields fixed / broken by a retry | 4 / 1 | 2 / 0 |

The QA agent earns its keep mostly on line items. On invoices with VAT, the first pass often reports the VAT-inclusive line amount, so the line items don't add up to the subtotal. That fails validation, and the retry usually corrects it. Retries aren't free of risk: on one public invoice, a correct invoice number came back with an extra digit.

### Are the confidence scores useful?

Not yet. On both datasets, every field-level confidence the model reported fell between 0.8 and 1.0, so the scores can't separate good extractions from bad ones:

| | Public | Local |
|--|--------|-------|
| Mean reported confidence vs. actual accuracy | 0.99 vs 99.2% | 0.95 vs 85.7% |
| Invoices auto-approved at the default 0.85 threshold | 100% | 60% |
| …of which contain a wrong field | 14.0% | 33.3% |

On the public set, raising the threshold makes this slightly worse rather than better (around 16% wrong at 0.90–0.95). Two misses that were approved anyway:
- A total of `1579929.37` read as `157929.37`, with confidence 1.0.
- A tax of `159.84` read as `153.84`, with confidence 0.9. Validation flagged the invoice and two QA retries didn't fix it, yet it was still approved at 0.855 overall.

### Cost & latency (GPT-4o-mini)

| Per invoice (mean) | Public | Local |
|--------------------|--------|-------|
| Cost | $0.0102 | $0.0121 |
| Latency | 10.4 s | 10.0 s |
| Share of cost spent on QA retries | 42% | 65% |

### How scoring works

- **Money:** correct within ±0.01.
- **Dates:** compared as calendar dates. Year-first dates are read one way. Ambiguous dates like `03/04/2024` count as correct under either the day-first or month-first reading. Partial dates never match.
- **Invoice numbers:** exact match, ignoring case, whitespace, and `#`.
- **Names and addresses:** exact match after lowercasing and stripping punctuation. A "fuzzy" score (token F1 ≥ 0.9) is also in the full report.
- **Currency:** symbols mapped to ISO codes (`$`→USD).
- **Line items:** paired to the correct rows by description similarity (≥ 0.6, greedy best-first), with a matching amount used only to break ties.
- **Misses and hallucinations:** a field that should be empty but was filled counts as a hallucination; a field that should be filled but was empty counts as a miss.

### Reproduce

```bash
pip install -r requirements-dev.txt
pytest                                                 # scoring logic tests, no API calls
python -m evals.fetch_public --n 50 --seed 42          # download the public sample
python -m evals.run_eval --dataset local               # or: public | all
python -m evals.run_eval --rescore evals/results/<run> # re-score cached predictions for free
```

Each run writes `predictions.jsonl`, `metrics.json`, and a full `report.md` with per-invoice errors to `evals/results/<run>/`.

## 🏗️ Architecture

```
Invoice Image → GPT-4o-mini Extraction → Deterministic Validation
                                              ↓
                                         Pass? → Done ✅
                                         Fail? → QA Agent corrects → Re-validate (max 2 retries)
```

**Key modules:**
- `schemas.py` — Pydantic models for structured extraction
- `extractor.py` — Vision-based invoice extraction with OpenAI
- `validator.py` — Deterministic validation checks (math, missing fields)
- `qa_agent.py` — Self-correcting QA agent with confidence scoring
- `batch.py` — Batch processing and markdown report generation
- `app.py` — Streamlit dashboard with all UI features

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- [Poppler](https://poppler.freedesktop.org/) (for PDF support)
- OpenAI API key

### Setup

```bash
# Clone the repo
git clone https://github.com/Akash-Sannidhanam/invoice-extraction-pipeline.git
cd invoice-extraction-pipeline

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install Poppler (macOS)
brew install poppler

# Add your API key
echo "OPENAI_API_KEY=sk-your-key-here" > .env
```

### Run the Dashboard

```bash
streamlit run app.py
```

### Run from CLI

```bash
# Single invoice
python main.py invoices/sample1.png

# Multiple invoices
python main.py invoices/sample1.png invoices/sample2.png
```

### Run Batch Processor

```bash
python batch.py invoices
```

## 📊 How It Works

1. **Extract** — GPT-4o-mini reads the invoice image and returns structured JSON via OpenAI Structured Outputs
2. **Validate** — Deterministic checks verify math (subtotal + tax = total), detect missing fields, and validate line items
3. **Correct** — If validation fails, the QA agent constructs a targeted correction prompt with specific error messages, re-sends the image, and re-validates (max 2 retries)
4. **Score** — Overall confidence combines model self-reported confidence (60%) with validation pass rate (40%)
5. **Approve** — Documents above the threshold are auto-approved; others go to a review queue

## 🛠️ Built With

- [OpenAI API](https://platform.openai.com/) — GPT-4o-mini for vision-based extraction
- [Streamlit](https://streamlit.io/) — Interactive dashboard UI
- [Pydantic](https://docs.pydantic.dev/) — Schema validation and structured outputs
- [pdf2image](https://github.com/Belval/pdf2image) — PDF to image conversion
- [Pandas](https://pandas.pydata.org/) — Data display and CSV export

## 📁 Project Structure

```
├── app.py                 # Streamlit dashboard
├── main.py                # CLI entry point
├── batch.py               # Batch processing + report generation
├── extractor.py           # Vision-based invoice extraction
├── validator.py           # Deterministic validation checks
├── qa_agent.py            # Self-correcting QA agent
├── schemas.py             # Pydantic data models
├── evals/                 # Eval suite: scoring, runner, reports, labeled data
├── tests/                 # Tests for the eval scoring logic
├── requirements.txt       # Python dependencies
├── requirements-dev.txt   # Eval + test dependencies
├── .env                   # API keys (git-ignored)
├── .gitignore             # Files excluded from Git
└── invoices/              # Sample invoice images
```

## 📄 License

This project was built as part of a [NextWork](https://learn.nextwork.org) hands-on project.
