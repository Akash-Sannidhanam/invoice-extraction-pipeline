# Eval suite for the invoice extraction pipeline

## Context
The project (GPT-4o-mini extraction → deterministic validator → self-correcting QA agent) has no measured accuracy. The user wants evals mainly for **portfolio credibility**: real, reproducible numbers in the README that a reviewer can trust. Field-level accuracy is the floor. The user also chose four more evals: QA-agent lift, confidence calibration, line-item matching, and cost/latency. Test data is the user's 6 sample invoices, hand-labeled, plus a public labeled invoice dataset for scale.

## Goals / non-goals
- **Goals:** one command reproduces every number; a results table goes in the README; per-field accuracy; an honest look at whether the QA agent and confidence scores earn their place.
- **Non-goals:** CI gating, an LLM-as-judge, changing extraction prompts (the suite should *enable* that later, not do it now).
- **Anti-goal:** numbers that look good because the matching is lenient or the labels were copied from model output. Labels for the 6 samples are drafted, then **corrected by the user against the image**.

## Layout (new `evals/` package, no changes to product behavior)
```
evals/
  data/
    local/labels/sample1.json ...        # hand-verified ground truth (InvoiceData shape, no confidences)
    public/                               # downloaded subset + converted labels (gitignored images if large)
  fetch_public.py      # download N invoices from the public dataset, map labels → InvoiceData shape
  matching.py          # field normalizers + comparators + line-item alignment (pure, unit-tested)
  metrics.py           # field accuracy, line-item P/R, calibration bins, QA lift, cost/latency aggregates
  run_eval.py          # CLI: run pipeline over a dataset, cache raw outputs, compute metrics, write report
  report.py            # markdown report + calibration chart PNG
  results/             # cached runs: <timestamp>_<dataset>/{predictions.jsonl, metrics.json, report.md}
tests/test_matching.py # deterministic tests for the scoring logic (no API calls)
```

## How each eval works
1. **Field-level accuracy:** for each scalar field in `schemas.InvoiceData` (vendor_name, vendor_address, invoice_number, invoice_date, due_date, customer_name, subtotal, tax_amount, total_amount, currency), report accuracy over the invoices where that field is labeled. Labeled-null vs predicted value counts as a **hallucination**, labeled value vs null as a **miss**; both are reported separately. Matching rules (my call):
   - money: abs diff ≤ 0.01
   - dates: parse both with `dateutil` and compare the calendar date (the prompt says not to normalize, so string equality would be unfair)
   - IDs (invoice_number): exact after stripping whitespace, `#`, and case
   - names/addresses: normalized (lowercase, punctuation/whitespace collapsed); exact match is the headline, with token-F1 ≥ 0.9 shown as a secondary "fuzzy" column
   - currency: map symbols to ISO codes ($→USD, etc.)
   Also report **document-level exact match**: the share of invoices with every labeled field correct.
2. **Line-item matching:** align predicted to gold items by Hungarian matching on description similarity (`difflib` ratio, threshold 0.6) plus amount. Report item precision/recall/F1 (catches missed, invented, and merged rows) and per-column accuracy (qty, unit_price, amount) on matched pairs.
3. **QA-agent lift:** score the **initial** extraction and the **final** (post-`run_qa_agent`) extraction for each invoice. Report the accuracy delta, the number of invoices that triggered correction, and "fixed / broke / unchanged" counts per field. Broken fields are the honest number.
4. **Confidence calibration:** for every field with a `*_confidence`, pair confidence with correctness. Output 5-bin reliability data + ECE and a reliability chart PNG. Also sweep the `overall_confidence` approval threshold (the app's slider): at each threshold, report the % of invoices auto-approved and the % of auto-approved invoices that contain a wrong field.
5. **Cost & latency:** wrap the OpenAI client in the eval with a thin proxy that records `response.usage` and wall time for each `responses.parse` call, so `extractor.py`/`qa_agent.py` don't need to change. Report tokens, $ (gpt-4o-mini price constant in one place), and seconds per invoice, split into first pass vs retries.

## Running
`python -m evals.run_eval --dataset local|public|all [--limit N] [--rescore RUN_DIR]`
- Raw predictions are cached as JSONL, so metric/matching changes can be re-scored without paying for API calls again.
- The pipeline is called exactly as `batch.py` calls it (`extract_invoice` → `validate_invoice` → `run_qa_agent` if invalid). Reuse that logic; don't reimplement it.

## Public dataset (builder's call, verify first)
First choice: a Hugging Face invoice set with JSON labels (e.g. `katanaml-org/invoices-donut-data-v1`). Fallback: SROIE (real scanned receipts, but only vendor/date/address/total). `fetch_public.py` takes a fixed seed and `--n` (default 50, for cost control). It maps only the fields the dataset actually labels; unlabeled fields are excluded from the denominator, not counted as null. The README states the dataset, N, and license.

## Labeling the 6 local samples
Claude drafts each `labels/sampleN.json` **by reading the image**, not from model output. The user then reviews all 6 side by side with the images before any numbers are published. This review is a blocking step.

## README
Add an "Evaluation" section covering datasets and N, the per-field accuracy table, line-item F1, QA lift (before → after, fixed/broke), a calibration chart, cost and latency per invoice, matching rules in one paragraph, and the reproduce command.

## Calls I made (flag any you disagree with)
- Put the eval code in a separate `evals/` dir and leave the product code untouched (usage is captured through a client proxy).
- Use the matching rules listed above, with date comparison done on parsed dates.
- Default public N=50 to keep a full run under ~$1.
- Use `pytest` for the scoring logic only. It's a dev dependency, not added to `requirements.txt` (Streamlit Cloud reads that file).
- Commit this design as `docs/superpowers/specs/2026-12-18-evals-design.md`, then write the implementation plan.

## Verification
- `pytest tests/test_matching.py`: hand-built cases for each comparator, line-item alignment (missing/extra/merged rows), and calibration/ECE on toy data.
- Sanity check: scoring the gold labels against themselves gives 100% everywhere; scoring an empty `InvoiceData` gives 0% with misses counted correctly.
- `python -m evals.run_eval --dataset local`, then open the `report.md` and spot-check 2 invoices by hand against the images.
- `--rescore` on the same run reproduces identical `metrics.json`.
- Public run with `--limit 5` first, then the full run.
