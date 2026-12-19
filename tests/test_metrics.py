import copy

import pytest

from evals.metrics import (
    calibration,
    compute_all,
    cost_latency,
    document_exact_match,
    field_accuracy,
    line_item_scores,
    qa_lift,
    threshold_sweep,
)
from schemas import InvoiceData

GOLD = {
    "vendor_name": "Acme Corp",
    "vendor_address": "12 Main St, Springfield",
    "invoice_number": "INV-001",
    "invoice_date": "2024-01-05",
    "due_date": "2024-02-05",
    "customer_name": "Globex",
    "subtotal": 150.0,
    "tax_amount": 15.0,
    "total_amount": 165.0,
    "currency": "USD",
    "line_items": [
        {"description": "Web hosting", "quantity": 1, "unit_price": 120.0, "amount": 120.0},
        {"description": "Domain renewal", "quantity": 2, "unit_price": 15.0, "amount": 30.0},
    ],
}


def record(gold=GOLD, initial=None, final=None, **extra):
    initial = copy.deepcopy(gold) if initial is None else initial
    final = copy.deepcopy(gold) if final is None else final
    return {"id": "r", "gold": gold, "initial": initial, "final": final,
            "attempts": 1, "overall_confidence": 0.9, "calls": [], **extra}


def test_gold_vs_itself_is_perfect():
    recs = [record()]
    acc = field_accuracy(recs)
    assert all(v["accuracy"] == 1.0 for v in acc.values())
    assert document_exact_match(recs) == 1.0
    assert line_item_scores(recs)["f1"] == 1.0
    lift = qa_lift(recs)
    assert sum(f["fixed"] for f in lift["per_field"].values()) == 0
    assert sum(f["broke"] for f in lift["per_field"].values()) == 0


def test_empty_prediction():
    recs = [record(final=InvoiceData().model_dump())]
    acc = field_accuracy(recs)
    for v in acc.values():
        assert v["accuracy"] == 0.0
        assert v["misses"] == v["n"]
    li = line_item_scores(recs)
    assert li["recall"] == 0.0
    assert li["precision"] is None


def test_unlabeled_field_excluded():
    gold = {k: v for k, v in GOLD.items() if k != "due_date"}
    acc = field_accuracy([record(gold=gold)])
    assert acc["due_date"]["n"] == 0
    assert acc["due_date"]["accuracy"] is None


def test_hallucination_counted():
    gold = {**GOLD, "due_date": None}
    final = {**GOLD, "due_date": "2024-03-01"}
    acc = field_accuracy([record(gold=gold, final=final)])
    assert acc["due_date"]["hallucinations"] == 1
    assert acc["due_date"]["misses"] == 0


def test_qa_lift_fixed_and_broke():
    initial = {**GOLD, "total_amount": 999.0}
    final = {**GOLD, "subtotal": 1.0}
    lift = qa_lift([record(initial=initial, final=final, attempts=2)])
    assert lift["per_field"]["total_amount"]["fixed"] == 1
    assert lift["per_field"]["subtotal"]["broke"] == 1
    assert lift["n_corrected"] == 1


def test_calibration_toy():
    gold = {"vendor_name": "A", "invoice_number": "1", "subtotal": 10.0, "total_amount": 11.0}
    final = {"vendor_name": "A", "vendor_name_confidence": 0.9,
             "invoice_number": "1", "invoice_number_confidence": 0.9,
             "subtotal": 99.0, "subtotal_confidence": 0.1,
             "total_amount": 99.0, "total_amount_confidence": 0.1}
    assert calibration([record(gold=gold, final=final)])["ece"] == pytest.approx(0.1)


def test_calibration_none_excluded_and_clipped():
    gold = {"vendor_name": "A", "invoice_number": "1"}
    final = {"vendor_name": "A", "vendor_name_confidence": 1.2,
             "invoice_number": "1", "invoice_number_confidence": None}
    result = calibration([record(gold=gold, final=final)])
    assert sum(b["count"] for b in result["bins"]) == 1
    assert result["bins"][-1]["count"] == 1
    assert result["ece"] == pytest.approx(0.0)


def test_threshold_sweep():
    wrong = {**GOLD, "total_amount": 1.0}
    recs = [record(overall_confidence=0.95), record(final=wrong, overall_confidence=0.7)]
    sweep = {row["threshold"]: row for row in threshold_sweep(recs)}
    assert sweep[0.5]["auto_approved_pct"] == 1.0
    assert sweep[0.5]["error_rate_in_approved"] == 0.5
    assert sweep[0.9]["auto_approved_pct"] == 0.5
    assert sweep[0.9]["error_rate_in_approved"] == 0.0


def test_cost_latency():
    calls = [{"stage": "initial", "input_tokens": 1_000_000, "output_tokens": 0, "seconds": 2.0},
             {"stage": "retry", "input_tokens": 0, "output_tokens": 1_000_000, "seconds": 3.0}]
    cl = cost_latency([record(calls=calls)])
    assert cl["per_invoice"]["usd"] == pytest.approx(0.75)
    assert cl["per_invoice"]["seconds"] == pytest.approx(5.0)
    assert cl["initial"]["usd"] == pytest.approx(0.15)
    assert cl["retry"]["usd"] == pytest.approx(0.60)


def test_errors_skipped():
    result = compute_all([record(), {"id": "x", "error": "boom"}])
    assert result["n_errors"] == 1
    assert result["n_invoices"] == 1


def test_no_line_items_either_side():
    gold = {**GOLD, "line_items": []}
    li = line_item_scores([record(gold=gold)])
    assert li["precision"] is None and li["recall"] is None and li["f1"] is None


def test_compute_all_includes_line_items_before_correction():
    initial = {**GOLD, "line_items": [{**GOLD["line_items"][0], "amount": 132.0}, GOLD["line_items"][1]]}
    result = compute_all([record(initial=initial, attempts=2)])
    assert result["line_items_initial"]["columns"]["amount"]["accuracy"] == 0.5
    assert result["line_items"]["columns"]["amount"]["accuracy"] == 1.0


def test_f1_zero_when_model_outputs_no_line_items():
    final = {**GOLD, "line_items": []}
    assert line_item_scores([record(final=final)])["f1"] == 0.0


def test_cost_charges_cached_input_at_cached_rate():
    calls = [{"stage": "initial", "input_tokens": 1_000_000, "cached_tokens": 1_000_000,
              "output_tokens": 0, "seconds": 1.0}]
    assert cost_latency([record(calls=calls)])["per_invoice"]["usd"] == pytest.approx(0.075)
