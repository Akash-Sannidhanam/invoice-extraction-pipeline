from evals.metrics import compute_all
from evals.report import render_markdown, write_report

GOLD = {"vendor_name": "Acme Corp", "total_amount": 165.0, "due_date": None,
        "line_items": [{"description": "Hosting", "amount": 165.0}]}
FINAL = {"vendor_name": "Acme Corp", "vendor_name_confidence": 0.9,
         "total_amount": 156.0, "total_amount_confidence": 0.8,
         "due_date": None, "line_items": [{"description": "Hosting", "amount": 165.0}]}
RECORDS = [{"id": "local/sample1", "gold": GOLD, "initial": FINAL, "final": FINAL, "attempts": 1,
            "overall_confidence": 0.9,
            "calls": [{"stage": "initial", "input_tokens": 1000, "output_tokens": 200, "seconds": 1.5}]}]


def test_report_sections():
    md = render_markdown(compute_all(RECORDS), RECORDS)
    for heading in ("## Field accuracy", "## Line items", "## QA agent lift", "## Confidence calibration",
                    "## Approval threshold sweep", "## Cost & latency"):
        assert heading in md
    assert "n/a" in md  # e.g. fields with no labels have no accuracy


def test_report_lists_wrong_fields_per_invoice():
    md = render_markdown(compute_all(RECORDS), RECORDS)
    assert "local/sample1" in md
    assert "total_amount" in md and "156.0" in md and "165.0" in md


def test_write_report_creates_files(tmp_path):
    path = write_report(tmp_path, compute_all(RECORDS), RECORDS)
    assert path == tmp_path / "report.md"
    assert path.exists()
    assert (tmp_path / "calibration.png").stat().st_size > 0


def test_report_shows_line_item_lift():
    initial = {**FINAL, "line_items": [{"description": "Hosting", "amount": 181.5}]}
    records = [{**RECORDS[0], "initial": initial, "attempts": 2}]
    md = render_markdown(compute_all(records), records)
    assert "Line-item amount accuracy before correction: 0.0% → after: 100.0%" in md
