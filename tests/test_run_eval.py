import json
from types import SimpleNamespace

import pytest

from evals.recording_client import RecordingClient
from evals.run_eval import load_dataset, rescore, run, run_one
from schemas import InvoiceData, InvoiceLineItem

VALID = InvoiceData(
    vendor_name="Acme Corp", invoice_number="INV-001", invoice_date="2024-01-05",
    subtotal=150.0, tax_amount=15.0, total_amount=165.0,
    vendor_name_confidence=0.95, invoice_number_confidence=0.95, invoice_date_confidence=0.95,
    subtotal_confidence=0.95, tax_amount_confidence=0.95, total_amount_confidence=0.95,
    line_items=[InvoiceLineItem(description="Hosting", amount=120.0),
                InvoiceLineItem(description="Domain", amount=30.0)],
)
# Line items sum to 100, not the 150 subtotal, so the QA agent retries
INVALID = VALID.model_copy(update={"line_items": [InvoiceLineItem(description="Hosting", amount=100.0)]})


class FakeOpenAI:
    """Returns queued InvoiceData objects (or raises queued exceptions) from responses.parse."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.n_calls = 0
        self.responses = SimpleNamespace(parse=self._parse)

    def _parse(self, **kwargs):
        self.n_calls += 1
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(output_parsed=out, usage=SimpleNamespace(input_tokens=100, output_tokens=20))


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "data"
    labels = root / "toy" / "labels"
    labels.mkdir(parents=True)
    for name in ("a", "b"):
        (root / "toy" / f"{name}.png").write_bytes(b"not really a png")
        gold = {"image": f"{name}.png", "vendor_name": "Acme Corp", "total_amount": 165.0}
        (labels / f"{name}.json").write_text(json.dumps(gold))
    return root


def test_recording_client_records_usage_by_stage():
    client = RecordingClient(FakeOpenAI([VALID, VALID]))
    client.stage = "initial"
    client.responses.parse(model="x")
    client.stage = "retry"
    client.responses.parse(model="x")
    assert [c["stage"] for c in client.calls] == ["initial", "retry"]
    assert client.calls[0]["input_tokens"] == 100
    assert client.calls[0]["output_tokens"] == 20
    assert client.calls[0]["seconds"] >= 0


def test_run_one_valid_invoice_single_call(dataset):
    client = RecordingClient(FakeOpenAI([VALID]))
    out = run_one(str(dataset / "toy" / "a.png"), client)
    assert out["attempts"] == 1
    assert len(out["calls"]) == 1
    assert out["initial"] == out["final"] == VALID.model_dump()


def test_run_one_invalid_triggers_retry_stage(dataset):
    client = RecordingClient(FakeOpenAI([INVALID, VALID]))
    out = run_one(str(dataset / "toy" / "a.png"), client)
    assert [c["stage"] for c in out["calls"]] == ["initial", "retry"]
    assert out["initial"] == INVALID.model_dump()
    assert out["final"] == VALID.model_dump()


def test_api_failure_recorded_and_run_continues(dataset, tmp_path):
    items = load_dataset("toy", data_root=dataset)
    run_dir = tmp_path / "run"
    run(items, RecordingClient(FakeOpenAI([RuntimeError("boom"), VALID])), run_dir)
    lines = [json.loads(l) for l in (run_dir / "predictions.jsonl").read_text().splitlines()]
    assert "boom" in lines[0]["error"]
    assert "error" not in lines[1]
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["n_errors"] == 1 and metrics["n_invoices"] == 1


def test_parse_returning_none_is_an_error(dataset, tmp_path):
    items = load_dataset("toy", data_root=dataset)[:1]
    run(items, RecordingClient(FakeOpenAI([None])), tmp_path / "run")
    line = json.loads((tmp_path / "run" / "predictions.jsonl").read_text())
    assert "error" in line


def test_resume_skips_cached_successes(dataset, tmp_path):
    items = load_dataset("toy", data_root=dataset)
    run_dir = tmp_path / "run"
    run(items, RecordingClient(FakeOpenAI([RuntimeError("boom"), VALID])), run_dir)
    fake = FakeOpenAI([VALID])
    run(items, RecordingClient(fake), run_dir)
    assert fake.n_calls == 1  # only the previously failed invoice is retried
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["n_errors"] == 0 and metrics["n_invoices"] == 2


def test_rescore_makes_no_calls(dataset, tmp_path):
    items = load_dataset("toy", data_root=dataset)
    run_dir = tmp_path / "run"
    run(items, RecordingClient(FakeOpenAI([VALID, VALID])), run_dir)
    before = (run_dir / "metrics.json").read_text()
    (run_dir / "metrics.json").unlink()
    rescore(items, run_dir)
    assert (run_dir / "metrics.json").read_text() == before


def test_run_writes_report(dataset, tmp_path):
    items = load_dataset("toy", data_root=dataset)
    run(items, RecordingClient(FakeOpenAI([VALID, VALID])), tmp_path / "run")
    assert (tmp_path / "run" / "report.md").exists()


def test_recording_client_records_cached_tokens():
    fake = FakeOpenAI([VALID])
    response = SimpleNamespace(output_parsed=VALID, usage=SimpleNamespace(
        input_tokens=100, output_tokens=20, input_tokens_details=SimpleNamespace(cached_tokens=60)))
    fake.responses = SimpleNamespace(parse=lambda **kw: response)
    client = RecordingClient(fake)
    client.responses.parse(model="x")
    assert client.calls[0]["cached_tokens"] == 60


def test_rescore_cli_defaults_to_the_run_datasets(dataset, tmp_path, monkeypatch):
    import shutil
    from evals import run_eval
    shutil.copytree(dataset / "toy", dataset / "public")
    shutil.copytree(dataset / "toy", dataset / "local")
    monkeypatch.setattr(run_eval, "DATA_ROOT", dataset)
    run_dir = tmp_path / "run"
    run(load_dataset("public", data_root=dataset), RecordingClient(FakeOpenAI([VALID, VALID])), run_dir)
    run_eval.main(["--rescore", str(run_dir)])  # no --dataset: must not fall back to local
    assert json.loads((run_dir / "metrics.json").read_text())["n_invoices"] == 2
