import argparse
import json
from datetime import datetime
from pathlib import Path

from extractor import extract_invoice
from qa_agent import calculate_overall_confidence, run_qa_agent
from validator import validate_invoice

from evals.metrics import compute_all
from evals.recording_client import RecordingClient
from evals.report import write_report

DATA_ROOT = Path(__file__).parent / "data"
RESULTS_ROOT = Path(__file__).parent / "results"
DATASETS = ("local", "public")


def load_dataset(name: str, data_root: Path | None = None) -> list[dict]:
    dataset_dir = Path(data_root or DATA_ROOT) / name
    items = []
    for label_path in sorted((dataset_dir / "labels").glob("*.json")):
        gold = json.loads(label_path.read_text())
        # The label's "image" path is relative to the dataset directory
        image = dataset_dir / gold.pop("image")
        items.append({"id": f"{name}/{label_path.stem}", "image": str(image.resolve()), "gold": gold})
    return items


def _parsed_or_raise(invoice):
    # responses.parse yields None when the model refuses or the output fails validation
    if invoice is None:
        raise RuntimeError("Model returned no parsed output")
    return invoice


def run_one(image_path: str, client: RecordingClient) -> dict:
    # Mirrors batch.process_batch, but keeps the initial extraction for QA-lift scoring
    first_call = len(client.calls)
    client.stage = "initial"
    initial = _parsed_or_raise(extract_invoice(image_path, client))
    validation = validate_invoice(initial)

    if validation.is_valid:
        final, attempts = initial, 1
        overall_confidence = calculate_overall_confidence(initial, validation)
    else:
        client.stage = "retry"
        result = run_qa_agent(image_path, initial, client)
        final = _parsed_or_raise(result.invoice)
        attempts, overall_confidence = result.attempts, result.overall_confidence

    return {
        "initial": initial.model_dump(),
        "final": final.model_dump(),
        "attempts": attempts,
        "overall_confidence": overall_confidence,
        "calls": client.calls[first_call:],
    }


def _load_predictions(run_dir: Path) -> dict[str, dict]:
    # Later lines win, so a retried invoice replaces its earlier error line
    path = run_dir / "predictions.jsonl"
    if not path.exists():
        return {}
    latest = {}
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            latest[record["id"]] = record
    return latest


def rescore(items: list[dict], run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    predictions = _load_predictions(run_dir)
    records = [{**predictions[item["id"]], "gold": item["gold"]} for item in items if item["id"] in predictions]
    metrics = compute_all(records)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
    write_report(run_dir, metrics, records)
    return metrics


def run(items: list[dict], client: RecordingClient, run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cached = _load_predictions(run_dir)

    with open(run_dir / "predictions.jsonl", "a") as f:
        for item in items:
            if item["id"] in cached and "error" not in cached[item["id"]]:
                continue
            print(f"Processing: {item['id']}...")
            try:
                record = {"id": item["id"], **run_one(item["image"], client)}
            except Exception as e:
                print(f"  Failed: {e}")
                record = {"id": item["id"], "error": f"{type(e).__name__}: {e}"}
            f.write(json.dumps(record) + "\n")
            f.flush()

    return rescore(items, run_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the invoice extraction eval suite")
    parser.add_argument("--dataset", choices=(*DATASETS, "all"),
                        help="Default: local for a new run; every dataset in the run for --rescore")
    parser.add_argument("--limit", type=int, help="Only evaluate the first N invoices")
    parser.add_argument("--run-dir", type=Path, help="Existing run directory to resume")
    parser.add_argument("--rescore", type=Path, metavar="RUN_DIR", help="Re-score cached predictions, no API calls")
    args = parser.parse_args(argv)

    # Rescoring only scores ids present in the run, so loading every dataset keeps the run's own invoices
    dataset = args.dataset or ("all" if args.rescore else "local")
    names = DATASETS if dataset == "all" else (dataset,)
    items = [item for name in names for item in load_dataset(name)][: args.limit]

    if args.rescore:
        metrics = rescore(items, args.rescore)
        run_dir = args.rescore
    else:
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        run_dir = args.run_dir or RESULTS_ROOT / f"{datetime.now():%Y%m%d-%H%M%S}_{dataset}"
        metrics = run(items, RecordingClient(OpenAI()), run_dir)

    print(f"\n{metrics['n_invoices']} invoices scored, {metrics['n_errors']} errors → {run_dir}")


if __name__ == "__main__":
    main()
