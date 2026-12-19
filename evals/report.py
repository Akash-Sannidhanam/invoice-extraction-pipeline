from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from evals.matching import SCALAR_FIELDS, match_field  # noqa: E402


def _pct(value) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _num(value, fmt="{:,.0f}") -> str:
    return "n/a" if value is None else fmt.format(value)


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _wrong_fields(record) -> list[str]:
    return [
        f"`{f}`: predicted `{record['final'].get(f)}`, expected `{record['gold'][f]}`"
        for f in SCALAR_FIELDS
        if f in record["gold"] and not match_field(f, record["final"].get(f), record["gold"][f])
    ]


def render_markdown(metrics: dict, records: list[dict] | None = None) -> str:
    lines = [
        "# Evaluation Report\n",
        f"**Invoices scored:** {metrics['n_invoices']}  ",
        f"**Errors (excluded):** {metrics['n_errors']}  ",
        f"**All labeled scalar fields correct:** {_pct(metrics['document_exact_match'])}\n",
    ]

    lines.append("## Field accuracy\n")
    rows = [
        [f"`{field}`", str(s["n"]), _pct(s["accuracy"]), _pct(s["fuzzy_accuracy"]), str(s["misses"]), str(s["hallucinations"])]
        for field, s in metrics["field_accuracy"].items()
    ]
    lines += _table(["Field", "N", "Accuracy", "Fuzzy", "Misses", "Hallucinations"], rows) + [""]

    li = metrics["line_items"]
    lines.append("## Line items\n")
    lines.append(f"Precision {_pct(li['precision'])} · Recall {_pct(li['recall'])} · F1 {_pct(li['f1'])} "
                 f"(matched {li['tp']}, extra {li['fp']}, missed {li['fn']})\n")
    rows = [[col, str(s["n"]), _pct(s["accuracy"])] for col, s in li["columns"].items()]
    lines += _table(["Column (matched rows)", "N", "Accuracy"], rows) + [""]

    lift = metrics["qa_lift"]
    lines.append("## QA agent lift\n")
    lines.append(f"Invoices sent to the QA agent: {lift['n_corrected']}  ")
    lines.append(f"Field accuracy before correction: {_pct(lift['initial_accuracy'])} → "
                 f"after: {_pct(lift['final_accuracy'])}  ")
    before_amount = metrics["line_items_initial"]["columns"]["amount"]["accuracy"]
    after_amount = metrics["line_items"]["columns"]["amount"]["accuracy"]
    lines.append(f"Line-item amount accuracy before correction: {_pct(before_amount)} → after: {_pct(after_amount)}\n")
    rows = [[f"`{f}`", str(s["fixed"]), str(s["broke"])]
            for f, s in lift["per_field"].items() if s["fixed"] or s["broke"]]
    if rows:
        lines += _table(["Field", "Fixed", "Broke"], rows) + [""]

    cal = metrics["calibration"]
    lines.append("## Confidence calibration\n")
    lines.append(f"Expected calibration error (ECE): {_num(cal['ece'], '{:.3f}')}\n")
    rows = [[f"{b['lo']:.1f}–{b['hi']:.1f}", str(b["count"]), _num(b["mean_conf"], "{:.2f}"), _pct(b["accuracy"])]
            for b in cal["bins"]]
    lines += _table(["Confidence", "Fields", "Mean confidence", "Accuracy"], rows)
    lines.append("\n![Calibration](calibration.png)\n")

    lines.append("## Approval threshold sweep\n")
    rows = [[f"{r['threshold']:.2f}", _pct(r["auto_approved_pct"]), _pct(r["error_rate_in_approved"])]
            for r in metrics["threshold_sweep"]]
    lines += _table(["Threshold", "Auto-approved", "Approved with a wrong field"], rows) + [""]

    lines.append("## Cost & latency\n")
    rows = [
        [label, _num(s["input_tokens"]), _num(s["output_tokens"]), _num(s["usd"], "${:.5f}"), _num(s["seconds"], "{:.2f}s")]
        for label, s in (("Total", metrics["cost_latency"]["per_invoice"]),
                         ("First pass", metrics["cost_latency"]["initial"]),
                         ("QA retries", metrics["cost_latency"]["retry"]))
    ]
    lines += _table(["Per invoice (mean)", "Input tokens", "Output tokens", "Cost", "Latency"], rows) + [""]

    if records:
        failures = [(r["id"], _wrong_fields(r)) for r in records if "error" not in r]
        failures = [(rid, wrong) for rid, wrong in failures if wrong]
        lines.append("## Per-invoice errors\n")
        if not failures:
            lines.append("No field errors.\n")
        for rid, wrong in failures:
            lines.append(f"**{rid}**")
            lines += [f"- {w}" for w in wrong] + [""]
        errored = [r["id"] for r in records if "error" in r]
        if errored:
            lines.append("Failed to process: " + ", ".join(errored) + "\n")

    return "\n".join(lines)


def _plot_calibration(calibration: dict, path: Path):
    bins = [b for b in calibration["bins"] if b["count"]]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1, label="Perfect calibration")
    ax.plot([b["mean_conf"] for b in bins], [b["accuracy"] for b in bins], marker="o", color="#2563eb", label="Model")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Reported confidence")
    ax.set_ylabel("Actual accuracy")
    ax.set_title("Field confidence calibration")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(run_dir: Path, metrics: dict, records: list[dict]) -> Path:
    run_dir = Path(run_dir)
    _plot_calibration(metrics["calibration"], run_dir / "calibration.png")
    report_path = run_dir / "report.md"
    report_path.write_text(render_markdown(metrics, records))
    return report_path
