from evals.matching import (
    LINE_ITEM_COLUMNS,
    SCALAR_FIELDS,
    align_line_items,
    fuzzy_match_field,
    match_field,
)

# gpt-4o-mini pricing, USD per 1M tokens
PRICE_PER_M = {"input": 0.15, "cached_input": 0.075, "output": 0.60}

DEFAULT_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _labeled_fields(record) -> list[str]:
    # A key absent from gold means "unlabeled"; a key present with None means "not on the document"
    return [f for f in SCALAR_FIELDS if f in record["gold"]]


def _field_correct(record, field, stage) -> bool:
    return match_field(field, record[stage].get(field), record["gold"][field])


def _is_wrong(record, stage="final") -> bool:
    return any(not _field_correct(record, f, stage) for f in _labeled_fields(record))


def field_accuracy(records, stage="final") -> dict:
    result = {}
    for field in SCALAR_FIELDS:
        n = correct = fuzzy_correct = misses = hallucinations = 0
        for r in records:
            if field not in r["gold"]:
                continue
            gold = r["gold"][field]
            pred = r[stage].get(field)
            n += 1
            correct += match_field(field, pred, gold)
            fuzzy_correct += fuzzy_match_field(field, pred, gold)
            misses += gold is not None and pred is None
            hallucinations += gold is None and pred is not None
        result[field] = {
            "n": n,
            "correct": correct,
            "fuzzy_correct": fuzzy_correct,
            "misses": misses,
            "hallucinations": hallucinations,
            "accuracy": _ratio(correct, n),
            "fuzzy_accuracy": _ratio(fuzzy_correct, n),
        }
    return result


def document_exact_match(records, stage="final") -> float | None:
    scored = [r for r in records if _labeled_fields(r)]
    return _ratio(sum(not _is_wrong(r, stage) for r in scored), len(scored))


def line_item_scores(records, stage="final") -> dict:
    tp = fp = fn = 0
    columns = {col: {"n": 0, "correct": 0} for col in LINE_ITEM_COLUMNS}
    for r in records:
        if "line_items" not in r["gold"]:
            continue
        gold_items = r["gold"]["line_items"]
        pred_items = r[stage].get("line_items") or []
        pairs = align_line_items(pred_items, gold_items)
        tp += len(pairs)
        fp += len(pred_items) - len(pairs)
        fn += len(gold_items) - len(pairs)
        for p_idx, g_idx in pairs:
            for col in LINE_ITEM_COLUMNS:
                if col not in gold_items[g_idx]:
                    continue
                columns[col]["n"] += 1
                # Quantities and prices compare with the same 0.01 tolerance as money
                columns[col]["correct"] += match_field(
                    "total_amount", pred_items[p_idx].get(col), gold_items[g_idx][col]
                )

    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    if tp == 0 and (fp or fn):
        f1 = 0.0  # a total miss is 0, even when precision is undefined because nothing was predicted
    elif precision is None or recall is None:
        f1 = None
    else:
        f1 = _ratio(2 * precision * recall, precision + recall) or 0.0
    for stats in columns.values():
        stats["accuracy"] = _ratio(stats["correct"], stats["n"])
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "columns": columns}


def qa_lift(records) -> dict:
    per_field = {f: {"fixed": 0, "broke": 0, "unchanged": 0} for f in SCALAR_FIELDS}
    initial_correct = final_correct = total = 0
    for r in records:
        for field in _labeled_fields(r):
            before = _field_correct(r, field, "initial")
            after = _field_correct(r, field, "final")
            total += 1
            initial_correct += before
            final_correct += after
            if after and not before:
                per_field[field]["fixed"] += 1
            elif before and not after:
                per_field[field]["broke"] += 1
            else:
                per_field[field]["unchanged"] += 1
    return {
        "n_corrected": sum(r["attempts"] > 1 for r in records),
        "initial_accuracy": _ratio(initial_correct, total),
        "final_accuracy": _ratio(final_correct, total),
        "per_field": per_field,
    }


def calibration(records, n_bins=5) -> dict:
    bins = [{"lo": i / n_bins, "hi": (i + 1) / n_bins, "confs": [], "hits": []} for i in range(n_bins)]
    for r in records:
        for field in _labeled_fields(r):
            conf = r["final"].get(f"{field}_confidence")
            if conf is None:
                continue
            conf = min(max(float(conf), 0.0), 1.0)
            b = bins[min(int(conf * n_bins), n_bins - 1)]
            b["confs"].append(conf)
            b["hits"].append(_field_correct(r, field, "final"))

    total = sum(len(b["confs"]) for b in bins)
    ece = 0.0 if total else None
    out = []
    for b in bins:
        count = len(b["confs"])
        mean_conf = _ratio(sum(b["confs"]), count)
        accuracy = _ratio(sum(b["hits"]), count)
        if count:
            ece += count / total * abs(accuracy - mean_conf)
        out.append({"lo": b["lo"], "hi": b["hi"], "count": count, "mean_conf": mean_conf, "accuracy": accuracy})
    return {"bins": out, "ece": ece}


def threshold_sweep(records, thresholds=DEFAULT_THRESHOLDS) -> list[dict]:
    rows = []
    for t in thresholds:
        approved = [r for r in records if r["overall_confidence"] >= t]
        rows.append({
            "threshold": t,
            "auto_approved_pct": _ratio(len(approved), len(records)),
            "error_rate_in_approved": _ratio(sum(_is_wrong(r) for r in approved), len(approved)),
        })
    return rows


def _usage_summary(records, stages) -> dict:
    n = len(records)
    totals = {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "seconds": 0.0}
    for r in records:
        for call in r["calls"]:
            if call["stage"] in stages:
                for key in totals:
                    # Runs recorded before cached tokens were tracked have no cached_tokens key
                    totals[key] += call.get(key, 0)
    summary = {key: _ratio(value, n) for key, value in totals.items()}
    if n:
        uncached = summary["input_tokens"] - summary["cached_tokens"]
        summary["usd"] = (
            uncached * PRICE_PER_M["input"]
            + summary["cached_tokens"] * PRICE_PER_M["cached_input"]
            + summary["output_tokens"] * PRICE_PER_M["output"]
        ) / 1_000_000
    else:
        summary["usd"] = None
    return summary


def cost_latency(records) -> dict:
    # Means per invoice; an invoice with no retries contributes zero to the retry mean
    return {
        "per_invoice": _usage_summary(records, {"initial", "retry"}),
        "initial": _usage_summary(records, {"initial"}),
        "retry": _usage_summary(records, {"retry"}),
    }


def compute_all(records) -> dict:
    ok = [r for r in records if "error" not in r]
    return {
        "n_invoices": len(ok),
        "n_errors": len(records) - len(ok),
        "field_accuracy": field_accuracy(ok),
        "document_exact_match": document_exact_match(ok),
        "line_items": line_item_scores(ok),
        "line_items_initial": line_item_scores(ok, stage="initial"),
        "qa_lift": qa_lift(ok),
        "calibration": calibration(ok),
        "threshold_sweep": threshold_sweep(ok),
        "cost_latency": cost_latency(ok),
    }
