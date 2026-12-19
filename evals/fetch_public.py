import argparse
import json
import random
import re
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

DATASET_ID = "katanaml-org/invoices-donut-data-v1"
REVISION = "d2cde298e79c94fb05bc320999deb4b7889b0464"
LICENSE = "MIT"
# Held-out splits only; train is skipped since it's the split models are most likely to have seen
SPLIT_FILES = (
    "data/test-00000-of-00001-56af6bd5ff7eb34d.parquet",
    "data/validation-00000-of-00001-b8a5c4a6237baf25.parquet",
)
OUT_DIR = Path(__file__).parent / "data" / "public"


def parse_amount(raw) -> float | None:
    # Dataset amounts look like "$ 889,20" or "$37 153,67": comma decimals, space or dot thousands
    if raw is None:
        return None
    s = re.sub(r"[^\d,.]", "", str(raw))
    if not s:
        return None
    if "," in s:
        s = s.replace(".", "").replace(",", ".")
    return float(s)


def is_well_formed(gt: dict) -> bool:
    parse = gt.get("gt_parse", {})
    return all(isinstance(parse.get(key), expected) for key, expected in
               (("header", dict), ("items", list), ("summary", dict)))


def map_record(gt: dict) -> dict:
    """Map a dataset ground-truth record to an eval gold label.

    Only fields the dataset labels are included. "seller" and "client" merge the company
    name with its address and can't be split reliably, so vendor/customer fields stay unlabeled.
    """
    parse = gt["gt_parse"]
    header, summary = parse["header"], parse["summary"]
    gold = {}

    if header.get("invoice_no"):
        gold["invoice_number"] = header["invoice_no"]
    try:
        gold["invoice_date"] = datetime.strptime(header.get("invoice_date") or "", "%m/%d/%Y").date().isoformat()
    except ValueError:
        pass  # unparseable dates stay unlabeled rather than guessed

    for field, key in (("subtotal", "total_net_worth"), ("tax_amount", "total_vat"), ("total_amount", "total_gross_worth")):
        if summary.get(key):
            gold[field] = parse_amount(summary[key])
    if "$" in (summary.get("total_gross_worth") or ""):
        gold["currency"] = "USD"

    # amount is the net worth, matching how the validator sums line items against the subtotal
    gold["line_items"] = [_map_item(item) for item in parse["items"]]
    return gold


def _map_item(item: dict) -> dict:
    # Values the dataset doesn't give are left out (unlabeled), not set to null.
    # A few items carry their net worth under "total_net_worth" instead of "item_net_worth".
    raw = {
        "quantity": item.get("item_qty"),
        "unit_price": item.get("item_net_price"),
        "amount": item.get("item_net_worth") or item.get("total_net_worth"),
    }
    mapped = {"description": item.get("item_desc") or ""}
    mapped.update({key: parse_amount(value) for key, value in raw.items() if parse_amount(value) is not None})
    return mapped


def write_sample(sample: list[tuple[str, bytes, dict]], out_dir: Path):
    images_dir, labels_dir = out_dir / "images", out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    # Remove files from an earlier sample so the dataset matches this one exactly
    for stale in [*labels_dir.glob("*.json"), *images_dir.glob("*.jpg")]:
        stale.unlink()
    for name, image_bytes, gt in sorted(sample):
        (images_dir / f"{name}.jpg").write_bytes(image_bytes)
        label = {"image": f"images/{name}.jpg", **map_record(gt)}
        (labels_dir / f"{name}.json").write_text(json.dumps(label, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=f"Download a labeled sample of {DATASET_ID}")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = []
    for split_file in SPLIT_FILES:
        path = hf_hub_download(DATASET_ID, split_file, repo_type="dataset", revision=REVISION)
        split = split_file.split("/")[1].split("-")[0]
        for idx, row in enumerate(pq.read_table(path).to_pylist()):
            gt = json.loads(row["ground_truth"])
            if is_well_formed(gt):
                rows.append((f"{split}_{idx:03d}", row["image"]["bytes"], gt))

    sample = random.Random(args.seed).sample(rows, min(args.n, len(rows)))

    write_sample(sample, OUT_DIR)

    (OUT_DIR / "SOURCE.md").write_text(
        f"# Public eval set\n\n"
        f"- Dataset: [{DATASET_ID}](https://huggingface.co/datasets/{DATASET_ID}) @ `{REVISION[:12]}`\n"
        f"- License: {LICENSE}\n"
        f"- Sample: {len(sample)} invoices from the test + validation splits "
        f"({len(rows)} well-formed records; malformed records skipped), seed {args.seed}\n"
        f"- Labeled fields: invoice_number, invoice_date, subtotal, tax_amount, total_amount, "
        f"currency (when a $ is present), line items\n"
        f"- Not labeled: vendor/customer name and address (the dataset merges name and address into one "
        f"string), due_date, so they are excluded from scoring\n"
        f"- Images are not committed; recreate them with `python -m evals.fetch_public --n {args.n} --seed {args.seed}`\n"
    )
    print(f"Wrote {len(sample)} invoices to {OUT_DIR}")


if __name__ == "__main__":
    main()
