# Public eval set

- Dataset: [katanaml-org/invoices-donut-data-v1](https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1) @ `d2cde298e79c`
- License: MIT
- Sample: 50 invoices from the test + validation splits (74 well-formed records; malformed records skipped), seed 42
- Labeled fields: invoice_number, invoice_date, subtotal, tax_amount, total_amount, currency (when a $ is present), line items
- Not labeled: vendor/customer name and address (the dataset merges name and address into one string), due_date, so they are excluded from scoring
- Images are not committed; recreate them with `python -m evals.fetch_public --n 50 --seed 42`
