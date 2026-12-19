import pytest

from evals.fetch_public import is_well_formed, map_record, parse_amount

# Verbatim ground truth from katanaml-org/invoices-donut-data-v1, test split, row 0
GT = {"gt_parse": {
    "header": {"invoice_no": "97159829", "invoice_date": "09/18/2015",
               "seller": "Bradley-Andrade 9879 Elizabeth Common Lake Jonathan, RI 12335",
               "client": "Castro PLC Unit 9678 Box 9664 DPO AP 69387",
               "seller_tax_id": "985-73-8194", "client_tax_id": "994-72-1270", "iban": "GB81LZWO32519172531418"},
    "items": [{"item_desc": "12\" Marble Lapis Inlay Chess Table Top With 2\" Pieces & 15\" Wooden Stand W537",
               "item_qty": "2,00", "item_net_price": "444,60", "item_net_worth": "889,20",
               "item_vat": "10%", "item_gross_worth": "978,12"}],
    "summary": {"total_net_worth": "$ 889,20", "total_vat": "$ 88,92", "total_gross_worth": "$ 978,12"},
}}


@pytest.mark.parametrize("raw, expected", [
    ("$ 889,20", 889.20),
    ("2,00", 2.0),
    ("$37 153,67", 37153.67),
    ("48 801,10", 48801.10),
    ("1.234,56", 1234.56),
    ("", None),
    (None, None),
])
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == (pytest.approx(expected) if expected is not None else None)


def test_map_record():
    gold = map_record(GT)
    assert gold["invoice_number"] == "97159829"
    assert gold["invoice_date"] == "2015-09-18"
    assert gold["subtotal"] == pytest.approx(889.20)
    assert gold["tax_amount"] == pytest.approx(88.92)
    assert gold["total_amount"] == pytest.approx(978.12)
    assert gold["currency"] == "USD"
    assert gold["line_items"] == [{
        "description": GT["gt_parse"]["items"][0]["item_desc"],
        "quantity": pytest.approx(2.0), "unit_price": pytest.approx(444.60), "amount": pytest.approx(889.20),
    }]
    # Not labeled by the dataset (seller/client merge name and address): absent, not null
    for field in ("vendor_name", "vendor_address", "customer_name", "due_date"):
        assert field not in gold


def test_currency_unlabeled_without_symbol():
    gt = {"gt_parse": {**GT["gt_parse"], "summary": {"total_net_worth": "889,20", "total_vat": "88,92",
                                                     "total_gross_worth": "978,12"}}}
    assert "currency" not in map_record(gt)


def test_malformed_records_rejected():
    assert is_well_formed(GT)
    assert not is_well_formed({"gt_parse": {"invoice_no": "1", "total_gross_worth": "1,00"}})


def test_unparseable_date_left_unlabeled():
    gt = {"gt_parse": {**GT["gt_parse"], "header": {**GT["gt_parse"]["header"], "invoice_date": "18.09.2015x"}}}
    assert "invoice_date" not in map_record(gt)


def _with_items(items):
    return {"gt_parse": {**GT["gt_parse"], "items": items}}


def test_missing_item_values_are_absent_not_null():
    item = {"item_desc": "Widget", "item_qty": "1,00", "item_net_price": "5,00"}
    assert map_record(_with_items([item]))["line_items"] == [
        {"description": "Widget", "quantity": pytest.approx(1.0), "unit_price": pytest.approx(5.0)}]


def test_alternate_item_net_worth_key():
    item = {"item_desc": "Widget", "item_qty": "1,00", "item_net_price": "29,20", "total_net_worth": "29,20"}
    assert map_record(_with_items([item]))["line_items"][0]["amount"] == pytest.approx(29.20)


def test_write_sample_removes_stale_files(tmp_path):
    from evals.fetch_public import write_sample
    write_sample([("old_001", b"x", GT), ("old_002", b"x", GT)], tmp_path)
    write_sample([("new_001", b"y", GT)], tmp_path)
    assert sorted(p.name for p in (tmp_path / "labels").iterdir()) == ["new_001.json"]
    assert sorted(p.name for p in (tmp_path / "images").iterdir()) == ["new_001.jpg"]
