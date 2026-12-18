from evals.matching import match_field, fuzzy_match_field, token_f1


def test_money():
    assert match_field("total_amount", 100.004, 100.0)
    assert not match_field("total_amount", 100.02, 100.0)


def test_null_semantics():
    assert match_field("due_date", None, None)
    assert not match_field("due_date", "2024-01-01", None)   # hallucination
    assert not match_field("due_date", None, "2024-01-01")   # miss


def test_dates_formats_and_ambiguity():
    assert match_field("invoice_date", "Jan 5, 2024", "2024-01-05")
    assert match_field("invoice_date", "05/01/2024", "2024-01-05")   # day-first
    assert match_field("invoice_date", "01/05/2024", "2024-01-05")   # month-first
    assert not match_field("invoice_date", "2024-01-06", "2024-01-05")


def test_unparseable_date_is_wrong_not_error():
    assert not match_field("invoice_date", "N/A", "2024-01-05")
    assert not match_field("due_date", "Net 30", "2024-02-05")


def test_invoice_number():
    assert match_field("invoice_number", " #inv-001 ", "INV-001")
    assert not match_field("invoice_number", "INV-0010", "INV-001")


def test_text_strict_and_fuzzy():
    assert match_field("vendor_name", "ACME, Inc.", "acme inc")
    assert not match_field("vendor_name", "ACME Incorporated Ltd", "ACME Inc")
    assert fuzzy_match_field("vendor_address", "12 Main St Springfield IL 62701 USA",
                             "12 Main St, Springfield, IL 62701, USA")
    assert token_f1("a b c d", "a b c d") == 1.0


def test_currency():
    assert match_field("currency", "$", "USD")
    assert match_field("currency", "eur", "EUR")
    assert match_field("currency", "€", "EUR")


from evals.matching import align_line_items

G = [{"description": "Web hosting (annual)", "quantity": 1, "unit_price": 120.0, "amount": 120.0},
     {"description": "Domain renewal", "quantity": 2, "unit_price": 15.0, "amount": 30.0}]


def test_align_reordered():
    P = [G[1], G[0]]
    assert sorted(align_line_items(P, G)) == [(0, 1), (1, 0)]


def test_align_missing_and_extra():
    P = [G[0], {"description": "Totally unrelated thing", "amount": 999.0}]
    assert align_line_items(P, G) == [(0, 0)]


def test_align_merged_row_matches_at_most_one():
    P = [{"description": "Web hosting (annual) Domain renewal", "amount": 150.0}]
    assert len(align_line_items(P, G)) <= 1


def test_align_empty():
    assert align_line_items([], G) == []
    assert align_line_items([], []) == []
