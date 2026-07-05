import json


def test_lookup_account_found(executor):
    output, is_error = executor.execute("lookup_account", {"email": "sam@startup.dev"})
    assert not is_error
    data = json.loads(output)
    assert data["found"] is True
    assert data["plan"] == "pro"
    assert data["payment_status"] == "past_due"


def test_lookup_account_missing(executor):
    output, is_error = executor.execute("lookup_account", {"email": "nobody@nowhere.com"})
    assert not is_error
    assert json.loads(output)["found"] is False


def test_search_known_issues_matches_keywords(executor):
    output, _ = executor.execute("search_known_issues", {"query": "CSV export timeout"})
    matches = json.loads(output)["matches"]
    assert [m["issue_id"] for m in matches] == ["INC-311"]


def test_check_service_status(executor):
    output, _ = executor.execute("check_service_status", {"component": "payments"})
    assert json.loads(output)["status"] == "degraded"


def test_billing_history(executor):
    output, _ = executor.execute("get_billing_history", {"account_id": "acct_2002"})
    invoices = json.loads(output)["invoices"]
    assert len(invoices) == 3
    assert invoices[-1]["status"] == "failed"


def test_unknown_tool_is_error_not_exception(executor):
    output, is_error = executor.execute("rm_rf_prod", {})
    assert is_error
    assert "unknown tool" in json.loads(output)["error"]


def test_bad_input_is_error_not_exception(executor):
    output, is_error = executor.execute("lookup_account", {})
    assert is_error
    assert "error" in json.loads(output)
