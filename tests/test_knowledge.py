import json

from platform_assistant import DocRetriever


def test_retriever_ranks_relevant_doc_first(store):
    docs = DocRetriever(store.docs).search("how do I deploy to staging", k=3)
    assert docs[0].id == "DOC-101"


def test_retriever_finds_secrets_doc(store):
    docs = DocRetriever(store.docs).search("store an API key secret", k=2)
    assert "DOC-103" in [d.id for d in docs]


def test_retriever_returns_nothing_for_unrelated_query(store):
    assert DocRetriever(store.docs).search("PTO vacation") == []


def test_search_docs_tool(executor):
    output, is_error = executor.execute("search_docs", {"query": "registry unauthorized ImagePullBackOff"})
    assert not is_error
    assert json.loads(output)["results"][0]["id"] == "DOC-104"


def test_lookup_service(executor):
    output, _ = executor.execute("lookup_service", {"service": "notif-service"})
    data = json.loads(output)
    assert data["found"] is True
    assert data["team"] == "growth"


def test_lookup_unknown_service_lists_known(executor):
    data = json.loads(executor.execute("lookup_service", {"service": "nope"})[0])
    assert data["found"] is False
    assert "payments-api" in data["known_services"]


def test_platform_status_and_quota(executor):
    status = json.loads(executor.execute("check_platform_status", {"component": "ci"})[0])
    assert status["status"] == "degraded" and status["incident"] == "INC-512"
    quota = json.loads(executor.execute("get_team_quota", {"team": "payments"})[0])
    assert quota["cpu_used"] == 15.5


def test_pipeline_run_accepts_hash_prefix(executor):
    data = json.loads(executor.execute("get_pipeline_run", {"run_id": "#88123"})[0])
    assert data["status"] == "failed"
    assert "unauthorized" in data["log_excerpt"]


def test_unknown_tool_is_error_not_exception(executor):
    output, is_error = executor.execute("rm_rf_prod", {})
    assert is_error
    assert "unknown tool" in json.loads(output)["error"]


def test_bad_input_is_error_not_exception(executor):
    output, is_error = executor.execute("lookup_service", {})
    assert is_error
    assert "error" in json.loads(output)
    _, is_error = executor.execute("check_platform_status", {"component": "mainframe"})
    assert is_error
