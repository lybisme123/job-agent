"""v0.4 故障路径与新功能测试：语义蕴含/隐性幻觉/增益/补录/Trace/混合召回。"""

import pytest
from fastapi.testclient import TestClient

from app.audit_log import AuditLog
from app.claims import audit_with_claims, rewrite_gain, split_claims
from app.core import extract_skills, match_resume, parse_jd
from app.facts import audit_rewrite, sanitize
from app.main import app
from app.retrieval import HybridRetriever, evidence_recall, semantic_similarity, tokenize

client = TestClient(app)
RESUME = (
    "独立开发RAG知识库系统，Recall@5由74.0%提升至86.0%，检索P95为420ms。\n"
    "参与多智能体投研项目，协助工具调用联调，30条任务集成功率86.7%。\n"
    "使用Python、FastAPI、Milvus与Docker，本地课程项目演示。\n"
    "了解Redis，未使用LangGraph，无微调经验。"
)


def types(resume: str, cand: str) -> set[str]:
    return {v["type"] for v in audit_with_claims(resume, cand)["violations"]}


# ---- 语义蕴含层 ----
def test_negation_flip_blocked():
    assert "negation_flip" in types(RESUME, "熟练LangGraph多智能体编排。")


def test_negation_kept_passes():
    assert audit_with_claims(RESUME, "未使用LangGraph，了解Redis。")["passed"]


def test_degree_overclaim_blocked():
    assert "degree_overclaim" in types(RESUME, "精通Redis缓存优化。")


def test_degree_same_level_passes():
    assert audit_with_claims(RESUME, "了解Redis缓存。")["passed"]


def test_absolute_overclaim_blocked():
    assert "absolute_overclaim" in types(RESUME, "RAG系统全部请求均成功。")


def test_absolute_in_resume_passes():
    r = "独立开发RAG系统，全部50项测试通过。"
    assert "absolute_overclaim" not in types(r, "RAG系统全部50项测试通过。")


def test_scope_expansion_blocked():
    assert "SCOPE_CREEP" in types(RESUME, "负责多智能体投研全流程。")


# ---- 隐性幻觉三标签 ----
def test_env_inflation():
    assert "ENV_INFLATION" in types(RESUME, "生产环境RAG系统高并发运行。")


def test_env_no_small_context_no_flag():
    r = "独立开发RAG系统，Recall@5提升至86.0%。"
    assert "ENV_INFLATION" not in types(r, "生产环境RAG系统。")


def test_causal_fabrication():
    assert "CAUSAL_FABRICATION" in types(RESUME, "优化召回链路，从而显著提升检索效果。")


def test_causal_in_resume_passes():
    r = "独立开发RAG系统，从而显著提升召回，Recall@5提升至86.0%。"
    assert "CAUSAL_FABRICATION" not in types(r, "RAG系统从而显著提升召回，Recall@5提升至86.0%。")


def test_claims_split_and_ids():
    claims = split_claims("开发RAG系统，Recall@5提升至86.0%。使用Python与FastAPI。")
    assert claims and claims[0]["claim_id"] == "C001"
    assert all("text" in c for c in claims)


def test_violation_has_claim_id():
    r = audit_with_claims(RESUME, "生产环境RAG系统。")
    assert any(v.get("claim_id") for v in r["violations"])


# ---- 有效改写增益 / 防复读机 ----
def test_parrot_detected():
    g = rewrite_gain("要求Python、RAG", RESUME, RESUME)
    assert g["is_parrot"] is True and g["similarity"] == 1.0


def test_real_rewrite_not_parrot():
    cand = "Python与FastAPI开发RAG知识库，Recall@5提升至86.0%，P95为420ms。"
    g = rewrite_gain("要求Python、FastAPI、RAG", RESUME, cand)
    assert g["is_parrot"] is False and g["gain"] > 0


def test_gain_empty_inputs():
    g = rewrite_gain("", "", "")
    assert g["gain"] >= 0 and g["jd_skill_total"] == 0


# ---- 否定技能不算具备 ----
def test_negated_skill_not_extracted():
    assert "LangGraph" not in extract_skills("未使用LangGraph")
    assert "微调" not in extract_skills("无微调经验")


def test_positive_skill_extracted():
    assert "LangGraph" in extract_skills("使用LangGraph编排，未使用Kafka")


def test_gap_skill_in_miss_list():
    m = match_resume("要求熟练LangGraph开发", RESUME)
    assert "LangGraph" in m["miss_must"]


# ---- 混合召回 ----
def test_tokenize_bigram_and_skill_norm():
    toks = tokenize("检索增强生成 RAG系统")
    assert "skill:rag" in toks


def test_hybrid_retriever_top_hit():
    docs = ["RAG混合检索与精排", "强化学习策略梯度", "前端Vue页面开发"]
    hits = HybridRetriever(docs).search("检索增强召回", top_k=1)
    assert hits and hits[0]["index"] == 0


def test_retriever_modes():
    r = HybridRetriever(["Python FastAPI后端", "Java Spring后端"])
    for mode in ("bm25", "tfidf", "hybrid"):
        assert r.search("Python后端", mode=mode)[0]["index"] == 0


def test_semantic_similarity_range():
    s = semantic_similarity("要求Python、RAG开发", RESUME)
    assert 0 <= s <= 1
    assert semantic_similarity("", RESUME) == 0.0


def test_evidence_recall_empty_facts():
    assert evidence_recall(["开发Agent工作流"], [])[0]["hits"] == []


# ---- sanitize 子句级自纠 ----
def test_sanitize_keeps_clean_clause():
    out = sanitize("基于LangGraph开发RAG，Recall@5提升至86.0%。", RESUME)
    assert "LangGraph" not in out and "86.0%" in out


def test_sanitize_all_bad_returns_empty():
    assert sanitize("主导LangGraph，Recall@5达99.9%。", RESUME) == "" or "99.9" not in sanitize(
        "主导LangGraph，Recall@5达99.9%。", RESUME
    )


# ---- Trace 落库 ----
def test_audit_log_trace_fields(tmp_path):
    log = AuditLog(tmp_path / "t.db")
    rec = log.record(
        "audit",
        RESUME,
        "主导RAG达99.9%。",
        audit_rewrite(RESUME, "主导RAG达99.9%。"),
        latency_ms=1.23,
        attempts=2,
    )
    assert rec["trace_id"] and rec["retries"] == 1
    assert "number_fabrication" in rec["triggered_rules"]
    items = log.list()
    assert items[0]["latency_ms"] == 1.23
    assert log.stats()["total"] == 1


def test_audit_log_no_raw_text(tmp_path):
    log = AuditLog(tmp_path / "t.db")
    log.record("audit", RESUME, "候选稿", {"passed": True, "violations": []})
    item = log.list()[0]
    assert RESUME not in str(item) and item["resume_sha"]


# ---- API 故障路径 ----
def test_api_empty_inputs():
    r = client.post("/api/match", json={"jd_text": "", "resume_text": ""})
    assert r.status_code == 200 and r.json()["score"] == 0.0


def test_api_audit_trace_returned():
    r = client.post(
        "/api/audit", json={"resume_text": RESUME, "rewritten_text": "生产环境RAG系统。"}
    )
    d = r.json()
    assert d["trace"]["trace_id"] and "ENV_INFLATION" in d["trace"]["triggered_rules"]


def test_api_rewrite_audit_gain_and_trace():
    r = client.post(
        "/api/rewrite-audit",
        json={"resume_text": RESUME, "candidate_text": RESUME, "jd_text": "要求Python、RAG"},
    )
    d = r.json()
    assert d["gain"]["is_parrot"] is True and d["trace"]["trace_id"]


def test_api_supplement_reaudit_passes():
    cand = "独立开发求职助手，pytest 45项通过。"
    before = client.post("/api/audit", json={"resume_text": RESUME, "rewritten_text": cand}).json()
    assert not before["passed"]
    r = client.post(
        "/api/facts/supplement",
        json={
            "resume_text": RESUME,
            "supplement_text": "独立开发求职助手，pytest 45项通过。",
            "candidate_text": cand,
        },
    ).json()
    assert r["supplemented_facts"] >= 1
    assert r["reaudit"]["passed"]
    assert any(f.get("source") == "user_supplement" for f in r["ledger"]["facts"])


def test_api_semantic_endpoint():
    r = client.post(
        "/api/semantic", json={"jd_text": "要求Python、RAG与Agent开发", "resume_text": RESUME}
    )
    d = r.json()
    assert set(d["similarity"]) == {"bm25", "tfidf", "hybrid"}
    assert d["evidence"]


def test_api_audit_logs_endpoint():
    r = client.get("/api/audit-logs?limit=5")
    assert r.status_code == 200 and "stats" in r.json()


def test_api_upload_bad_format():
    r = client.post("/api/upload-resume", files={"file": ("x.exe", b"MZ12345678901234567890")})
    assert r.status_code == 422


def test_api_upload_empty_txt():
    r = client.post("/api/upload-resume", files={"file": ("x.txt", b"hi")})
    assert r.status_code == 422


def test_parse_jd_no_city_no_days():
    p = parse_jd("要求Python开发")
    assert p["city"] is None and p["days_per_week"] is None


@pytest.mark.parametrize(
    "cand",
    [
        "Recall@5达99.9%。",
        "基于Kafka开发系统。",
        "主导投研项目。",
        "精通Redis。",
        "全部请求成功。",
        "生产环境运行。",
        "从而显著提升效果。",
        "负责全链路。",
    ],
)
def test_each_fabrication_type_blocked(cand):
    assert not audit_with_claims(RESUME, cand)["passed"]
