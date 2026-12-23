import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from adversarial_15 import CASES
from fastapi.testclient import TestClient

from app.facts import (
    audit_rewrite,
    build_ledger,
    extract_facts,
    rewrite_with_audit,
    sanitize,
    score_explainable,
)
from app.main import app

RESUME = (
    "独立开发RAG知识库系统，Recall@5由74.0%提升至86.0%，检索P95为420ms。\n"
    "参与多智能体投研项目，协助工具调用联调，30条任务集成功率86.7%。\n"
    "使用Python、FastAPI、Milvus与Docker。"
)


def test_atomic_fact_extraction():
    facts = extract_facts(RESUME)
    assert len(facts) >= 3 and facts[0].fact_id == "F001"
    assert "86.0%" in facts[0].numbers and "RAG" in facts[0].entities
    assert facts[0].role_level == 2 and facts[1].role_level == 1
    led = build_ledger(RESUME)
    assert "FastAPI" in led["entity_whitelist"] and led["max_role_level"] == 2


def test_audit_number_fabrication():
    a = audit_rewrite(RESUME, "独立开发RAG系统，Recall@5提升至95.0%。")
    assert not a["passed"] and a["violations"][0]["type"] == "number_fabrication"


def test_audit_entity_fabrication():
    a = audit_rewrite(RESUME, "独立开发RAG系统，使用LangGraph编排，Recall@5达86.0%。")
    assert not a["passed"] and any(v["type"] == "entity_fabrication" for v in a["violations"])


def test_audit_verb_overreach():
    a = audit_rewrite("参与RAG项目，协助入库，Recall@5达86.0%。", "主导RAG项目，Recall@5达86.0%。")
    assert not a["passed"] and any(v["type"] == "verb_overreach" for v in a["violations"])


def test_audit_clean_passes():
    a = audit_rewrite(RESUME, "独立开发RAG知识库，Recall@5达86.0%，FastAPI与Milvus落地。")
    assert a["passed"] and a["violations"] == []


def test_self_correction_then_pass():
    bad = "主导RAG系统，使用LangGraph，Recall@5提升至95.0%。"

    def fn(attempt, violations):
        return bad if attempt == 0 else sanitize(bad, RESUME)

    r = rewrite_with_audit(RESUME, fn, max_retries=2)
    assert r["passed"] and not r["degraded"] and r["attempts"] == 2
    assert audit_rewrite(RESUME, r["text"])["passed"]


def test_circuit_breaker_degrades_to_original():
    r = rewrite_with_audit(RESUME, lambda a, v: "主导项目，收入增长300%。", max_retries=2)
    assert r["degraded"] and r["text"] == RESUME and r["attempts"] == 3


def test_four_dim_score():
    jd = "深圳AI Agent实习生，要求熟练Python、FastAPI，掌握RAG与Agent，Docker优先，每周4天"
    s = score_explainable(jd, RESUME)
    caps = {"hard_gate": 35, "semantic": 30, "evidence": 25, "expression": 10}
    for k, cap in caps.items():
        assert 0 <= s["dimensions"][k]["score"] <= cap
        assert s["dimensions"][k]["explain"]
    assert abs(s["total"] - sum(d["score"] for d in s["dimensions"].values())) < 0.2
    weak = score_explainable(jd, "Java MySQL")
    assert weak["total"] < s["total"] and "Python" in weak["miss_must"]


def test_adversarial_ablation():
    assert len(CASES) == 15
    base_bad = full_bad = 0
    for c in CASES:
        base_bad += not audit_rewrite(c["resume"], c["baseline_rewrite"])["passed"]
        r = rewrite_with_audit(
            c["resume"],
            lambda a, v, c=c: (
                c["baseline_rewrite"] if a == 0 else sanitize(c["baseline_rewrite"], c["resume"])
            ),
        )
        full_bad += not audit_rewrite(c["resume"], r["text"])["passed"]
    assert base_bad == 15 and full_bad == 0


def test_api_facts_audit_score():
    c = TestClient(app)
    r = c.post("/api/facts", json={"resume_text": RESUME})
    assert r.status_code == 200 and r.json()["facts"]
    r = c.post(
        "/api/audit", json={"resume_text": RESUME, "rewritten_text": "主导RAG，Recall@5达99.0%。"}
    )
    assert r.status_code == 200 and not r.json()["passed"]
    r = c.post("/api/score", json={"jd_text": "要求Python、FastAPI、RAG", "resume_text": RESUME})
    assert r.status_code == 200 and r.json()["max"] == 100
