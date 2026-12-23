import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient

from app.core import Ledger, match_resume, parse_jd
from app.main import app

JD = "深圳 AI Agent实习生，要求熟练Python、FastAPI，掌握RAG与Agent开发，Docker优先，每周4天，连续6个月，硕士在读"
RESUME = "Python FastAPI RAG Agent Docker Redis PostgreSQL pytest"


def test_parse():
    p = parse_jd(JD)
    assert p["city"] == "深圳" and p["days_per_week"] == 4 and p["months"] == 6
    assert "Python" in p["must_have"] and "Docker" in p["nice_to_have"]


def test_match():
    m = match_resume(JD, RESUME)
    assert m["score"] >= 90 and m["miss_must"] == []
    m2 = match_resume(JD, "Java MySQL")
    assert m2["score"] < 30 and "Python" in m2["miss_must"]


def test_ledger(tmp_path):
    led = Ledger(tmp_path / "t.db")
    a = led.create(company="X", role="AI实习", status="已投递", score=88)
    assert led.get(a["id"])["company"] == "X"
    assert led.update(a["id"], status="面试")["status"] == "面试"
    assert led.stats()["total"] == 1
    assert led.delete(a["id"]) and led.list() == []


def test_api():
    c = TestClient(app)
    assert c.get("/api/health").json()["ok"]
    r = c.post("/api/match", json={"jd_text": JD, "resume_text": RESUME})
    assert r.status_code == 200 and r.json()["score"] >= 90
    r = c.post("/api/suggest", json={"jd_text": JD, "resume_text": RESUME})
    assert r.json()["mode"] in {"rule", "llm"} and r.json()["suggestions"]
    r = c.post("/api/applications", json={"company": "测试公司", "role": "AI实习"})
    assert r.status_code == 201
    aid = r.json()["id"]
    assert c.patch(f"/api/applications/{aid}", json={"status": "面试"}).json()["status"] == "面试"
    assert c.delete(f"/api/applications/{aid}").status_code == 200
