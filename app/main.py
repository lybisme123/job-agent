"""AI求职投递助手 API. Run: uvicorn app.main:app --reload --port 8000"""

import re
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .audit_log import AuditLog
from .claims import audit_with_claims, rewrite_gain
from .core import Ledger, match_resume, parse_jd, rewrite_suggestions
from .demo import DEMO_APPLICATIONS, demo_payload
from .facts import build_ledger, extract_facts, rewrite_with_audit, score_explainable
from .llm import llm_available, llm_suggest
from .retrieval import evidence_recall, semantic_similarity
from .upload import extract_resume_text

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="AI求职投递助手", version="0.4.0")
ledger = Ledger(ROOT / "data" / "ledger.db")
audit_log = AuditLog(ROOT / "data" / "ledger.db")


class JDIn(BaseModel):
    jd_text: str


class MatchIn(BaseModel):
    jd_text: str
    resume_text: str


class ResumeIn(BaseModel):
    resume_text: str


class AuditIn(BaseModel):
    resume_text: str
    rewritten_text: str


class AppIn(BaseModel):
    company: str
    role: str
    city: str | None = None
    channel: str | None = None
    status: str = "已投递"
    score: float | None = None
    jd_text: str | None = None


class AppPatch(BaseModel):
    status: str | None = None
    score: float | None = None
    city: str | None = None
    channel: str | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "llm_mode": "llm" if llm_available() else "rule"}


@app.post("/api/parse-jd")
def api_parse(body: JDIn) -> dict:
    return parse_jd(body.jd_text)


@app.post("/api/match")
def api_match(body: MatchIn) -> dict:
    return {
        **match_resume(body.jd_text, body.resume_text),
        "breakdown": score_explainable(body.jd_text, body.resume_text),
    }


@app.post("/api/suggest")
def api_suggest(body: MatchIn) -> dict:
    rule = rewrite_suggestions(body.jd_text, body.resume_text)
    llm = llm_suggest(body.jd_text, body.resume_text)
    if llm and "suggestions" in llm:
        return {"mode": "llm", "score": rule["score"], **llm}
    return {"mode": "rule", **rule, **({"llm_error": llm["error"]} if llm else {})}


@app.post("/api/facts")
def api_facts(body: ResumeIn) -> dict:
    return build_ledger(body.resume_text)


@app.post("/api/audit")
def api_audit(body: AuditIn) -> dict:
    t0 = time.perf_counter()
    result = audit_with_claims(body.resume_text, body.rewritten_text)
    trace = audit_log.record(
        "audit",
        body.resume_text,
        body.rewritten_text,
        result,
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )
    return {**result, "trace": trace}


@app.get("/api/audit-logs")
def api_audit_logs(limit: int = 50) -> dict:
    return {"items": audit_log.list(limit), "stats": audit_log.stats()}


@app.post("/api/semantic")
def api_semantic(body: MatchIn) -> dict:
    """BM25/TF-IDF/RRF 混合语义相似度 + JD句→事实证据召回。"""
    facts = [f.text for f in extract_facts(body.resume_text)]
    jd_sents = [x.strip() for x in re.split(r"[\n。；;]", body.jd_text) if len(x.strip()) >= 6][:12]
    return {
        "similarity": {
            m: semantic_similarity(body.jd_text, body.resume_text, m)
            for m in ("bm25", "tfidf", "hybrid")
        },
        "evidence": evidence_recall(jd_sents, facts, top_k=2),
    }


@app.post("/api/score")
def api_score(body: MatchIn) -> dict:
    return score_explainable(body.jd_text, body.resume_text)


@app.get("/api/applications")
def list_apps(status: str | None = None) -> dict:
    return {"items": ledger.list(status), "stats": ledger.stats()}


@app.post("/api/applications", status_code=201)
def create_app(body: AppIn) -> dict:
    return ledger.create(**body.model_dump())


@app.patch("/api/applications/{app_id}")
def patch_app(app_id: int, body: AppPatch) -> dict:
    r = ledger.update(app_id, **body.model_dump())
    if not r:
        raise HTTPException(404, "not found")
    return r


@app.delete("/api/applications/{app_id}")
def delete_app(app_id: int) -> dict:
    if not ledger.delete(app_id):
        raise HTTPException(404, "not found")
    return {"deleted": app_id}


class RewriteAuditIn(BaseModel):
    resume_text: str
    candidate_text: str
    jd_text: str = ""


@app.post("/api/rewrite-audit")
def api_rewrite_audit(body: RewriteAuditIn) -> dict:
    """改写稿过三层审计：违规自动规则自纠（≤2次），仍违规则熔断降级回原文。"""
    from .facts import sanitize

    t0 = time.perf_counter()
    first = audit_with_claims(body.resume_text, body.candidate_text)
    result = rewrite_with_audit(
        body.resume_text,
        lambda attempt, violations: (
            body.candidate_text if attempt == 0 else sanitize(body.candidate_text, body.resume_text)
        ),
    )
    trace = audit_log.record(
        "rewrite-audit",
        body.resume_text,
        body.candidate_text,
        first,
        degraded=result["degraded"],
        attempts=result["attempts"],
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )
    gain = rewrite_gain(body.jd_text, body.resume_text, result["text"])
    return {
        "candidate": body.candidate_text,
        "first_audit": first,
        "gain": gain,
        "trace": trace,
        **result,
    }


@app.post("/api/upload-resume")
async def api_upload_resume(file: UploadFile = File(...)):  # noqa: B008
    data = await file.read()
    try:
        return extract_resume_text(file.filename or "", data)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        raise HTTPException(422, f"文件解析失败：{type(e).__name__}") from e


class SupplementIn(BaseModel):
    resume_text: str
    supplement_text: str
    candidate_text: str = ""


@app.post("/api/facts/supplement")
def api_supplement(body: SupplementIn) -> dict:
    """人机补录：用户补充真实事实写入账本（标注来源），可立即重审计改写稿。"""
    merged = body.resume_text.rstrip() + "\n" + body.supplement_text.strip()
    ledger = build_ledger(merged)
    base_facts = len(build_ledger(body.resume_text)["facts"])
    for i, f in enumerate(ledger["facts"]):
        f["source"] = "user_supplement" if i >= base_facts else "resume"
    out = {
        "merged_resume_text": merged,
        "ledger": ledger,
        "supplemented_facts": len(ledger["facts"]) - base_facts,
    }
    if body.candidate_text:
        out["reaudit"] = audit_with_claims(merged, body.candidate_text)
    return out


@app.get("/api/demo")
def api_demo() -> dict:
    return demo_payload()


@app.post("/api/demo-seed")
def api_demo_seed() -> dict:
    """幂等填充示例台账（按公司名去重），不覆盖真实记录。"""
    existing = {a["company"] for a in ledger.list()}
    created = [ledger.create(**a) for a in DEMO_APPLICATIONS if a["company"] not in existing]
    return {"created": len(created), "stats": ledger.stats(), "note": "示例数据，非真实投递记录"}
