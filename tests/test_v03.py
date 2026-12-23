"""v0.3：文件上传解析 / 改写审计接口 / 演示数据 / 真实JD解析回归。"""

import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient

from app.core import extract_skills, parse_jd
from app.main import app
from app.upload import extract_resume_text

client = TestClient(app)


def _docx_bytes(text: str) -> bytes:
    paras = "".join(f"<w:p><w:r><w:t>{line}</w:t></w:r></w:p>" for line in text.split("\n"))
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{paras}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", xml)
    return buf.getvalue()


def test_upload_docx_txt_and_reject():
    r = extract_resume_text(
        "简历.docx", _docx_bytes("深圳大学人工智能硕士\nPython与RAG项目经验丰富")
    )
    assert r["format"] == "docx" and "Python" in r["text"]
    r = extract_resume_text("简历.txt", "深圳大学人工智能硕士，Python开发经验".encode("gb18030"))
    assert r["format"] == "txt" and "Python" in r["text"]
    try:
        extract_resume_text("简历.exe", b"x" * 100)
        raise AssertionError("应拒绝不支持格式")
    except ValueError:
        pass


def test_upload_api():
    data = _docx_bytes("深圳大学人工智能硕士在读\n独立开发RAG系统，Recall@5 86.0%")
    r = client.post(
        "/api/upload-resume",
        files={
            "file": (
                "resume.docx",
                data,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert r.status_code == 200 and "86.0%" in r.json()["text"]
    r = client.post(
        "/api/upload-resume", files={"file": ("x.exe", b"x" * 50, "application/octet-stream")}
    )
    assert r.status_code == 422


def test_rewrite_audit_api_intercepts_and_sanitizes():
    demo = client.get("/api/demo").json()
    r = client.post(
        "/api/rewrite-audit",
        json={"resume_text": demo["resume_text"], "candidate_text": demo["rewrite_candidate"]},
    ).json()
    assert r["first_audit"]["passed"] is False
    types = {v["type"] for v in r["first_audit"]["violations"]}
    assert "number_fabrication" in types and "entity_fabrication" in types
    # 放行稿不得含虚构数字/实体
    assert "99.9" not in r["text"] and "LangGraph" not in r["text"]


def test_demo_seed_idempotent():
    a = client.post("/api/demo-seed").json()
    b = client.post("/api/demo-seed").json()
    assert b["created"] == 0 and a["stats"]["total"] == b["stats"]["total"]


def test_real_jd_regressions():
    # 子串误报修复：MySQL 不应抽出 SQL，JavaScript 不应抽出 Java
    assert "SQL" not in extract_skills("熟悉MySQL数据库")
    assert "Java" not in extract_skills("掌握JavaScript前后端")
    # 每周至少N天
    assert parse_jd("每周至少4天，连续3个月")["days_per_week"] == 4
    # 真实标注集文件存在且 30+ 条
    data = json.loads(
        (Path(__file__).parent.parent / "eval" / "real_jd.json").read_text(encoding="utf-8")
    )
    assert len(data) >= 30 and all(d["source"].startswith("real-posting") for d in data)
