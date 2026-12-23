"""Core logic: JD parsing, resume matching, rewrite suggestions, ledger.
Rule-based by default; LLM enhancement is optional (see llm.py).
No fabricated metrics: scores are deterministic functions of extracted skills.
"""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

# Skill lexicon: canonical -> aliases (lowercase matching)
LEXICON = {
    "Python": ["python"],
    "PyTorch": ["pytorch"],
    "FastAPI": ["fastapi"],
    "Vue": ["vue", "vue3"],
    "Docker": ["docker"],
    "Redis": ["redis"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "RAG": ["rag", "检索增强"],
    "Agent": ["agent", "智能体"],
    "LangChain": ["langchain"],
    "LangGraph": ["langgraph"],
    "LLM": ["llm", "大模型", "大语言模型"],
    "Prompt工程": ["prompt", "提示词"],
    "强化学习": ["强化学习", "reinforcement learning", "ppo", "dqn"],
    "多智能体": ["多智能体", "marl", "multi-agent"],
    "Milvus": ["milvus"],
    "Neo4j": ["neo4j"],
    "向量检索": ["向量检索", "embedding", "向量数据库"],
    "SQL": ["sql"],
    "Git": ["git"],
    "Linux": ["linux"],
    "C++": ["c++"],
    "Java": ["java"],
    "Go": ["golang"],
    "Kubernetes": ["kubernetes", "k8s"],
    "机器学习": ["机器学习", "machine learning"],
    "深度学习": ["深度学习", "deep learning"],
    "数据分析": ["数据分析", "pandas"],
    "A/B测试": ["a/b", "ab测试"],
    "产品经理": ["产品经理", "prd", "需求分析"],
    "评测": ["评测", "evaluation", "benchmark"],
    "微调": ["微调", "sft", "lora", "fine-tun"],
    "推理优化": ["推理优化", "vllm", "量化"],
    "SSE": ["sse", "流式"],
    "异步队列": ["arq", "celery", "消息队列", "异步队列"],
    "测试": ["pytest", "单元测试", "自动化测试"],
    "JavaScript": ["javascript"],
    "TypeScript": ["typescript"],
    "React": ["react"],
    "计算机视觉": ["计算机视觉", "opencv", "目标检测"],
    "自然语言处理": ["自然语言处理", "nlp", "文本分类"],
    "语音": ["语音识别", "asr", "tts", "语音合成"],
    "推荐系统": ["推荐系统", "召回排序"],
    "多模态": ["多模态", "multimodal"],
    "金融科技": ["金融科技", "量化交易", "资产定价", "风险管理"],
    "时序模型": ["时序", "时间序列", "time series"],
}
CITIES = [
    "深圳",
    "北京",
    "上海",
    "杭州",
    "广州",
    "成都",
    "武汉",
    "南京",
    "西安",
    "厦门",
    "苏州",
    "济南",
    "东莞",
    "远程",
]
EDU = ["博士", "硕士", "本科", "大专"]

_ALIAS_RE: dict[str, re.Pattern] = {}


def _alias_hit(alias: str, t: str) -> bool:
    # 纯 ASCII 别名用词边界匹配，避免 sql∈mysql、java∈javascript 子串误报
    if alias.isascii() and alias.replace("+", "").replace("/", "").isalnum():
        pat = _ALIAS_RE.get(alias)
        if pat is None:
            pat = re.compile(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])")
            _ALIAS_RE[alias] = pat
        return pat.search(t) is not None
    return alias in t


_NEG_BEFORE = ["未曾", "没有", "尚未", "未", "没", "无", "不曾"]


def _alias_hit_positive(alias: str, t: str) -> bool:
    """别名命中且至少一处不是被否定（“未使用LangGraph”不算具备）。"""
    if not _alias_hit(alias, t):
        return False
    start = 0
    while True:
        i = t.find(alias, start)
        if i < 0:
            return False
        window = t[max(0, i - 8) : i]
        if not any(w in window for w in _NEG_BEFORE):
            return True
        start = i + len(alias)


def extract_skills(text: str) -> list[str]:
    t = (text or "").lower()
    return [k for k, aliases in LEXICON.items() if any(_alias_hit_positive(a, t) for a in aliases)]


def parse_jd(text: str) -> dict:
    text = text or ""
    skills = extract_skills(text)
    city = next((c for c in CITIES if c in text), None)
    edu = next((e for e in EDU if e in text), None)
    m = re.search(r"(\d+)\s*[-~至]\s*(\d+)\s*(?:元\s*/\s*天|/天|k|K|万)", text)
    days = re.search(r"每周\s*(?:至少)?\s*(\d+)\s*天", text)
    months = re.search(r"(\d+)\s*个?月(?:以上)?", text)
    # must-have vs nice-to-have split by cue words
    must, nice, mode = [], [], None
    for line in re.split(r"[\n。；;，,]", text):
        ls = extract_skills(line)
        if any(w in line for w in ["优先", "加分", "熟悉更佳", "nice"]):
            mode = "nice"
        elif any(w in line for w in ["要求", "必须", "熟练", "掌握", "精通", "具备"]):
            mode = "must"
        if mode == "nice":
            nice += [s for s in ls if s not in nice]
        elif mode == "must":
            must += [s for s in ls if s not in must]
    if not must:
        must = [s for s in skills if s not in nice]
    return {
        "skills": skills,
        "must_have": must,
        "nice_to_have": nice,
        "city": city,
        "education": edu,
        "salary_raw": m.group(0) if m else None,
        "days_per_week": int(days.group(1)) if days else None,
        "months": int(months.group(1)) if months else None,
        "char_len": len(text),
    }


def match_resume(jd_text: str, resume_text: str) -> dict:
    jd = parse_jd(jd_text)
    resume_skills = set(extract_skills(resume_text))
    must, nice = jd["must_have"], jd["nice_to_have"]
    hit_must = [s for s in must if s in resume_skills]
    miss_must = [s for s in must if s not in resume_skills]
    hit_nice = [s for s in nice if s in resume_skills]
    # weighted score: must 80%, nice 20%; empty must -> use all skills
    if must:
        score = 80 * len(hit_must) / len(must)
    else:
        score = 0.0
    if nice:
        score += 20 * len(hit_nice) / len(nice)
    elif must:
        score = score / 80 * 100
    return {
        "score": round(score, 1),
        "jd": jd,
        "resume_skills": sorted(resume_skills),
        "hit_must": hit_must,
        "miss_must": miss_must,
        "hit_nice": hit_nice,
    }


def rewrite_suggestions(jd_text: str, resume_text: str) -> dict:
    m = match_resume(jd_text, resume_text)
    sugg = []
    if m["hit_must"]:
        sugg.append(
            f"把已匹配技能前置到技能栏首行并加粗：{'、'.join(m['hit_must'])}，每项后跟一个真实项目数字。"
        )
    for s in m["miss_must"]:
        sugg.append(
            f"JD要求「{s}」简历未体现：如确有相关经历，补一条方法+数字；没有则列入待补学习清单，不要虚构。"
        )
    if m["jd"]["city"]:
        sugg.append(f"自我评价写明可到{m['jd']['city']}、到岗时间与每周天数，降低HR沟通成本。")
    if not sugg:
        sugg.append("匹配度已高：检查每条项目是否含方法、工具、量化结果三要素。")
    return {"score": m["score"], "suggestions": sugg, "miss_must": m["miss_must"]}


class Ledger:
    """SQLite application ledger CRUD."""

    def __init__(self, db_path: str | Path) -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS applications(
          id INTEGER PRIMARY KEY AUTOINCREMENT, company TEXT, role TEXT, city TEXT,
          channel TEXT, status TEXT DEFAULT '已投递', score REAL, jd_text TEXT,
          created_at REAL, updated_at REAL)""")
        self.db.commit()

    def create(self, **kw) -> dict:
        now = time.time()
        cols = ["company", "role", "city", "channel", "status", "score", "jd_text"]
        vals = [kw.get(c) for c in cols]
        cur = self.db.execute(
            f"INSERT INTO applications({','.join(cols)},created_at,updated_at) VALUES({','.join('?' * len(cols))},?,?)",
            (*vals, now, now),
        )
        self.db.commit()
        return self.get(cur.lastrowid)

    def get(self, id_: int) -> dict | None:
        r = self.db.execute("SELECT * FROM applications WHERE id=?", (id_,)).fetchone()
        return dict(r) if r else None

    def list(self, status: str | None = None) -> list[dict]:
        q = (
            "SELECT * FROM applications"
            + (" WHERE status=?" if status else "")
            + " ORDER BY id DESC"
        )
        rows = self.db.execute(q, (status,) if status else ()).fetchall()
        return [dict(r) for r in rows]

    def update(self, id_: int, **kw) -> dict | None:
        allowed = {
            k: v
            for k, v in kw.items()
            if k in {"company", "role", "city", "channel", "status", "score", "jd_text"}
            and v is not None
        }
        if not allowed:
            return self.get(id_)
        sets = ",".join(f"{k}=?" for k in allowed)
        self.db.execute(
            f"UPDATE applications SET {sets},updated_at=? WHERE id=?",
            (*allowed.values(), time.time(), id_),
        )
        self.db.commit()
        return self.get(id_)

    def delete(self, id_: int) -> bool:
        cur = self.db.execute("DELETE FROM applications WHERE id=?", (id_,))
        self.db.commit()
        return cur.rowcount > 0

    def stats(self) -> dict:
        rows = self.db.execute(
            "SELECT status, COUNT(*) c FROM applications GROUP BY status"
        ).fetchall()
        return {
            "total": sum(r["c"] for r in rows),
            "by_status": {r["status"]: r["c"] for r in rows},
        }
