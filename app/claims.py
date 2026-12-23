"""原子声明拆解 + 隐性幻觉检测 + 有效改写增益（Gemini 评审 P0）。

显性虚构（新数字/新实体）好抓，隐性幻觉更隐蔽：
- ENV_INFLATION 环境膨胀：本地/课程/演示级 → 生产/企业级/大规模
- CAUSAL_FABRICATION 因果编造：原文无因果链，改写新增“因此带来提升”
- SCOPE_CREEP 范围蔓延：部分模块 → 全流程/全系统/全栈负责
检测口径：规则版，只抓显性词面证据，不冒充 NLI；每条违规挂 claim_id
定位到具体原子声明，便于前端高亮与人工复核。

有效改写增益（防复读机）：改写若与原文近乎复制、JD 术语对齐无提升，
即使审计通过也判低增益，避免系统靠“原样返回”刷防虚构指标。
"""

from __future__ import annotations

import difflib
import re

from .core import extract_skills, parse_jd
from .facts import audit_rewrite, implicit_hallucination_violations  # noqa: F401


def split_claims(text: str) -> list[dict]:
    """改写稿拆原子声明：按句切分，长句再按逗号切子句（≥6字独立成声明）。"""
    claims: list[dict] = []
    for part in re.split(r"[\n。；;]", text or ""):
        part = part.strip(" -·•\t")
        if len(part) < 4:
            continue
        subs = [x.strip() for x in re.split(r"[，,]", part) if len(x.strip()) >= 6]
        for x in subs if len(subs) > 1 else [part]:
            claims.append({"claim_id": f"C{len(claims) + 1:03d}", "text": x})
    return claims


def audit_with_claims(resume_text: str, rewritten_text: str) -> dict:
    """五层审计（audit_rewrite）+ 原子声明拆解定位。"""
    # audit_rewrite 已含隐性幻觉层，此处只补原子声明定位，不重复计数
    base = audit_rewrite(resume_text, rewritten_text)
    violations = base["violations"]
    return {
        "passed": not violations,
        "violations": violations,
        "claims": split_claims(rewritten_text),
        "ledger_summary": base["ledger_summary"],
    }


def rewrite_gain(jd_text: str, resume_text: str, rewritten_text: str) -> dict:
    """有效改写增益：JD 术语对齐提升 + 结构量化保持 - 复读惩罚。

    gain ∈ [0,100]；is_parrot=True 表示近乎复制原文且无对齐增益，
    审计通过也不能算有效改写（防靠原样返回刷指标）。
    """
    jd_skills = set(parse_jd(jd_text)["skills"]) if jd_text else set()
    before = set(extract_skills(resume_text)) & jd_skills
    after = set(extract_skills(rewritten_text)) & jd_skills
    align_gain = (len(after) - len(before)) / max(len(jd_skills), 1)
    similarity = difflib.SequenceMatcher(None, resume_text or "", rewritten_text or "").ratio()
    # 增益：对齐提升占 60，适度改写（相似度 0.5-0.9）占 40
    rewrite_degree = 1.0 - abs(similarity - 0.7) / 0.7
    gain = round(max(0.0, min(100.0, 60 * max(align_gain, 0) + 40 * rewrite_degree)), 1)
    is_parrot = similarity > 0.95 and align_gain <= 0
    return {
        "gain": gain,
        "is_parrot": is_parrot,
        "similarity": round(similarity, 4),
        "jd_skill_coverage_before": len(before),
        "jd_skill_coverage_after": len(after),
        "jd_skill_total": len(jd_skills),
        "note": "复读机：与原文相似度>0.95且JD对齐无提升，不算有效改写"
        if is_parrot
        else "增益=JD对齐提升60%+适度改写40%",
    }
