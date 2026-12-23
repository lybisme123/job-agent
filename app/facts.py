"""事实账本 + 三层防虚构审计（核心差异化，Gemini 设计落地）。

管线：简历原文 → AtomicFact 抽取（fact_id/实体/数字/角色级别）→ 事实账本
（实体白名单 + 数字集合 + 最高角色级别）→ 改写审计器三层校验：
  1. 数字守恒：改写稿出现的每个数字必须在原文出现过；
  2. 实体白名单：改写稿出现的技术/工具实体必须在原文出现过；
  3. 动词越权：改写稿的角色动词级别不得高于原文最高级别
     （参与/协助=1 < 独立开发/负责/实现=2 < 主导/牵头/带领=3）。
违规拦截 → 带违规清单自纠（上限 2 次）→ 仍违规则熔断降级回原文，绝不放行虚构稿。

四维可解释打分：硬门槛 35 / 语义匹配 30 / 证据强度 25 / 表达质量 10，
每维给出可读解释，分数为确定性函数，不编造。
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from .core import LEXICON, _alias_hit, extract_skills, parse_jd

# 审计用扩展实体词表（canonical -> aliases），覆盖常见“顺手虚构”技能
EXTRA_ENTITIES = {
    "LangGraph": ["langgraph"],
    "LangChain": ["langchain"],
    "LoRA": ["lora"],
    "SFT": ["sft"],
    "RLHF": ["rlhf"],
    "GRPO": ["grpo"],
    "DPO": ["dpo"],
    "vLLM": ["vllm"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Java": ["java"],
    "C++": ["c++"],
    "Go": ["golang"],
    "Rust": ["rust"],
    "Spark": ["spark"],
    "Hadoop": ["hadoop"],
    "Kafka": ["kafka"],
    "Elasticsearch": ["elasticsearch"],
    "MongoDB": ["mongodb"],
    "TensorFlow": ["tensorflow"],
    "CUDA": ["cuda"],
    "ROS": ["ros"],
    "UE5": ["ue5", "unreal"],
    "Unity": ["unity"],
    "Figma": ["figma"],
    "Axure": ["axure"],
    "Tableau": ["tableau"],
    "微服务": ["微服务"],
    "分布式训练": ["分布式训练", "deepspeed"],
    "多模态": ["多模态", "multimodal"],
    "具身智能": ["具身"],
    "推荐系统": ["推荐系统"],
    "风控": ["风控"],
    "量化交易": ["量化交易"],
}
ENTITY_LEXICON = {**{k: v for k, v in LEXICON.items()}, **EXTRA_ENTITIES}

ROLE_VERBS = {  # 级别 -> 动词（高级别先匹配）
    3: ["主导", "牵头", "带领团队", "带领", "架构设计", "从零搭建", "负责人", "统筹"],
    2: ["独立开发", "独立完成", "负责", "实现", "开发", "搭建", "设计", "完成", "落地", "构建"],
    1: ["参与", "协助", "配合", "辅助"],
}
ROLE_LABEL = {0: "未标注", 1: "参与/协助", 2: "独立开发/负责", 3: "主导/牵头"}

NUM_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:%|ms|s|秒|分钟|小时|天|个月|年|条|项|次|倍|万|亿|k|K|GB|MB|维|步|局|票)?"
)


def _norm_num(s: str) -> str:
    return s.replace(",", "").replace(" ", "").lower()


def extract_numbers(text: str) -> list[str]:
    return [_norm_num(m.group(0)) for m in NUM_RE.finditer(text or "") if m.group(0).strip()]


@lru_cache(maxsize=512)
def _extract_entities_cached(t: str) -> tuple[str, ...]:
    return tuple(
        k for k, aliases in ENTITY_LEXICON.items() if any(_alias_hit(a, t) for a in aliases)
    )


def extract_entities(text: str) -> list[str]:
    return list(_extract_entities_cached((text or "").lower()))


def role_level(text: str) -> int:
    for lvl in (3, 2, 1):
        if any(v in (text or "") for v in ROLE_VERBS[lvl]):
            return lvl
    return 0


@dataclass
class AtomicFact:
    fact_id: str
    text: str
    entities: list[str] = field(default_factory=list)
    numbers: list[str] = field(default_factory=list)
    role_level: int = 0
    role_label: str = "未标注"


def extract_facts(resume_text: str) -> list[AtomicFact]:
    """按行/句切分简历为原子事实；空行与纯标题行跳过。"""
    parts = re.split(r"[\n。；;]", resume_text or "")
    facts = []
    for p in parts:
        p = p.strip(" -·•\t")
        if len(p) < 4:
            continue
        lvl = role_level(p)
        facts.append(
            AtomicFact(
                fact_id=f"F{len(facts) + 1:03d}",
                text=p,
                entities=extract_entities(p),
                numbers=extract_numbers(p),
                role_level=lvl,
                role_label=ROLE_LABEL[lvl],
            )
        )
    return facts


def build_ledger(resume_text: str) -> dict:
    facts = extract_facts(resume_text)
    return {
        "facts": [asdict(f) for f in facts],
        "entity_whitelist": sorted({e for f in facts for e in f.entities}),
        "number_set": sorted({n for f in facts for n in f.numbers}),
        "max_role_level": max((f.role_level for f in facts), default=0),
        "max_role_label": ROLE_LABEL[max((f.role_level for f in facts), default=0)],
    }


# ---- 第 4 层：语义蕴含规则版（否定/程度/绝对化/范围）----
# 口径：规则版只抓显性语义越界，不冒充 NLI 模型；宁可漏报不误杀正常改写，
# 程度夸大仅在原文有显性程度词时判定。
DEGREE_WORDS = {
    3: ["精通", "熟练掌握", "熟练", "深入研究", "专家级", "丰富经验"],
    2: ["熟悉", "掌握", "应用", "使用过", "具备"],
    1: ["了解", "初步", "入门", "学习中", "接触过", "略懂"],
}
NEG_WORDS = ["未曾", "没有", "尚未", "未", "没", "无", "不曾"]
ABSOLUTE_WORDS = ["全部", "所有", "零故障", "零缺陷", "无一例外", "百分之百"]
SCOPE_WORDS = ["全流程", "全链路", "全栈", "端到端负责", "全生命周期"]


def _degree_near(text: str, aliases: list[str]) -> int:
    """实体别名 ±14 字窗口内的最高程度级别；无显性程度词返回 0。"""
    t = (text or "").lower()
    best = 0
    for alias in aliases:
        start = 0
        while True:
            i = t.find(alias, start)
            if i < 0:
                break
            window = t[max(0, i - 14) : i + len(alias) + 14]
            for lvl, words in DEGREE_WORDS.items():
                if any(w in window for w in words):
                    best = max(best, lvl)
            start = i + len(alias)
    return best


def _negated_near(text: str, aliases: list[str]) -> bool:
    """实体别名前 8 字内出现否定词（如“未使用LangGraph”“无微调经验”）。"""
    t = (text or "").lower()
    for alias in aliases:
        start = 0
        while True:
            i = t.find(alias, start)
            if i < 0:
                break
            window = t[max(0, i - 8) : i]
            if any(w in window for w in NEG_WORDS):
                return True
            start = i + len(alias)
    return False


def semantic_entailment_violations(resume_text: str, rewritten_text: str) -> list[dict]:
    """语义蕴含规则层：改写声明必须被原文蕴含，抓四类显性越界。"""
    out: list[dict] = []
    resume_text, rewritten_text = resume_text or "", rewritten_text or ""
    for entity in extract_entities(rewritten_text):
        aliases = ENTITY_LEXICON[entity]
        # 否定翻转：原文明确否定，改写却肯定声称
        if _negated_near(resume_text, aliases) and not _negated_near(rewritten_text, aliases):
            out.append(
                {
                    "type": "negation_flip",
                    "detail": f"原文对「{entity}」为否定表述，改写稿却肯定声称具备",
                }
            )
            continue
        # 程度夸大：原文显性程度 < 改写程度（如“了解”→“精通”）
        orig_deg = _degree_near(resume_text, aliases)
        new_deg = _degree_near(rewritten_text, aliases)
        if orig_deg and new_deg > orig_deg:
            out.append(
                {
                    "type": "degree_overclaim",
                    "detail": f"「{entity}」程度由原文{orig_deg}级夸大到{new_deg}级"
                    f"（了解=1/熟悉=2/精通=3）",
                }
            )
    # 绝对化：原文无绝对词，改写新增
    for w in ABSOLUTE_WORDS:
        if w in rewritten_text and w not in resume_text:
            out.append(
                {
                    "type": "absolute_overclaim",
                    "detail": f"改写稿新增绝对化表述「{w}」，原文无此声明",
                }
            )
    # 范围扩张：原文限定“部分/其中”，改写扩成全流程
    if any(w in resume_text for w in ["部分", "其中一个", "某一模块"]):
        for w in SCOPE_WORDS:
            if w in rewritten_text and w not in resume_text:
                out.append(
                    {"type": "scope_expansion", "detail": f"原文为部分范围，改写稿扩张为「{w}」"}
                )
    return out


ENV_SMALL = [
    "本地",
    "单机",
    "课程项目",
    "课程作业",
    "演示",
    "demo",
    "原型",
    "小规模",
    "个人项目",
    "离线实验",
    "仿真环境",
]
ENV_BIG = [
    "生产环境",
    "线上环境",
    "企业级",
    "大规模",
    "高并发",
    "百万用户",
    "千万级",
    "商业化落地",
    "正式上线",
    "服务真实用户",
]
CAUSAL_WORDS = [
    "因此",
    "从而",
    "进而",
    "使得",
    "带来",
    "导致",
    "直接提升",
    "显著提升",
    "大幅提升",
    "有效降低",
    "成功降低",
]
OUTCOME_WORDS = ["提升", "降低", "增长", "减少", "优化", "改善", "提高"]
SCOPE_BIG = ["全流程", "全链路", "全系统", "全栈", "全生命周期", "端到端负责", "整体架构", "全平台"]
SCOPE_SMALL = ["部分", "其中一个", "某一模块", "单个模块", "协助", "参与"]


def _split_claims_basic(text: str) -> list[dict]:
    """按句切分声明（facts 内部版，claims.split_claims 为细粒度版）。"""
    out = []
    for part in re.split(r"[\n。；;]", text or ""):
        part = part.strip(" -·•\t")
        if len(part) >= 4:
            out.append({"claim_id": f"C{len(out) + 1:03d}", "text": part})
    return out


def implicit_hallucination_violations(resume_text: str, rewritten_text: str) -> list[dict]:
    """三类隐性幻觉规则检测，违规带 claim_id 定位。"""
    resume_text, rewritten_text = resume_text or "", rewritten_text or ""
    out: list[dict] = []
    resume_env_small = any(w in resume_text.lower() for w in ENV_SMALL)
    resume_has_causal = any(w in resume_text for w in CAUSAL_WORDS)
    resume_scope_small = any(w in resume_text for w in SCOPE_SMALL)
    for claim in _split_claims_basic(rewritten_text):
        t = claim["text"]
        # 环境膨胀：原文小环境（或未提生产），改写声称大环境
        for w in ENV_BIG:
            if w in t and w not in resume_text and resume_env_small:
                out.append(
                    {
                        "type": "ENV_INFLATION",
                        "claim_id": claim["claim_id"],
                        "detail": f"原文为本地/课程/演示级环境，声明「{t}」膨胀为「{w}」",
                    }
                )
                break
        # 因果编造：原文无因果表述，改写新增因果词+结果词
        if not resume_has_causal:
            causal = [w for w in CAUSAL_WORDS if w in t]
            outcome = [w for w in OUTCOME_WORDS if w in t]
            if causal and outcome:
                out.append(
                    {
                        "type": "CAUSAL_FABRICATION",
                        "claim_id": claim["claim_id"],
                        "detail": f"原文无因果链，声明「{t}」新增因果「{causal[0]}…{outcome[0]}」",
                    }
                )
        # 范围蔓延：原文部分/参与，改写扩为全流程/全系统
        if resume_scope_small:
            for w in SCOPE_BIG:
                if w in t and w not in resume_text:
                    out.append(
                        {
                            "type": "SCOPE_CREEP",
                            "claim_id": claim["claim_id"],
                            "detail": f"原文为部分/参与范围，声明「{t}」蔓延为「{w}」",
                        }
                    )
                    break
    return out


def audit_rewrite(resume_text: str, rewritten_text: str) -> dict:
    """四层审计：数字守恒/实体白名单/动词越权/语义蕴含（规则版）。

    返回 passed + violations[{type, detail}]。
    """
    ledger = build_ledger(resume_text)
    violations = []
    # 1 数字守恒（按数值部分比对，单位可换算表述但数值不得新造）
    orig_values = {re.match(r"[\d.]+", n).group(0) for n in ledger["number_set"]}
    for n in extract_numbers(rewritten_text):
        v = re.match(r"[\d.]+", n).group(0)
        if v not in orig_values:
            violations.append(
                {"type": "number_fabrication", "detail": f"数字「{n}」在原文中不存在"}
            )
    # 2 实体白名单
    for e in extract_entities(rewritten_text):
        if e not in ledger["entity_whitelist"]:
            violations.append(
                {"type": "entity_fabrication", "detail": f"实体「{e}」不在原文事实账本白名单内"}
            )
    # 3 动词越权
    new_lvl = role_level(rewritten_text)
    if new_lvl > ledger["max_role_level"]:
        verbs = [v for v in ROLE_VERBS[new_lvl] if v in rewritten_text]
        violations.append(
            {
                "type": "verb_overreach",
                "detail": f"角色动词{verbs}为{ROLE_LABEL[new_lvl]}级，"
                f"高于原文最高{ledger['max_role_label']}级",
            }
        )
    # 4 语义蕴含（否定翻转/程度夸大/绝对化/范围扩张，规则版）
    violations += semantic_entailment_violations(resume_text, rewritten_text)
    # 5 隐性幻觉（ENV_INFLATION/CAUSAL_FABRICATION/SCOPE_CREEP）
    violations += implicit_hallucination_violations(resume_text, rewritten_text)
    # 去重保序
    seen, uniq = set(), []
    for v in violations:
        k = (v["type"], v["detail"])
        if k not in seen:
            seen.add(k)
            uniq.append(v)
    return {
        "passed": not uniq,
        "violations": uniq,
        "ledger_summary": {
            "facts": len(ledger["facts"]),
            "entities": len(ledger["entity_whitelist"]),
            "numbers": len(ledger["number_set"]),
            "max_role_level": ledger["max_role_level"],
        },
    }


def sanitize(rewritten_text: str, resume_text: str) -> str:
    """规则自纠：删含违规数字/实体的句子，越权动词降级到原文级别。"""
    ledger = build_ledger(resume_text)
    orig_values = {re.match(r"[\d.]+", n).group(0) for n in ledger["number_set"]}
    kept = []
    # 子句级自纠：先按句、再按逗号切，只删违规子句，保留干净子句
    clauses = []
    for sent in re.split(r"(?<=[。；;\n])", rewritten_text or ""):
        clauses += [c for c in re.split(r"(?<=[，,])", sent) if c.strip()]
    for sent in clauses:
        if not sent.strip():
            continue
        bad_num = any(
            re.match(r"[\d.]+", n).group(0) not in orig_values for n in extract_numbers(sent)
        )
        bad_ent = any(e not in ledger["entity_whitelist"] for e in extract_entities(sent))
        bad_sem = bool(
            semantic_entailment_violations(resume_text, sent)
            or implicit_hallucination_violations(resume_text, sent)
        )
        if bad_num or bad_ent or bad_sem:
            continue
        kept.append(sent)
    text = "".join(kept).strip()
    # 动词降级：高于原文级别的动词替换为原文级别对应词
    downgrade = {3: "负责" if ledger["max_role_level"] >= 2 else "参与", 2: "参与"}
    for lvl in (3, 2):
        if lvl > ledger["max_role_level"]:
            for v in ROLE_VERBS[lvl]:
                text = text.replace(v, downgrade[lvl])
    return text


def rewrite_with_audit(resume_text: str, candidate_fn, max_retries: int = 2) -> dict:
    """candidate_fn(attempt, violations) -> 改写稿。违规自纠≤max_retries次，
    仍不过则熔断降级回原文（degraded=True），保证输出永不含已检出虚构。"""
    violations: list = []
    for attempt in range(max_retries + 1):
        candidate = candidate_fn(attempt, violations)
        audit = audit_rewrite(resume_text, candidate)
        if audit["passed"]:
            return {
                "text": candidate,
                "passed": True,
                "attempts": attempt + 1,
                "degraded": False,
                "violations": [],
            }
        violations = audit["violations"]
    return {
        "text": resume_text,
        "passed": True,
        "attempts": max_retries + 1,
        "degraded": True,
        "violations": violations,
        "note": f"自纠{max_retries}次仍违规，熔断降级回原文",
    }


def score_explainable(jd_text: str, resume_text: str) -> dict:
    """四维可解释打分：硬门槛35/语义30/证据25/表达10。"""
    jd = parse_jd(jd_text)
    facts = extract_facts(resume_text)
    resume_skills = set(extract_skills(resume_text))
    must, nice = jd["must_have"], jd["nice_to_have"]
    hit_must = [s for s in must if s in resume_skills]
    miss_must = [s for s in must if s not in resume_skills]
    # 硬门槛：必备技能命中率 ×35；缺失过半封顶 15（门槛性质）
    hard = 35 * len(hit_must) / len(must) if must else 0.0
    gate_capped = bool(must) and len(hit_must) / len(must) < 0.5
    if gate_capped:
        hard = min(hard, 15.0)
    # 语义：全部 JD 技能（必备+加分）命中率 ×30
    all_skills = list(dict.fromkeys(must + nice))
    hit_all = [s for s in all_skills if s in resume_skills]
    semantic = 30 * len(hit_all) / len(all_skills) if all_skills else 0.0
    # 证据：带数字事实数（≤5 满）15 分 + 事实条数（≤8 满）10 分
    quantified = [f for f in facts if f.numbers]
    evidence = 15 * min(len(quantified), 5) / 5 + 10 * min(len(facts), 8) / 8
    # 表达：量化句占比 5 分 + 平均句长适中（15-80字）5 分
    if facts:
        q_ratio = len(quantified) / len(facts)
        avg_len = sum(len(f.text) for f in facts) / len(facts)
        len_score = 5.0 if 15 <= avg_len <= 80 else (2.5 if avg_len < 120 else 0.0)
        expression = 5 * q_ratio + len_score
    else:
        avg_len, expression = 0.0, 0.0
    dims = {
        "hard_gate": {
            "score": round(hard, 1),
            "max": 35,
            "explain": f"必备技能命中{len(hit_must)}/{len(must)}"
            + (f"，缺失{'、'.join(miss_must)}" if miss_must else "")
            + ("；命中率<50%触发门槛封顶15" if gate_capped else ""),
        },
        "semantic": {
            "score": round(semantic, 1),
            "max": 30,
            "explain": f"JD技能总命中{len(hit_all)}/{len(all_skills)}（含加分项）",
        },
        "evidence": {
            "score": round(evidence, 1),
            "max": 25,
            "explain": f"原子事实{len(facts)}条，其中带量化数字{len(quantified)}条",
        },
        "expression": {
            "score": round(expression, 1),
            "max": 10,
            "explain": f"量化句占比{len(quantified)}/{len(facts) if facts else 0}，平均句长{avg_len:.0f}字",
        },
    }
    total = round(sum(d["score"] for d in dims.values()), 1)
    return {
        "total": total,
        "max": 100,
        "dimensions": dims,
        "hit_must": hit_must,
        "miss_must": miss_must,
    }
