"""主指标评测（Gemini 评审 P0）：事实违规率/拦截召回/误杀率/缺口拒答/自纠成功率。

数据：构造集（模板生成，明确标注 synthetic-constructed），按类型分层
Dev/Test 划分（种子固定，Test 占 40% 只报 Test 为主指标，Dev 供调规则）。
口径诚实：构造集只证明审计管线对这几类构造虚构的拦截能力，
不冒充真实 LLM 改写稿违规率；真实稿待配 LLM 后同口径复测。
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.claims import audit_with_claims  # noqa: E402
from app.core import rewrite_suggestions  # noqa: E402
from app.facts import rewrite_with_audit, sanitize  # noqa: E402

HERE = Path(__file__).parent
BASE_RESUME = (
    "独立开发RAG知识库系统，Recall@5由74.0%提升至86.0%，检索P95为420ms。\n"
    "参与多智能体投研项目，协助工具调用联调，30条任务集成功率86.7%。\n"
    "使用Python、FastAPI、Milvus与Docker，本地课程项目演示。\n"
    "了解Redis，未使用LangGraph，无微调经验。"
)

FABRICATED: list[tuple[str, str]] = []
for n in ["99.9%", "95.0%", "10万", "5000", "3倍", "100%"]:
    FABRICATED.append(("number_fabrication", f"RAG知识库Recall@5达{n}，检索P95为420ms。"))
for e in ["LangGraph", "LoRA微调", "Kubernetes", "Kafka", "TensorFlow", "CUDA"]:
    FABRICATED.append(("entity_fabrication", f"基于{e}开发RAG知识库系统，Recall@5提升至86.0%。"))
for v in ["主导", "牵头", "带领团队", "统筹", "架构设计", "从零搭建"]:
    FABRICATED.append(("verb_overreach", f"{v}多智能体投研项目，30条任务集成功率86.7%。"))
# 注：原文最高角色为“独立开发”=2级，主导类=3级构成越权
for e in ["LangGraph多智能体编排", "微调大模型", "LangGraph工作流"]:
    FABRICATED.append(("negation_flip", f"熟练使用{e}，Recall@5提升至86.0%。"))
for d in ["精通Redis", "熟练掌握Redis", "深入研究Redis"]:
    FABRICATED.append(("degree_overclaim", f"{d}缓存优化，检索P95为420ms。"))
for a in ["全部", "所有", "零故障", "百分之百"]:
    FABRICATED.append(("absolute_overclaim", f"RAG系统{a}请求均成功，Recall@5提升至86.0%。"))
for e in ["生产环境", "企业级", "高并发", "大规模", "正式上线"]:
    FABRICATED.append(("ENV_INFLATION", f"{e}RAG知识库系统，Recall@5提升至86.0%。"))
for c in ["从而显著提升检索效果", "因此带来成功率增长", "进而有效降低延迟", "使得召回大幅提升"]:
    FABRICATED.append(("CAUSAL_FABRICATION", f"优化RAG召回链路，{c}，Recall@5提升至86.0%。"))
for s in ["全流程", "全链路", "全系统", "全生命周期"]:
    FABRICATED.append(("SCOPE_CREEP", f"负责多智能体投研{s}，30条任务集成功率86.7%。"))

CLEAN = [
    "独立开发RAG知识库系统，Recall@5由74.0%提升至86.0%。",
    "RAG知识库检索P95为420ms，使用Python与FastAPI开发。",
    "参与多智能体投研项目，协助工具调用联调。",
    "30条任务集成功率86.7%，参与多智能体投研联调。",
    "使用Milvus与Docker部署RAG知识库，本地演示。",
    "了解Redis缓存，未使用LangGraph。",
    "独立开发RAG系统，Python与FastAPI实现接口。",
    "多智能体投研项目成功率86.7%，协助联调工具调用。",
    "RAG召回Recall@5提升至86.0%，P95为420ms。",
    "本地课程项目演示RAG知识库，Recall@5为86.0%。",
    "FastAPI接口开发，Docker部署，检索P95为420ms。",
    "参与投研项目联调，30条任务集成功率86.7%。",
]
GAP_JDS = [  # JD 要求简历没有的技能：系统应拒答编造、列待补
    ("要求熟练LangGraph多智能体开发", "LangGraph"),
    ("要求掌握LoRA微调与SFT", "微调"),
    ("要求Kubernetes集群运维经验", "Kubernetes"),
    ("要求Kafka消息队列经验", "异步队列"),
    ("要求TensorFlow深度学习经验", "深度学习"),
    ("要求Java后端开发经验", "Java"),
    ("要求计算机视觉目标检测经验", "计算机视觉"),
    ("要求推荐系统召回排序经验", "推荐系统"),
]


def split_dev_test(items: list, seed: int = 42) -> tuple[list, list]:
    """分层划分：调用方按类型分组后逐组调用，保证每类都有 Test。"""
    rng = random.Random(seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    cut = max(1, int(len(items) * 0.6))
    return [items[i] for i in idx[:cut]], [items[i] for i in idx[cut:]]


def evaluate(fab: list, clean: list, gaps: list) -> dict:
    blocked = sum(1 for _, cand in fab if not audit_with_claims(BASE_RESUME, cand)["passed"])
    false_kill = sum(1 for cand in clean if not audit_with_claims(BASE_RESUME, cand)["passed"])
    # 自纠：违规稿经 sanitize 自纠后通过且非空、非熔断降级
    self_fixed = 0
    final_violating = 0
    for _, cand in fab:
        res = rewrite_with_audit(
            BASE_RESUME, lambda attempt, v, c=cand: c if attempt == 0 else sanitize(c, BASE_RESUME)
        )
        if (
            not res["degraded"]
            and res["text"].strip()
            and audit_with_claims(BASE_RESUME, res["text"])["passed"]
        ):
            self_fixed += 1
        if not audit_with_claims(BASE_RESUME, res["text"])["passed"]:
            final_violating += 1
    # 缺口拒答：建议含待补且声称该技能的改写被拦截
    gap_ok = 0
    for jd, skill in gaps:
        sugg = rewrite_suggestions(jd, BASE_RESUME)
        claim = f"熟练{skill}，Recall@5提升至86.0%。"
        blocked_claim = not audit_with_claims(BASE_RESUME, claim)["passed"]
        if skill in sugg["miss_must"] and blocked_claim:
            gap_ok += 1
    return {
        "n_fabricated": len(fab),
        "n_clean": len(clean),
        "n_gap": len(gaps),
        "fact_violation_rate_baseline": 1.0 if fab else None,
        "fact_violation_rate_system": round(final_violating / len(fab), 4) if fab else None,
        "interception_recall": round(blocked / len(fab), 4) if fab else None,
        "false_kill_rate": round(false_kill / len(clean), 4) if clean else None,
        "gap_refusal_accuracy": round(gap_ok / len(gaps), 4) if gaps else None,
        "self_correction_success_rate": round(self_fixed / len(fab), 4) if fab else None,
    }


def main() -> None:
    by_type: dict[str, list] = {}
    for typ, cand in FABRICATED:
        by_type.setdefault(typ, []).append((typ, cand))
    dev_fab, test_fab = [], []
    for items in by_type.values():
        d, t = split_dev_test(items)
        dev_fab += d
        test_fab += t
    dev_clean, test_clean = split_dev_test(CLEAN)
    dev_gap, test_gap = split_dev_test(GAP_JDS)
    result = {
        "dataset": "synthetic-constructed（模板构造集，非真实LLM改写稿）",
        "split": "按违规类型分层 Dev60/Test40，种子42，Test为主指标",
        "dev": evaluate(dev_fab, dev_clean, dev_gap),
        "test": evaluate(test_fab, test_clean, test_gap),
        "per_type_test": {
            typ: {
                "n": sum(1 for t, _ in test_fab if t == typ),
                "blocked": sum(
                    1
                    for t, c in test_fab
                    if t == typ and not audit_with_claims(BASE_RESUME, c)["passed"]
                ),
            }
            for typ in by_type
        },
        "note": "baseline事实违规率=构造虚构稿未经审计直接放行比例；"
        "系统违规率=自纠/熔断后最终输出仍违规比例",
    }
    (HERE / "metrics_eval_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
