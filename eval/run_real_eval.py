"""真实 JD 评测：must 技能抽取 P/R/F1 + 城市/天数准确率 + 逐条失败归因。
数字由本脚本实跑产出，结果写 eval/real_eval_result.json。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.core import match_resume, parse_jd

HERE = Path(__file__).parent
data = json.loads((HERE / "real_jd.json").read_text(encoding="utf-8"))
# 匹配评测用简历：与演示一致的真实技能面（无 LangGraph/LoRA 等未做技能）
RESUME = (
    "深圳大学人工智能硕士，强化学习与多智能体研究。Python、PyTorch、FastAPI、"
    "RAG混合检索、Agent多智能体编排、Milvus、Neo4j、Redis、PostgreSQL、"
    "Docker、Git、Linux、SQL、评测、数据分析、pytest单元测试。"
)

tp = fp = fn = city_ok = city_n = days_ok = days_n = 0
failures, scores = [], []
for d in data:
    p = parse_jd(d["jd_text"])
    pred, gold = set(p["must_have"]), set(d["must_have"])
    tp += len(pred & gold)
    fp += len(pred - gold)
    fn += len(gold - pred)
    if d["city"]:
        city_n += 1
        city_ok += p["city"] == d["city"]
    if d["days_per_week"]:
        days_n += 1
        days_ok += p["days_per_week"] == d["days_per_week"]
    m = match_resume(d["jd_text"], RESUME)
    scores.append({"role": d["role"], "match_score": m["score"], "miss_must": m["miss_must"]})
    if (
        pred != gold
        or (d["city"] and p["city"] != d["city"])
        or (d["days_per_week"] and p["days_per_week"] != d["days_per_week"])
    ):
        failures.append(
            {
                "role": d["role"],
                "false_positive": sorted(pred - gold),
                "false_negative": sorted(gold - pred),
                "pred_city": p["city"],
                "gold_city": d["city"],
                "pred_days": p["days_per_week"],
                "gold_days": d["days_per_week"],
            }
        )
prec = tp / (tp + fp) if tp + fp else 0
rec = tp / (tp + fn) if tp + fn else 0
f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
result = {
    "n": len(data),
    "must_skill_precision": round(prec, 4),
    "must_skill_recall": round(rec, 4),
    "must_skill_f1": round(f1, 4),
    "city_acc": round(city_ok / city_n, 4) if city_n else None,
    "days_acc": round(days_ok / days_n, 4) if days_n else None,
    "match_scores": scores,
    "failures": failures,
    "note": "真实岗位台账记录要求文本（摘要转录）人工标注，非官网全文；"
    "匹配分用固定技能面简历，仅测管线区分度",
}
(HERE / "real_eval_result.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False, indent=1))
