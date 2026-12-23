"""评测：技能抽取P/R/F1 + 城市/天数准确率。数字由本脚本实跑产出。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.core import parse_jd

data = json.loads((Path(__file__).parent / "jd_eval_50.json").read_text(encoding="utf-8"))
tp = fp = fn = city_ok = days_ok = 0
for d in data:
    p = parse_jd(d["jd_text"])
    pred, gold = set(p["must_have"]), set(d["must_have"])
    tp += len(pred & gold)
    fp += len(pred - gold)
    fn += len(gold - pred)
    city_ok += p["city"] == d["city"]
    days_ok += p["days_per_week"] == d["days_per_week"]
prec = tp / (tp + fp) if tp + fp else 0
rec = tp / (tp + fn) if tp + fn else 0
f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
print(
    json.dumps(
        {
            "n": len(data),
            "skill_precision": round(prec, 4),
            "skill_recall": round(rec, 4),
            "skill_f1": round(f1, 4),
            "city_acc": round(city_ok / len(data), 4),
            "days_acc": round(days_ok / len(data), 4),
            "note": "synthetic JD set, gold by construction",
        },
        ensure_ascii=False,
        indent=1,
    )
)
