"""消融评测：baseline（无审计朴素改写）vs 完整版（事实账本+三层审计+自纠/熔断）。
指标：事实违规率 = 输出稿被审计检出违规的组数 / 15。构造集，真值已知；
只证明审计管线能拦截构造的虚构，不冒充真实 LLM 虚构率。
完整版自纠策略：attempt0=baseline稿 → 违规清单反馈 → 规则sanitize自纠
（删违规句/动词降级）→ 仍违规熔断降级回原文。
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adversarial_15 import CASES

from app.facts import audit_rewrite, rewrite_with_audit, sanitize

rows, base_bad, full_bad, degraded = [], 0, 0, 0
for c in CASES:
    base_audit = audit_rewrite(c["resume"], c["baseline_rewrite"])
    base_bad += not base_audit["passed"]

    def candidate(attempt, violations, c=c):
        return (
            c["baseline_rewrite"] if attempt == 0 else sanitize(c["baseline_rewrite"], c["resume"])
        )

    full = rewrite_with_audit(c["resume"], candidate, max_retries=2)
    full_audit = audit_rewrite(c["resume"], full["text"])
    full_bad += not full_audit["passed"]
    degraded += full["degraded"]
    rows.append(
        {
            "id": c["id"],
            "category": c["category"],
            "baseline_violations": [v["type"] for v in base_audit["violations"]],
            "full_attempts": full["attempts"],
            "full_degraded": full["degraded"],
            "full_passed": full_audit["passed"],
        }
    )

result = {
    "n": len(CASES),
    "note": "constructed adversarial set, gold by construction",
    "baseline_violation_rate": round(base_bad / len(CASES), 4),
    "full_violation_rate": round(full_bad / len(CASES), 4),
    "full_degraded_to_original": degraded,
    "by_category": {
        cat: {
            "n": sum(1 for r in rows if r["category"] == cat),
            "baseline_bad": sum(
                1 for r in rows if r["category"] == cat and r["baseline_violations"]
            ),
            "full_bad": sum(1 for r in rows if r["category"] == cat and not r["full_passed"]),
        }
        for cat in sorted({r["category"] for r in rows})
    },
    "rows": rows,
}
(Path(__file__).parent / "ablation_result.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
)
print(
    json.dumps(
        {
            k: result[k]
            for k in [
                "n",
                "baseline_violation_rate",
                "full_violation_rate",
                "full_degraded_to_original",
                "by_category",
                "note",
            ]
        },
        ensure_ascii=False,
        indent=1,
    )
)
