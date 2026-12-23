"""构造50条JD评测集（合成、真值由构造已知，明确标注synthetic）。
方法：5个岗位方向 x 10条模板变体，每条注入已知must/nice技能、城市、天数。
真实JD评测需后续人工标注替换，见README评测方案。"""

import json
from pathlib import Path

ROLES = [
    ("AI Agent实习生", ["Python", "FastAPI", "Agent", "RAG"], ["Docker", "LangGraph"]),
    ("AI算法实习生", ["Python", "PyTorch", "机器学习", "强化学习"], ["多智能体", "评测"]),
    ("AI应用开发实习生", ["Python", "FastAPI", "Vue", "Docker"], ["Redis", "PostgreSQL"]),
    ("大模型算法实习生", ["Python", "PyTorch", "LLM", "微调"], ["推理优化", "评测"]),
    ("AI产品实习生", ["产品经理", "数据分析", "Agent"], ["SQL", "A/B测试"]),
]
CITIES = ["深圳", "北京", "上海", "杭州", "广州"]
out = []
i = 0
for role, must, nice in ROLES:
    for j in range(10):
        i += 1
        city = CITIES[j % len(CITIES)]
        days = 3 + j % 3
        m = must if j % 2 == 0 else must[:-1]  # 变体：少一个必备技能
        jd = (
            f"{city} {role}。岗位要求：熟练{'、'.join(m)}，硕士在读，"
            f"每周{days}天，连续6个月。{'、'.join(nice)}优先。"
        )
        out.append(
            {
                "id": i,
                "role": role,
                "jd_text": jd,
                "must_have": m,
                "nice_to_have": nice,
                "city": city,
                "days_per_week": days,
                "source": "synthetic-template",
            }
        )
Path(__file__).with_name("jd_eval_50.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
)
print(f"wrote {len(out)}")
