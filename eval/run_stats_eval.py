"""统计评测（v0.4）：Bootstrap 置信区间 + Spearman 排序 + 语义消融。

- Bootstrap：以 JD 为重采样单位（n=32，有放回，B=2000，种子固定），
  给 must 技能抽取 P/R/F1 的 95% 百分位区间，避免只报点估计。
- Spearman：系统匹配分 vs 人工 gold_fit 相关性等级（0-3）的秩相关，
  测“排序对不对”，不只是分数区分度。
- 消融：规则匹配分（技能命中）vs BM25 vs TF-IDF vs RRF 混合语义分
  vs 规则+混合融合，各自与 gold_fit 的 Spearman。
数字全部实跑产出，写 eval/stats_eval_result.json。
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.core import match_resume, parse_jd  # noqa: E402
from app.retrieval import semantic_similarity  # noqa: E402

HERE = Path(__file__).parent
RESUME = (
    "深圳大学人工智能硕士，强化学习与多智能体研究。Python、PyTorch、FastAPI、"
    "RAG混合检索、Agent多智能体编排、Milvus、Neo4j、Redis、PostgreSQL、"
    "Docker、Git、Linux、SQL、评测、数据分析、pytest单元测试、Vue、"
    "机器学习、深度学习、金融科技量化交易。"
)


def ranks(xs: list[float]) -> list[float]:
    """平均秩（并列取均值），Spearman 标准处理。"""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(xs: list[float], ys: list[float]) -> float:
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return round(num / den, 4) if den else 0.0


_PRED_CACHE: dict[int, set] = {}


def _pred(d: dict) -> set:
    if id(d) not in _PRED_CACHE:
        _PRED_CACHE[id(d)] = set(parse_jd(d["jd_text"])["must_have"])
    return _PRED_CACHE[id(d)]


def prf(rows: list[dict]) -> tuple[float, float, float]:
    tp = fp = fn = 0
    for d in rows:
        pred = _pred(d)
        gold = set(d["must_have"])
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def bootstrap_ci(data: list[dict], b: int = 2000, seed: int = 42) -> dict:
    rng = random.Random(seed)
    samples = {"precision": [], "recall": [], "f1": []}
    for _ in range(b):
        rows = [data[rng.randrange(len(data))] for _ in data]
        p, r, f = prf(rows)
        samples["precision"].append(p)
        samples["recall"].append(r)
        samples["f1"].append(f)
    out = {}
    for k, vals in samples.items():
        vals.sort()
        out[k] = {
            "ci95_low": round(vals[int(0.025 * b)], 4),
            "ci95_high": round(vals[int(0.975 * b) - 1], 4),
        }
    return out


def main() -> None:
    data = json.loads((HERE / "real_jd.json").read_text(encoding="utf-8"))
    p, r, f = prf(data)
    gold = [d["gold_fit"] for d in data]
    rule = [match_resume(d["jd_text"], RESUME)["score"] for d in data]
    sem = {
        m: [semantic_similarity(d["jd_text"], RESUME, m) * 100 for d in data]
        for m in ("bm25", "tfidf", "hybrid")
    }
    fused = [0.7 * a + 0.3 * b for a, b in zip(rule, sem["hybrid"], strict=True)]
    ablation = {
        "rule_only": spearman(rule, gold),
        "bm25_only": spearman(sem["bm25"], gold),
        "tfidf_only": spearman(sem["tfidf"], gold),
        "hybrid_rrf_only": spearman(sem["hybrid"], gold),
        "rule70_hybrid30": spearman(fused, gold),
    }
    # Spearman 的 Bootstrap 区间（同样以 JD 为单位重采样）
    rng = random.Random(7)
    boot = []
    for _ in range(2000):
        idx = [rng.randrange(len(data)) for _ in data]
        boot.append(spearman([fused[i] for i in idx], [gold[i] for i in idx]))
    boot.sort()
    result = {
        "n": len(data),
        "must_skill": {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f, 4),
            "bootstrap95": bootstrap_ci(data),
        },
        "spearman_vs_gold_fit": ablation,
        "spearman_fused_bootstrap95": {
            "ci95_low": round(boot[int(0.025 * 2000)], 4),
            "ci95_high": round(boot[int(0.975 * 2000) - 1], 4),
        },
        "per_jd": [
            {
                "role": d["role"],
                "gold_fit": d["gold_fit"],
                "rule_score": rule[i],
                "hybrid_semantic": round(sem["hybrid"][i], 1),
                "fused": round(fused[i], 1),
            }
            for i, d in enumerate(data)
        ],
        "note": "32条真实岗位台账记录文本人工标注（单人标注+第二遍自检，"
        "见ANNOTATION.md）；gold_fit为人工相关性等级0-3；"
        "Bootstrap以JD为重采样单位B=2000种子固定；"
        "语义分为BM25+TF-IDF词面混合召回，非神经embedding",
    }
    (HERE / "stats_eval_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("n", "must_skill", "spearman_vs_gold_fit", "spearman_fused_bootstrap95")
            },
            ensure_ascii=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
