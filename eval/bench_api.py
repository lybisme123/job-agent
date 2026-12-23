"""接口性能压测：TestClient 进程内调用，测各接口 P50/P95/P99 延迟。

口径：进程内 ASGI 调用（无网络栈），反映应用层处理延迟下限；
真实部署延迟另加网络 RTT。结果写 eval/bench_result.json。
"""

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient  # noqa: E402

from app.demo import demo_payload  # noqa: E402
from app.main import app  # noqa: E402

HERE = Path(__file__).parent
N = 200


def bench(client: TestClient, name: str, fn) -> dict:
    fn()  # 预热
    lat = []
    for _ in range(N):
        t0 = time.perf_counter()
        fn()
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    return {
        "endpoint": name,
        "n": N,
        "p50_ms": round(statistics.median(lat), 2),
        "p95_ms": round(lat[int(0.95 * N) - 1], 2),
        "p99_ms": round(lat[int(0.99 * N) - 1], 2),
        "mean_ms": round(statistics.mean(lat), 2),
    }


def main() -> None:
    client = TestClient(app)
    d = demo_payload()
    match = {"jd_text": d["jd_text"], "resume_text": d["resume_text"]}
    audit = {
        "resume_text": d["resume_text"],
        "candidate_text": d["rewrite_candidate"],
        "jd_text": d["jd_text"],
    }
    results = [
        bench(client, "GET /api/health", lambda: client.get("/api/health")),
        bench(
            client,
            "POST /api/parse-jd",
            lambda: client.post("/api/parse-jd", json={"jd_text": d["jd_text"]}),
        ),
        bench(client, "POST /api/match", lambda: client.post("/api/match", json=match)),
        bench(
            client,
            "POST /api/facts",
            lambda: client.post("/api/facts", json={"resume_text": d["resume_text"]}),
        ),
        bench(
            client, "POST /api/rewrite-audit", lambda: client.post("/api/rewrite-audit", json=audit)
        ),
        bench(client, "POST /api/semantic", lambda: client.post("/api/semantic", json=match)),
        bench(client, "GET /api/applications", lambda: client.get("/api/applications")),
    ]
    out = {"n_per_endpoint": N, "mode": "in-process ASGI (no network)", "results": results}
    (HERE / "bench_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    for r in results:
        print(
            f"{r['endpoint']:28s} p50={r['p50_ms']:7.2f}ms "
            f"p95={r['p95_ms']:7.2f}ms p99={r['p99_ms']:7.2f}ms"
        )


if __name__ == "__main__":
    main()
