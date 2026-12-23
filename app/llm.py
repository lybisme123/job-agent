"""Optional LLM enhancement via OpenAI-compatible API.
Config via env: LLM_API_KEY, LLM_BASE_URL (default OpenAI), LLM_MODEL.
Without a key, callers fall back to rule-based results (mode='rule').
"""

import json
import os
import urllib.request


def llm_available() -> bool:
    return bool(os.environ.get("LLM_API_KEY"))


def llm_suggest(jd_text: str, resume_text: str) -> dict | None:
    if not llm_available():
        return None
    base = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    prompt = (
        "你是求职顾问。只依据简历真实内容，针对JD给5条简历改写建议，"
        '禁止虚构经历或数字，缺失技能列为待补清单。输出JSON: {"suggestions":[...],"to_learn":[...]}\n'
        f"JD:\n{jd_text[:4000]}\n\n简历:\n{resume_text[:4000]}"
    )
    body = json.dumps(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2}
    ).encode()
    req = urllib.request.Request(
        base + "/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['LLM_API_KEY']}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
        content = data["choices"][0]["message"]["content"]
        return json.loads(content[content.find("{") : content.rfind("}") + 1])
    except Exception as e:  # degrade to rules, surface reason
        return {"error": str(e)}
