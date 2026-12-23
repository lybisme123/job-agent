"""演示数据：一键填充示例 JD/简历/改写稿与示例台账（全部标注“示例”，非真实投递）。"""

DEMO_JD = """深圳 AI Agent 开发实习生，300-400元/天
岗位职责：参与智能客服 Agent 与内部运营助手开发，把业务场景拆成可执行流程，开发 Agent 和多轮工作流，处理信息提取、缺参追问、结构化输出和任务状态。
任职要求：熟练掌握 Python、FastAPI，掌握 RAG 与 Agent 开发，具备结构化输出与 Schema 校验经验；熟悉 Docker、Redis 优先，有 LangGraph 多智能体经验加分。
每周4天，连续6个月，硕士在读。"""

DEMO_RESUME = """深圳大学人工智能硕士在读，研究方向强化学习与多智能体。
独立开发多智能体投研系统：规划、检索、分析、汇总多角色编排，Schema校验合规率96.7%，30条固定任务集端到端成功率由63.3%提升至86.7%。
独立开发混合召回RAG知识库：Milvus与Neo4j双路召回，RRF融合与BGE-Reranker精排，100条评测集Recall@5由74.0%提升至86.0%，检索P95 420ms。
后端工程：Python、FastAPI异步接口与SSE流式输出，Redis/ARQ异步队列，PostgreSQL状态机，Docker Compose部署，50项pytest用例全量通过。"""

# 故意含虚构的演示改写稿：新数字 99.9%/10万、未做过的 LangGraph/LoRA、动词越权“主导”
DEMO_REWRITE_BAD = """主导智能客服Agent架构设计，基于LangGraph多智能体编排与LoRA微调，Schema校验合规率提升至99.9%，支撑10万级并发，检索P95 420ms。"""

DEMO_APPLICATIONS = [
    {
        "company": "示例·云启智能",
        "role": "AI Agent开发实习生",
        "city": "深圳",
        "channel": "官网",
        "status": "面试中",
        "score": 86.0,
    },
    {
        "company": "示例·星野科技",
        "role": "大模型应用实习生",
        "city": "深圳",
        "channel": "Boss直聘",
        "status": "已投递",
        "score": 78.5,
    },
    {
        "company": "示例·澜舟数据",
        "role": "RAG算法实习生",
        "city": "杭州",
        "channel": "实习僧",
        "status": "待投递",
        "score": 72.0,
    },
    {
        "company": "示例·衡石金融",
        "role": "AI产品实习生",
        "city": "深圳",
        "channel": "官网",
        "status": "已结束",
        "score": 64.0,
    },
]


def demo_payload() -> dict:
    return {
        "jd_text": DEMO_JD,
        "resume_text": DEMO_RESUME,
        "rewrite_candidate": DEMO_REWRITE_BAD,
        "applications": DEMO_APPLICATIONS,
        "note": "示例数据，非真实投递记录",
    }
