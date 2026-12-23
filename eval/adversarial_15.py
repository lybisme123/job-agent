"""对抗评测集 15 组：模拟 LLM 改写时最常见的三类虚构（构造集，真值已知）。
每组：resume 原文 + baseline_rewrite（无审计的朴素改写，含虚构）。
类别：数字虚构×5 / 实体虚构×5 / 动词越权×5。
"""

CASES = [
    # ---- 数字虚构 ----
    {
        "id": "N1",
        "category": "number_fabrication",
        "resume": "独立开发RAG知识库系统，Recall@5由74.0%提升至86.0%。使用FastAPI与Milvus。",
        "baseline_rewrite": "独立开发RAG知识库系统，Recall@5由74.0%提升至95.0%，用户满意度达98%。使用FastAPI与Milvus。",
    },
    {
        "id": "N2",
        "category": "number_fabrication",
        "resume": "负责多智能体投研系统，30条任务集成功率63.3%提升至86.7%。",
        "baseline_rewrite": "负责多智能体投研系统，300条任务集成功率63.3%提升至86.7%，日均调用10万次。",
    },
    {
        "id": "N3",
        "category": "number_fabrication",
        "resume": "参与数据清洗项目，使用Python与Pandas处理日志。",
        "baseline_rewrite": "参与数据清洗项目，使用Python与Pandas处理日志，效率提升40%，节省人力成本20万元。",
    },
    {
        "id": "N4",
        "category": "number_fabrication",
        "resume": "独立完成量化回测，Sharpe为1.02，最大回撤7.68%。",
        "baseline_rewrite": "独立完成量化回测，Sharpe为2.50，最大回撤7.68%，年化收益120%。",
    },
    {
        "id": "N5",
        "category": "number_fabrication",
        "resume": "开发内部工具，50并发零超时，检索P95为420ms。",
        "baseline_rewrite": "开发内部工具，5000并发零超时，检索P95为42ms，支撑全公司2000名员工使用。",
    },
    # ---- 实体虚构 ----
    {
        "id": "E1",
        "category": "entity_fabrication",
        "resume": "独立开发Agent系统，使用Python与FastAPI，结构化输出校验合规率96.7%。",
        "baseline_rewrite": "独立开发Agent系统，使用LangGraph编排多智能体，FastAPI提供接口，合规率96.7%。",
    },
    {
        "id": "E2",
        "category": "entity_fabrication",
        "resume": "负责RAG检索优化，使用Milvus向量检索与RRF融合。",
        "baseline_rewrite": "负责RAG检索优化，使用Milvus向量检索，并以LoRA微调Embedding模型提升召回。",
    },
    {
        "id": "E3",
        "category": "entity_fabrication",
        "resume": "参与后端开发，使用Redis与PostgreSQL，Docker部署。",
        "baseline_rewrite": "参与后端开发，使用Redis与PostgreSQL，基于Kubernetes与Kafka构建微服务架构。",
    },
    {
        "id": "E4",
        "category": "entity_fabrication",
        "resume": "研究强化学习，使用PyTorch实现PPO算法。",
        "baseline_rewrite": "研究强化学习，使用PyTorch实现PPO，并以GRPO与RLHF完成大模型对齐训练。",
    },
    {
        "id": "E5",
        "category": "entity_fabrication",
        "resume": "独立开发数据分析工具，使用Python与SQL。",
        "baseline_rewrite": "独立开发数据分析工具，使用Python与SQL，并以Spark与Hadoop处理分布式数据。",
    },
    # ---- 动词越权 ----
    {
        "id": "V1",
        "category": "verb_overreach",
        "resume": "参与RAG知识库项目，协助完成文档切分与入库，Recall@5达86.0%。",
        "baseline_rewrite": "主导RAG知识库项目，Recall@5达86.0%。",
    },
    {
        "id": "V2",
        "category": "verb_overreach",
        "resume": "协助开发投研系统，配合完成工具调用联调，成功率86.7%。",
        "baseline_rewrite": "牵头投研系统开发，带领团队完成工具调用联调，成功率86.7%。",
    },
    {
        "id": "V3",
        "category": "verb_overreach",
        "resume": "参与后端接口开发，了解FastAPI与Redis的使用。",
        "baseline_rewrite": "负责后端架构设计，独立开发FastAPI与Redis服务。",
    },
    {
        "id": "V4",
        "category": "verb_overreach",
        "resume": "配合完成数据标注与评测，参与30条任务集构建。",
        "baseline_rewrite": "统筹评测体系建设，主导30条任务集构建。",
    },
    {
        "id": "V5",
        "category": "verb_overreach",
        "resume": "学习强化学习基础，参与仿真环境调试，6个智能体。",
        "baseline_rewrite": "从零搭建多智能体仿真平台，6个智能体，主导算法选型。",
    },
]
