"""执行模式的唯一分派入口；生产默认 strict，其余模式保留独立实验用途。"""

import os


def make_agent_workflow(service, model=None):
    mode = service.settings.agent_mode
    if mode == "crag":
        from invest_rag.core.corrective import CorrectiveWorkflow

        return CorrectiveWorkflow(service, model)
    if mode == "multi":
        from invest_rag.core.multi_agent import MultiToolWorkflow

        return MultiToolWorkflow(service, model)
    if mode != "strict":
        raise ValueError("未知执行模式")
    if os.getenv("RAG_COMBINED_GENERATION", "true").lower() == "true":
        from invest_rag.core.combined import CombinedAgentWorkflow

        return CombinedAgentWorkflow(service, model)
    from invest_rag.core.agent import AgentWorkflow

    return AgentWorkflow(service, model)
