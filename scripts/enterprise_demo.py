"""Run the production User Query -> governed Final Output workflow."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    """Execute the real graph with local data and credentialed semantic evaluation."""
    from research_assistant.agents import ResearcherAgent, SupervisorAgent, WriterAgent
    from research_assistant.communication import AgentCommunication
    from research_assistant.evaluation import SemanticJudgeAdapter, evaluate_live_report
    from research_assistant.evaluation.workflow_outputs import OfflineWebProvider
    from research_assistant.graph import create_research_workflow
    from research_assistant.mcp import MCPClient, MCPServer
    from research_assistant.memory import create_agent_memory
    from research_assistant.models import ApprovalResponse, ApprovalStatus
    from research_assistant.observability import configure_observability
    from research_assistant.safety import SafetyAgent
    from research_assistant.text_to_sql import create_text_to_sql_service
    from research_assistant.tools import AgentTools

    query = "Summarize quarterly sales performance and identify the strongest product."
    safety = SafetyAgent()
    memory = create_agent_memory()
    tools = AgentTools(
        web_provider=OfflineWebProvider(),  # type: ignore[arg-type]
        sql_service=create_text_to_sql_service(),
        memory=memory,
        configure_logging=False,
    )
    server = MCPServer.from_config(
        ROOT / "data" / "documents" / "mcp_config.json",
        agent_tools=tools,
        safety_agent=safety,
    )
    mcp_client = MCPClient.connect_in_process(server)
    a2a = AgentCommunication.from_config(
        ROOT / "data" / "documents" / "agent_registry.json"
    )
    for descriptor in a2a.discovery.agents():
        a2a.router.register_handler(
            descriptor.name,
            lambda message: {"accepted_capability": message.capability},
        )
    configure_observability()
    judge = SemanticJudgeAdapter()

    def evaluate_report(query_text: str, report: Any, findings: Any) -> Any:
        contexts = [source.excerpt for source in findings.sources if source.excerpt]
        contexts.extend(result.model_dump_json() for result in findings.sql_results)
        return evaluate_live_report(
            query=query_text,
            answer="\n\n".join(report.sections.values()),
            reference=findings.summary,
            contexts=contexts,
            semantic_judge=judge,
        )

    workflow = create_research_workflow(
        SupervisorAgent(configure_logging=False),
        ResearcherAgent(tools, configure_logging=False),
        WriterAgent(configure_logging=False),
        safety=safety,
        a2a=a2a,
        mcp_client=mcp_client,
        memory=memory,
        report_evaluator=evaluate_report,
        approval_handler=lambda _report: ApprovalResponse(
            status=ApprovalStatus.APPROVED,
            reviewer_id="enterprise-demo-reviewer",
            comments="Approved after semantic quality gate.",
        ),
    )
    result = workflow.invoke(
        {
            "user_query": query,
            "session_id": "enterprise-demo",
            "user_id": "enterprise-demo-user",
        }
    )
    report = result.get("final_report")
    evaluation = result.get("evaluation_report")
    output = {
        "status": "delivered" if report is not None else "blocked",
        "query": query,
        "safety": result.get("safety_decision"),
        "research_status": result.get("research_status"),
        "evaluation_status": result.get("evaluation_status"),
        "evaluation": evaluation,
        "approval": result.get("approval_status"),
        "report": report,
        "a2a_messages": result.get("a2a_messages", []),
        "mcp_tools": [tool.name for tool in mcp_client.discover_tools()],
    }
    print(json.dumps(output, indent=2, default=str))
    return 0 if report is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
