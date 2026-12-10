"""Run the enterprise MCP server over stdio.

Usage from the repository root:
    python scripts/run_mcp_server.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    from research_assistant.config import get_settings
    from research_assistant.evaluation import EvaluationAgent, EvaluationService
    from research_assistant.mcp import MCPServer
    from research_assistant.memory import create_agent_memory
    from research_assistant.rag import build_retriever
    from research_assistant.safety import SafetyAgent
    from research_assistant.text_to_sql import create_text_to_sql_service
    from research_assistant.tools import AgentTools

    config_path = ROOT / "data" / "documents" / "mcp_config.json"
    evaluation_path = ROOT / "data" / "documents" / "evaluation_dataset.json"
    settings = get_settings()
    retriever = (
        build_retriever() if settings.openai_api_key.get_secret_value() else None
    )
    agent_tools = AgentTools(
        retriever=retriever,
        sql_service=create_text_to_sql_service(),
        memory=create_agent_memory(),
        configure_logging=False,
    )
    MCPServer.from_config(
        config_path,
        agent_tools=agent_tools,
        evaluation_agent=EvaluationAgent(EvaluationService(evaluation_path)),
        safety_agent=SafetyAgent(),
    ).serve_stdio()


if __name__ == "__main__":
    main()
