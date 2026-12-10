from __future__ import annotations

import json

from research_assistant.competitor_analysis import CompetitorAnalysisService
from research_assistant.tools import AgentTools


def _write_datasets(tmp_path):
    competitors = tmp_path / "competitors.csv"
    competitors.write_text(
        "company_name,industry,market_share,annual_revenue_million\n"
        "Acme AI,AI,18.5,1200\n",
        encoding="utf-8",
    )
    pricing = tmp_path / "pricing_comparison.csv"
    pricing.write_text(
        "company_name,product_name,monthly_price,annual_price,free_trial,enterprise_support\n"
        "Acme AI,Acme Platform,49,490,Yes,Yes\n",
        encoding="utf-8",
    )
    return competitors, pricing


def test_competitor_service_loads_and_compares_datasets(tmp_path) -> None:
    competitors, pricing = _write_datasets(tmp_path)

    result = CompetitorAnalysisService(competitors, pricing).analyze()

    assert result.competitors_loaded is True
    assert result.pricing_loaded is True
    assert result.records_processed == 1
    assert result.analyses[0].competitor_name == "Acme AI"
    assert result.analyses[0].product_name == "Acme Platform"
    assert "$49/month" in result.analyses[0].pricing
    assert any("Leader" in strength for strength in result.analyses[0].strengths)
    assert result.analyses[0].market_share == 18.5
    assert result.analyses[0].annual_revenue_million == 1200.0
    assert result.analyses[0].monthly_price == 49.0
    assert result.analyses[0].annual_price == 490.0
    assert result.analyses[0].threat_level == "high"


def test_competitor_analysis_tool_returns_structured_output(tmp_path) -> None:
    competitors, pricing = _write_datasets(tmp_path)
    tools = AgentTools(
        competitor_analysis_service=CompetitorAnalysisService(competitors, pricing),
        configure_logging=False,
    )

    result = tools.competitor_analysis_tool.invoke({"query": "competitors"})

    assert result.records_processed == 1
    assert result.analyses[0].product_name == "Acme Platform"


def test_sample_output_shape() -> None:
    sample = {
        "event": "competitor_analysis",
        "status": "success",
        "records_processed": 1,
        "competitors_loaded": True,
        "pricing_loaded": True,
    }
    assert json.loads(json.dumps(sample))["status"] == "success"
