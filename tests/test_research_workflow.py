import asyncio
from types import SimpleNamespace

import pytest
from shared.eventbus.events import EventEnvelope

from fxtrading.workflows.research import (
    AGENT, COMPLETED, REQUESTED, ResearchAgent, research_request,
)


def test_request_round_trip():
    event = research_request(" eurusd ")
    restored = EventEnvelope.model_validate_json(event.model_dump_json())
    assert restored.event_type == REQUESTED
    assert restored.payload == {"pair": "EURUSD"}
    assert restored.event_id == event.event_id


@pytest.mark.parametrize("pair", ["", "EUR/USD", "123456"])
def test_invalid_pair(pair):
    with pytest.raises(ValueError):
        research_request(pair)


def test_research_handler():
    async def run():
        agent = ResearchAgent(SimpleNamespace(redis=object()), object())
        request = research_request("EURUSD")
        result, = await agent.handle_event(request)
        assert result.event_type == COMPLETED
        assert result.source_agent == AGENT
        assert result.correlation_id == request.correlation_id
        assert result.causation_id == request.event_id
        assert result.payload["analysis_performed"] is False

    asyncio.run(run())
