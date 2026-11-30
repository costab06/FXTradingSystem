"""Minimal research event contract and OAF agent."""

from shared.agent import BaseAgent
from shared.eventbus.events import EventEnvelope

REQUESTED = "fx.research.requested"
COMPLETED = "fx.research.completed"
STREAM = "fxtrading.events"
AGENT = "fx-research"


def research_request(pair: str) -> EventEnvelope:
    pair = pair.strip().upper()
    if len(pair) != 6 or not pair.isascii() or not pair.isalpha():
        raise ValueError("Expected a six-letter FX pair, e.g. EURUSD")
    return EventEnvelope(
        event_type=REQUESTED,
        source_agent="fx-cli",
        payload={"pair": pair},
    )


class ResearchAgent(BaseAgent):
    """Scaffold only: acknowledges a research request without trading."""

    def __init__(self, event_bus, correlation_registry):
        super().__init__(
            name=AGENT,
            event_bus=event_bus,
            correlation_registry=correlation_registry,
            subscribed_event_types={REQUESTED},
            stream=STREAM,
            dlq_stream="fxtrading.events.dlq",
            completion_event_type=COMPLETED,
        )

    async def handle_event(self, event: EventEnvelope):
        if event.event_type != REQUESTED or not isinstance(event.payload, dict):
            raise ValueError("Invalid research request")
        pair = research_request(event.payload["pair"]).payload["pair"]
        return [
            EventEnvelope(
                event_type=COMPLETED,
                source_agent=AGENT,
                correlation_id=event.correlation_id,
                causation_id=event.event_id,
                payload={"pair": pair, "status": "scaffold", "analysis_performed": False},
            )
        ]
