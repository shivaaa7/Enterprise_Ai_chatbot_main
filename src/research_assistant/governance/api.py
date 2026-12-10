"""Small dependency-injected governance API facade."""

from __future__ import annotations

from research_assistant.observability.schemas import (
    GovernanceDashboard,
    GovernanceEventQuery,
    ObservabilityEvent,
    ObservabilityEventType,
)
from research_assistant.observability.service import ObservabilityService


class GovernanceAPI:
    """Read-only API surface for dashboard and audit consumers."""

    def __init__(self, observability: ObservabilityService) -> None:
        self.observability = observability

    def get_dashboard(self) -> GovernanceDashboard:
        return self.observability.dashboard(
            langsmith_enabled=bool(
                getattr(self.observability.publisher, "enabled", False)
            )
        )

    def record_event(self, event: ObservabilityEvent) -> ObservabilityEvent:
        """Record a validated event for audit and dashboard projections."""
        return self.observability.record(event)

    def list_events(
        self,
        event_type: ObservabilityEventType | None = None,
        *,
        query: GovernanceEventQuery | None = None,
    ) -> tuple[ObservabilityEvent, ...]:
        resolved = query or GovernanceEventQuery(event_type=event_type)
        events = self.observability.events(resolved.event_type)
        if resolved.actor is not None:
            events = tuple(event for event in events if event.actor == resolved.actor)
        if resolved.success is not None:
            events = tuple(event for event in events if event.success is resolved.success)
        if resolved.newest_first:
            events = tuple(reversed(events))
        return events[: resolved.limit]


__all__ = ["GovernanceAPI"]
