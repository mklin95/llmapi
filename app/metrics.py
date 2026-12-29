"""Prometheus metrics. They contain counts and timings, never request content."""

from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from app.limiter import Limiter

TIME_BUCKETS = (0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120, 180)
SPEED_BUCKETS = (5, 10, 20, 30, 40, 50, 60, 70, 80, 100)


class Metrics:
    def __init__(self, limiter: Limiter) -> None:
        # A separate registry per app keeps tests independent of each other.
        self.registry = CollectorRegistry()

        def gauge(name: str, text: str) -> Gauge:
            return Gauge(name, text, registry=self.registry)

        def histogram(name: str, text: str, buckets: tuple[float, ...]) -> Histogram:
            return Histogram(name, text, buckets=buckets, registry=self.registry)

        # Gauges are read from the limiter whenever /metrics is requested.
        gauge(
            "llmapi_active_generations", "Requests holding a generation slot."
        ).set_function(lambda: limiter.active)
        gauge("llmapi_queued_requests", "Requests waiting for a slot.").set_function(
            lambda: limiter.waiting
        )

        self._requests = Counter(
            "llmapi_requests",
            "Finished requests. The error label is empty on success.",
            ["path", "status", "error"],
            registry=self.registry,
        )
        self._tokens = Counter(
            "llmapi_tokens",
            "Tokens of completed replies.",
            ["type"],
            registry=self.registry,
        )
        self._duration = histogram(
            "llmapi_chat_duration_seconds",
            "Total time of successful chat requests, including queueing.",
            TIME_BUCKETS,
        )
        self._queue = histogram(
            "llmapi_queue_seconds",
            "Time that requests waited before getting a slot.",
            TIME_BUCKETS,
        )
        self._first_token = histogram(
            "llmapi_first_token_seconds",
            "Time from getting a slot to the first text.",
            TIME_BUCKETS,
        )
        self._speed = histogram(
            "llmapi_generation_tokens_per_second",
            "Generation speed of completed replies.",
            SPEED_BUCKETS,
        )

    def observe(self, record: dict[str, Any], route: str) -> None:
        """Add one finished request, using the same record as the request log."""
        error = record.get("error", "cancelled" if record.get("cancelled") else "")
        self._requests.labels(route, str(record["status"] or 500), error).inc()

        if "queue_s" in record:
            self._queue.observe(record["queue_s"])
        if "first_token_s" in record:
            self._first_token.observe(record["first_token_s"])
        if "completion_tokens" in record:
            self._tokens.labels("prompt").inc(record["prompt_tokens"])
            self._tokens.labels("completion").inc(record["completion_tokens"])
            if record["tokens_per_s"]:
                self._speed.observe(record["tokens_per_s"])
            if not error:
                self._duration.observe(record["duration_s"])
