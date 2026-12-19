import time


class _RecordingResponses:
    def __init__(self, owner):
        self._owner = owner

    def parse(self, **kwargs):
        start = time.perf_counter()
        response = self._owner._client.responses.parse(**kwargs)
        seconds = time.perf_counter() - start
        usage = getattr(response, "usage", None)
        self._owner.calls.append({
            "stage": self._owner.stage,
            "input_tokens": getattr(usage, "input_tokens", 0) or 0,
            "cached_tokens": getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0) or 0,
            "output_tokens": getattr(usage, "output_tokens", 0) or 0,
            "seconds": seconds,
        })
        return response

    def __getattr__(self, name):
        return getattr(self._owner._client.responses, name)


class RecordingClient:
    """Wraps an OpenAI client and records usage and latency of every responses.parse call.

    The pipeline code takes a client argument, so it runs unchanged against this proxy.
    """

    def __init__(self, client):
        self._client = client
        self.stage = "initial"
        self.calls: list[dict] = []
        self.responses = _RecordingResponses(self)

    def __getattr__(self, name):
        return getattr(self._client, name)
