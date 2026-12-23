"""The OpenRouter path of `memshift.llm`: key, pinned host, retries, ledger and spending cap."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import memshift.llm as llm
from memshift.llm import LLMClient, SpendingCapError, SpendLedger, default_extra_body

MODEL = "deepseek/deepseek-v4.1-flash-1214"
MESSAGES = [{"role": "user", "content": "hi"}]


def reply(cost: float = 0.4, **choice: Any) -> dict[str, Any]:
    return {
        "id": "gen-1",
        "model": MODEL,
        "provider": "DeepInfra",
        "choices": [{"finish_reason": "stop", "message": {"content": "ok"}, **choice}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "cost": cost},
    }


@pytest.fixture
def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("MEMSHIFT_OPENROUTER_LEDGER", str(tmp_path / "spend.jsonl"))
    monkeypatch.setenv("MEMSHIFT_OPENROUTER_CAP", "1.0")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)

    def build(responses: list[httpx.Response]) -> tuple[LLMClient, list[httpx.Request]]:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return responses[min(len(seen), len(responses)) - 1]

        c = LLMClient("https://openrouter.ai/api/v1", MODEL, tmp_path / "c.sqlite")
        c._http = httpx.Client(transport=httpx.MockTransport(handler))
        return c, seen

    return build


def test_request_is_authorised_pinned_and_cached(make: Any, tmp_path: Path) -> None:
    c, seen = make([httpx.Response(200, json=reply())])
    first, second = c.complete(MESSAGES), c.complete(MESSAGES)
    assert (first.text, first.cached, second.cached, len(seen)) == ("ok", False, True, 1)
    assert seen[0].headers["authorization"] == "Bearer test-key"
    body = json.loads(seen[0].content)
    assert body["provider"]["allow_fallbacks"] is False and len(body["provider"]["only"]) == 1
    assert body["reasoning"] == {"enabled": False} and body["temperature"] == 0.0
    row = json.loads((tmp_path / "spend.jsonl").read_text())
    assert (row["cost"], row["provider"]) == (0.4, "DeepInfra")


def test_retries_then_counts_every_reply(make: Any) -> None:
    c, seen = make(
        [
            httpx.Response(429),
            httpx.Response(200, json=reply(0.1, finish_reason="error")),
            httpx.Response(200, json=reply(0.2)),
        ]
    )
    assert c.complete(MESSAGES).text == "ok"
    assert len(seen) == 3 and c._ledger.total() == pytest.approx(0.3)


def test_an_empty_reply_is_retried_and_never_cached(make: Any) -> None:
    c, seen = make([httpx.Response(200, json=reply(0.01, message={"content": None}))])
    with pytest.raises(RuntimeError, match="empty reply"):
        c.complete(MESSAGES)
    assert len(seen) == llm.OPENROUTER_ATTEMPTS
    c._http = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=reply(0.01)))
    )
    assert c.complete(MESSAGES).cached is False


def test_no_request_beyond_the_cap(make: Any) -> None:
    c, seen = make([httpx.Response(200, json=reply(0.6))])
    for i in range(2):
        c.complete([{"role": "user", "content": str(i)}])
    with pytest.raises(SpendingCapError):
        c.complete([{"role": "user", "content": "2"}])
    assert len(seen) == 2


def test_client_errors_are_raised(make: Any) -> None:
    c, seen = make([httpx.Response(400, text="bad")])
    with pytest.raises(RuntimeError, match="HTTP 400"):
        c.complete(MESSAGES)
    assert len(seen) == 1


def test_ledger_sums_the_rows_of_other_processes(tmp_path: Path) -> None:
    a, b = (SpendLedger(tmp_path / "s.jsonl", 1.0) for _ in range(2))
    a.add({"cost": 0.25})
    b.add({"cost": 0.5})
    assert a.total() == b.total() == 0.75
    b.add({"cost": 0.5})
    with pytest.raises(SpendingCapError):
        a.check()


def test_cap_and_ledger_are_required(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MEMSHIFT_OPENROUTER_CAP", raising=False)
    with pytest.raises(RuntimeError, match="MEMSHIFT_OPENROUTER"):
        LLMClient("https://openrouter.ai/api/v1", MODEL, tmp_path / "c.sqlite")


def test_other_models_keep_their_bodies() -> None:
    assert default_extra_body("Qwen/Qwen3.5-9B") == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
