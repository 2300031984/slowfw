from __future__ import annotations

import sys
import time
import types

import pytest

from slowfw import SlowAPI
from slowfw.exceptions import ConfigurationError
from slowfw.middleware import RateLimitMiddleware, RedisRateLimitStore


class _FakePipe:
    def __init__(self, client: _FakeRedis) -> None:
        self._client = client
        self._zrange_key: str | None = None

    def zremrangebyscore(self, *args, **kwargs) -> None:
        pass

    def zadd(self, key: str, mapping: dict) -> None:
        self._client._data.setdefault(key, []).extend(mapping.items())

    def zremrangebyrank(self, *args, **kwargs) -> None:
        pass

    def zcard(self, key: str) -> None:
        self._client._count = len(self._client._data.get(key, []))

    def expire(self, *args, **kwargs) -> None:
        pass

    def zrange(self, key: str, start: int, end: int, withscores: bool = False) -> None:
        self._zrange_key = key

    def execute(self) -> list:
        oldest = []
        if self._zrange_key is not None:
            entries = sorted(self._client._data.get(self._zrange_key, []), key=lambda item: item[1])
            if entries:
                oldest = [entries[0]]
        return [None, None, None, self._client._count, None, oldest]


class _FakeRedis:
    def __init__(self) -> None:
        self._data: dict[str, list[tuple[str, float]]] = {}
        self._count = 0

    def time(self) -> tuple[int, int]:
        now = time.time()
        return int(now), int((now % 1) * 1_000_000)

    def pipeline(self) -> _FakePipe:
        return _FakePipe(self)

    def zrange(self, key: str, start: int, end: int, withscores: bool = False) -> list:
        entries = sorted(self._data.get(key, []), key=lambda item: item[1])
        if not entries:
            return []
        return [entries[0]]


@pytest.fixture
def fake_redis(monkeypatch):
    client = _FakeRedis()
    module = types.ModuleType("redis")
    module.from_url = lambda *args, **kwargs: client
    monkeypatch.setitem(sys.modules, "redis", module)
    return client


def test_redis_rate_limit_store_on_both_protocols(fake_redis, make_client) -> None:
    app = SlowAPI()
    store = RedisRateLimitStore()
    app.use(RateLimitMiddleware(limit=2, window=60, store=store))

    @app.get("/ping")
    def ping() -> dict:
        return {"ok": True}

    client = make_client(app)
    first = client.get("/ping")
    second = client.get("/ping")
    third = client.get("/ping")
    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert third.headers.get("retry-after") is not None


@pytest.mark.parametrize("timeout", [float("inf"), float("nan"), 0.0, -1.0])
def test_redis_rate_limit_store_rejects_invalid_timeout(fake_redis, timeout) -> None:
    with pytest.raises(ConfigurationError):
        RedisRateLimitStore(timeout=timeout)


def test_redis_rate_limit_store_fails_open_when_clock_unavailable(fake_redis) -> None:
    store = RedisRateLimitStore()
    fake_redis.time = lambda: (_ for _ in ()).throw(RuntimeError("no time"))
    assert store.hit("client", 1, 60.0) == (0, 60.0)
    assert fake_redis._data == {}


def test_redis_rate_limit_store_isolates_windows_and_limits(fake_redis) -> None:
    store = RedisRateLimitStore()
    store.hit("client", 1, 60.0)
    store.hit("client", 1, 60.00001)
    store.hit("client", 2, 60.0)
    assert len(fake_redis._data) == 3
