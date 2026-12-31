"""Review-state providers — where the last completed review is remembered.

Incremental re-review (`cora.review._incremental`) needs the previous
review's outcome, and a CI job has no memory of its own. A store holds one
opaque blob per PR; the format and its validation belong to
`cora.core.incremental`, so a store never has to understand what it keeps.

The default remembers nothing, which makes every review a full one.
`RedisReviewStateStore` is the shipped implementation, behind the optional
`redis` extra. Stores may raise or hang: the engine bounds every call and
treats any failure as "no state", so a broken store costs a full review
and never a failed one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from cora.core import config as _c

if TYPE_CHECKING:
    from cora.config import ReviewerConfig

# Every key sits under this prefix, so a store ACL can be scoped to it.
KEY_PREFIX = "cora:review-state:"


class ReviewStateStore(ABC):
    """One opaque blob per `(repo, pr_number)`."""

    @abstractmethod
    def load(self, repo: str, pr_number: str) -> bytes | None: ...

    @abstractmethod
    def save(self, repo: str, pr_number: str, blob: bytes) -> None: ...

    @classmethod
    def from_config(cls, cfg: ReviewerConfig) -> ReviewStateStore:
        """Redis when the feature is on and a URL is set, else Null. A
        missing package or bad URL degrades to Null with a warning. Only
        the exception type is printed: its text can carry the store host."""
        if not (cfg.incremental_review and cfg.review_state_url):
            return NullReviewStateStore()
        try:
            return RedisReviewStateStore(
                cfg.review_state_url,
                username=cfg.review_state_username,
                password=cfg.review_state_password,
                ttl_s=cfg.review_state_ttl_s,
            )
        except ImportError:
            print(
                "::warning::CORA_REVIEW_STATE_URL is set but the `redis` "
                "package is not installed; every review will be full"
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"::warning::review-state store unusable ({type(exc).__name__}); "
                "every review will be full"
            )
        return NullReviewStateStore()


class NullReviewStateStore(ReviewStateStore):
    """Remembers nothing."""

    def load(self, repo: str, pr_number: str) -> bytes | None:
        return None

    def save(self, repo: str, pr_number: str, blob: bytes) -> None:
        return None


class RedisReviewStateStore(ReviewStateStore):
    """Redis-backed store. Uses only `GET` and `SET … EX`.

    `url` may list several comma-separated addresses of one replicated
    store. Each call tries them in order and moves on after any Redis
    error: an unreachable node, or a read-only replica refusing a `SET`.
    A `GET` takes the first answer, so it can be a replica's slightly old
    state, which only costs review work. The addresses share `timeout_s`,
    so trying all of them stays inside the engine's deadline.
    """

    def __init__(
        self,
        url: str,
        *,
        username: str | None = None,
        password: str | None = None,
        ttl_s: int = _c.REVIEW_STATE_TTL_S,
        timeout_s: float = _c.REVIEW_STATE_TIMEOUT_S,
    ) -> None:
        import redis
        from redis.backoff import NoBackoff
        from redis.exceptions import RedisError
        from redis.retry import Retry

        self._ttl_s = ttl_s
        self._store_error = RedisError
        addresses = [part.strip() for part in url.split(",") if part.strip()] or [url]
        share = timeout_s / len(addresses)
        # The client's default retry policy would multiply the timeouts.
        self._clients = [
            redis.Redis.from_url(
                address,
                username=username,
                password=password,
                socket_connect_timeout=share,
                socket_timeout=share,
                retry=Retry(NoBackoff(), 0),
            )
            for address in addresses
        ]

    def _first(self, call: Callable[[Any], Any]) -> Any:
        """The first address that answers. The last one's error propagates."""
        *others, last = self._clients
        for client in others:
            try:
                return call(client)
            except self._store_error:
                continue
        return call(last)

    @staticmethod
    def _key(repo: str, pr_number: str) -> str:
        return f"{KEY_PREFIX}{repo}:{pr_number}"

    def load(self, repo: str, pr_number: str) -> bytes | None:
        key = self._key(repo, pr_number)
        return self._first(lambda client: client.get(key))

    def save(self, repo: str, pr_number: str, blob: bytes) -> None:
        key = self._key(repo, pr_number)
        self._first(lambda client: client.set(key, blob, ex=self._ttl_s))
