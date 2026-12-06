"""Cooperative stop of a research future without closing the run's executors."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Condition, Event, Lock


class ExperimentCancelled(Exception):
    """The host ended this experiment to honor the planner's stop."""


_current: ContextVar[Cancellation | None] = ContextVar("experiment_cancellation", default=None)


class Cancellation:
    def __init__(self) -> None:
        self.cancelled = Event()
        self._lock = Lock()
        self._waiting: set[Condition] = set()

    def run[T](self, work: Callable[[], T]) -> T:
        token = _current.set(self)
        try:
            check_cancelled()
            return work()
        finally:
            _current.reset(token)

    def cancel(self) -> None:
        with self._lock:
            self.cancelled.set()
            waiting = tuple(self._waiting)
        for condition in waiting:
            with condition:
                condition.notify_all()


def is_cancelled() -> bool:
    scope = _current.get()
    return scope is not None and scope.cancelled.is_set()


def check_cancelled() -> None:
    if is_cancelled():
        raise ExperimentCancelled


@contextmanager
def wake_on_cancel(condition: Condition) -> Generator[None]:
    """Wake an existing condition wait whose predicate checks cancellation."""
    scope = _current.get()
    if scope is None:
        yield
        return
    with scope._lock:
        scope._waiting.add(condition)
    try:
        check_cancelled()
        yield
    finally:
        with scope._lock:
            scope._waiting.discard(condition)
