"""Event Bus - In-memory pub/sub for component communication."""
import time
import threading
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional
from dataclasses import dataclass, field
from enum import IntEnum


class EventPriority(IntEnum):
    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3


@dataclass
class Event:
    topic: str
    data: Any
    timestamp: float = field(default_factory=time.time)
    source: str = ""
    priority: EventPriority = EventPriority.NORMAL


class EventBus:
    """
    In-memory event bus. Không cần Redis cho mock/test.
    Thread-safe publish/subscribe.
    """

    def __init__(self):
        self._subscribers: Dict[str, List[Callable]] = defaultdict(list)
        self._lock = threading.Lock()
        self._event_log: List[Event] = []
        self._max_log = 500
        self._stats: Dict[str, int] = defaultdict(int)

    def subscribe(self, topic: str, callback: Callable, priority: EventPriority = EventPriority.NORMAL):
        with self._lock:
            self._subscribers[topic].append((priority, callback))
            self._subscribers[topic].sort(key=lambda x: x[0])

    def unsubscribe(self, topic: str, callback: Callable):
        with self._lock:
            if topic in self._subscribers:
                self._subscribers[topic] = [
                    (p, cb) for p, cb in self._subscribers[topic] if cb != callback
                ]

    def publish(self, topic: str, data: Any = None, source: str = "", priority: EventPriority = EventPriority.NORMAL):
        event = Event(topic=topic, data=data, source=source, priority=priority)
        with self._lock:
            self._event_log.append(event)
            if len(self._event_log) > self._max_log:
                self._event_log = self._event_log[-self._max_log // 2:]
            self._stats[topic] += 1

        subscribers = list(self._subscribers.get(topic, []))
        for _, callback in subscribers:
            try:
                callback(event)
            except Exception as e:
                print(f"EventBus error in '{topic}': {e}")

    def get_recent_events(self, topic: str = None, n: int = 10) -> List[Event]:
        events = self._event_log
        if topic:
            events = [e for e in events if e.topic == topic]
        return events[-n:]

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_events": sum(self._stats.values()),
            "by_topic": dict(self._stats),
            "subscribers": {t: len(subs) for t, subs in self._subscribers.items()},
        }

    def clear(self):
        with self._lock:
            self._event_log.clear()
            self._stats.clear()


class TaskQueue:
    """Priority task queue with timeout and state tracking."""

    @dataclass
    class Task:
        task_id: str
        name: str
        data: Any
        priority: EventPriority = EventPriority.NORMAL
        state: str = "pending"   # pending, running, completed, failed
        created_at: float = field(default_factory=time.time)
        started_at: float = 0.0
        completed_at: float = 0.0
        result: Any = None
        error: str = ""
        timeout: float = 30.0

        @property
        def elapsed(self) -> float:
            if self.started_at == 0:
                return 0
            end = self.completed_at if self.completed_at > 0 else time.time()
            return end - self.started_at

        @property
        def is_expired(self) -> bool:
            if self.state != "running":
                return False
            return self.elapsed > self.timeout

    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self._tasks: Dict[str, "TaskQueue.Task"] = {}
        self._pending: List[str] = []
        self._lock = threading.Lock()
        self._counter = 0

    def enqueue(self, name: str, data: Any = None, priority: EventPriority = EventPriority.NORMAL, timeout: float = 30.0) -> str:
        with self._lock:
            self._counter += 1
            task_id = f"task_{self._counter}_{int(time.time())}"
            task = self.Task(task_id=task_id, name=name, data=data, priority=priority, timeout=timeout)
            self._tasks[task_id] = task
            self._pending.append(task_id)
            self._pending.sort(key=lambda tid: self._tasks[tid].priority)
        return task_id

    def dequeue(self) -> Optional["TaskQueue.Task"]:
        with self._lock:
            while self._pending:
                task_id = self._pending.pop(0)
                task = self._tasks.get(task_id)
                if task and task.state == "pending":
                    task.state = "running"
                    task.started_at = time.time()
                    return task
        return None

    def complete(self, task_id: str, result: Any = None):
        with self._lock:
            if task_id in self._tasks:
                self._tasks[task_id].state = "completed"
                self._tasks[task_id].result = result
                self._tasks[task_id].completed_at = time.time()

    def fail(self, task_id: str, error: str = ""):
        with self._lock:
            if task_id in self._tasks:
                self._tasks[task_id].state = "failed"
                self._tasks[task_id].error = error
                self._tasks[task_id].completed_at = time.time()

    def get_task(self, task_id: str) -> Optional["TaskQueue.Task"]:
        return self._tasks.get(task_id)

    def has_tasks(self) -> bool:
        return len(self._pending) > 0

    def peek(self) -> Optional["TaskQueue.Task"]:
        with self._lock:
            for task_id in self._pending:
                task = self._tasks.get(task_id)
                if task and task.state == "pending":
                    return task
        return None

    def cleanup_expired(self):
        with self._lock:
            expired = [tid for tid, t in self._tasks.items() if t.is_expired]
            for tid in expired:
                self._tasks[tid].state = "failed"
                self._tasks[tid].error = "timeout"
                self._tasks[tid].completed_at = time.time()
                if tid in self._pending:
                    self._pending.remove(tid)

    def get_stats(self) -> Dict[str, Any]:
        by_state = defaultdict(int)
        for t in self._tasks.values():
            by_state[t.state] += 1
        return {
            "total": len(self._tasks),
            "pending": len(self._pending),
            "by_state": dict(by_state),
        }


if __name__ == "__main__":
    bus = EventBus()
    received = []
    bus.subscribe("sensor", lambda e: received.append(e.data))
    bus.publish("sensor", {"temp": 25.5}, source="imu")
    bus.publish("sensor", {"temp": 26.0}, source="imu")
    print(f"Events: {len(received)}, stats: {bus.get_stats()}")

    q = TaskQueue()
    t1 = q.enqueue("walk", {"direction": "forward"})
    t2 = q.enqueue("pick", {"object": "cup"}, priority=EventPriority.HIGH)
    task = q.dequeue()
    print(f"Dequeued: {task.name}, state: {task.state}")
    q.complete(task.task_id, result="done")
    print(f"Queue stats: {q.get_stats()}")
