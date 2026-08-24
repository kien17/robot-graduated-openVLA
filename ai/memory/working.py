"""Working Memory - Short-term context buffer for current conversation/task."""
import time
from collections import deque
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class MemorySlot:
    slot_type: str      # 'context', 'task', 'goal', 'dialogue'
    content: Any
    priority: int = 0
    created_at: float = field(default_factory=time.time)
    ttl: float = 300.0  # seconds

    @property
    def is_expired(self) -> bool:
        return (time.time() - self.created_at) > self.ttl


class WorkingMemory:
    """
    Working Memory - holds current context (last N interactions).

    Types:
    - context: environmental context (what's happening)
    - task: current task info
    - goal: current goal
    - dialogue: recent dialogue turns
    """

    def __init__(self, max_slots: int = 50, default_ttl: float = 300.0):
        self.max_slots = max_slots
        self.default_ttl = default_ttl
        self.slots: deque[MemorySlot] = deque(maxlen=max_slots)
        self.dialogue_history: deque[Dict] = deque(maxlen=20)

    def add(self, slot_type: str, content: Any, priority: int = 0, ttl: float = None):
        slot = MemorySlot(
            slot_type=slot_type,
            content=content,
            priority=priority,
            ttl=ttl or self.default_ttl,
        )
        self.slots.append(slot)

    def add_dialogue(self, user_text: str, robot_response: str):
        turn = {
            "user": user_text,
            "robot": robot_response,
            "timestamp": time.time(),
        }
        self.dialogue_history.append(turn)
        self.add("dialogue", turn, priority=1)

    def get_by_type(self, slot_type: str) -> List[MemorySlot]:
        return [s for s in self.slots if s.slot_type == slot_type and not s.is_expired]

    def get_recent_dialogue(self, n: int = 10) -> List[Dict]:
        return list(self.dialogue_history)[-n:]

    def get_context_string(self) -> str:
        """Build context string for LLM."""
        parts = []
        for slot in self.slots:
            if not slot.is_expired and slot.slot_type in ("context", "task", "goal"):
                parts.append(f"[{slot.slot_type}] {slot.content}")
        recent = self.get_recent_dialogue(5)
        for turn in recent:
            parts.append(f"User: {turn['user']}")
            parts.append(f"Robot: {turn['robot']}")
        return "\n".join(parts)

    def clear(self):
        self.slots.clear()
        self.dialogue_history.clear()

    def cleanup_expired(self):
        self.slots = deque(
            [s for s in self.slots if not s.is_expired],
            maxlen=self.max_slots,
        )

    def get_stats(self) -> Dict[str, Any]:
        active = [s for s in self.slots if not s.is_expired]
        by_type = {}
        for s in active:
            by_type[s.slot_type] = by_type.get(s.slot_type, 0) + 1
        return {
            "total_slots": len(active),
            "by_type": by_type,
            "dialogue_turns": len(self.dialogue_history),
        }


if __name__ == "__main__":
    wm = WorkingMemory()
    wm.add("context", "robot is in kitchen")
    wm.add("task", "pick up cup", priority=2)
    wm.add("goal", "serve water to user", priority=3)
    wm.add_dialogue("Hello robot", "Hello! How can I help?")
    wm.add_dialogue("Pick up the cup", "Okay, picking up the cup.")

    print("Context string:")
    print(wm.get_context_string())
    print(f"\nStats: {wm.get_stats()}")
    print(f"Recent dialogue: {wm.get_recent_dialogue(2)}")
