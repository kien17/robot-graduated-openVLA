"""Procedural Memory - Stores learned skills and motor patterns."""
import json
import time
import sqlite3
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class Skill:
    name: str
    description: str
    policy_path: Optional[str] = None   # path to trained policy file
    action_sequence: List[List[float]] = field(default_factory=list)
    success_rate: float = 0.0
    attempts: int = 0
    successes: int = 0
    last_used: float = 0.0
    created_at: float = field(default_factory=time.time)

    @property
    def recent_success_rate(self) -> float:
        if self.attempts == 0:
            return 0.0
        return self.successes / self.attempts


class ProceduralMemory:
    """
    Procedural Memory - How to do things.
    Stores skills, motor patterns, and action sequences.
    """

    def __init__(self, db_path: str = "memory/procedural.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.skills: Dict[str, Skill] = {}
        self._init_db()
        self._load_cache()

    def _init_db(self):
        conn = sqlite3.connect(str(self.db_path))
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS skills (
                name TEXT PRIMARY KEY,
                description TEXT,
                policy_path TEXT,
                action_sequence TEXT DEFAULT '[]',
                success_rate REAL DEFAULT 0.0,
                attempts INTEGER DEFAULT 0,
                successes INTEGER DEFAULT 0,
                last_used REAL,
                created_at REAL
            )
        """)
        conn.commit()
        conn.close()

    def _load_cache(self):
        conn = sqlite3.connect(str(self.db_path))
        c = conn.cursor()
        c.execute("SELECT name, description, policy_path, action_sequence, success_rate, attempts, successes, last_used, created_at FROM skills")
        for row in c.fetchall():
            self.skills[row[0]] = Skill(
                name=row[0], description=row[1], policy_path=row[2],
                action_sequence=json.loads(row[3]), success_rate=row[4],
                attempts=row[5], successes=row[6], last_used=row[7] or 0,
                created_at=row[8] or time.time(),
            )
        conn.close()

    def store_skill(self, name: str, description: str, action_sequence: List[List[float]] = None, policy_path: str = None):
        skill = Skill(
            name=name, description=description, action_sequence=action_sequence or [],
            policy_path=policy_path,
        )
        self.skills[name] = skill
        conn = sqlite3.connect(str(self.db_path))
        c = conn.cursor()
        c.execute("""
            INSERT OR REPLACE INTO skills (name, description, policy_path, action_sequence, success_rate, attempts, successes, last_used, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (name, description, policy_path, json.dumps(action_sequence or []),
              0.0, 0, 0, 0, time.time()))
        conn.commit()
        conn.close()

    def record_attempt(self, name: str, success: bool):
        if name not in self.skills:
            return
        skill = self.skills[name]
        skill.attempts += 1
        if success:
            skill.successes += 1
        skill.success_rate = skill.recent_success_rate
        skill.last_used = time.time()
        self._update_db(skill)

    def _update_db(self, skill: Skill):
        conn = sqlite3.connect(str(self.db_path))
        c = conn.cursor()
        c.execute("""
            UPDATE skills SET success_rate=?, attempts=?, successes=?, last_used=?
            WHERE name=?
        """, (skill.success_rate, skill.attempts, skill.successes, skill.last_used, skill.name))
        conn.commit()
        conn.close()

    def get_skill(self, name: str) -> Optional[Skill]:
        return self.skills.get(name)

    def get_all_skills(self) -> List[Skill]:
        return list(self.skills.values())

    def get_best_skills(self) -> List[Skill]:
        return sorted(self.skills.values(), key=lambda s: s.success_rate, reverse=True)

    def delete_skill(self, name: str):
        if name in self.skills:
            del self.skills[name]
        conn = sqlite3.connect(str(self.db_path))
        c = conn.cursor()
        c.execute("DELETE FROM skills WHERE name=?", (name,))
        conn.commit()
        conn.close()

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_skills": len(self.skills),
            "avg_success_rate": sum(s.success_rate for s in self.skills.values()) / max(len(self.skills), 1),
            "skills": {s.name: {"success_rate": s.success_rate, "attempts": s.attempts} for s in self.skills.values()},
        }


if __name__ == "__main__":
    pm = ProceduralMemory(db_path="test_proc.db")
    pm.store_skill("pick_cup", "Pick up a cup from the table", action_sequence=[[0.1, 0.2]] * 10)
    pm.store_skill("walk_forward", "Walk forward steadily")
    pm.record_attempt("pick_cup", True)
    pm.record_attempt("pick_cup", True)
    pm.record_attempt("pick_cup", False)
    print(f"Skills: {pm.get_all_skills()}")
    print(f"Stats: {pm.get_stats()}")
    print(f"Best: {[s.name for s in pm.get_best_skills()]}")
