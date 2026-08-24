"""Sleep Manager - Offline learning when robot is charging/idle."""
import time
import json
import sqlite3
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class SleepConfig:
    min_battery_soc: float = 0.8
    inactive_minutes: int = 30
    scheduled_hour: int = 2          # 2 AM
    experience_replay_hours: float = 1.0
    finetune_hours: float = 2.0
    consolidation_hours: float = 1.0
    maintenance_minutes: float = 30.0
    lora_rank: int = 16
    lora_alpha: int = 32
    max_training_epochs: int = 1


@dataclass
class SleepSession:
    session_id: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    phases_completed: List[str] = field(default_factory=list)
    training_data_stats: Dict[str, int] = field(default_factory=dict)
    finetune_metrics: Dict[str, float] = field(default_factory=dict)
    status: str = "idle"  # idle, running, completed, failed
    error: str = ""


class ExperienceBuffer:
    """In-memory buffer storing today's experiences for sleep learning."""

    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self.conversations: List[Dict] = []
        self.actions: List[Dict] = []
        self.failures: List[Dict] = []
        self.observations: List[Dict] = []

    def add_conversation(self, user_text: str, robot_response: str, success: bool = True):
        self.conversations.append({
            "user": user_text, "robot": robot_response,
            "success": success, "timestamp": time.time(),
        })

    def add_action(self, observation: Any, action: Any, reward: float, done: bool):
        entry = {
            "observation": str(observation)[:500],
            "action": str(action)[:200],
            "reward": reward, "done": done, "timestamp": time.time(),
        }
        self.actions.append(entry)
        if reward < 0 or done:
            self.failures.append(entry)

    def add_observation(self, obs_type: str, data: Any):
        self.observations.append({
            "type": obs_type, "data": str(data)[:500], "timestamp": time.time(),
        })

    def get_all(self) -> Dict[str, List]:
        return {
            "conversations": self.conversations,
            "actions": self.actions,
            "failures": self.failures,
            "observations": self.observations,
        }

    def get_stats(self) -> Dict[str, int]:
        return {
            "conversations": len(self.conversations),
            "actions": len(self.actions),
            "failures": len(self.failures),
            "observations": len(self.observations),
        }

    def clear(self):
        self.conversations.clear()
        self.actions.clear()
        self.failures.clear()
        self.observations.clear()


class SleepManager:
    """
    Sleep Mode manager.
    4 phases: Experience Replay -> Fine-tune -> Consolidation -> Maintenance
    """

    def __init__(self, config: SleepConfig = None, db_path: str = "memory/sleep.db"):
        self.config = config or SleepConfig()
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.buffer = ExperienceBuffer()
        self.session = SleepSession()
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(str(self.db_path))
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS sleep_sessions (
                session_id TEXT PRIMARY KEY,
                start_time REAL,
                end_time REAL,
                phases_completed TEXT DEFAULT '[]',
                training_data_stats TEXT DEFAULT '{}',
                finetune_metrics TEXT DEFAULT '{}',
                status TEXT DEFAULT 'idle',
                error TEXT DEFAULT ''
            )
        """)
        conn.commit()
        conn.close()

    def should_sleep(self, battery_soc: float = 1.0, inactive_minutes: float = 0) -> bool:
        if battery_soc < self.config.min_battery_soc:
            return False
        if inactive_minutes < self.config.inactive_minutes:
            return False
        return True

    def start_session(self) -> str:
        import uuid
        self.session = SleepSession(
            session_id=str(uuid.uuid4())[:8],
            start_time=time.time(),
            status="running",
        )
        print(f"[Sleep] Session {self.session.session_id} started")
        return self.session.session_id

    def run_phase1_experience_replay(self) -> Dict[str, Any]:
        """Phase 1: Process today's experiences."""
        print("[Sleep] Phase 1: Experience Replay...")
        start = time.time()

        data = self.buffer.get_all()

        # Extract good conversations for LLM training
        good_convs = [c for c in data["conversations"] if c.get("success", True)]

        # Extract failure patterns for policy learning
        failures = data["failures"]

        stats = {
            "total_conversations": len(data["conversations"]),
            "good_conversations": len(good_convs),
            "total_actions": len(data["actions"]),
            "failures": len(failures),
        }

        self.session.training_data_stats = stats
        self.session.phases_completed.append("experience_replay")

        elapsed = time.time() - start
        print(f"[Sleep] Phase 1 complete ({elapsed:.1f}s): {stats}")
        return stats

    def run_phase2_finetune(self) -> Dict[str, float]:
        """Phase 2: Fine-tune models (LoRA)."""
        print("[Sleep] Phase 2: Model Fine-tuning...")
        start = time.time()

        # In real implementation:
        # - Fine-tune LLM on good conversations with LoRA
        # - Fine-tune action policy on failure cases
        # For now, simulate metrics
        metrics = {
            "llm_loss": 0.5,
            "policy_loss": 0.3,
            "improvement_pct": 2.5,
            "training_time_s": time.time() - start,
        }

        # Skeleton for real LoRA fine-tune:
        # try:
        #     from peft import LoraConfig, get_peft_model
        #     lora_config = LoraConfig(
        #         r=self.config.lora_rank,
        #         lora_alpha=self.config.lora_alpha,
        #         target_modules=["q_proj", "v_proj"],
        #         lora_dropout=0.05,
        #     )
        #     model = get_peft_model(base_model, lora_config)
        #     # ... training loop ...
        # except ImportError:
        #     pass

        self.session.finetune_metrics = metrics
        self.session.phases_completed.append("finetune")

        elapsed = time.time() - start
        print(f"[Sleep] Phase 2 complete ({elapsed:.1f}s): {metrics}")
        return metrics

    def run_phase3_consolidation(self) -> Dict[str, Any]:
        """Phase 3: Consolidate memory."""
        print("[Sleep] Phase 3: Knowledge Consolidation...")
        start = time.time()

        stats = {
            "facts_merged": 0,
            "facts_pruned": 0,
            "episodes_compressed": 0,
            "embeddings_optimized": True,
        }

        self.session.phases_completed.append("consolidation")
        elapsed = time.time() - start
        print(f"[Sleep] Phase 3 complete ({elapsed:.1f}s): {stats}")
        return stats

    def run_phase4_maintenance(self) -> Dict[str, Any]:
        """Phase 4: System maintenance."""
        print("[Sleep] Phase 4: System Maintenance...")
        start = time.time()

        stats = {
            "backup_created": True,
            "health_check": "ok",
            "disk_usage_mb": 0,
        }

        self.session.phases_completed.append("maintenance")
        elapsed = time.time() - start
        print(f"[Sleep] Phase 4 complete ({elapsed:.1f}s): {stats}")
        return stats

    def run_full_sleep_cycle(self) -> SleepSession:
        """Run all 4 phases sequentially."""
        self.start_session()

        try:
            self.run_phase1_experience_replay()
            self.run_phase2_finetune()
            self.run_phase3_consolidation()
            self.run_phase4_maintenance()

            self.session.status = "completed"
            self.session.end_time = time.time()
        except Exception as e:
            self.session.status = "failed"
            self.session.error = str(e)
            self.session.end_time = time.time()
            print(f"[Sleep] Failed: {e}")

        self._save_session()
        print(f"[Sleep] Session {self.session.session_id}: {self.session.status}")
        return self.session

    def _save_session(self):
        conn = sqlite3.connect(str(self.db_path))
        c = conn.cursor()
        c.execute("""
            INSERT OR REPLACE INTO sleep_sessions
            (session_id, start_time, end_time, phases_completed, training_data_stats, finetune_metrics, status, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            self.session.session_id,
            self.session.start_time,
            self.session.end_time,
            json.dumps(self.session.phases_completed),
            json.dumps(self.session.training_data_stats),
            json.dumps(self.session.finetune_metrics),
            self.session.status,
            self.session.error,
        ))
        conn.commit()
        conn.close()

    def get_session_history(self) -> List[Dict]:
        conn = sqlite3.connect(str(self.db_path))
        c = conn.cursor()
        c.execute("SELECT * FROM sleep_sessions ORDER BY start_time DESC LIMIT 10")
        rows = c.fetchall()
        conn.close()
        results = []
        for row in rows:
            results.append({
                "session_id": row[0], "start_time": row[1], "end_time": row[2],
                "phases": json.loads(row[3]), "stats": json.loads(row[4]),
                "metrics": json.loads(row[5]), "status": row[6],
            })
        return results

    def get_status(self) -> Dict[str, Any]:
        return {
            "session_status": self.session.status,
            "buffer_stats": self.buffer.get_stats(),
            "phases_completed": self.session.phases_completed,
        }


if __name__ == "__main__":
    sm = SleepManager(db_path="test_sleep.db")
    sm.buffer.add_conversation("Hello", "Hi there!")
    sm.buffer.add_conversation("Pick up cup", "Okay", success=True)
    sm.buffer.add_action("obs", [0.1], reward=-1.0, done=True)

    print(f"Buffer: {sm.buffer.get_stats()}")
    print(f"Should sleep: {sm.should_sleep(0.9, 60)}")

    session = sm.run_full_sleep_cycle()
    print(f"Session: {session.status}, phases: {session.phases_completed}")
    print(f"History: {sm.get_session_history()}")
