"""
Episodic Memory - Stores events and experiences.

What happened? When? Where?
- Conversations
- Actions taken
- Failures/successes
- Camera snapshots
"""

import json
import time
import sqlite3
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict


@dataclass
class Episode:
    """Single memory episode."""
    timestamp: float
    event_type: str  # 'conversation', 'action', 'failure', 'success'
    content: Dict[str, Any]
    importance: float = 0.5  # 0.0 - 1.0
    tags: List[str] = None
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []


class EpisodicMemory:
    """
    Episodic Memory System.
    
    Stores timestamped events:
    - What happened (event_type, content)
    - When it happened (timestamp)
    - How important (importance score)
    - Tags for filtering
    
    Retention: configurable (default 30 days)
    Storage: SQLite + optional vector embeddings
    """
    
    def __init__(self, db_path: str = "memory/episodic.db", retention_days: int = 30):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        
        # Initialize database
        self._init_db()
        
    def _init_db(self):
        """Initialize SQLite database."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                event_type TEXT NOT NULL,
                content TEXT NOT NULL,
                importance REAL DEFAULT 0.5,
                tags TEXT DEFAULT '[]',
                created_at REAL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_timestamp 
            ON episodes(timestamp)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_event_type 
            ON episodes(event_type)
        """)
        
        conn.commit()
        conn.close()
    
    def store(self, episode: Episode):
        """Store an episode in memory."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO episodes (timestamp, event_type, content, importance, tags)
            VALUES (?, ?, ?, ?, ?)
        """, (
            episode.timestamp,
            episode.event_type,
            json.dumps(episode.content),
            episode.importance,
            json.dumps(episode.tags),
        ))
        
        conn.commit()
        conn.close()
        
    def store_conversation(self, user_text: str, robot_response: str, importance: float = 0.7):
        """Store a conversation episode."""
        episode = Episode(
            timestamp=time.time(),
            event_type="conversation",
            content={
                "user": user_text,
                "robot": robot_response,
            },
            importance=importance,
            tags=["conversation"],
        )
        self.store(episode)
    
    def store_action(self, action: str, result: str, success: bool, importance: float = 0.6):
        """Store an action episode."""
        episode = Episode(
            timestamp=time.time(),
            event_type="success" if success else "failure",
            content={
                "action": action,
                "result": result,
                "success": success,
            },
            importance=importance,
            tags=["action", "success" if success else "failure"],
        )
        self.store(episode)
    
    def store_event(self, event_type: str, content: Dict[str, Any], importance: float = 0.5):
        """Store a generic event."""
        episode = Episode(
            timestamp=time.time(),
            event_type=event_type,
            content=content,
            importance=importance,
        )
        self.store(episode)
    
    def query_recent(self, hours: int = 24, limit: int = 100) -> List[Episode]:
        """Query recent episodes."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        cutoff = time.time() - (hours * 3600)
        
        cursor.execute("""
            SELECT timestamp, event_type, content, importance, tags
            FROM episodes
            WHERE timestamp > ?
            ORDER BY timestamp DESC
            LIMIT ?
        """, (cutoff, limit))
        
        episodes = []
        for row in cursor.fetchall():
            episodes.append(Episode(
                timestamp=row[0],
                event_type=row[1],
                content=json.loads(row[2]),
                importance=row[3],
                tags=json.loads(row[4]),
            ))
        
        conn.close()
        return episodes
    
    def query_by_type(self, event_type: str, limit: int = 100) -> List[Episode]:
        """Query episodes by type."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT timestamp, event_type, content, importance, tags
            FROM episodes
            WHERE event_type = ?
            ORDER BY timestamp DESC
            LIMIT ?
        """, (event_type, limit))
        
        episodes = []
        for row in cursor.fetchall():
            episodes.append(Episode(
                timestamp=row[0],
                event_type=row[1],
                content=json.loads(row[2]),
                importance=row[3],
                tags=json.loads(row[4]),
            ))
        
        conn.close()
        return episodes
    
    def query_by_tag(self, tag: str, limit: int = 100) -> List[Episode]:
        """Query episodes by tag."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT timestamp, event_type, content, importance, tags
            FROM episodes
            WHERE tags LIKE ?
            ORDER BY timestamp DESC
            LIMIT ?
        """, (f'%"{tag}"%', limit))
        
        episodes = []
        for row in cursor.fetchall():
            episodes.append(Episode(
                timestamp=row[0],
                event_type=row[1],
                content=json.loads(row[2]),
                importance=row[3],
                tags=json.loads(row[4]),
            ))
        
        conn.close()
        return episodes
    
    def cleanup_old(self):
        """Remove episodes older than retention period."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        cutoff = time.time() - (self.retention_days * 24 * 3600)
        
        cursor.execute("DELETE FROM episodes WHERE timestamp < ?", (cutoff,))
        deleted = cursor.rowcount
        
        conn.commit()
        conn.close()
        
        return deleted
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM episodes")
        total = cursor.fetchone()[0]
        
        cursor.execute("SELECT event_type, COUNT(*) FROM episodes GROUP BY event_type")
        by_type = dict(cursor.fetchall())
        
        conn.close()
        
        return {
            "total_episodes": total,
            "by_type": by_type,
            "retention_days": self.retention_days,
            "db_path": str(self.db_path),
        }


if __name__ == "__main__":
    # Test episodic memory
    memory = EpisodicMemory(db_path="test_episodic.db")
    
    # Store some episodes
    memory.store_conversation(
        user_text="Hello robot!",
        robot_response="Hello! How can I help you?"
    )
    
    memory.store_action(
        action="pick up cup",
        result="Successfully picked up the cup",
        success=True
    )
    
    memory.store_event(
        event_type="startup",
        content={"status": "ready"},
        importance=0.3
    )
    
    # Query
    recent = memory.query_recent(hours=1)
    print(f"Recent episodes: {len(recent)}")
    for ep in recent:
        print(f"  {ep.event_type}: {ep.content}")
    
    # Stats
    print(f"Stats: {memory.get_stats()}")
