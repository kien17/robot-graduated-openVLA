"""
Semantic Memory - Stores facts and knowledge.

What do I know?
- User preferences
- Learned facts
- Common commands
- Object locations
- Visual descriptions
"""

import json
import time
import sqlite3
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass


@dataclass
class Fact:
    """Single fact/knowledge."""
    key: str           # Fact identifier (e.g., "user_name", "cup_location")
    value: Any         # Fact value
    confidence: float  # 0.0 - 1.0
    source: str        # Where learned from
    last_updated: float


class SemanticMemory:
    """
    Semantic Memory System.
    
    Stores:
    - Key-value facts (user preferences, object locations)
    - Visual descriptions (what objects look like)
    - Learned patterns (common commands, routines)
    
    Features:
    - Confidence-based updates
    - Time decay for uncertain facts
    - Query by key or category
    """
    
    def __init__(self, db_path: str = "memory/semantic.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # In-memory cache for fast access
        self.facts: Dict[str, Fact] = {}
        
        # Initialize database
        self._init_db()
        self._load_cache()
    
    def _init_db(self):
        """Initialize SQLite database."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS facts (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                confidence REAL DEFAULT 0.5,
                source TEXT DEFAULT 'unknown',
                last_updated REAL,
                category TEXT DEFAULT 'general'
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS visual_descriptions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                object_name TEXT NOT NULL,
                description TEXT NOT NULL,
                position_x REAL,
                position_y REAL,
                position_z REAL,
                timestamp REAL,
                confidence REAL DEFAULT 0.5
            )
        """)
        
        conn.commit()
        conn.close()
    
    def _load_cache(self):
        """Load facts into memory cache."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        cursor.execute("SELECT key, value, confidence, source, last_updated FROM facts")
        
        for row in cursor.fetchall():
            self.facts[row[0]] = Fact(
                key=row[0],
                value=json.loads(row[1]),
                confidence=row[2],
                source=row[3],
                last_updated=row[4],
            )
        
        conn.close()
    
    def store_fact(self, key: str, value: Any, confidence: float = 0.5, source: str = "learned"):
        """Store or update a fact."""
        now = time.time()
        
        # Update cache
        self.facts[key] = Fact(
            key=key,
            value=value,
            confidence=confidence,
            source=source,
            last_updated=now,
        )
        
        # Update database
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT OR REPLACE INTO facts (key, value, confidence, source, last_updated)
            VALUES (?, ?, ?, ?, ?)
        """, (key, json.dumps(value), confidence, source, now))
        
        conn.commit()
        conn.close()
    
    def get_fact(self, key: str) -> Optional[Any]:
        """Get a fact value by key."""
        if key in self.facts:
            return self.facts[key].value
        return None
    
    def get_fact_info(self, key: str) -> Optional[Fact]:
        """Get full fact info."""
        return self.facts.get(key)
    
    def delete_fact(self, key: str):
        """Delete a fact."""
        if key in self.facts:
            del self.facts[key]
        
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute("DELETE FROM facts WHERE key = ?", (key,))
        conn.commit()
        conn.close()
    
    def query_by_category(self, category: str) -> List[Fact]:
        """Query facts by category prefix."""
        return [
            f for f in self.facts.values()
            if f.key.startswith(category)
        ]
    
    def store_visual_description(
        self,
        object_name: str,
        description: str,
        position: Optional[List[float]] = None,
        confidence: float = 0.5,
    ):
        """Store visual description of an object."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        pos_x = position[0] if position else None
        pos_y = position[1] if position else None
        pos_z = position[2] if position else None
        
        cursor.execute("""
            INSERT INTO visual_descriptions 
            (object_name, description, position_x, position_y, position_z, timestamp, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (object_name, description, pos_x, pos_y, pos_z, time.time(), confidence))
        
        conn.commit()
        conn.close()
    
    def get_visual_descriptions(self, object_name: str = None) -> List[Dict]:
        """Get visual descriptions."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        if object_name:
            cursor.execute("""
                SELECT object_name, description, position_x, position_y, position_z, confidence
                FROM visual_descriptions
                WHERE object_name = ?
                ORDER BY timestamp DESC
                LIMIT 10
            """, (object_name,))
        else:
            cursor.execute("""
                SELECT object_name, description, position_x, position_y, position_z, confidence
                FROM visual_descriptions
                ORDER BY timestamp DESC
                LIMIT 50
            """)
        
        results = []
        for row in cursor.fetchall():
            results.append({
                "object": row[0],
                "description": row[1],
                "position": [row[2], row[3], row[4]],
                "confidence": row[5],
            })
        
        conn.close()
        return results
    
    def update_confidence(self, key: str, new_confidence: float):
        """Update confidence for a fact."""
        if key in self.facts:
            self.facts[key].confidence = new_confidence
        
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE facts SET confidence = ? WHERE key = ?",
            (new_confidence, key)
        )
        conn.commit()
        conn.close()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM facts")
        total_facts = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM visual_descriptions")
        total_visual = cursor.fetchone()[0]
        
        cursor.execute("SELECT source, COUNT(*) FROM facts GROUP BY source")
        by_source = dict(cursor.fetchall())
        
        conn.close()
        
        return {
            "total_facts": total_facts,
            "total_visual_descriptions": total_visual,
            "by_source": by_source,
            "cached_facts": len(self.facts),
        }
    
    def export_knowledge(self) -> Dict[str, Any]:
        """Export all knowledge as JSON-serializable dict."""
        return {
            "facts": {
                k: {
                    "value": v.value,
                    "confidence": v.confidence,
                    "source": v.source,
                }
                for k, v in self.facts.items()
            },
            "visual_descriptions": self.get_visual_descriptions(),
        }


if __name__ == "__main__":
    # Test semantic memory
    memory = SemanticMemory(db_path="test_semantic.db")
    
    # Store facts
    memory.store_fact("user_name", "Minh", confidence=0.9, source="conversation")
    memory.store_fact("favorite_color", "blue", confidence=0.7, source="learned")
    memory.store_fact("cup_location", [0.5, 0.2, 0.3], confidence=0.8, source="vision")
    
    # Store visual description
    memory.store_visual_description(
        object_name="red cup",
        description="A small red plastic cup on the table",
        position=[0.5, 0.2, 0.3],
        confidence=0.9
    )
    
    # Query
    print(f"User name: {memory.get_fact('user_name')}")
    print(f"Cup location: {memory.get_fact('cup_location')}")
    print(f"Visual descriptions: {memory.get_visual_descriptions('red cup')}")
    print(f"Stats: {memory.get_stats()}")
    print(f"Knowledge: {memory.export_knowledge()}")
