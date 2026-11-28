"""SQLite connection management, schema initialization, and preset seeding."""

import sqlite3
from datetime import datetime
from pathlib import Path

from src.config import BUILTIN_PRESETS

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "docs" / "schema.sql"


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and Row factory set."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(
    db_path: str | Path,
    *,
    schema_path: str | Path | None = None,
    seed_presets: bool = True,
) -> None:
    """Initialize SQLite tables from ``docs/schema.sql`` and seed built-in presets."""
    ddl_path = Path(schema_path) if schema_path is not None else DEFAULT_SCHEMA_PATH
    if not ddl_path.exists():
        raise FileNotFoundError(f"SQL schema file not found: '{ddl_path}'")

    ddl_sql = ddl_path.read_text(encoding="utf-8")
    now_iso = datetime.now().astimezone().isoformat()

    with get_connection(db_path) as conn:
        conn.executescript(ddl_sql)
        if seed_presets:
            for preset in BUILTIN_PRESETS.values():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO presets (
                        id, name, description, default_config_json, is_builtin, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        preset.id,
                        preset.name,
                        preset.description,
                        preset.default_config.model_dump_json(),
                        1 if preset.is_builtin else 0,
                        now_iso,
                    ),
                )
        conn.commit()
