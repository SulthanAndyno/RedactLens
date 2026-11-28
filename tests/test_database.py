"""Unit tests for SQLite schema initialization and built-in preset seeding."""

from src.storage.database import get_connection, init_db


def test_init_db_creates_tables_and_seeds_builtin_presets_idempotently(tmp_path) -> None:
    db_path = tmp_path / "test_app.db"
    init_db(db_path)
    # Second call must remain idempotent without IntegrityError.
    init_db(db_path)

    with get_connection(db_path) as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {"presets", "redaction_jobs", "detection_items", "audit_summaries"}.issubset(
            tables
        )

        preset_rows = conn.execute("SELECT id, is_builtin FROM presets").fetchall()
        preset_ids = {row["id"] for row in preset_rows}
        assert preset_ids == {"preset_medsos", "preset_dokumen", "preset_dashcam"}
        assert all(row["is_builtin"] == 1 for row in preset_rows)

        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_enabled == 1
