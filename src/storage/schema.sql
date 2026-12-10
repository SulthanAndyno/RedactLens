PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS presets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    default_config_json TEXT NOT NULL,
    is_builtin INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS redaction_jobs (
    id TEXT PRIMARY KEY,
    preset_id TEXT,
    original_filename TEXT NOT NULL,
    media_type TEXT NOT NULL CHECK (media_type IN ('image', 'video')),
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    total_frames INTEGER NOT NULL DEFAULT 1,
    fps REAL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'done', 'failed')),
    config_snapshot_json TEXT NOT NULL,
    input_path TEXT NOT NULL,
    output_path TEXT,
    processing_time_ms REAL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (preset_id) REFERENCES presets(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS detection_items (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    frame_idx INTEGER NOT NULL DEFAULT 0,
    track_id INTEGER,
    category TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('vision', 'ocr', 'manual')),
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    confidence REAL NOT NULL,
    is_redacted INTEGER NOT NULL DEFAULT 1,
    is_manual INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (job_id) REFERENCES redaction_jobs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS audit_summaries (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    category TEXT NOT NULL,
    total_detected INTEGER NOT NULL DEFAULT 0,
    total_redacted INTEGER NOT NULL DEFAULT 0,
    total_overridden INTEGER NOT NULL DEFAULT 0,
    avg_confidence REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (job_id) REFERENCES redaction_jobs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_detection_job_frame
    ON detection_items(job_id, frame_idx);

CREATE INDEX IF NOT EXISTS idx_summary_job
    ON audit_summaries(job_id);
