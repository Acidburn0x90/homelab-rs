use std::fs;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, OpenFlags};

use super::DB_BUSY_TIMEOUT;

pub(crate) fn default_db_path() -> PathBuf {
    if let Ok(path) = std::env::var("RESEARCH_PULSE_DB") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".local/state/atlas/pulse.db")
}

fn create_schema(conn: &Connection) -> Result<(), String> {
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
         PRAGMA synchronous=NORMAL;
         PRAGMA foreign_keys=ON;
         CREATE TABLE IF NOT EXISTS feeds (
             id INTEGER PRIMARY KEY,
             url TEXT NOT NULL UNIQUE,
             title TEXT NOT NULL DEFAULT '',
             etag TEXT,
             last_modified TEXT,
             last_polled INTEGER,
             last_status INTEGER,
             last_error TEXT
         );
         CREATE TABLE IF NOT EXISTS entries (
             id INTEGER PRIMARY KEY,
             feed_id INTEGER NOT NULL REFERENCES feeds(id) ON DELETE CASCADE,
             entry_key TEXT NOT NULL,
             url TEXT NOT NULL,
             title TEXT NOT NULL,
             summary TEXT NOT NULL DEFAULT '',
             feed_title TEXT NOT NULL DEFAULT '',
             published_at INTEGER,
             fetched_at INTEGER NOT NULL,
             UNIQUE(feed_id, entry_key)
         );
         CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
             title, summary, feed_title,
             content='entries', content_rowid='id',
             tokenize='porter unicode61'
         );
         CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
             INSERT INTO entries_fts(rowid, title, summary, feed_title)
             VALUES (new.id, new.title, new.summary, new.feed_title);
         END;
         CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
             INSERT INTO entries_fts(entries_fts, rowid, title, summary, feed_title)
             VALUES ('delete', old.id, old.title, old.summary, old.feed_title);
         END;
         CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN
             INSERT INTO entries_fts(entries_fts, rowid, title, summary, feed_title)
             VALUES ('delete', old.id, old.title, old.summary, old.feed_title);
             INSERT INTO entries_fts(rowid, title, summary, feed_title)
             VALUES (new.id, new.title, new.summary, new.feed_title);
         END;",
    )
    .map_err(|e| e.to_string())
}

pub(super) fn reject_symlink_path(path: &Path) -> Result<(), String> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(format!(
            "refusing to open symlinked pulse DB path: {}",
            path.display()
        ));
    }
    if let Some(name) = path.file_name().and_then(|n| n.to_str())
        && let Some(parent) = path.parent()
    {
        for suffix in ["-wal", "-shm"] {
            let sidecar = parent.join(format!("{name}{suffix}"));
            if let Ok(meta) = fs::symlink_metadata(&sidecar)
                && meta.file_type().is_symlink()
            {
                return Err(format!(
                    "refusing to open symlinked pulse DB sidecar: {}",
                    sidecar.display()
                ));
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
pub(super) fn set_db_permissions(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    if fs::symlink_metadata(path).is_ok_and(|m| !m.file_type().is_symlink()) {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    if let Some(name) = path.file_name().and_then(|n| n.to_str())
        && let Some(parent) = path.parent()
    {
        for suffix in ["-wal", "-shm"] {
            let sidecar = parent.join(format!("{name}{suffix}"));
            if fs::symlink_metadata(&sidecar).is_ok_and(|m| !m.file_type().is_symlink()) {
                let _ = fs::set_permissions(sidecar, fs::Permissions::from_mode(0o600));
            }
        }
    }
}

#[cfg(not(unix))]
pub(super) fn set_db_permissions(_path: &Path) {}

pub(super) fn init_db(path: &Path) -> Result<Connection, String> {
    reject_symlink_path(path)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
        | OpenFlags::SQLITE_OPEN_CREATE
        | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path, flags).map_err(|e| e.to_string())?;
    conn.busy_timeout(DB_BUSY_TIMEOUT)
        .map_err(|e| e.to_string())?;
    create_schema(&conn)?;
    set_db_permissions(path);
    Ok(conn)
}
