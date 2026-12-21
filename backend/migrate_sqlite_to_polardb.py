"""
将本地 SQLite (data/app.db) 历史问答数据导入 PostgreSQL/PolarDB 应用库

用法：
  cd backend
  python migrate_sqlite_to_polardb.py

注意：
  - 运行前确保目标库连接参数已配置（APP_DB_HOST 等，见 .env.example）；
    目标库建表由 init_db 自动完成（先启动一次服务即可）
  - admin/demo 用户如已存在则跳过，不覆盖
  - 数据按依赖顺序导入：users → conversations → messages → llm_traces → eval_sessions → gen_sessions
"""
import sqlite3
import sys
import os
from pathlib import Path

# ── 应用库连接配置（与 config.py 一致）──
# 敏感配置：仅从环境变量读取，禁止在代码中硬编码
# 本地运行时在 backend/.env 中配置 APP_DB_HOST / APP_DB_PASSWORD 等
POLARDB_HOST_RAW = os.environ.get("APP_DB_HOST", "")
POLARDB_PORT = int(os.environ.get("APP_DB_PORT", "5432"))
POLARDB_DATABASE = os.environ.get("APP_DB_NAME", "hrrag")
POLARDB_USER = os.environ.get("APP_DB_USER", "")
POLARDB_PASSWORD = os.environ.get("APP_DB_PASSWORD", "")

SQLITE_PATH = Path(__file__).parent / "data" / "app.db"


def _parse_host_port(raw_host: str, default_port: int):
    """解析 host:port 合并格式"""
    if raw_host and ":" in raw_host and not raw_host.startswith("["):
        parts = raw_host.rsplit(":", 1)
        try:
            return parts[0], int(parts[1])
        except ValueError:
            pass
    return raw_host, default_port


def main():
    if not SQLITE_PATH.exists():
        print(f"[ERROR] 本地 SQLite 文件不存在: {SQLITE_PATH}")
        sys.exit(1)

    # 解析 PolarDB 连接信息
    host, port = _parse_host_port(POLARDB_HOST_RAW, POLARDB_PORT)
    print(f"[INFO] 源数据库: SQLite ({SQLITE_PATH})")
    print(f"[INFO] 目标数据库: PolarDB ({host}:{port}/{POLARDB_DATABASE}, user={POLARDB_USER})")

    # 连接 PolarDB
    try:
        import psycopg2
        from psycopg2.extras import execute_batch
    except ImportError:
        print("[ERROR] 缺少 psycopg2，请先 pip install psycopg2-binary")
        sys.exit(1)

    try:
        pg_conn = psycopg2.connect(
            host=host,
            port=port,
            database=POLARDB_DATABASE,
            user=POLARDB_USER,
            password=POLARDB_PASSWORD,
            connect_timeout=10,
        )
        pg_conn.autocommit = False
        pg_cur = pg_conn.cursor()
        print("[INFO] PolarDB 连接成功")
    except Exception as e:
        print(f"[ERROR] PolarDB 连接失败: {e}")
        sys.exit(1)

    # 确保 PolarDB 已建表
    print("[INFO] 确保 PolarDB 表结构存在...")
    pg_cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id SERIAL PRIMARY KEY,
            username VARCHAR(64) UNIQUE NOT NULL,
            password_hash VARCHAR(128) NOT NULL,
            role VARCHAR(16) NOT NULL DEFAULT 'user',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    pg_cur.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id VARCHAR(36) PRIMARY KEY,
            user_id INTEGER REFERENCES users(id),
            title VARCHAR(200) DEFAULT '新对话',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    pg_cur.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id VARCHAR(36) PRIMARY KEY,
            conversation_id VARCHAR(36) REFERENCES conversations(id),
            role VARCHAR(16) NOT NULL,
            content TEXT NOT NULL,
            layer VARCHAR(16),
            confidence FLOAT,
            hit BOOLEAN,
            evidence_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    pg_cur.execute("""
        CREATE TABLE IF NOT EXISTS llm_traces (
            id VARCHAR(36) PRIMARY KEY,
            message_id VARCHAR(36) UNIQUE REFERENCES messages(id),
            user_id INTEGER REFERENCES users(id),
            query TEXT NOT NULL,
            context TEXT NOT NULL DEFAULT '',
            source VARCHAR(200) DEFAULT '',
            model VARCHAR(64) DEFAULT '',
            latency_ms INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    pg_cur.execute("""
        CREATE TABLE IF NOT EXISTS eval_sessions (
            id VARCHAR(36) PRIMARY KEY,
            user_id INTEGER REFERENCES users(id),
            name VARCHAR(200) DEFAULT '',
            model_name VARCHAR(100) DEFAULT '',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            metrics_json TEXT NOT NULL DEFAULT '{}',
            results_json TEXT NOT NULL DEFAULT '[]'
        )
    """)
    pg_cur.execute("""
        CREATE TABLE IF NOT EXISTS gen_sessions (
            id VARCHAR(36) PRIMARY KEY,
            user_id INTEGER REFERENCES users(id),
            name VARCHAR(200) DEFAULT '',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            results_json TEXT NOT NULL DEFAULT '[]'
        )
    """)
    pg_conn.commit()
    print("[INFO] 表结构就绪")

    # 连接 SQLite
    lite_conn = sqlite3.connect(str(SQLITE_PATH))
    lite_conn.row_factory = sqlite3.Row
    lite_cur = lite_conn.cursor()

    # ── 迁移 users ──
    print("\n[INFO] 迁移 users...")
    lite_cur.execute("SELECT * FROM users")
    users = lite_cur.fetchall()
    user_id_map = {}  # SQLite id -> PolarDB id
    imported = 0
    for u in users:
        # 检查是否已存在
        pg_cur.execute("SELECT id FROM users WHERE username = %s", (u["username"],))
        existing = pg_cur.fetchone()
        if existing:
            user_id_map[u["id"]] = existing[0]
            print(f"  跳过（已存在）: {u['username']} (PolarDB id={existing[0]})")
            continue
        pg_cur.execute(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (%s, %s, %s, %s) RETURNING id",
            (u["username"], u["password_hash"], u["role"], u["created_at"]),
        )
        new_id = pg_cur.fetchone()[0]
        user_id_map[u["id"]] = new_id
        print(f"  导入: {u['username']} (SQLite id={u['id']} → PolarDB id={new_id})")
        imported += 1
    pg_conn.commit()
    print(f"  users 导入完成: {imported} 条新增, {len(users) - imported} 条跳过")

    # ── 迁移 conversations ──
    print("\n[INFO] 迁移 conversations...")
    lite_cur.execute("SELECT * FROM conversations")
    convs = lite_cur.fetchall()
    imported = 0
    for c in convs:
        pg_user_id = user_id_map.get(c["user_id"])
        if not pg_user_id:
            print(f"  跳过（user_id={c['user_id']} 无映射）: {c['id']}")
            continue
        # 检查是否已存在
        pg_cur.execute("SELECT id FROM conversations WHERE id = %s", (c["id"],))
        if pg_cur.fetchone():
            print(f"  跳过（已存在）: {c['id']}")
            continue
        pg_cur.execute(
            "INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (%s, %s, %s, %s, %s)",
            (c["id"], pg_user_id, c["title"], c["created_at"], c["updated_at"]),
        )
        imported += 1
    pg_conn.commit()
    print(f"  conversations 导入完成: {imported} 条")

    # ── 迁移 messages ──
    print("\n[INFO] 迁移 messages...")
    lite_cur.execute("SELECT * FROM messages")
    msgs = lite_cur.fetchall()
    imported = 0
    for m in msgs:
        # 检查是否已存在
        pg_cur.execute("SELECT id FROM messages WHERE id = %s", (m["id"],))
        if pg_cur.fetchone():
            continue
        # SQLite 的 boolean 存为 0/1 整数，PostgreSQL 需要真正的 bool
        hit_val = bool(m["hit"]) if m["hit"] is not None else None
        pg_cur.execute(
            """INSERT INTO messages (id, conversation_id, role, content, layer, confidence, hit, evidence_json, created_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (
                m["id"], m["conversation_id"], m["role"], m["content"],
                m["layer"], m["confidence"], hit_val, m["evidence_json"],
                m["created_at"],
            ),
        )
        imported += 1
    pg_conn.commit()
    print(f"  messages 导入完成: {imported} 条")

    # ── 迁移 llm_traces ──
    print("\n[INFO] 迁移 llm_traces...")
    lite_cur.execute("SELECT * FROM llm_traces")
    traces = lite_cur.fetchall()
    imported = 0
    for t in traces:
        pg_user_id = user_id_map.get(t["user_id"])
        if not pg_user_id:
            continue
        # 检查是否已存在
        pg_cur.execute("SELECT id FROM llm_traces WHERE id = %s", (t["id"],))
        if pg_cur.fetchone():
            continue
        pg_cur.execute(
            """INSERT INTO llm_traces (id, message_id, user_id, query, context, source, model, latency_ms, created_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (
                t["id"], t["message_id"], pg_user_id, t["query"],
                t["context"], t["source"], t["model"], t["latency_ms"],
                t["created_at"],
            ),
        )
        imported += 1
    pg_conn.commit()
    print(f"  llm_traces 导入完成: {imported} 条")

    # ── 迁移 eval_sessions ──
    print("\n[INFO] 迁移 eval_sessions...")
    lite_cur.execute("SELECT * FROM eval_sessions")
    sessions = lite_cur.fetchall()
    imported = 0
    for s in sessions:
        pg_user_id = user_id_map.get(s["user_id"])
        if not pg_user_id:
            continue
        pg_cur.execute("SELECT id FROM eval_sessions WHERE id = %s", (s["id"],))
        if pg_cur.fetchone():
            continue
        pg_cur.execute(
            """INSERT INTO eval_sessions (id, user_id, name, model_name, created_at, metrics_json, results_json)
               VALUES (%s, %s, %s, %s, %s, %s, %s)""",
            (
                s["id"], pg_user_id, s["name"], s["model_name"],
                s["created_at"], s["metrics_json"], s["results_json"],
            ),
        )
        imported += 1
    pg_conn.commit()
    print(f"  eval_sessions 导入完成: {imported} 条")

    # ── 迁移 gen_sessions ──
    print("\n[INFO] 迁移 gen_sessions...")
    lite_cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='gen_sessions'")
    if lite_cur.fetchone():
        lite_cur.execute("SELECT * FROM gen_sessions")
        gen_sessions = lite_cur.fetchall()
        imported = 0
        skipped = 0
        for s in gen_sessions:
            pg_user_id = user_id_map.get(s["user_id"])
            if not pg_user_id:
                skipped += 1
                continue
            pg_cur.execute("SELECT id FROM gen_sessions WHERE id = %s", (s["id"],))
            if pg_cur.fetchone():
                skipped += 1
                continue
            pg_cur.execute(
                """INSERT INTO gen_sessions (id, user_id, name, created_at, results_json)
                   VALUES (%s, %s, %s, %s, %s)""",
                (s["id"], pg_user_id, s["name"], s["created_at"], s["results_json"]),
            )
            imported += 1
        pg_conn.commit()
        print(f"  gen_sessions 导入完成: {imported} 条新增, {skipped} 条跳过")
    else:
        print("  SQLite 中无 gen_sessions 表，跳过")

    # ── 清理 ──
    lite_conn.close()
    pg_cur.close()
    pg_conn.close()
    print("\n[DONE] 迁移完成！")


if __name__ == "__main__":
    main()
