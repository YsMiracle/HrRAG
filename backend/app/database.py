"""数据库连接与初始化 — 支持 SQLite（本地开发） / PostgreSQL PolarDB（生产）

职责划分：
  - PostgreSQL/PolarDB（可选，配置 APP_DB_HOST 启用）：应用表 users/conversations/messages 等
  - 本地默认：SQLite（data/app.db），零外部依赖
  - PostgreSQL 不可达时自动回退 SQLite，确保服务可启动
"""
from __future__ import annotations

import logging

import psycopg2
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, DeclarativeBase

from config import DB_PATH, APP_DB_HOST, APP_DB_PORT, APP_DB_NAME, APP_DB_USER, APP_DB_PASSWORD, _parse_host_port, APP_DB_POOL_SIZE, APP_DB_MAX_OVERFLOW, APP_DB_POOL_TIMEOUT

logger = logging.getLogger(__name__)

DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def _sqlite_engine():
    """创建 SQLite 引擎（本地开发 / PolarDB 不可达时回退）"""
    return create_engine(
        f"sqlite:///{DB_PATH}",
        connect_args={"check_same_thread": False},
    )


def _build_engine():
    """根据环境变量自动选择数据库引擎：
    - 生产环境（有 APP_DB_HOST）：先测试连接，成功则用 PostgreSQL PolarDB + 连接池
    - 本地开发（无环境变量）：使用 SQLite
    - PolarDB 不可达时自动回退 SQLite，确保服务可启动
    """
    if APP_DB_HOST:
        host, port = _parse_host_port(APP_DB_HOST, APP_DB_PORT)

        def _pg_connect():
            return psycopg2.connect(
                host=host,
                port=port,
                database=APP_DB_NAME,
                user=APP_DB_USER,
                password=APP_DB_PASSWORD,
                connect_timeout=10,
                # TCP keepalive：池内连接被网关/NAT 静默断开后，pre_ping 探活
                # 会在约 20s 内失败并重建连接，而不是无限阻塞问答链路。
                keepalives=1,
                keepalives_idle=10,
                keepalives_interval=5,
                keepalives_count=2,
            )

        try:
            test_conn = _pg_connect()
            test_conn.close()
            logger.info(
                f"应用数据库：PostgreSQL（host={host}:{port}, db={APP_DB_NAME}, "
                f"pool_size={APP_DB_POOL_SIZE}, max_overflow={APP_DB_MAX_OVERFLOW}, "
                f"pool_timeout={APP_DB_POOL_TIMEOUT}s）"
            )
            return create_engine(
                "postgresql+psycopg2://",
                creator=_pg_connect,
                pool_size=APP_DB_POOL_SIZE,
                max_overflow=APP_DB_MAX_OVERFLOW,
                pool_timeout=APP_DB_POOL_TIMEOUT,
                pool_recycle=1800,
                pool_pre_ping=True,
            )
        except Exception as e:
            logger.warning(f"PolarDB 应用数据库连接失败（{e}），回退到 SQLite（{DB_PATH}）")

    logger.info(f"应用数据库：SQLite（{DB_PATH}）")
    return _sqlite_engine()


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _ensure_sqlite_user_columns(_engine) -> None:
    """SQLite 降级库 users 表增量迁移（create_all 不会为已存在表补新列）。"""
    try:
        with _engine.connect() as conn:
            cols = {row[1] for row in conn.execute(text("PRAGMA table_info(users)"))}
            if cols and "can_config_model" not in cols:
                conn.execute(text(
                    "ALTER TABLE users ADD COLUMN can_config_model BOOLEAN DEFAULT 0"
                ))
                conn.commit()
    except Exception as e:
        logger.warning(f"SQLite users.can_config_model 列迁移跳过: {e}")


def get_sqlite_fallback_session():
    """获取 SQLite 降级会话（PolarDB 写入失败时的兜底）。

    确保 SQLite 表结构存在，返回独立的 Session。
    用于后台保存消息时 PolarDB 不可达或写入失败的降级场景。
    """
    _engine = _sqlite_engine()
    from app import models  # noqa: F401  确保所有模型已注册
    Base.metadata.create_all(bind=_engine)
    _ensure_sqlite_user_columns(_engine)
    _session = sessionmaker(autocommit=False, autoflush=False, bind=_engine)
    return _session()


def init_db():
    """创建所有应用表。
    
    安全网：如果 create_all 因数据库连接失败，回退到 SQLite 并重试。
    """
    from app import models  # noqa: F401
    global engine, SessionLocal
    try:
        Base.metadata.create_all(bind=engine)
    except Exception as e:
        logger.warning(f"数据库表初始化失败（{e}），回退到 SQLite 重试...")
        engine = _sqlite_engine()
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        try:
            Base.metadata.create_all(bind=engine)
        except Exception as e2:
            logger.error(f"SQLite 回退也失败（{e2}），服务将以降级模式启动")

    # 增量迁移：为已存在的 messages 表添加 feedback 列（create_all 不会添加新列）
    try:
        with engine.connect() as conn:
            dialect = engine.dialect.name
            if dialect == "postgresql":
                conn.execute(text(
                    "ALTER TABLE messages ADD COLUMN IF NOT EXISTS feedback VARCHAR(16)"
                ))
            else:  # sqlite
                result = conn.execute(text("PRAGMA table_info(messages)"))
                cols = {row[1] for row in result}
                if "feedback" not in cols:
                    conn.execute(text(
                        "ALTER TABLE messages ADD COLUMN feedback VARCHAR(16)"
                    ))
            conn.commit()
    except Exception as e:
        logger.warning(f"messages.feedback 列迁移跳过: {e}")

    # 增量迁移：为已存在的 trace_logs 表添加 message_id 列
    try:
        with engine.connect() as conn:
            dialect = engine.dialect.name
            if dialect == "postgresql":
                conn.execute(text(
                    "ALTER TABLE trace_logs ADD COLUMN IF NOT EXISTS message_id VARCHAR(64)"
                ))
                conn.execute(text(
                    "CREATE INDEX IF NOT EXISTS ix_trace_logs_message_id ON trace_logs (message_id)"
                ))
            else:  # sqlite
                result = conn.execute(text("PRAGMA table_info(trace_logs)"))
                cols = {row[1] for row in result}
                if "message_id" not in cols:
                    conn.execute(text(
                        "ALTER TABLE trace_logs ADD COLUMN message_id VARCHAR(64)"
                    ))
            conn.commit()
    except Exception as e:
        logger.warning(f"trace_logs.message_id 列迁移跳过: {e}")

    # 增量迁移：为已存在的 users 表添加 can_config_model 列（模型接入配置权限）
    try:
        with engine.connect() as conn:
            dialect = engine.dialect.name
            if dialect == "postgresql":
                conn.execute(text(
                    "ALTER TABLE users ADD COLUMN IF NOT EXISTS can_config_model BOOLEAN DEFAULT FALSE"
                ))
            else:  # sqlite
                result = conn.execute(text("PRAGMA table_info(users)"))
                cols = {row[1] for row in result}
                if "can_config_model" not in cols:
                    conn.execute(text(
                        "ALTER TABLE users ADD COLUMN can_config_model BOOLEAN DEFAULT 0"
                    ))
            conn.commit()
    except Exception as e:
        logger.warning(f"users.can_config_model 列迁移跳过: {e}")


def sync_sqlite_to_polardb():
    """启动时将 SQLite 降级数据同步到 PolarDB（PolarDB 为准）。

    当 PolarDB 可达时，检查 SQLite 中是否存在 PolarDB 没有的数据
    （之前 PolarDB 不可达时降级写入的），将其迁移到 PolarDB，确保数据一致。

    仅在主引擎为 PostgreSQL 时执行；SQLite 模式下跳过。
    """
    from app import models  # noqa: F401
    from app.models import User, Conversation, Message, LlmTrace, EvalSession, GenSession

    # 判断主引擎是否为 PostgreSQL
    if not str(engine.url).startswith("postgresql"):
        logger.info("主引擎非 PostgreSQL，跳过 SQLite→PolarDB 同步")
        return

    try:
        lite_db = get_sqlite_fallback_session()
    except Exception as e:
        logger.info(f"SQLite 降级库不可用，跳过同步: {e}")
        return

    # ── 判空短路：降级库无任何数据时直接返回（正常重启零 PG 往返）──
    # 旧实现无论有无可同步数据都全表遍历 + 逐行 PG get，历史消息多时
    # O(N) 网络往返可达分钟级；现在空库仅 6 次本地 SQLite count。
    _tables = (User, Conversation, Message, LlmTrace, EvalSession, GenSession)
    try:
        if not any(lite_db.query(m).count() for m in _tables):
            logger.info("SQLite→PolarDB 同步: 降级库为空，跳过")
            lite_db.close()
            return
    except Exception as e:
        logger.info(f"SQLite 降级库读取失败，跳过同步: {e}")
        lite_db.close()
        return

    polar_db = SessionLocal()
    user_count = 0
    conv_count = 0
    msg_count = 0
    trace_count = 0
    eval_count = 0
    gen_count = 0

    def _existing_ids(model, ids) -> set:
        """批量拉取 PG 已存在 id 集合（分块 IN，消灭逐行 get 网络往返）"""
        out: set = set()
        ids = list(ids)
        for i in range(0, len(ids), 1000):
            chunk = ids[i:i + 1000]
            rows = polar_db.query(model.id).filter(model.id.in_(chunk)).all()
            out.update(r[0] for r in rows)
        return out

    try:
        # 1. 同步 Users（PolarDB 中不存在的，批量判重 + 批量写入）
        lite_users = lite_db.query(User).all()
        if lite_users:
            existing = _existing_ids(User, [u.id for u in lite_users])
            for lu in lite_users:
                if lu.id not in existing:
                    polar_db.add(User(
                        id=lu.id, username=lu.username, password_hash=lu.password_hash,
                        role=lu.role, created_at=lu.created_at,
                    ))
                    user_count += 1
            if user_count:
                polar_db.flush()

        # 2. 同步 Conversations + Messages + Traces（全量一次拉取，批量判重）
        lite_convs = lite_db.query(Conversation).all()
        if lite_convs:
            existing_convs = _existing_ids(Conversation, [c.id for c in lite_convs])
            for lc in lite_convs:
                if lc.id not in existing_convs:
                    polar_db.add(Conversation(
                        id=lc.id, user_id=lc.user_id, title=lc.title,
                        created_at=lc.created_at, updated_at=lc.updated_at,
                    ))
                    conv_count += 1
            polar_db.flush()  # 先落会话，满足消息外键

        lite_msgs = lite_db.query(Message).all()
        migrated_msg_ids: list = []
        if lite_msgs:
            existing_msgs = _existing_ids(Message, [m.id for m in lite_msgs])
            for lm in lite_msgs:
                if lm.id not in existing_msgs:
                    polar_db.add(Message(
                        id=lm.id, conversation_id=lm.conversation_id, role=lm.role,
                        content=lm.content, layer=lm.layer, confidence=lm.confidence,
                        hit=lm.hit, evidence_json=lm.evidence_json, created_at=lm.created_at,
                    ))
                    migrated_msg_ids.append(lm.id)
                    msg_count += 1
            if msg_count:
                polar_db.flush()

        # 仅迁移新迁入消息的 trace（与旧逻辑语义一致）
        if migrated_msg_ids:
            lite_traces = []
            for i in range(0, len(migrated_msg_ids), 1000):
                chunk = migrated_msg_ids[i:i + 1000]
                lite_traces.extend(
                    lite_db.query(LlmTrace).filter(LlmTrace.message_id.in_(chunk)).all()
                )
            if lite_traces:
                existing_traces = _existing_ids(LlmTrace, [t.id for t in lite_traces])
                for lt in lite_traces:
                    if lt.id not in existing_traces:
                        polar_db.add(LlmTrace(
                            id=lt.id, message_id=lt.message_id,
                            user_id=lt.user_id, query=lt.query,
                            context=lt.context, source=lt.source,
                            model=lt.model, latency_ms=lt.latency_ms,
                            created_at=lt.created_at,
                        ))
                        trace_count += 1

        # 3. 同步评测历史与生成历史（独立表，批量按 id 去重）
        lite_evals = lite_db.query(EvalSession).all()
        if lite_evals:
            existing = _existing_ids(EvalSession, [e.id for e in lite_evals])
            for le in lite_evals:
                if le.id not in existing:
                    polar_db.add(EvalSession(
                        id=le.id, user_id=le.user_id, name=le.name,
                        model_name=le.model_name, created_at=le.created_at,
                        metrics_json=le.metrics_json, results_json=le.results_json,
                    ))
                    eval_count += 1
        lite_gens = lite_db.query(GenSession).all()
        if lite_gens:
            existing = _existing_ids(GenSession, [g.id for g in lite_gens])
            for lg in lite_gens:
                if lg.id not in existing:
                    polar_db.add(GenSession(
                        id=lg.id, user_id=lg.user_id, name=lg.name,
                        created_at=lg.created_at, results_json=lg.results_json,
                    ))
                    gen_count += 1

        polar_db.commit()

        if conv_count or msg_count or trace_count or user_count or eval_count or gen_count:
            logger.info(
                f"SQLite→PolarDB 同步完成: {user_count} 用户, {conv_count} 会话, "
                f"{msg_count} 消息, {trace_count} traces, "
                f"{eval_count} 评测历史, {gen_count} 生成历史"
            )
        else:
            logger.info("SQLite→PolarDB 同步完成: 无需同步的数据")

    except Exception as e:
        logger.error(f"SQLite→PolarDB 同步失败: {e}", exc_info=True)
        polar_db.rollback()
    finally:
        polar_db.close()
        lite_db.close()

