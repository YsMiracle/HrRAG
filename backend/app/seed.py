"""初始化 admin / demo 用户（默认密码可通过环境变量覆盖，生产部署请务必修改）"""
from __future__ import annotations

import os
import secrets

from app.auth import hash_password
from app.database import SessionLocal, init_db
from app.models import User, SYSTEM_ADMIN_USERNAMES

SEED_USERS = [
    {"username": "admin", "password": os.environ.get("ADMIN_INITIAL_PASSWORD", "admin123"), "role": "admin"},
    {"username": "demo", "password": os.environ.get("DEMO_INITIAL_PASSWORD", "demo123"), "role": "user"},
]


def seed():
    init_db()
    db = SessionLocal()
    try:
        for u in SEED_USERS:
            existing = db.query(User).filter(User.username == u["username"]).first()
            if existing:
                print(f"  跳过（已存在）: {u['username']}")
                continue
            db.add(User(
                username=u["username"],
                password_hash=hash_password(u["password"]),
                role=u["role"],
            ))
            print(f"  创建用户: {u['username']} / {u['password']} ({u['role']})")
        # SessionLocal 为 autoflush=False：必须先 flush，否则下方 system admin
        # 自愈查询看不到刚 add 的 admin，会重复插入触发 UNIQUE 冲突导致整体回滚
        db.flush()
        # system admin账号（admin 等受保护账号）：角色恒为 admin（自愈），
        # 不存在时自动创建（随机不可登录密码，可由管理员在后台重置）
        for name in sorted(SYSTEM_ADMIN_USERNAMES):
            existing = db.query(User).filter(User.username == name).first()
            if existing:
                if existing.role != "admin":
                    existing.role = "admin"
                    print(f"  system admin权限自愈: {name} → admin")
                continue
            db.add(User(
                username=name,
                password_hash=hash_password(secrets.token_urlsafe(32)),
                role="admin",
            ))
            print(f"  创建system admin: {name}（随机密码，可由管理员在后台重置）")
        db.commit()
        print("种子用户初始化完成")
    finally:
        db.close()


if __name__ == "__main__":
    print("初始化种子用户...")
    seed()
