"""认证路由（本地账号密码登录）"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.auth import create_access_token, verify_password
from app.database import get_db
from app.deps import get_current_user
from app.models import User

logger = logging.getLogger(__name__)

router = APIRouter(tags=["auth"])


class LoginRequest(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    id: int
    username: str
    role: str
    can_config_model: bool = False

    model_config = {"from_attributes": True}


class LoginResponse(BaseModel):
    access_token: str
    user: UserOut


class TokenResponse(BaseModel):
    """OAuth2 标准令牌响应（Swagger UI 授权专用，附带用户信息便于核对）"""
    access_token: str
    token_type: str = "bearer"
    user: UserOut


def _authenticate_user(db: Session, username: str, password: str) -> User:
    """本地账号验证（admin / demo 等种子账号或管理员创建的账号）"""
    user = db.query(User).filter(User.username == username).first()
    if not user or not verify_password(password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户名或密码错误")
    return user


@router.post("/login", response_model=LoginResponse)
def login(req: LoginRequest, db: Session = Depends(get_db)):
    """用户登录（JSON，前端使用）：本地账号密码验证，签发本系统 JWT。"""
    user = _authenticate_user(db, req.username, req.password)
    token = create_access_token(user.id, user.username, user.role)
    logger.info("登录成功：%s（role=%s）", user.username, user.role)
    return LoginResponse(access_token=token, user=UserOut.model_validate(user))


@router.post("/token", response_model=TokenResponse, summary="获取访问令牌（OAuth2 密码模式，Swagger UI 授权入口）")
def issue_token(
    form: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    """OAuth2 标准令牌端点（API 调试 / 程序化调用入口）：本地账号验证，签发本系统 JWT。"""
    user = _authenticate_user(db, form.username, form.password)
    token = create_access_token(user.id, user.username, user.role)
    logger.info("令牌签发（OAuth2 密码模式）：%s（role=%s）", user.username, user.role)
    return TokenResponse(access_token=token, user=UserOut.model_validate(user))


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return UserOut.model_validate(user)