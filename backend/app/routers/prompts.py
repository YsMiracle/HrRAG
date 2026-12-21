# -*- coding: utf-8 -*-
"""
提示词模板路由
═══════════════════════════════════════════════════════════════════
权限口径：
- 列表 / 切换启用 / 新建：全体登录用户（切换全局生效）；
- 编辑 / 删除 / 恢复内置默认：仅管理员。
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.deps import get_current_user, require_admin
from app.models import User
from app import prompt_templates as pt

router = APIRouter(prefix="/prompts", tags=["prompts"])


class PromptCreate(BaseModel):
    name: str
    content: str


class PromptUpdate(BaseModel):
    name: str
    content: str


class PromptActivate(BaseModel):
    id: str


@router.get("", summary="提示词模板列表＋当前启用 ID")
def list_prompt_templates(user: User = Depends(get_current_user)):
    return pt.list_templates()


@router.post("", summary="新建提示词模板（全体登录用户）")
def create_prompt_template(req: PromptCreate, user: User = Depends(get_current_user)):
    try:
        return pt.create_template(req.name, req.content, getattr(user, "username", "") or "")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/activate", summary="切换启用模板（全体登录用户，全局生效）")
def activate_prompt_template(req: PromptActivate, user: User = Depends(get_current_user)):
    try:
        return {"active_id": pt.activate_template(req.id)}
    except KeyError:
        raise HTTPException(status_code=404, detail="提示词模板不存在")


@router.put("/{template_id}", summary="编辑提示词模板（仅管理员）")
def update_prompt_template(template_id: str, req: PromptUpdate, user: User = Depends(require_admin)):
    try:
        return pt.update_template(template_id, req.name, req.content)
    except KeyError:
        raise HTTPException(status_code=404, detail="提示词模板不存在")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/{template_id}", summary="删除提示词模板（仅管理员）")
def delete_prompt_template(template_id: str, user: User = Depends(require_admin)):
    try:
        return pt.delete_template(template_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="提示词模板不存在")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{template_id}/reset", summary="恢复内置模板默认内容（仅管理员）")
def reset_prompt_template(template_id: str, user: User = Depends(require_admin)):
    try:
        return pt.reset_template(template_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="提示词模板不存在")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))