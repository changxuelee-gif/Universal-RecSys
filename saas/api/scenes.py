"""场景管理路由模块

提供推荐场景的CRUD管理接口，包括创建、查询、更新、删除和激活场景。
"""

import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from saas.auth.deps import get_current_active_user
from saas.core.context import get_current_tenant_id
from saas.database.session import get_db
from saas.models.scene import Scene
from saas.models.user import User
from saas.services.base import BaseService

router = APIRouter(prefix="/api/v1/scenes", tags=["场景管理"])

scene_service = BaseService[Scene, "SceneCreate", "SceneUpdate"](Scene)


class SceneCreate(BaseModel):
    """创建场景请求模型"""
    name: str = Field(..., min_length=2, max_length=100, description="场景名称")
    slug: str = Field(..., min_length=2, max_length=50, description="场景标识（小写字母数字中划线）")
    description: Optional[str] = Field(None, max_length=500, description="场景描述")
    scene_type: Optional[str] = Field("custom", description="场景类型")
    item_fields_config: Optional[Dict[str, Any]] = Field(None, description="物品字段配置")
    user_fields_config: Optional[Dict[str, Any]] = Field(None, description="用户字段配置")
    behavior_weights: Optional[Dict[str, Any]] = Field(None, description="行为权重配置")
    config: Optional[Dict[str, Any]] = Field(None, description="其他配置")

    @field_validator("slug")
    @classmethod
    def validate_slug(cls, v: str) -> str:
        if not re.match(r"^[a-z0-9-]+$", v):
            raise ValueError("slug只能包含小写字母、数字和中划线")
        return v


class SceneUpdate(BaseModel):
    """更新场景请求模型"""
    name: Optional[str] = Field(None, min_length=2, max_length=100, description="场景名称")
    description: Optional[str] = Field(None, max_length=500, description="场景描述")
    item_fields_config: Optional[Dict[str, Any]] = Field(None, description="物品字段配置")
    user_fields_config: Optional[Dict[str, Any]] = Field(None, description="用户字段配置")
    behavior_weights: Optional[Dict[str, Any]] = Field(None, description="行为权重配置")
    config: Optional[Dict[str, Any]] = Field(None, description="其他配置")


class SceneResponse(BaseModel):
    """场景响应模型"""
    id: int
    name: str
    slug: str
    description: Optional[str]
    scene_type: str
    status: str
    item_fields_config: Optional[Dict[str, Any]]
    user_fields_config: Optional[Dict[str, Any]]
    behavior_weights: Optional[Dict[str, Any]]
    config: Optional[Dict[str, Any]]
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


def _scene_to_response(scene: Scene) -> Dict[str, Any]:
    """将Scene模型转换为响应字典"""
    return {
        "id": scene.id,
        "name": scene.name,
        "slug": scene.slug,
        "description": scene.description,
        "scene_type": scene.scene_type,
        "status": scene.status,
        "item_fields_config": scene.item_fields_config,
        "user_fields_config": scene.user_fields_config,
        "behavior_weights": scene.behavior_weights,
        "config": scene.config,
        "created_at": scene.created_at,
        "updated_at": scene.updated_at,
    }


@router.post(
    "/",
    summary="创建场景",
    description="创建新的推荐场景，slug在租户内必须唯一",
)
async def create_scene(
    request: SceneCreate,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """创建场景"""
    tenant_id = get_current_tenant_id()

    existing = await db.execute(
        select(Scene).where(
            Scene.tenant_id == tenant_id,
            Scene.slug == request.slug,
            Scene.is_deleted == False,
        )
    )
    if existing.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": 400, "message": "该场景标识已存在"},
        )

    scene_data = request.model_dump()
    scene_data["status"] = "initializing"
    scene_data["is_deleted"] = False
    scene = await scene_service.create_with_data(db, scene_data)

    return {"code": 0, "message": "success", "data": _scene_to_response(scene)}


@router.get(
    "/",
    summary="列出场景",
    description="分页列出当前租户所有场景",
)
async def list_scenes(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """列出场景列表"""
    filters = {"is_deleted": False}
    items, total = await scene_service.list(
        db, page=page, page_size=page_size, filters=filters
    )

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": [_scene_to_response(s) for s in items],
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.get(
    "/{scene_id}",
    summary="获取场景详情",
    description="根据ID获取场景详情",
)
async def get_scene(
    scene_id: int,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """获取场景详情"""
    scene = await scene_service.get_by_id(db, scene_id)
    if not scene or scene.is_deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "场景不存在"},
        )

    return {"code": 0, "message": "success", "data": _scene_to_response(scene)}


@router.put(
    "/{scene_id}",
    summary="更新场景",
    description="更新场景信息",
)
async def update_scene(
    scene_id: int,
    request: SceneUpdate,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """更新场景"""
    scene = await scene_service.get_by_id(db, scene_id)
    if not scene or scene.is_deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "场景不存在"},
        )

    update_data = request.model_dump(exclude_unset=True)
    scene = await scene_service.update(db, scene, update_data)

    return {"code": 0, "message": "success", "data": _scene_to_response(scene)}


@router.delete(
    "/{scene_id}",
    summary="删除场景",
    description="软删除场景（设置is_deleted=True）",
)
async def delete_scene(
    scene_id: int,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """删除场景"""
    scene = await scene_service.get_by_id(db, scene_id)
    if not scene or scene.is_deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "场景不存在"},
        )

    scene = await scene_service.soft_delete(db, scene_id)
    return {"code": 0, "message": "场景已删除", "data": None}


@router.post(
    "/{scene_id}/activate",
    summary="激活场景",
    description="激活场景（训练完成后切换到online或waiting_data状态）",
)
async def activate_scene(
    scene_id: int,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """激活场景"""
    scene = await scene_service.get_by_id(db, scene_id)
    if not scene or scene.is_deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "场景不存在"},
        )

    from sqlalchemy import func
    from saas.models.item import Item
    from saas.models.behavior import Behavior

    item_count = await db.scalar(
        select(func.count()).select_from(Item).where(
            Item.tenant_id == get_current_tenant_id(),
            Item.scene_id == scene_id,
        )
    )
    behavior_count = await db.scalar(
        select(func.count()).select_from(Behavior).where(
            Behavior.tenant_id == get_current_tenant_id(),
            Behavior.scene_id == scene_id,
        )
    )

    if item_count < 10 or behavior_count < 50:
        scene.status = "waiting_data"
    else:
        scene.status = "online"

    db.add(scene)
    await db.commit()
    await db.refresh(scene)

    return {"code": 0, "message": "success", "data": _scene_to_response(scene)}
