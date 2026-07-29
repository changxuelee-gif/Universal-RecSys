"""C端用户与行为路由模块

提供C端用户管理和行为上报、查询、统计接口。
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from saas.auth.deps import get_current_active_user
from saas.core.context import get_current_tenant_id
from saas.database.session import get_db
from saas.models.behavior import Behavior
from saas.models.c_user import CUser
from saas.models.item import Item
from saas.models.scene import Scene
from saas.models.user import User
from saas.services.base import BaseService

router = APIRouter(prefix="/api/v1", tags=["C端用户与行为"])

cuser_service = BaseService[CUser, "CUserCreate", "CUserUpdate"](CUser)
behavior_service = BaseService[Behavior, "BehaviorCreate", "BehaviorCreate"](Behavior)

VALID_BEHAVIOR_TYPES = {"view", "click", "like", "purchase", "rating", "share", "favorite"}


class CUserCreate(BaseModel):
    """创建C端用户请求模型"""
    user_id: str = Field(..., min_length=1, max_length=100, description="C端用户ID")
    profile: Optional[Dict[str, Any]] = Field(None, description="用户画像")


class CUserUpdate(BaseModel):
    """更新C端用户请求模型"""
    profile: Optional[Dict[str, Any]] = Field(None, description="用户画像")


class CUserResponse(BaseModel):
    """C端用户响应模型"""
    id: int
    user_id: str
    scene_id: int
    profile: Optional[Dict[str, Any]]
    registered_at: Optional[datetime]
    last_active_at: Optional[datetime]
    created_at: datetime

    model_config = {"from_attributes": True}


class BatchCUserCreate(BaseModel):
    """批量创建C端用户请求模型"""
    users: List[CUserCreate] = Field(..., max_length=500, description="用户列表（最多500个）")


class BehaviorCreate(BaseModel):
    """创建行为请求模型"""
    user_id: str = Field(..., min_length=1, max_length=100, description="C端用户ID")
    item_id: str = Field(..., min_length=1, max_length=100, description="物品ID")
    behavior_type: str = Field(..., description="行为类型")
    context: Optional[Dict[str, Any]] = Field(None, description="上下文信息")
    weight: Optional[float] = Field(1.0, description="行为权重")
    rating: Optional[float] = Field(None, description="评分值")

    @field_validator("behavior_type")
    @classmethod
    def validate_behavior_type(cls, v: str) -> str:
        if v not in VALID_BEHAVIOR_TYPES:
            raise ValueError(f"无效的行为类型，支持: {', '.join(VALID_BEHAVIOR_TYPES)}")
        return v


class BehaviorResponse(BaseModel):
    """行为响应模型"""
    id: int
    user_id: str
    item_id: str
    behavior_type: str
    timestamp: datetime
    context: Optional[Dict[str, Any]]
    weight: float
    rating: Optional[float]

    model_config = {"from_attributes": True}


class BatchBehaviorCreate(BaseModel):
    """批量创建行为请求模型"""
    behaviors: List[BehaviorCreate] = Field(..., max_length=500, description="行为列表（最多500条）")


class FailedCUserInfo(BaseModel):
    """失败用户信息"""
    index: int
    error: str
    user_id: Optional[str] = None


class BatchCUserResponse(BaseModel):
    """批量创建用户响应"""
    success_count: int
    failed_users: List[FailedCUserInfo]


class FailedBehaviorInfo(BaseModel):
    """失败行为信息"""
    index: int
    error: str
    user_id: Optional[str] = None
    item_id: Optional[str] = None


class BatchBehaviorResponse(BaseModel):
    """批量创建行为响应"""
    success_count: int
    failed_behaviors: List[FailedBehaviorInfo]


def _cuser_to_response(cuser: CUser) -> Dict[str, Any]:
    return {
        "id": cuser.id,
        "user_id": cuser.user_id,
        "scene_id": cuser.scene_id,
        "profile": cuser.profile,
        "registered_at": cuser.registered_at,
        "last_active_at": cuser.last_active_at,
        "created_at": cuser.created_at,
    }


def _behavior_to_response(behavior: Behavior) -> Dict[str, Any]:
    return {
        "id": behavior.id,
        "user_id": behavior.user_id,
        "item_id": behavior.item_id,
        "behavior_type": behavior.behavior_type,
        "timestamp": behavior.timestamp,
        "context": behavior.context,
        "weight": behavior.weight,
        "rating": behavior.rating,
    }


async def _verify_scene_access(db: AsyncSession, scene_id: int, tenant_id: int) -> Scene:
    result = await db.execute(
        select(Scene).where(
            Scene.id == scene_id,
            Scene.tenant_id == tenant_id,
            Scene.is_deleted == False,
        )
    )
    scene = result.scalar_one_or_none()
    if not scene:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "场景不存在"},
        )
    return scene


# C端用户路由

@router.post(
    "/scenes/{scene_id}/users",
    summary="创建C端用户",
    description="在指定场景下创建一个C端用户",
)
async def create_cuser(
    scene_id: int,
    request: CUserCreate,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    existing = await db.execute(
        select(CUser).where(
            CUser.tenant_id == tenant_id,
            CUser.scene_id == scene_id,
            CUser.user_id == request.user_id,
        )
    )
    if existing.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": 400, "message": "该用户ID已存在"},
        )

    now = datetime.utcnow()
    cuser_data = request.model_dump()
    cuser_data["scene_id"] = scene_id
    cuser_data["registered_at"] = now
    cuser_data["last_active_at"] = now
    cuser = await cuser_service.create_with_data(db, cuser_data)

    return {"code": 0, "message": "success", "data": _cuser_to_response(cuser)}


@router.post(
    "/scenes/{scene_id}/users/batch",
    summary="批量创建C端用户",
    description="批量创建C端用户（一次最多500个）",
)
async def batch_create_cusers(
    scene_id: int,
    request: BatchCUserCreate,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    if len(request.users) > 500:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": 400, "message": "一次最多创建500个用户"},
        )

    success_count = 0
    failed_users: List[FailedCUserInfo] = []
    now = datetime.utcnow()

    for idx, user_data in enumerate(request.users):
        try:
            existing = await db.execute(
                select(CUser).where(
                    CUser.tenant_id == tenant_id,
                    CUser.scene_id == scene_id,
                    CUser.user_id == user_data.user_id,
                )
            )
            if existing.scalar_one_or_none():
                failed_users.append(FailedCUserInfo(
                    index=idx,
                    error="用户ID已存在",
                    user_id=user_data.user_id,
                ))
                continue

            user_dict = user_data.model_dump()
            user_dict["scene_id"] = scene_id
            user_dict["tenant_id"] = tenant_id
            user_dict["registered_at"] = now
            user_dict["last_active_at"] = now
            db.add(CUser(**user_dict))
            success_count += 1
        except Exception as e:
            failed_users.append(FailedCUserInfo(
                index=idx,
                error=str(e),
                user_id=user_data.user_id if hasattr(user_data, 'user_id') else None,
            ))

    await db.commit()

    return {
        "code": 0,
        "message": "success",
        "data": BatchCUserResponse(
            success_count=success_count,
            failed_users=failed_users,
        ).model_dump(),
    }


@router.get(
    "/scenes/{scene_id}/users",
    summary="列出C端用户",
    description="分页列出场景下的C端用户",
)
async def list_cusers(
    scene_id: int,
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    query = select(CUser).where(
        CUser.tenant_id == tenant_id,
        CUser.scene_id == scene_id,
    )
    count_query = select(func.count()).select_from(CUser).where(
        CUser.tenant_id == tenant_id,
        CUser.scene_id == scene_id,
    )

    total = await db.scalar(count_query) or 0
    query = query.order_by(CUser.created_at.desc()).offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    users = list(result.scalars().all())

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": [_cuser_to_response(u) for u in users],
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.get(
    "/scenes/{scene_id}/users/{user_id_str}",
    summary="获取C端用户",
    description="根据user_id获取C端用户详情",
)
async def get_cuser(
    scene_id: int,
    user_id_str: str,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    result = await db.execute(
        select(CUser).where(
            CUser.tenant_id == tenant_id,
            CUser.scene_id == scene_id,
            CUser.user_id == user_id_str,
        )
    )
    cuser = result.scalar_one_or_none()
    if not cuser:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "用户不存在"},
        )

    return {"code": 0, "message": "success", "data": _cuser_to_response(cuser)}


@router.put(
    "/scenes/{scene_id}/users/{user_id_str}",
    summary="更新C端用户",
    description="更新C端用户信息",
)
async def update_cuser(
    scene_id: int,
    user_id_str: str,
    request: CUserUpdate,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    result = await db.execute(
        select(CUser).where(
            CUser.tenant_id == tenant_id,
            CUser.scene_id == scene_id,
            CUser.user_id == user_id_str,
        )
    )
    cuser = result.scalar_one_or_none()
    if not cuser:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "用户不存在"},
        )

    update_data = request.model_dump(exclude_unset=True)
    update_data["last_active_at"] = datetime.utcnow()
    cuser = await cuser_service.update(db, cuser, update_data)

    return {"code": 0, "message": "success", "data": _cuser_to_response(cuser)}


# 行为路由

@router.post(
    "/scenes/{scene_id}/behaviors",
    summary="上报单条行为",
    description="上报一条用户行为数据",
)
async def create_behavior(
    scene_id: int,
    request: BehaviorCreate,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    user_result = await db.execute(
        select(CUser).where(
            CUser.tenant_id == tenant_id,
            CUser.scene_id == scene_id,
            CUser.user_id == request.user_id,
        )
    )
    cuser = user_result.scalar_one_or_none()
    if not cuser:
        cuser = CUser(
            user_id=request.user_id,
            scene_id=scene_id,
            tenant_id=tenant_id,
            profile={},
            registered_at=datetime.utcnow(),
            last_active_at=datetime.utcnow(),
        )
        db.add(cuser)
    else:
        cuser.last_active_at = datetime.utcnow()
        db.add(cuser)

    behavior_data = request.model_dump()
    behavior_data["scene_id"] = scene_id
    behavior_data["timestamp"] = datetime.utcnow()
    behavior = await behavior_service.create_with_data(db, behavior_data)

    return {"code": 0, "message": "success", "data": _behavior_to_response(behavior)}


@router.post(
    "/scenes/{scene_id}/behaviors/batch",
    summary="批量上报行为",
    description="批量上报用户行为（一次最多500条）",
)
async def batch_create_behaviors(
    scene_id: int,
    request: BatchBehaviorCreate,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    if len(request.behaviors) > 500:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": 400, "message": "一次最多上报500条行为"},
        )

    success_count = 0
    failed_behaviors: List[FailedBehaviorInfo] = []
    now = datetime.utcnow()

    for idx, beh_data in enumerate(request.behaviors):
        try:
            if beh_data.behavior_type not in VALID_BEHAVIOR_TYPES:
                failed_behaviors.append(FailedBehaviorInfo(
                    index=idx,
                    error=f"无效的行为类型: {beh_data.behavior_type}",
                    user_id=beh_data.user_id,
                    item_id=beh_data.item_id,
                ))
                continue

            user_result = await db.execute(
                select(CUser).where(
                    CUser.tenant_id == tenant_id,
                    CUser.scene_id == scene_id,
                    CUser.user_id == beh_data.user_id,
                )
            )
            cuser = user_result.scalar_one_or_none()
            if not cuser:
                cuser = CUser(
                    user_id=beh_data.user_id,
                    scene_id=scene_id,
                    tenant_id=tenant_id,
                    profile={},
                    registered_at=now,
                    last_active_at=now,
                )
                db.add(cuser)
            else:
                cuser.last_active_at = now
                db.add(cuser)

            beh_dict = beh_data.model_dump()
            beh_dict["scene_id"] = scene_id
            beh_dict["tenant_id"] = tenant_id
            beh_dict["timestamp"] = now
            db.add(Behavior(**beh_dict))
            success_count += 1
        except Exception as e:
            failed_behaviors.append(FailedBehaviorInfo(
                index=idx,
                error=str(e),
                user_id=beh_data.user_id if hasattr(beh_data, 'user_id') else None,
                item_id=beh_data.item_id if hasattr(beh_data, 'item_id') else None,
            ))

    await db.commit()

    return {
        "code": 0,
        "message": "success",
        "data": BatchBehaviorResponse(
            success_count=success_count,
            failed_behaviors=failed_behaviors,
        ).model_dump(),
    }


@router.get(
    "/scenes/{scene_id}/behaviors",
    summary="查询行为日志",
    description="分页查询行为日志，支持多维度过滤",
)
async def list_behaviors(
    scene_id: int,
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    user_id: Optional[str] = Query(None, description="过滤用户ID"),
    item_id: Optional[str] = Query(None, description="过滤物品ID"),
    behavior_type: Optional[str] = Query(None, description="过滤行为类型"),
    start_time: Optional[datetime] = Query(None, description="开始时间"),
    end_time: Optional[datetime] = Query(None, description="结束时间"),
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    query = select(Behavior).where(
        Behavior.tenant_id == tenant_id,
        Behavior.scene_id == scene_id,
    )
    count_query = select(func.count()).select_from(Behavior).where(
        Behavior.tenant_id == tenant_id,
        Behavior.scene_id == scene_id,
    )

    if user_id:
        query = query.where(Behavior.user_id == user_id)
        count_query = count_query.where(Behavior.user_id == user_id)
    if item_id:
        query = query.where(Behavior.item_id == item_id)
        count_query = count_query.where(Behavior.item_id == item_id)
    if behavior_type:
        query = query.where(Behavior.behavior_type == behavior_type)
        count_query = count_query.where(Behavior.behavior_type == behavior_type)
    if start_time:
        query = query.where(Behavior.timestamp >= start_time)
        count_query = count_query.where(Behavior.timestamp >= start_time)
    if end_time:
        query = query.where(Behavior.timestamp <= end_time)
        count_query = count_query.where(Behavior.timestamp <= end_time)

    total = await db.scalar(count_query) or 0
    query = query.order_by(Behavior.timestamp.desc()).offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    behaviors = list(result.scalars().all())

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": [_behavior_to_response(b) for b in behaviors],
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.get(
    "/scenes/{scene_id}/behaviors/stats",
    summary="行为统计",
    description="行为统计（按类型分组计数，最近7天趋势）",
)
async def get_behavior_stats(
    scene_id: int,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    type_result = await db.execute(
        select(Behavior.behavior_type, func.count(Behavior.id)).where(
            Behavior.tenant_id == tenant_id,
            Behavior.scene_id == scene_id,
        ).group_by(Behavior.behavior_type)
    )
    by_type = {bt: cnt for bt, cnt in type_result.all()}

    seven_days_ago = datetime.utcnow() - timedelta(days=7)
    daily_result = await db.execute(
        select(
            func.date(Behavior.timestamp).label("date"),
            func.count(Behavior.id).label("count"),
        ).where(
            Behavior.tenant_id == tenant_id,
            Behavior.scene_id == scene_id,
            Behavior.timestamp >= seven_days_ago,
        ).group_by(func.date(Behavior.timestamp)).order_by(func.date(Behavior.timestamp))
    )
    daily_trend = [{"date": str(d), "count": c} for d, c in daily_result.all()]

    total_count = sum(by_type.values())

    return {
        "code": 0,
        "message": "success",
        "data": {
            "total_count": total_count,
            "by_type": by_type,
            "daily_trend_7d": daily_trend,
        },
    }
