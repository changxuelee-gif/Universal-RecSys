"""超级管理员路由模块

提供平台级管理API，包括系统概览、租户管理、用户管理、训练任务监控、API日志查询等功能。
所有接口仅admin角色可访问，支持跨租户操作。
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import func, select, and_, or_
from sqlalchemy.ext.asyncio import AsyncSession

from saas.auth.deps import admin_required
from saas.database.session import get_db
from saas.models.api_key import ApiKey
from saas.models.api_log import ApiLog
from saas.models.behavior import Behavior
from saas.models.c_user import CUser
from saas.models.item import Item
from saas.models.model_version import ModelVersion
from saas.models.scene import Scene
from saas.models.tenant import Tenant
from saas.models.training_job import TrainingJob
from saas.models.user import User

router = APIRouter(prefix="/api/v1/admin", tags=["平台管理"])


class TenantUpdateRequest(BaseModel):
    """更新租户请求模型"""
    status: Optional[str] = None
    quota_daily_calls: Optional[int] = None


class UserUpdateRequest(BaseModel):
    """更新用户请求模型"""
    is_active: Optional[bool] = None


def _tenant_to_dict(tenant: Tenant) -> Dict[str, Any]:
    """将Tenant模型转换为基础字典"""
    return {
        "id": tenant.id,
        "name": tenant.name,
        "slug": tenant.slug,
        "status": tenant.status,
        "quota_daily_calls": tenant.quota_daily_calls,
        "created_at": tenant.created_at,
        "updated_at": tenant.updated_at,
    }


def _scene_to_dict(scene: Scene) -> Dict[str, Any]:
    """将Scene模型转换为字典"""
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
        "is_deleted": scene.is_deleted,
        "tenant_id": scene.tenant_id,
        "created_at": scene.created_at,
        "updated_at": scene.updated_at,
    }


def _user_to_dict(user: User, tenant_name: Optional[str] = None) -> Dict[str, Any]:
    """将User模型转换为字典"""
    return {
        "id": user.id,
        "email": user.email,
        "nickname": user.nickname,
        "role": user.role,
        "tenant_id": user.tenant_id,
        "tenant_name": tenant_name,
        "is_active": user.is_active,
        "is_verified": user.is_verified,
        "created_at": user.created_at,
        "updated_at": user.updated_at,
    }


def _training_job_to_dict(
    job: TrainingJob,
    tenant_name: Optional[str] = None,
    scene_name: Optional[str] = None,
) -> Dict[str, Any]:
    """将TrainingJob模型转换为字典"""
    return {
        "id": job.id,
        "tenant_id": job.tenant_id,
        "tenant_name": tenant_name,
        "scene_id": job.scene_id,
        "scene_name": scene_name,
        "model_version": job.model_version,
        "algorithm_type": job.algorithm_type,
        "status": job.status,
        "metrics": job.metrics,
        "error_message": job.error_message,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }


def _api_log_to_dict(
    log: ApiLog,
    tenant_name: Optional[str] = None,
    api_key_name: Optional[str] = None,
) -> Dict[str, Any]:
    """将ApiLog模型转换为字典"""
    return {
        "id": log.id,
        "tenant_id": log.tenant_id,
        "tenant_name": tenant_name,
        "api_key_id": log.api_key_id,
        "api_key_name": api_key_name,
        "scene_id": log.scene_id,
        "endpoint": log.endpoint,
        "response_code": log.response_code,
        "response_time_ms": log.response_time_ms,
        "ip_address": log.ip_address,
        "user_agent": log.user_agent,
        "created_at": log.created_at,
    }


@router.get("/overview", summary="系统概览统计")
async def get_overview(
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """获取系统概览统计数据"""
    # 今日开始时间
    today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    # 7天前
    seven_days_ago = datetime.utcnow() - timedelta(days=7)

    # 租户总数
    tenant_count_result = await db.execute(select(func.count()).select_from(Tenant))
    tenant_count = tenant_count_result.scalar() or 0

    # 用户总数
    user_count_result = await db.execute(select(func.count()).select_from(User))
    user_count = user_count_result.scalar() or 0

    # 场景总数（未删除）
    scene_count_result = await db.execute(
        select(func.count()).select_from(Scene).where(Scene.is_deleted == False)
    )
    scene_count = scene_count_result.scalar() or 0

    # 物品总数
    item_count_result = await db.execute(select(func.count()).select_from(Item))
    item_count = item_count_result.scalar() or 0

    # 行为总数
    behavior_count_result = await db.execute(select(func.count()).select_from(Behavior))
    behavior_count = behavior_count_result.scalar() or 0

    # 今日API调用数
    today_api_calls_result = await db.execute(
        select(func.count()).select_from(ApiLog).where(ApiLog.created_at >= today_start)
    )
    today_api_calls = today_api_calls_result.scalar() or 0

    # 7天内活跃租户数（有API调用的租户）
    active_tenant_result = await db.execute(
        select(func.count(func.distinct(ApiLog.tenant_id))).select_from(ApiLog).where(
            ApiLog.created_at >= seven_days_ago
        )
    )
    active_tenant_count_7d = active_tenant_result.scalar() or 0

    return {
        "code": 0,
        "message": "success",
        "data": {
            "tenant_count": tenant_count,
            "user_count": user_count,
            "scene_count": scene_count,
            "item_count": item_count,
            "behavior_count": behavior_count,
            "today_api_calls": today_api_calls,
            "active_tenant_count_7d": active_tenant_count_7d,
        },
    }


@router.get("/tenants", summary="租户列表")
async def list_tenants(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    search: Optional[str] = Query(None, description="搜索关键词（名称或slug）"),
    status: Optional[str] = Query(None, description="状态筛选"),
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """分页获取租户列表"""
    query = select(Tenant)
    conditions = []

    if search:
        conditions.append(
            or_(
                Tenant.name.ilike(f"%{search}%"),
                Tenant.slug.ilike(f"%{search}%"),
            )
        )
    if status:
        conditions.append(Tenant.status == status)

    if conditions:
        query = query.where(and_(*conditions))

    # 总数
    count_query = select(func.count()).select_from(query.subquery())
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    # 分页查询
    query = query.order_by(Tenant.created_at.desc())
    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    tenants = result.scalars().all()

    # 统计每个租户的用户数、场景数、今日调用数
    today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    items = []
    for tenant in tenants:
        # 用户数
        user_count_result = await db.execute(
            select(func.count()).select_from(User).where(User.tenant_id == tenant.id)
        )
        user_count = user_count_result.scalar() or 0

        # 场景数（未删除）
        scene_count_result = await db.execute(
            select(func.count()).select_from(Scene).where(
                Scene.tenant_id == tenant.id,
                Scene.is_deleted == False,
            )
        )
        scene_count = scene_count_result.scalar() or 0

        # 今日API调用数
        today_calls_result = await db.execute(
            select(func.count()).select_from(ApiLog).where(
                ApiLog.tenant_id == tenant.id,
                ApiLog.created_at >= today_start,
            )
        )
        today_calls = today_calls_result.scalar() or 0

        tenant_dict = _tenant_to_dict(tenant)
        tenant_dict["user_count"] = user_count
        tenant_dict["scene_count"] = scene_count
        tenant_dict["today_calls"] = today_calls
        items.append(tenant_dict)

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.put("/tenants/{tenant_id}", summary="更新租户")
async def update_tenant(
    tenant_id: int,
    request: TenantUpdateRequest,
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """更新租户信息（状态、配额等）"""
    result = await db.execute(select(Tenant).where(Tenant.id == tenant_id))
    tenant = result.scalar_one_or_none()
    if not tenant:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "租户不存在"},
        )

    update_data = request.model_dump(exclude_unset=True)
    if "status" in update_data:
        if update_data["status"] not in ("active", "disabled"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": 400, "message": "status只能是active或disabled"},
            )
        tenant.status = update_data["status"]
    if "quota_daily_calls" in update_data:
        if update_data["quota_daily_calls"] < 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": 400, "message": "quota_daily_calls不能为负数"},
            )
        tenant.quota_daily_calls = update_data["quota_daily_calls"]

    db.add(tenant)
    await db.commit()
    await db.refresh(tenant)

    return {"code": 0, "message": "success", "data": _tenant_to_dict(tenant)}


@router.get("/tenants/{tenant_id}/scenes", summary="获取租户场景列表")
async def get_tenant_scenes(
    tenant_id: int,
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """获取指定租户的所有未删除场景"""
    # 验证租户存在
    tenant_result = await db.execute(select(Tenant).where(Tenant.id == tenant_id))
    tenant = tenant_result.scalar_one_or_none()
    if not tenant:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "租户不存在"},
        )

    # 查询该租户所有未删除场景
    result = await db.execute(
        select(Scene).where(
            Scene.tenant_id == tenant_id,
            Scene.is_deleted == False,
        ).order_by(Scene.created_at.desc())
    )
    scenes = result.scalars().all()

    return {
        "code": 0,
        "message": "success",
        "data": [_scene_to_dict(s) for s in scenes],
    }


@router.get("/users", summary="用户列表")
async def list_users(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    role: Optional[str] = Query(None, description="角色筛选"),
    is_active: Optional[bool] = Query(None, description="是否激活"),
    tenant_id: Optional[int] = Query(None, description="租户ID筛选"),
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """分页获取用户列表"""
    query = select(User, Tenant.name).outerjoin(Tenant, User.tenant_id == Tenant.id)
    conditions = []

    if role:
        conditions.append(User.role == role)
    if is_active is not None:
        conditions.append(User.is_active == is_active)
    if tenant_id is not None:
        conditions.append(User.tenant_id == tenant_id)

    if conditions:
        query = query.where(and_(*conditions))

    # 总数
    count_query = select(func.count()).select_from(User)
    if conditions:
        count_query = count_query.where(and_(*conditions))
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    # 分页查询
    query = query.order_by(User.created_at.desc())
    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    rows = result.all()

    items = []
    for user, tenant_name in rows:
        items.append(_user_to_dict(user, tenant_name))

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.put("/users/{user_id}", summary="更新用户")
async def update_user(
    user_id: int,
    request: UserUpdateRequest,
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """更新用户信息（激活/禁用）"""
    result = await db.execute(
        select(User, Tenant.name).outerjoin(Tenant, User.tenant_id == Tenant.id).where(User.id == user_id)
    )
    row = result.first()
    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "用户不存在"},
        )

    user, tenant_name = row
    update_data = request.model_dump(exclude_unset=True)
    if "is_active" in update_data:
        user.is_active = update_data["is_active"]

    db.add(user)
    await db.commit()
    await db.refresh(user)

    return {"code": 0, "message": "success", "data": _user_to_dict(user, tenant_name)}


@router.get("/training-jobs", summary="训练任务列表")
async def list_training_jobs(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    status_filter: Optional[str] = Query(None, alias="status", description="状态筛选"),
    tenant_id: Optional[int] = Query(None, description="租户ID筛选"),
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """分页获取跨租户训练任务列表"""
    query = select(
        TrainingJob,
        Tenant.name.label("tenant_name"),
        Scene.name.label("scene_name"),
    ).outerjoin(
        Tenant, TrainingJob.tenant_id == Tenant.id
    ).outerjoin(
        Scene, TrainingJob.scene_id == Scene.id
    )
    conditions = []

    if status_filter:
        conditions.append(TrainingJob.status == status_filter)
    if tenant_id is not None:
        conditions.append(TrainingJob.tenant_id == tenant_id)

    if conditions:
        query = query.where(and_(*conditions))

    # 总数
    count_query = select(func.count()).select_from(TrainingJob)
    if conditions:
        count_query = count_query.where(and_(*conditions))
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    # 分页查询
    query = query.order_by(TrainingJob.created_at.desc())
    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    rows = result.all()

    items = []
    for job, tenant_name, scene_name in rows:
        items.append(_training_job_to_dict(job, tenant_name, scene_name))

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.get("/api-logs", summary="API日志列表")
async def list_api_logs(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    tenant_id: Optional[int] = Query(None, description="租户ID筛选"),
    endpoint: Optional[str] = Query(None, description="端点模糊匹配"),
    response_code: Optional[int] = Query(None, description="响应码筛选"),
    start_time: Optional[datetime] = Query(None, description="开始时间"),
    end_time: Optional[datetime] = Query(None, description="结束时间"),
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """分页获取全局API调用日志"""
    query = select(
        ApiLog,
        Tenant.name.label("tenant_name"),
        ApiKey.name.label("api_key_name"),
    ).outerjoin(
        Tenant, ApiLog.tenant_id == Tenant.id
    ).outerjoin(
        ApiKey, ApiLog.api_key_id == ApiKey.id
    )
    conditions = []

    if tenant_id is not None:
        conditions.append(ApiLog.tenant_id == tenant_id)
    if endpoint:
        conditions.append(ApiLog.endpoint.ilike(f"%{endpoint}%"))
    if response_code is not None:
        conditions.append(ApiLog.response_code == response_code)
    if start_time is not None:
        conditions.append(ApiLog.created_at >= start_time)
    if end_time is not None:
        conditions.append(ApiLog.created_at <= end_time)

    if conditions:
        query = query.where(and_(*conditions))

    # 总数
    count_query = select(func.count()).select_from(ApiLog)
    if conditions:
        count_query = count_query.where(and_(*conditions))
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    # 分页查询
    query = query.order_by(ApiLog.created_at.desc())
    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    rows = result.all()

    items = []
    for log, tenant_name, api_key_name in rows:
        items.append(_api_log_to_dict(log, tenant_name, api_key_name))

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


def _cuser_to_dict(
    cuser: CUser,
    tenant_name: Optional[str] = None,
    scene_name: Optional[str] = None,
    behavior_count: Optional[int] = None,
) -> Dict[str, Any]:
    """将CUser模型转换为字典"""
    result = {
        "id": cuser.id,
        "tenant_id": cuser.tenant_id,
        "tenant_name": tenant_name,
        "scene_id": cuser.scene_id,
        "scene_name": scene_name,
        "external_user_id": cuser.user_id,
        "profile": cuser.profile,
        "registered_at": cuser.registered_at,
        "last_active_at": cuser.last_active_at,
        "created_at": cuser.created_at,
        "updated_at": cuser.updated_at,
    }
    if behavior_count is not None:
        result["behavior_count"] = behavior_count
    return result


def _item_to_dict(
    item: Item,
    tenant_name: Optional[str] = None,
    scene_name: Optional[str] = None,
) -> Dict[str, Any]:
    """将Item模型转换为字典"""
    return {
        "id": item.id,
        "tenant_id": item.tenant_id,
        "tenant_name": tenant_name,
        "scene_id": item.scene_id,
        "scene_name": scene_name,
        "item_id": item.item_id,
        "title": item.title,
        "description": item.description,
        "category": item.category,
        "tags": item.tags,
        "features": item.features,
        "created_at": item.created_at,
        "updated_at": item.updated_at,
    }


def _behavior_to_dict(
    behavior: Behavior,
    tenant_name: Optional[str] = None,
    scene_name: Optional[str] = None,
    include_context: bool = True,
) -> Dict[str, Any]:
    """将Behavior模型转换为字典"""
    result = {
        "id": behavior.id,
        "tenant_id": behavior.tenant_id,
        "tenant_name": tenant_name,
        "scene_id": behavior.scene_id,
        "scene_name": scene_name,
        "c_user_id": behavior.user_id,
        "item_id": behavior.item_id,
        "behavior_type": behavior.behavior_type,
        "timestamp": behavior.timestamp,
        "context": behavior.context if include_context else None,
        "weight": behavior.weight,
        "rating": behavior.rating,
        "created_at": behavior.created_at,
    }
    return result


def _api_key_to_dict(
    key: ApiKey,
    tenant_name: Optional[str] = None,
) -> Dict[str, Any]:
    """将ApiKey模型转换为字典"""
    return {
        "id": key.id,
        "tenant_id": key.tenant_id,
        "tenant_name": tenant_name,
        "name": key.name,
        "key_prefix": key.key_prefix,
        "is_active": key.is_active,
        "last_used_at": key.last_used_at,
        "created_at": key.created_at,
        "updated_at": key.updated_at,
    }


def _model_version_to_dict(
    mv: ModelVersion,
    tenant_name: Optional[str] = None,
    scene_name: Optional[str] = None,
) -> Dict[str, Any]:
    """将ModelVersion模型转换为字典"""
    return {
        "id": mv.id,
        "tenant_id": mv.tenant_id,
        "tenant_name": tenant_name,
        "scene_id": mv.scene_id,
        "scene_name": scene_name,
        "version": mv.version,
        "file_path": mv.file_path,
        "algorithm_type": mv.algorithm_type,
        "metrics": mv.metrics,
        "is_active": mv.is_active,
        "is_current": mv.is_current,
        "training_job_id": mv.training_job_id,
        "created_at": mv.created_at,
        "updated_at": mv.updated_at,
    }


def _scene_stats_to_dict(
    scene: Scene,
    tenant_name: Optional[str] = None,
    item_count: int = 0,
    cuser_count: int = 0,
    behavior_count: int = 0,
    model_version_count: int = 0,
) -> Dict[str, Any]:
    """将Scene模型转换为带统计信息的字典"""
    scene_dict = _scene_to_dict(scene)
    scene_dict["tenant_name"] = tenant_name
    scene_dict["item_count"] = item_count
    scene_dict["cuser_count"] = cuser_count
    scene_dict["behavior_count"] = behavior_count
    scene_dict["model_version_count"] = model_version_count
    return scene_dict


class SceneUpdateRequest(BaseModel):
    """更新场景请求模型"""
    status: Optional[str] = None


class ApiKeyUpdateRequest(BaseModel):
    """更新API密钥请求模型"""
    is_active: Optional[bool] = None


@router.get("/scenes", summary="跨租户场景列表")
async def list_scenes_admin(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    tenant_id: Optional[int] = Query(None, description="租户ID筛选"),
    keyword: Optional[str] = Query(None, description="搜索关键词（名称或slug）"),
    status: Optional[str] = Query(None, description="状态筛选"),
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """分页获取跨租户场景列表（含统计信息）"""
    query = select(Scene, Tenant.name.label("tenant_name")).outerjoin(
        Tenant, Scene.tenant_id == Tenant.id
    )
    conditions = [Scene.is_deleted == False]

    if tenant_id is not None:
        conditions.append(Scene.tenant_id == tenant_id)
    if keyword:
        conditions.append(
            or_(
                Scene.name.ilike(f"%{keyword}%"),
                Scene.slug.ilike(f"%{keyword}%"),
            )
        )
    if status:
        conditions.append(Scene.status == status)

    if conditions:
        query = query.where(and_(*conditions))

    count_query = select(func.count()).select_from(Scene).where(Scene.is_deleted == False)
    count_conditions = []
    if tenant_id is not None:
        count_conditions.append(Scene.tenant_id == tenant_id)
    if keyword:
        count_conditions.append(
            or_(
                Scene.name.ilike(f"%{keyword}%"),
                Scene.slug.ilike(f"%{keyword}%"),
            )
        )
    if status:
        count_conditions.append(Scene.status == status)
    if count_conditions:
        count_query = count_query.where(and_(*count_conditions))
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    query = query.order_by(Scene.created_at.desc())
    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    rows = result.all()

    scenes = []
    scene_ids = []
    for scene, tenant_name in rows:
        scenes.append((scene, tenant_name))
        scene_ids.append(scene.id)

    item_counts = {}
    cuser_counts = {}
    behavior_counts = {}
    mv_counts = {}
    if scene_ids:
        item_count_result = await db.execute(
            select(Item.scene_id, func.count(Item.id)).where(
                Item.scene_id.in_(scene_ids)
            ).group_by(Item.scene_id)
        )
        for sid, cnt in item_count_result.all():
            item_counts[sid] = cnt

        cuser_count_result = await db.execute(
            select(CUser.scene_id, func.count(CUser.id)).where(
                CUser.scene_id.in_(scene_ids)
            ).group_by(CUser.scene_id)
        )
        for sid, cnt in cuser_count_result.all():
            cuser_counts[sid] = cnt

        behavior_count_result = await db.execute(
            select(Behavior.scene_id, func.count(Behavior.id)).where(
                Behavior.scene_id.in_(scene_ids)
            ).group_by(Behavior.scene_id)
        )
        for sid, cnt in behavior_count_result.all():
            behavior_counts[sid] = cnt

        mv_count_result = await db.execute(
            select(ModelVersion.scene_id, func.count(ModelVersion.id)).where(
                ModelVersion.scene_id.in_(scene_ids)
            ).group_by(ModelVersion.scene_id)
        )
        for sid, cnt in mv_count_result.all():
            mv_counts[sid] = cnt

    items = []
    for scene, tenant_name in scenes:
        items.append(_scene_stats_to_dict(
            scene,
            tenant_name=tenant_name,
            item_count=item_counts.get(scene.id, 0),
            cuser_count=cuser_counts.get(scene.id, 0),
            behavior_count=behavior_counts.get(scene.id, 0),
            model_version_count=mv_counts.get(scene.id, 0),
        ))

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.put("/scenes/{scene_id}", summary="更新场景状态")
async def update_scene_admin(
    scene_id: int,
    request: SceneUpdateRequest,
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """更新场景状态（active/disabled）"""
    result = await db.execute(
        select(Scene, Tenant.name.label("tenant_name")).outerjoin(
            Tenant, Scene.tenant_id == Tenant.id
        ).where(Scene.id == scene_id, Scene.is_deleted == False)
    )
    row = result.first()
    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "场景不存在"},
        )

    scene, tenant_name = row
    update_data = request.model_dump(exclude_unset=True)
    if "status" in update_data:
        if update_data["status"] not in ("active", "disabled"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": 400, "message": "status只能是active或disabled"},
            )
        scene.status = update_data["status"]

    db.add(scene)
    await db.commit()
    await db.refresh(scene)

    return {
        "code": 0,
        "message": "success",
        "data": _scene_to_dict(scene),
    }


@router.get("/items", summary="跨租户物品列表")
async def list_items_admin(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    tenant_id: Optional[int] = Query(None, description="租户ID筛选"),
    scene_id: Optional[int] = Query(None, description="场景ID筛选"),
    keyword: Optional[str] = Query(None, description="搜索关键词（标题或item_id）"),
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """分页获取跨租户物品列表"""
    query = select(
        Item,
        Tenant.name.label("tenant_name"),
        Scene.name.label("scene_name"),
    ).outerjoin(
        Tenant, Item.tenant_id == Tenant.id
    ).outerjoin(
        Scene, Item.scene_id == Scene.id
    )
    conditions = []

    if tenant_id is not None:
        conditions.append(Item.tenant_id == tenant_id)
    if scene_id is not None:
        conditions.append(Item.scene_id == scene_id)
    if keyword:
        conditions.append(
            or_(
                Item.title.ilike(f"%{keyword}%"),
                Item.item_id.ilike(f"%{keyword}%"),
            )
        )

    if conditions:
        query = query.where(and_(*conditions))

    count_query = select(func.count()).select_from(Item)
    if conditions:
        count_query = count_query.where(and_(*conditions))
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    query = query.order_by(Item.created_at.desc())
    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    rows = result.all()

    items = []
    for item, tenant_name, scene_name in rows:
        items.append(_item_to_dict(item, tenant_name, scene_name))

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.get("/items/{item_id}", summary="获取物品详情")
async def get_item_admin(
    item_id: int,
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """获取单个物品详情"""
    result = await db.execute(
        select(
            Item,
            Tenant.name.label("tenant_name"),
            Scene.name.label("scene_name"),
        ).outerjoin(
            Tenant, Item.tenant_id == Tenant.id
        ).outerjoin(
            Scene, Item.scene_id == Scene.id
        ).where(Item.id == item_id)
    )
    row = result.first()
    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "物品不存在"},
        )

    item, tenant_name, scene_name = row
    return {
        "code": 0,
        "message": "success",
        "data": _item_to_dict(item, tenant_name, scene_name),
    }


@router.delete("/items/{item_id}", summary="删除物品")
async def delete_item_admin(
    item_id: int,
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """物理删除物品"""
    result = await db.execute(select(Item).where(Item.id == item_id))
    item = result.scalar_one_or_none()
    if not item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "物品不存在"},
        )

    await db.delete(item)
    await db.commit()

    return {"code": 0, "message": "删除成功"}


@router.get("/c-users", summary="跨租户C端用户列表")
async def list_c_users_admin(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    tenant_id: Optional[int] = Query(None, description="租户ID筛选"),
    scene_id: Optional[int] = Query(None, description="场景ID筛选"),
    keyword: Optional[str] = Query(None, description="搜索关键词（user_id）"),
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """分页获取跨租户C端用户列表（含行为统计）"""
    query = select(
        CUser,
        Tenant.name.label("tenant_name"),
        Scene.name.label("scene_name"),
    ).outerjoin(
        Tenant, CUser.tenant_id == Tenant.id
    ).outerjoin(
        Scene, CUser.scene_id == Scene.id
    )
    conditions = []

    if tenant_id is not None:
        conditions.append(CUser.tenant_id == tenant_id)
    if scene_id is not None:
        conditions.append(CUser.scene_id == scene_id)
    if keyword:
        conditions.append(CUser.user_id.ilike(f"%{keyword}%"))

    if conditions:
        query = query.where(and_(*conditions))

    count_query = select(func.count()).select_from(CUser)
    if conditions:
        count_query = count_query.where(and_(*conditions))
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    query = query.order_by(CUser.created_at.desc())
    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    rows = result.all()

    cusers = []
    cuser_scene_user = []
    for cuser, tenant_name, scene_name in rows:
        cusers.append((cuser, tenant_name, scene_name))
        cuser_scene_user.append((cuser.tenant_id, cuser.scene_id, cuser.user_id, cuser.id))

    behavior_counts = {}
    if cuser_scene_user:
        tenant_ids = set(cu[0] for cu in cuser_scene_user)
        scene_ids = set(cu[1] for cu in cuser_scene_user)
        user_ids = set(cu[2] for cu in cuser_scene_user)
        
        conditions_list = [
            Behavior.tenant_id.in_(list(tenant_ids)),
            Behavior.scene_id.in_(list(scene_ids)),
            Behavior.user_id.in_(list(user_ids)),
        ]
        behavior_count_result = await db.execute(
            select(
                Behavior.tenant_id,
                Behavior.scene_id,
                Behavior.user_id,
                func.count(Behavior.id).label("cnt")
            ).where(and_(*conditions_list)).group_by(
                Behavior.tenant_id, Behavior.scene_id, Behavior.user_id
            )
        )
        bc_map = {}
        for tid, sid, uid, cnt in behavior_count_result.all():
            bc_map[(tid, sid, uid)] = cnt
        
        for tid, sid, uid, cid in cuser_scene_user:
            behavior_counts[cid] = bc_map.get((tid, sid, uid), 0)

    items = []
    for cuser, tenant_name, scene_name in cusers:
        items.append(_cuser_to_dict(
            cuser,
            tenant_name=tenant_name,
            scene_name=scene_name,
            behavior_count=behavior_counts.get(cuser.id, 0),
        ))

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.get("/behaviors", summary="跨租户行为数据列表")
async def list_behaviors_admin(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    tenant_id: Optional[int] = Query(None, description="租户ID筛选"),
    scene_id: Optional[int] = Query(None, description="场景ID筛选"),
    c_user_id: Optional[str] = Query(None, description="C端用户ID筛选"),
    item_id: Optional[str] = Query(None, description="物品ID筛选"),
    behavior_type: Optional[str] = Query(None, description="行为类型筛选"),
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """分页获取跨租户行为数据列表"""
    query = select(
        Behavior,
        Tenant.name.label("tenant_name"),
        Scene.name.label("scene_name"),
    ).outerjoin(
        Tenant, Behavior.tenant_id == Tenant.id
    ).outerjoin(
        Scene, Behavior.scene_id == Scene.id
    )
    conditions = []

    if tenant_id is not None:
        conditions.append(Behavior.tenant_id == tenant_id)
    if scene_id is not None:
        conditions.append(Behavior.scene_id == scene_id)
    if c_user_id:
        conditions.append(Behavior.user_id == c_user_id)
    if item_id:
        conditions.append(Behavior.item_id == item_id)
    if behavior_type:
        conditions.append(Behavior.behavior_type == behavior_type)

    if conditions:
        query = query.where(and_(*conditions))

    count_query = select(func.count()).select_from(Behavior)
    if conditions:
        count_query = count_query.where(and_(*conditions))
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    query = query.order_by(Behavior.timestamp.desc())
    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    rows = result.all()

    items = []
    for behavior, tenant_name, scene_name in rows:
        items.append(_behavior_to_dict(behavior, tenant_name, scene_name, include_context=False))

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.get("/behaviors/{behavior_id}", summary="获取行为详情")
async def get_behavior_admin(
    behavior_id: int,
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """获取单条行为详情（含完整context）"""
    result = await db.execute(
        select(
            Behavior,
            Tenant.name.label("tenant_name"),
            Scene.name.label("scene_name"),
        ).outerjoin(
            Tenant, Behavior.tenant_id == Tenant.id
        ).outerjoin(
            Scene, Behavior.scene_id == Scene.id
        ).where(Behavior.id == behavior_id)
    )
    row = result.first()
    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "行为数据不存在"},
        )

    behavior, tenant_name, scene_name = row
    return {
        "code": 0,
        "message": "success",
        "data": _behavior_to_dict(behavior, tenant_name, scene_name, include_context=True),
    }


@router.get("/api-keys", summary="跨租户API密钥列表")
async def list_api_keys_admin(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    tenant_id: Optional[int] = Query(None, description="租户ID筛选"),
    is_active: Optional[bool] = Query(None, description="是否激活筛选"),
    keyword: Optional[str] = Query(None, description="搜索关键词（名称）"),
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """分页获取跨租户API密钥列表"""
    query = select(
        ApiKey,
        Tenant.name.label("tenant_name"),
    ).outerjoin(
        Tenant, ApiKey.tenant_id == Tenant.id
    )
    conditions = []

    if tenant_id is not None:
        conditions.append(ApiKey.tenant_id == tenant_id)
    if is_active is not None:
        conditions.append(ApiKey.is_active == is_active)
    if keyword:
        conditions.append(ApiKey.name.ilike(f"%{keyword}%"))

    if conditions:
        query = query.where(and_(*conditions))

    count_query = select(func.count()).select_from(ApiKey)
    if conditions:
        count_query = count_query.where(and_(*conditions))
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    query = query.order_by(ApiKey.created_at.desc())
    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    rows = result.all()

    items = []
    for key, tenant_name in rows:
        items.append(_api_key_to_dict(key, tenant_name))

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.put("/api-keys/{key_id}", summary="更新API密钥状态")
async def update_api_key_admin(
    key_id: int,
    request: ApiKeyUpdateRequest,
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """更新API密钥激活状态"""
    result = await db.execute(
        select(ApiKey, Tenant.name.label("tenant_name")).outerjoin(
            Tenant, ApiKey.tenant_id == Tenant.id
        ).where(ApiKey.id == key_id)
    )
    row = result.first()
    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "API密钥不存在"},
        )

    key, tenant_name = row
    update_data = request.model_dump(exclude_unset=True)
    if "is_active" in update_data:
        key.is_active = update_data["is_active"]

    db.add(key)
    await db.commit()
    await db.refresh(key)

    return {
        "code": 0,
        "message": "success",
        "data": _api_key_to_dict(key, tenant_name),
    }


@router.delete("/api-keys/{key_id}", summary="删除API密钥")
async def delete_api_key_admin(
    key_id: int,
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """物理删除API密钥"""
    result = await db.execute(select(ApiKey).where(ApiKey.id == key_id))
    key = result.scalar_one_or_none()
    if not key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "API密钥不存在"},
        )

    await db.delete(key)
    await db.commit()

    return {"code": 0, "message": "删除成功"}


@router.get("/model-versions", summary="跨租户模型版本列表")
async def list_model_versions_admin(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    tenant_id: Optional[int] = Query(None, description="租户ID筛选"),
    scene_id: Optional[int] = Query(None, description="场景ID筛选"),
    is_active: Optional[bool] = Query(None, description="是否可回滚筛选"),
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """分页获取跨租户模型版本列表"""
    query = select(
        ModelVersion,
        Tenant.name.label("tenant_name"),
        Scene.name.label("scene_name"),
    ).outerjoin(
        Tenant, ModelVersion.tenant_id == Tenant.id
    ).outerjoin(
        Scene, ModelVersion.scene_id == Scene.id
    )
    conditions = []

    if tenant_id is not None:
        conditions.append(ModelVersion.tenant_id == tenant_id)
    if scene_id is not None:
        conditions.append(ModelVersion.scene_id == scene_id)
    if is_active is not None:
        conditions.append(ModelVersion.is_active == is_active)

    if conditions:
        query = query.where(and_(*conditions))

    count_query = select(func.count()).select_from(ModelVersion)
    if conditions:
        count_query = count_query.where(and_(*conditions))
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    query = query.order_by(ModelVersion.created_at.desc())
    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    rows = result.all()

    items = []
    for mv, tenant_name, scene_name in rows:
        items.append(_model_version_to_dict(mv, tenant_name, scene_name))

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.get("/model-versions/{version_id}", summary="获取模型版本详情")
async def get_model_version_admin(
    version_id: int,
    admin: User = Depends(admin_required),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """获取模型版本详情（含完整metrics）"""
    result = await db.execute(
        select(
            ModelVersion,
            Tenant.name.label("tenant_name"),
            Scene.name.label("scene_name"),
        ).outerjoin(
            Tenant, ModelVersion.tenant_id == Tenant.id
        ).outerjoin(
            Scene, ModelVersion.scene_id == Scene.id
        ).where(ModelVersion.id == version_id)
    )
    row = result.first()
    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "模型版本不存在"},
        )

    mv, tenant_name, scene_name = row
    return {
        "code": 0,
        "message": "success",
        "data": _model_version_to_dict(mv, tenant_name, scene_name),
    }