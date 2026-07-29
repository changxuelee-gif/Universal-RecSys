"""API Key管理路由模块

提供API Key的创建、列表查询、吊销、统计和日志查询等管理接口。
"""

from datetime import datetime
from typing import Any, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from saas.auth.deps import get_current_active_user, get_current_user
from saas.auth.schemas import ApiKeyCreateRequest, ApiKeyResponse, MessageResponse
from saas.core.security import generate_api_key
from saas.database.session import get_db
from saas.models.api_key import ApiKey
from saas.models.user import User
from saas.services import api_log_service


router = APIRouter(prefix="/api/v1/api-keys", tags=["API Key管理"])


@router.post(
    "/",
    response_model=ApiKeyResponse,
    summary="创建API Key",
    description="""
创建新的API Key。

注意：明文Key仅在创建时返回一次，请妥善保存，后续无法再获取。
    """,
)
async def create_api_key(
    request: ApiKeyCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """创建API Key接口"""
    plain_key, key_hash = generate_api_key()

    api_key = ApiKey(
        name=request.name,
        key_hash=key_hash,
        key_prefix=plain_key[:8],
        tenant_id=current_user.tenant_id,
        is_active=True,
    )
    db.add(api_key)
    await db.commit()
    await db.refresh(api_key)

    response = ApiKeyResponse.model_validate(api_key)
    response.plain_key = plain_key
    return response


@router.get(
    "/",
    response_model=List[ApiKeyResponse],
    summary="获取API Key列表",
    description="获取当前租户下所有API Key列表（不返回明文Key）",
)
async def list_api_keys(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """获取API Key列表接口"""
    result = await db.execute(
        select(ApiKey)
        .where(ApiKey.tenant_id == current_user.tenant_id)
        .order_by(ApiKey.created_at.desc())
    )
    api_keys = result.scalars().all()

    return [ApiKeyResponse.model_validate(key) for key in api_keys]


@router.delete(
    "/{key_id}",
    response_model=MessageResponse,
    summary="吊销API Key",
    description="""
吊销指定的API Key（软删除，设置is_active=False）。

吊销后该Key将无法用于API认证。
    """,
)
async def revoke_api_key(
    key_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """吊销API Key接口"""
    result = await db.execute(
        select(ApiKey).where(
            ApiKey.id == key_id,
            ApiKey.tenant_id == current_user.tenant_id,
        )
    )
    api_key = result.scalar_one_or_none()

    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "API Key不存在"},
        )

    api_key.is_active = False
    await db.commit()

    return MessageResponse(code=0, message="API Key已吊销")


@router.get(
    "/stats",
    summary="获取API用量统计",
    description="获取API调用统计数据，包括今日/本周/本月调用次数、按endpoint分组统计、平均响应时间、错误率、配额使用率",
)
async def get_api_stats(
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """获取API用量统计"""
    stats = await api_log_service.get_stats(db, tenant_id=current_user.tenant_id)
    return {"code": 0, "message": "success", "data": stats}


@router.get(
    "/logs",
    summary="查询API调用日志",
    description="分页查询API调用日志，支持时间范围、endpoint、状态码过滤",
)
async def get_api_logs(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    start_time: Optional[datetime] = Query(None, description="开始时间"),
    end_time: Optional[datetime] = Query(None, description="结束时间"),
    endpoint: Optional[str] = Query(None, description="API端点"),
    response_code: Optional[int] = Query(None, description="响应状态码"),
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """查询API调用日志"""
    logs, total = await api_log_service.get_logs(
        db,
        tenant_id=current_user.tenant_id,
        page=page,
        page_size=page_size,
        start_time=start_time,
        end_time=end_time,
        endpoint=endpoint,
        response_code=response_code,
    )

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": logs,
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }
