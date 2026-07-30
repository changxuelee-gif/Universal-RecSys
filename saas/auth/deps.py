"""认证依赖项模块

提供FastAPI依赖注入函数，用于JWT认证、用户验证、权限检查、API Key认证等。
"""

from datetime import datetime
from typing import Optional, Tuple

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from saas.core.context import set_current_tenant, set_current_user
from saas.core.security import decode_token, verify_api_key
from saas.database.session import get_db
from saas.models.api_key import ApiKey
from saas.models.tenant import Tenant
from saas.models.user import User


security = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    db: AsyncSession = Depends(get_db),
) -> User:
    """获取当前JWT认证用户"""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "未提供认证令牌"},
        )

    token = credentials.credentials
    payload = decode_token(token)

    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "无效或过期的令牌"},
        )

    if payload.get("type") != "access":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "令牌类型错误"},
        )

    user_id: Optional[int] = payload.get("sub")
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "无效的令牌内容"},
        )

    result = await db.execute(select(User).where(User.id == int(user_id)))
    user = result.scalar_one_or_none()

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "用户不存在"},
        )

    return user


async def get_current_active_user(
    current_user: User = Depends(get_current_user),
) -> User:
    """获取当前激活用户"""
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": 403, "message": "账户已被禁用"},
        )
    return current_user


async def get_tenant_from_user(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Tenant:
    """从当前用户获取所属租户"""
    result = await db.execute(select(Tenant).where(Tenant.id == current_user.tenant_id))
    tenant = result.scalar_one_or_none()

    if tenant is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "租户不存在"},
        )

    return tenant


async def admin_required(
    current_user: User = Depends(get_current_user),
) -> User:
    """管理员权限检查"""
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": 403, "message": "需要管理员权限"},
        )
    return current_user


async def get_api_key_tenant(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    db: AsyncSession = Depends(get_db),
) -> Tuple[Tenant, Optional[ApiKey], Optional[User]]:
    """通过API Key或JWT认证获取租户和上下文

    支持两种认证方式（优先级：JWT > API Key）：
    1. JWT Bearer Token（管理后台使用）
    2. X-API-Key请求头（生产环境API调用）

    Admin用户跨租户支持：
    - 当JWT认证用户是admin角色时，检查X-Admin-Tenant-ID请求头
    - 如果存在且值为有效数字，验证租户存在后切换到该租户
    - 非admin用户传该header时忽略
    - admin不传该header时使用自己的tenant_id

    禁用租户检查：
    - API Key认证：租户disabled时返回403
    - JWT普通用户（tenant_admin）：租户disabled时返回403
    - JWT admin角色：允许访问（可查看已禁用租户）

    Args:
        request: FastAPI请求对象
        credentials: JWT Bearer凭证（可选）
        db: 数据库会话

    Returns:
        (Tenant, ApiKey或None, User或None) 元组
    """
    # 方式1：JWT认证
    if credentials is not None and credentials.credentials:
        token = credentials.credentials
        payload = decode_token(token)
        if payload is not None and payload.get("type") == "access":
            user_id = payload.get("sub")
            if user_id:
                user_result = await db.execute(select(User).where(User.id == int(user_id)))
                user = user_result.scalar_one_or_none()
                if user and user.is_active:
                    # 默认使用用户自己的租户
                    tenant_id = user.tenant_id

                    # Admin用户支持跨租户操作
                    if user.role == "admin":
                        admin_tenant_header = request.headers.get("X-Admin-Tenant-ID")
                        if admin_tenant_header:
                            try:
                                target_tenant_id = int(admin_tenant_header)
                                # 验证目标租户存在
                                target_tenant_result = await db.execute(
                                    select(Tenant).where(Tenant.id == target_tenant_id)
                                )
                                target_tenant = target_tenant_result.scalar_one_or_none()
                                if target_tenant:
                                    tenant_id = target_tenant_id
                            except (ValueError, TypeError):
                                # header值不是有效数字，忽略
                                pass

                    # 获取目标租户
                    tenant_result = await db.execute(
                        select(Tenant).where(Tenant.id == tenant_id)
                    )
                    tenant = tenant_result.scalar_one_or_none()
                    if tenant:
                        # 禁用租户检查
                        if tenant.status != "active":
                            # Admin可以访问已禁用租户
                            if user.role != "admin":
                                raise HTTPException(
                                    status_code=status.HTTP_403_FORBIDDEN,
                                    detail={"code": 403, "message": "租户已被禁用"},
                                )
                        set_current_tenant(tenant.id)
                        set_current_user(user.id)
                        return tenant, None, user

    # 方式2：API Key认证
    api_key_plain = request.headers.get("X-API-Key")
    if not api_key_plain:
        # 也尝试从Authorization: ApiKey <key>读取
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("apikey "):
            api_key_plain = auth_header[7:].strip()

    if not api_key_plain:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "未提供认证令牌或API Key"},
        )

    key_prefix = api_key_plain[:8]
    result = await db.execute(
        select(ApiKey).where(
            ApiKey.key_prefix == key_prefix,
            ApiKey.is_active == True,
        )
    )
    api_keys = result.scalars().all()

    valid_api_key: Optional[ApiKey] = None
    for api_key in api_keys:
        if verify_api_key(api_key_plain, api_key.key_hash):
            valid_api_key = api_key
            break

    if valid_api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "无效的API Key"},
        )

    tenant_result = await db.execute(
        select(Tenant).where(Tenant.id == valid_api_key.tenant_id)
    )
    tenant = tenant_result.scalar_one_or_none()

    if tenant is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "API Key所属租户不存在"},
        )

    # API Key认证：禁用租户直接拒绝
    if tenant.status != "active":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": 403, "message": "租户已被禁用"},
        )

    valid_api_key.last_used_at = datetime.utcnow()
    await db.commit()

    set_current_tenant(tenant.id)
    return tenant, valid_api_key, None
