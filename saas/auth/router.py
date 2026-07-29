"""认证路由模块

提供用户注册、登录、Token刷新、用户信息获取、密码修改、登出等认证相关API接口。
"""

import secrets
import string
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from saas.auth.deps import get_current_user
from saas.auth.schemas import (
    ChangePasswordRequest,
    MessageResponse,
    RefreshTokenRequest,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from saas.core.config import settings
from saas.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    generate_api_key,
    hash_password,
    verify_password,
)
from saas.database.session import get_db
from saas.models.api_key import ApiKey
from saas.models.tenant import Tenant
from saas.models.user import User


router = APIRouter(prefix="/api/v1/auth", tags=["认证接口"])


def _generate_slug(length: int = 8) -> str:
    """生成随机slug（小写字母+数字）

    Args:
        length: slug长度，默认8位

    Returns:
        随机生成的slug字符串
    """
    alphabet = string.ascii_lowercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))


def _create_token_response(user: User) -> TokenResponse:
    """为用户创建Token响应

    Args:
        user: 用户对象

    Returns:
        TokenResponse包含access_token、refresh_token等信息
    """
    token_data = {
        "sub": str(user.id),
        "email": user.email,
        "tenant_id": user.tenant_id,
        "role": user.role,
    }
    access_token = create_access_token(token_data)
    refresh_token = create_refresh_token(token_data)

    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


@router.post(
    "/register",
    response_model=TokenResponse,
    summary="用户注册",
    description="""
注册新用户并自动创建租户。

注册流程：
1. 校验邮箱是否已被注册
2. 创建租户（自动生成slug）
3. 创建用户（密码哈希存储），角色为tenant_admin
4. 自动创建默认API Key（名称：默认密钥）
5. 自动登录返回Token
    """,
)
async def register(
    request: UserRegisterRequest,
    db: AsyncSession = Depends(get_db),
) -> Any:
    """用户注册接口"""
    existing_user = await db.execute(
        select(User).where(User.email == request.email)
    )
    if existing_user.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": 400, "message": "该邮箱已被注册"},
        )

    slug = _generate_slug()
    while True:
        existing_tenant = await db.execute(
            select(Tenant).where(Tenant.slug == slug)
        )
        if existing_tenant.scalar_one_or_none() is None:
            break
        slug = _generate_slug()

    tenant = Tenant(
        name=request.tenant_name,
        slug=slug,
        status="active",
    )
    db.add(tenant)
    await db.flush()

    user = User(
        email=request.email,
        password_hash=hash_password(request.password),
        nickname=request.email.split("@")[0],
        role="tenant_admin",
        tenant_id=tenant.id,
        is_active=True,
        is_verified=False,
    )
    db.add(user)
    await db.flush()

    plain_key, key_hash = generate_api_key()
    api_key = ApiKey(
        name="默认密钥",
        key_hash=key_hash,
        key_prefix=plain_key[:8],
        tenant_id=tenant.id,
        is_active=True,
    )
    db.add(api_key)
    await db.commit()

    return _create_token_response(user)


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="用户登录",
    description="""
用户邮箱密码登录。

登录校验：
1. 邮箱是否存在
2. 密码是否正确
3. 账户是否已激活
    """,
)
async def login(
    request: UserLoginRequest,
    db: AsyncSession = Depends(get_db),
) -> Any:
    """用户登录接口"""
    result = await db.execute(
        select(User).where(User.email == request.email)
    )
    user = result.scalar_one_or_none()

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "邮箱或密码错误"},
        )

    if not verify_password(request.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "邮箱或密码错误"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": 403, "message": "账户已被禁用"},
        )

    return _create_token_response(user)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="刷新Token",
    description="使用refresh_token获取新的access_token",
)
async def refresh_token(
    request: RefreshTokenRequest,
    db: AsyncSession = Depends(get_db),
) -> Any:
    """刷新Token接口"""
    payload = decode_token(request.refresh_token)

    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "无效或过期的刷新令牌"},
        )

    if payload.get("type") != "refresh":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "令牌类型错误"},
        )

    user_id = payload.get("sub")
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "无效的令牌内容"},
        )

    result = await db.execute(
        select(User).where(User.id == int(user_id))
    )
    user = result.scalar_one_or_none()

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": 401, "message": "用户不存在"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": 403, "message": "账户已被禁用"},
        )

    return _create_token_response(user)


@router.get(
    "/me",
    response_model=UserResponse,
    summary="获取当前用户信息",
    description="获取当前登录用户的详细信息",
)
async def get_me(
    current_user: User = Depends(get_current_user),
) -> Any:
    """获取当前用户信息接口"""
    return current_user


@router.put(
    "/me/password",
    response_model=MessageResponse,
    summary="修改密码",
    description="验证旧密码后修改为新密码",
)
async def change_password(
    request: ChangePasswordRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """修改密码接口"""
    if not verify_password(request.old_password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": 400, "message": "旧密码错误"},
        )

    current_user.password_hash = hash_password(request.new_password)
    await db.commit()

    return MessageResponse(code=0, message="密码修改成功")


@router.post(
    "/logout",
    response_model=MessageResponse,
    summary="用户登出",
    description="""
用户登出（JWT是无状态的，客户端删除Token即可，此接口仅返回成功响应）。
注：完整实现可添加Token黑名单机制。
    """,
)
async def logout(
    current_user: User = Depends(get_current_user),
) -> Any:
    """用户登出接口"""
    return MessageResponse(code=0, message="登出成功")
