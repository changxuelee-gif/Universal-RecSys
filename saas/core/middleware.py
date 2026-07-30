"""租户上下文中间件模块

提供HTTP中间件，自动从认证信息中提取租户ID并设置到上下文，
请求结束后自动清除上下文，确保租户隔离。
"""

import logging
from typing import Optional

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy import select
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from saas.core.context import (
    clear_all_context,
    set_current_tenant,
    set_current_user,
)
from saas.database.session import AsyncSessionLocal
from saas.models.api_key import ApiKey
from saas.models.tenant import Tenant
from saas.models.user import User

logger = logging.getLogger(__name__)


class TenantContextMiddleware(BaseHTTPMiddleware):
    """租户上下文中间件

    对于已认证请求：
    1. JWT认证：从user中提取tenant_id设置到context
    2. API Key认证：从api_key关联的tenant设置tenant_id
    3. 请求结束后清除context
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """中间件处理逻辑

        Args:
            request: FastAPI请求对象
            call_next: 下一个处理函数

        Returns:
            响应对象
        """
        tenant_id: Optional[int] = None
        user_id: Optional[int] = None

        try:
            db = AsyncSessionLocal()
            try:
                auth_header = request.headers.get("Authorization")
                api_key_header = request.headers.get("X-API-Key")

                if auth_header and auth_header.startswith("Bearer "):
                    token = auth_header[7:]
                    from saas.core.security import decode_token
                    payload = decode_token(token)
                    if payload and payload.get("type") == "access":
                        sub = payload.get("sub")
                        if sub:
                            user_id = int(sub)
                            result = await db.execute(
                                select(User).where(User.id == user_id)
                            )
                            user = result.scalar_one_or_none()
                            if user:
                                tenant_id = user.tenant_id
                                # Admin用户跨租户支持
                                if user.role == "admin":
                                    admin_tenant_header = request.headers.get("X-Admin-Tenant-ID")
                                    if admin_tenant_header:
                                        try:
                                            target_tenant_id = int(admin_tenant_header)
                                            tenant_result = await db.execute(
                                                select(Tenant).where(Tenant.id == target_tenant_id)
                                            )
                                            target_tenant = tenant_result.scalar_one_or_none()
                                            if target_tenant:
                                                tenant_id = target_tenant_id
                                        except (ValueError, TypeError):
                                            pass

                elif api_key_header:
                    key_prefix = api_key_header[:8]
                    from saas.core.security import verify_api_key
                    result = await db.execute(
                        select(ApiKey).where(
                            ApiKey.key_prefix == key_prefix,
                            ApiKey.is_active == True,
                        )
                    )
                    api_keys = result.scalars().all()
                    for api_key in api_keys:
                        if verify_api_key(api_key_header, api_key.key_hash):
                            tenant_result = await db.execute(
                                select(Tenant).where(Tenant.id == api_key.tenant_id)
                            )
                            tenant = tenant_result.scalar_one_or_none()
                            if tenant:
                                tenant_id = tenant.id
                            break
            finally:
                await db.close()

            if tenant_id is not None:
                set_current_tenant(tenant_id)
            if user_id is not None:
                set_current_user(user_id)

            response = await call_next(request)
            return response

        except Exception as e:
            logger.error(f"租户上下文中间件错误: {str(e)}", exc_info=True)
            return await call_next(request)
        finally:
            clear_all_context()
