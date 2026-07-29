"""数据库会话管理模块

提供异步SQLAlchemy引擎、会话工厂和FastAPI依赖注入功能。
针对Neon PostgreSQL Serverless特性优化连接池配置。
"""

from typing import AsyncGenerator
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from saas.core.config import settings


def _get_async_database_url(url: str) -> tuple[str, bool]:
    """确保数据库URL使用asyncpg驱动，并提取SSL配置

    Args:
        url: 原始数据库URL

    Returns:
        (转换后的URL, 是否需要SSL)
    """
    ssl_required = False
    # 解析URL，移除sslmode参数（asyncpg通过connect_args设置ssl）
    parsed = urlparse(url)
    query_params = parse_qs(parsed.query)
    if "sslmode" in query_params:
        ssl_required = query_params["sslmode"][0] in ("require", "verify-ca", "verify-full")
        del query_params["sslmode"]
    if "channel_binding" in query_params:
        # asyncpg不识别channel_binding参数，移除
        del query_params["channel_binding"]

    # 重建查询字符串
    new_query = urlencode(query_params, doseq=True)
    new_parsed = parsed._replace(query=new_query)
    clean_url = urlunparse(new_parsed)

    if clean_url.startswith("postgresql://") and "+asyncpg" not in clean_url:
        clean_url = clean_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return clean_url, ssl_required


DATABASE_URL, SSL_REQUIRED = _get_async_database_url(settings.DATABASE_URL)

engine_kwargs = {
    "echo": False,
    "pool_size": 5,
    "max_overflow": 10,
    "pool_recycle": 300,
    "pool_pre_ping": True,
}

if SSL_REQUIRED:
    import ssl
    ssl_ctx = ssl.create_default_context()
    engine_kwargs["connect_args"] = {"ssl": ssl_ctx}

engine = create_async_engine(DATABASE_URL, **engine_kwargs)

AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """获取数据库会话的FastAPI依赖

    创建一个异步数据库会话，在请求结束后自动关闭。
    使用事务管理，发生异常时自动回滚。

    Yields:
        AsyncSession: 异步数据库会话
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
