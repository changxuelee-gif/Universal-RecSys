"""Alembic环境配置

支持异步数据库迁移，配置SQLAlchemy模型元数据。
"""

import asyncio
import ssl as ssl_module
from logging.config import fileConfig
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from saas.core.config import settings
from saas.database.base import Base
from saas.models import *

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _get_async_database_url(url: str) -> tuple[str, bool]:
    """转换数据库URL为asyncpg格式，移除sslmode参数

    Returns:
        (转换后的URL, 是否需要SSL)
    """
    parsed = urlparse(url)

    scheme = parsed.scheme
    if scheme == "postgresql" and "+asyncpg" not in scheme:
        scheme = "postgresql+asyncpg"

    query_params = parse_qs(parsed.query)
    ssl_required = False
    if "sslmode" in query_params:
        sslmode_values = query_params.pop("sslmode")
        if sslmode_values[0] in ("require", "verify-ca", "verify-full"):
            ssl_required = True
    if "channel_binding" in query_params:
        query_params.pop("channel_binding")

    new_query = urlencode(query_params, doseq=True)
    new_parsed = parsed._replace(scheme=scheme, query=new_query)
    return urlunparse(new_parsed), ssl_required


def get_url():
    """从配置获取数据库URL"""
    url, _ = _get_async_database_url(settings.DATABASE_URL)
    return url


def get_ssl_required():
    """检查是否需要SSL"""
    _, ssl_required = _get_async_database_url(settings.DATABASE_URL)
    return ssl_required


def run_migrations_offline() -> None:
    """离线模式运行迁移

    配置context仅使用URL，不需要创建Engine。
    """
    url = get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """同步执行迁移"""
    context.configure(connection=connection, target_metadata=target_metadata)

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """异步模式运行迁移"""
    configuration = config.get_section(config.config_ini_section)
    configuration["sqlalchemy.url"] = get_url()

    connect_args = {}
    if get_ssl_required():
        ssl_ctx = ssl_module.create_default_context()
        connect_args["ssl"] = ssl_ctx

    connectable = async_engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        connect_args=connect_args,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """在线模式运行迁移（使用异步引擎）"""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
