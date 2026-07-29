"""数据库初始化脚本

提供演示数据初始化功能，幂等设计，重复执行不会重复创建数据。
"""

import asyncio
import sys

from sqlalchemy import select

from saas.core.config import settings
from saas.core.security import hash_password
from saas.database.base import Base
from saas.database.session import AsyncSessionLocal, engine
from saas.models import Tenant, User


async def init_demo_data() -> None:
    """初始化演示数据

    创建：
    1. Demo租户（slug="demo"，name="演示租户"）
    2. Admin用户（使用配置中的邮箱密码，role="admin"，关联Demo租户）

    幂等设计：如果数据已存在则跳过创建。
    """
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(Tenant).where(Tenant.slug == "demo")
        )
        demo_tenant = result.scalar_one_or_none()

        if demo_tenant is None:
            demo_tenant = Tenant(
                name="演示租户",
                slug="demo",
                status="active",
                quota_daily_calls=10000,
                config={},
            )
            session.add(demo_tenant)
            await session.flush()
            print(f"创建Demo租户: id={demo_tenant.id}, name={demo_tenant.name}")
        else:
            print(f"Demo租户已存在: id={demo_tenant.id}")

        result = await session.execute(
            select(User).where(User.email == settings.ADMIN_EMAIL)
        )
        admin_user = result.scalar_one_or_none()

        if admin_user is None:
            admin_user = User(
                email=settings.ADMIN_EMAIL,
                password_hash=hash_password(settings.ADMIN_PASSWORD),
                nickname="管理员",
                is_active=True,
                is_verified=True,
                role="admin",
                tenant_id=demo_tenant.id,
            )
            session.add(admin_user)
            await session.flush()
            print(f"创建Admin用户: id={admin_user.id}, email={admin_user.email}")
        else:
            print(f"Admin用户已存在: id={admin_user.id}")

        await session.commit()

    print("数据库初始化完成！")


async def main() -> None:
    """命令行入口"""
    print("开始初始化数据库...")
    await init_demo_data()
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
