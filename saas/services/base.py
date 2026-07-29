"""基础服务类模块

提供通用的CRUD服务基类，所有业务服务继承此类，自动实现租户隔离。
"""

from typing import Any, Dict, Generic, List, Optional, Type, TypeVar

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from saas.core.context import get_current_tenant_id
from saas.database.base import TenantModel

ModelType = TypeVar("ModelType", bound=TenantModel)
CreateSchemaType = TypeVar("CreateSchemaType", bound=BaseModel)
UpdateSchemaType = TypeVar("UpdateSchemaType", bound=BaseModel)


class BaseService(Generic[ModelType, CreateSchemaType, UpdateSchemaType]):
    """基础CRUD服务类

    提供通用的增删改查方法，所有查询自动过滤tenant_id，
    所有写入自动填充tenant_id（从context获取）。

    Attributes:
        model: SQLAlchemy模型类
    """

    def __init__(self, model: Type[ModelType]):
        """初始化服务

        Args:
            model: SQLAlchemy ORM模型类
        """
        self.model = model

    async def get_by_id(self, db: AsyncSession, id: int) -> Optional[ModelType]:
        """根据ID获取单条记录（自动过滤租户）

        Args:
            db: 数据库会话
            id: 记录ID

        Returns:
            模型实例或None
        """
        tenant_id = get_current_tenant_id()
        result = await db.execute(
            select(self.model).where(
                self.model.id == id,
                self.model.tenant_id == tenant_id,
            )
        )
        return result.scalar_one_or_none()

    async def get_by_filters(
        self, db: AsyncSession, filters: Dict[str, Any], limit: int = 100, offset: int = 0
    ) -> List[ModelType]:
        """根据过滤条件查询记录列表

        Args:
            db: 数据库会话
            filters: 过滤条件字典
            limit: 返回数量限制
            offset: 偏移量

        Returns:
            模型实例列表
        """
        tenant_id = get_current_tenant_id()
        query = select(self.model).where(self.model.tenant_id == tenant_id)

        for field, value in filters.items():
            if hasattr(self.model, field) and value is not None:
                query = query.where(getattr(self.model, field) == value)

        query = query.offset(offset).limit(limit)
        result = await db.execute(query)
        return list(result.scalars().all())

    async def list(
        self,
        db: AsyncSession,
        page: int = 1,
        page_size: int = 20,
        filters: Optional[Dict[str, Any]] = None,
        order_by: Optional[Any] = None,
    ) -> tuple[List[ModelType], int]:
        """分页查询记录列表

        Args:
            db: 数据库会话
            page: 页码（从1开始）
            page_size: 每页数量
            filters: 额外过滤条件
            order_by: 排序字段

        Returns:
            (记录列表, 总记录数)
        """
        tenant_id = get_current_tenant_id()
        filters = filters or {}

        count_query = select(func.count()).select_from(self.model).where(
            self.model.tenant_id == tenant_id
        )
        for field, value in filters.items():
            if hasattr(self.model, field) and value is not None:
                count_query = count_query.where(getattr(self.model, field) == value)
        count_result = await db.execute(count_query)
        total = count_result.scalar() or 0

        query = select(self.model).where(self.model.tenant_id == tenant_id)
        for field, value in filters.items():
            if hasattr(self.model, field) and value is not None:
                query = query.where(getattr(self.model, field) == value)

        if order_by is not None:
            query = query.order_by(order_by)
        else:
            query = query.order_by(self.model.created_at.desc())

        query = query.offset((page - 1) * page_size).limit(page_size)
        result = await db.execute(query)
        items = list(result.scalars().all())

        return items, total

    async def create(self, db: AsyncSession, obj_in: CreateSchemaType) -> ModelType:
        """创建新记录（自动填充tenant_id）

        Args:
            db: 数据库会话
            obj_in: 创建数据Pydantic模型

        Returns:
            创建的模型实例
        """
        tenant_id = get_current_tenant_id()
        obj_data = obj_in.model_dump(exclude_unset=True) if hasattr(obj_in, 'model_dump') else obj_in.dict(exclude_unset=True)
        db_obj = self.model(**obj_data, tenant_id=tenant_id)
        db.add(db_obj)
        await db.commit()
        await db.refresh(db_obj)
        return db_obj

    async def create_with_data(self, db: AsyncSession, data: Dict[str, Any]) -> ModelType:
        """使用字典数据创建新记录（自动填充tenant_id）

        Args:
            db: 数据库会话
            data: 数据字典

        Returns:
            创建的模型实例
        """
        tenant_id = get_current_tenant_id()
        db_obj = self.model(**data, tenant_id=tenant_id)
        db.add(db_obj)
        await db.commit()
        await db.refresh(db_obj)
        return db_obj

    async def update(
        self,
        db: AsyncSession,
        db_obj: ModelType,
        obj_in: UpdateSchemaType | Dict[str, Any],
    ) -> ModelType:
        """更新记录

        Args:
            db: 数据库会话
            db_obj: 要更新的模型实例
            obj_in: 更新数据（Pydantic模型或字典）

        Returns:
            更新后的模型实例
        """
        if isinstance(obj_in, dict):
            update_data = obj_in
        else:
            update_data = obj_in.model_dump(exclude_unset=True) if hasattr(obj_in, 'model_dump') else obj_in.dict(exclude_unset=True)

        for field, value in update_data.items():
            if hasattr(db_obj, field) and value is not None:
                setattr(db_obj, field, value)

        db.add(db_obj)
        await db.commit()
        await db.refresh(db_obj)
        return db_obj

    async def delete(self, db: AsyncSession, id: int) -> Optional[ModelType]:
        """硬删除记录

        Args:
            db: 数据库会话
            id: 记录ID

        Returns:
            被删除的模型实例或None
        """
        obj = await self.get_by_id(db, id)
        if obj:
            await db.delete(obj)
            await db.commit()
        return obj

    async def soft_delete(self, db: AsyncSession, id: int) -> Optional[ModelType]:
        """软删除记录（设置is_deleted=True）

        Args:
            db: 数据库会话
            id: 记录ID

        Returns:
            被软删除的模型实例或None
        """
        obj = await self.get_by_id(db, id)
        if obj and hasattr(obj, 'is_deleted'):
            obj.is_deleted = True
            db.add(obj)
            await db.commit()
            await db.refresh(obj)
        return obj

    async def count(self, db: AsyncSession, filters: Optional[Dict[str, Any]] = None) -> int:
        """统计记录数量

        Args:
            db: 数据库会话
            filters: 过滤条件

        Returns:
            记录数量
        """
        tenant_id = get_current_tenant_id()
        filters = filters or {}

        query = select(func.count()).select_from(self.model).where(
            self.model.tenant_id == tenant_id
        )
        for field, value in filters.items():
            if hasattr(self.model, field) and value is not None:
                query = query.where(getattr(self.model, field) == value)

        result = await db.execute(query)
        return result.scalar() or 0
