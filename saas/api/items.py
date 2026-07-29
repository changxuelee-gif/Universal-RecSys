"""物品数据管理路由模块

提供推荐物品的增删改查、批量导入和统计接口。
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from saas.auth.deps import get_current_active_user
from saas.core.context import get_current_tenant_id
from saas.database.session import get_db
from saas.models.item import Item
from saas.models.scene import Scene
from saas.models.user import User
from saas.services.base import BaseService

router = APIRouter(prefix="/api/v1/items", tags=["物品管理"])

item_service = BaseService[Item, "ItemCreate", "ItemUpdate"](Item)


class ItemCreate(BaseModel):
    """创建物品请求模型"""
    item_id: str = Field(..., min_length=1, max_length=100, description="物品ID")
    title: str = Field(..., min_length=1, max_length=500, description="物品标题")
    description: Optional[str] = Field(None, description="物品描述")
    category: Optional[str] = Field(None, max_length=100, description="物品分类")
    tags: Optional[List[str]] = Field(None, description="标签列表")
    features: Optional[Dict[str, Any]] = Field(None, description="自定义特征")


class ItemUpdate(BaseModel):
    """更新物品请求模型"""
    title: Optional[str] = Field(None, min_length=1, max_length=500, description="物品标题")
    description: Optional[str] = Field(None, description="物品描述")
    category: Optional[str] = Field(None, max_length=100, description="物品分类")
    tags: Optional[List[str]] = Field(None, description="标签列表")
    features: Optional[Dict[str, Any]] = Field(None, description="自定义特征")


class ItemResponse(BaseModel):
    """物品响应模型"""
    id: int
    item_id: str
    scene_id: int
    title: str
    description: Optional[str]
    category: Optional[str]
    tags: Optional[List[str]]
    features: Optional[Dict[str, Any]]
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class BatchItemCreate(BaseModel):
    """批量创建物品请求模型"""
    items: List[ItemCreate] = Field(..., max_length=1000, description="物品列表（最多1000个）")


class FailedItemInfo(BaseModel):
    """失败物品信息"""
    index: int
    error: str
    item_id: Optional[str] = None


class BatchItemResponse(BaseModel):
    """批量创建物品响应模型"""
    success_count: int
    failed_items: List[FailedItemInfo]


def _item_to_response(item: Item) -> Dict[str, Any]:
    """将Item模型转换为响应字典"""
    return {
        "id": item.id,
        "item_id": item.item_id,
        "scene_id": item.scene_id,
        "title": item.title,
        "description": item.description,
        "category": item.category,
        "tags": item.tags,
        "features": item.features,
        "created_at": item.created_at,
        "updated_at": item.updated_at,
    }


async def _verify_scene_access(db: AsyncSession, scene_id: int, tenant_id: int) -> Scene:
    """验证场景存在且属于当前租户"""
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


@router.post(
    "/{scene_id}",
    summary="创建单个物品",
    description="在指定场景下创建一个物品",
)
async def create_item(
    scene_id: int,
    request: ItemCreate,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """创建单个物品"""
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    existing = await db.execute(
        select(Item).where(
            Item.tenant_id == tenant_id,
            Item.scene_id == scene_id,
            Item.item_id == request.item_id,
        )
    )
    if existing.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": 400, "message": "该物品ID已存在"},
        )

    item_data = request.model_dump()
    item_data["scene_id"] = scene_id
    item = await item_service.create_with_data(db, item_data)

    return {"code": 0, "message": "success", "data": _item_to_response(item)}


@router.post(
    "/{scene_id}/batch",
    summary="批量创建物品",
    description="批量创建物品（一次最多1000个，部分失败不影响其他）",
)
async def batch_create_items(
    scene_id: int,
    request: BatchItemCreate,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """批量创建物品"""
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    if len(request.items) > 1000:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": 400, "message": "一次最多创建1000个物品"},
        )

    success_count = 0
    failed_items: List[FailedItemInfo] = []

    for idx, item_data in enumerate(request.items):
        try:
            existing = await db.execute(
                select(Item).where(
                    Item.tenant_id == tenant_id,
                    Item.scene_id == scene_id,
                    Item.item_id == item_data.item_id,
                )
            )
            if existing.scalar_one_or_none():
                failed_items.append(FailedItemInfo(
                    index=idx,
                    error="物品ID已存在",
                    item_id=item_data.item_id,
                ))
                continue

            item_dict = item_data.model_dump()
            item_dict["scene_id"] = scene_id
            item_dict["tenant_id"] = tenant_id
            db.add(Item(**item_dict))
            success_count += 1
        except Exception as e:
            failed_items.append(FailedItemInfo(
                index=idx,
                error=str(e),
                item_id=item_data.item_id if hasattr(item_data, 'item_id') else None,
            ))

    await db.commit()

    return {
        "code": 0,
        "message": "success",
        "data": BatchItemResponse(
            success_count=success_count,
            failed_items=failed_items,
        ).model_dump(),
    }


@router.get(
    "/{scene_id}",
    summary="列出场景物品",
    description="分页列出场景下的物品，支持分类和关键词搜索",
)
async def list_items(
    scene_id: int,
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    category: Optional[str] = Query(None, description="分类筛选"),
    keyword: Optional[str] = Query(None, description="标题关键词搜索"),
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """列出场景物品"""
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    query = select(Item).where(
        Item.tenant_id == tenant_id,
        Item.scene_id == scene_id,
    )
    count_query = select(func.count()).select_from(Item).where(
        Item.tenant_id == tenant_id,
        Item.scene_id == scene_id,
    )

    if category:
        query = query.where(Item.category == category)
        count_query = count_query.where(Item.category == category)

    if keyword:
        search_pattern = f"%{keyword}%"
        query = query.where(Item.title.ilike(search_pattern))
        count_query = count_query.where(Item.title.ilike(search_pattern))

    total = await db.scalar(count_query) or 0
    query = query.order_by(Item.created_at.desc()).offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    items = list(result.scalars().all())

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": [_item_to_response(i) for i in items],
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.get(
    "/{scene_id}/stats",
    summary="物品统计",
    description="获取场景物品统计数据（总数、分类分布、最近新增）",
)
async def get_item_stats(
    scene_id: int,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """物品统计"""
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    total_count = await db.scalar(
        select(func.count()).select_from(Item).where(
            Item.tenant_id == tenant_id,
            Item.scene_id == scene_id,
        )
    ) or 0

    category_result = await db.execute(
        select(Item.category, func.count(Item.id)).where(
            Item.tenant_id == tenant_id,
            Item.scene_id == scene_id,
            Item.category.isnot(None),
        ).group_by(Item.category)
    )
    category_distribution = {cat: cnt for cat, cnt in category_result.all()}

    seven_days_ago = datetime.utcnow() - timedelta(days=7)
    recent_count = await db.scalar(
        select(func.count()).select_from(Item).where(
            Item.tenant_id == tenant_id,
            Item.scene_id == scene_id,
            Item.created_at >= seven_days_ago,
        )
    ) or 0

    return {
        "code": 0,
        "message": "success",
        "data": {
            "total_count": total_count,
            "category_distribution": category_distribution,
            "recent_7days_count": recent_count,
        },
    }


@router.get(
    "/{scene_id}/{item_id_str}",
    summary="获取单个物品详情",
    description="根据item_id获取物品详情",
)
async def get_item(
    scene_id: int,
    item_id_str: str,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """获取单个物品"""
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    result = await db.execute(
        select(Item).where(
            Item.tenant_id == tenant_id,
            Item.scene_id == scene_id,
            Item.item_id == item_id_str,
        )
    )
    item = result.scalar_one_or_none()
    if not item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "物品不存在"},
        )

    return {"code": 0, "message": "success", "data": _item_to_response(item)}


@router.put(
    "/{scene_id}/{item_id_str}",
    summary="更新物品",
    description="更新物品信息",
)
async def update_item(
    scene_id: int,
    item_id_str: str,
    request: ItemUpdate,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """更新物品"""
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    result = await db.execute(
        select(Item).where(
            Item.tenant_id == tenant_id,
            Item.scene_id == scene_id,
            Item.item_id == item_id_str,
        )
    )
    item = result.scalar_one_or_none()
    if not item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "物品不存在"},
        )

    update_data = request.model_dump(exclude_unset=True)
    item = await item_service.update(db, item, update_data)

    return {"code": 0, "message": "success", "data": _item_to_response(item)}


@router.delete(
    "/{scene_id}/{item_id_str}",
    summary="删除物品",
    description="删除物品",
)
async def delete_item(
    scene_id: int,
    item_id_str: str,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """删除物品"""
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    result = await db.execute(
        select(Item).where(
            Item.tenant_id == tenant_id,
            Item.scene_id == scene_id,
            Item.item_id == item_id_str,
        )
    )
    item = result.scalar_one_or_none()
    if not item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "物品不存在"},
        )

    await db.delete(item)
    await db.commit()

    return {"code": 0, "message": "物品已删除", "data": None}
