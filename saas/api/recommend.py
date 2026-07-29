"""租户级推荐路由模块

提供SaaS多租户推荐API，支持JWT和API Key两种认证方式，包括个性化推荐、召回、精排、反馈接口。
"""

import asyncio
import logging
import pickle
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from saas.auth.deps import get_api_key_tenant
from saas.core.context import get_current_tenant_id
from saas.database.session import AsyncSessionLocal, get_db
from saas.models.api_key import ApiKey
from saas.models.behavior import Behavior
from saas.models.c_user import CUser
from saas.models.item import Item
from saas.models.model_version import ModelVersion
from saas.models.scene import Scene
from saas.models.tenant import Tenant

router = APIRouter(prefix="/api/v1/saas", tags=["租户推荐API"])

logger = logging.getLogger(__name__)

SAAS_DATA_DIR = Path(__file__).parent.parent.parent / "saas_data"

_model_cache: Dict[Tuple[int, int], Tuple[Any, datetime]] = {}


class RecommendItemInfo(BaseModel):
    """推荐物品信息"""
    item_id: str
    title: str
    score: float
    recall_source: str
    category: Optional[str] = None


class RecommendRequest(BaseModel):
    """推荐请求模型"""
    user_id: str = Field(..., min_length=1, max_length=100, description="C端用户ID")
    scene_slug: str = Field(..., min_length=1, max_length=50, description="场景标识")
    top_n: int = Field(10, ge=1, le=50, description="返回推荐数量")
    recall_methods: Optional[List[str]] = Field(None, description="召回方法列表")
    context: Optional[Dict[str, Any]] = Field(None, description="上下文信息")
    features: Optional[Dict[str, Any]] = Field(None, description="用户特征")

    @field_validator("top_n")
    @classmethod
    def validate_top_n(cls, v: int) -> int:
        if v < 1 or v > 50:
            raise ValueError("top_n必须在1-50之间")
        return v


class RecallRequest(BaseModel):
    """召回请求模型"""
    user_id: str = Field(..., min_length=1, max_length=100, description="C端用户ID")
    scene_slug: str = Field(..., min_length=1, max_length=50, description="场景标识")
    top_n: int = Field(20, ge=1, le=100, description="返回召回数量")
    methods: Optional[List[str]] = Field(None, description="召回方法列表")


class RankRequest(BaseModel):
    """精排请求模型"""
    user_id: str = Field(..., min_length=1, max_length=100, description="C端用户ID")
    scene_slug: str = Field(..., min_length=1, max_length=50, description="场景标识")
    item_ids: List[str] = Field(..., min_length=1, max_length=500, description="待排序物品ID列表")
    context: Optional[Dict[str, Any]] = Field(None, description="上下文信息")


class FeedbackRequest(BaseModel):
    """反馈请求模型"""
    user_id: str = Field(..., min_length=1, max_length=100, description="C端用户ID")
    scene_slug: str = Field(..., min_length=1, max_length=50, description="场景标识")
    item_id: str = Field(..., min_length=1, max_length=100, description="物品ID")
    action: str = Field(..., description="行为类型")
    context: Optional[Dict[str, Any]] = Field(None, description="上下文信息")
    rating: Optional[float] = Field(None, description="评分值")

    @field_validator("action")
    @classmethod
    def validate_action(cls, v: str) -> str:
        valid_actions = {"view", "click", "like", "purchase", "rating", "share", "favorite"}
        if v not in valid_actions:
            raise ValueError(f"无效的行为类型，支持: {', '.join(valid_actions)}")
        return v


class RecommendResponse(BaseModel):
    """推荐响应模型"""
    items: List[RecommendItemInfo]
    request_id: str
    latency_ms: float


def _get_model_path(tenant_id: int, scene_id: int, version: str) -> Path:
    return SAAS_DATA_DIR / str(tenant_id) / str(scene_id) / "models" / f"{version}.pkl"


def _load_model(tenant_id: int, scene_id: int, model_path: Path) -> Optional[Dict[str, Any]]:
    """加载模型文件"""
    try:
        if not model_path.exists():
            return None
        with open(model_path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        logger.error(f"加载模型失败: {model_path}, error: {str(e)}")
        return None


async def _get_or_load_model(
    db: AsyncSession, tenant_id: int, scene_id: int
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """获取或加载当前模型（带缓存）"""
    cache_key = (tenant_id, scene_id)
    now = datetime.utcnow()

    result = await db.execute(
        select(ModelVersion).where(
            ModelVersion.tenant_id == tenant_id,
            ModelVersion.scene_id == scene_id,
            ModelVersion.is_current == True,
        ).order_by(ModelVersion.created_at.desc())
    )
    current_model = result.scalar_one_or_none()

    if not current_model:
        return None, "该场景尚未训练模型或未设置当前版本"

    if cache_key in _model_cache:
        cached_model, loaded_at = _model_cache[cache_key]
        if cached_model and cached_model.get("version") == current_model.version:
            return cached_model, None

    model_path = Path(current_model.file_path)
    if not model_path.exists():
        model_path = _get_model_path(tenant_id, scene_id, current_model.version)

    model_data = _load_model(tenant_id, scene_id, model_path)
    if model_data:
        _model_cache[cache_key] = (model_data, now)
        return model_data, None

    return None, "模型文件不存在或加载失败"


async def _get_scene_by_slug(db: AsyncSession, tenant_id: int, scene_slug: str) -> Optional[Scene]:
    """根据slug获取场景"""
    result = await db.execute(
        select(Scene).where(
            Scene.tenant_id == tenant_id,
            Scene.slug == scene_slug,
            Scene.is_deleted == False,
        )
    )
    return result.scalar_one_or_none()


def _simple_recommend(
    model_data: Dict[str, Any],
    user_id: str,
    top_n: int,
    items_data: List[Dict[str, Any]],
    user_behaviors: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """简单推荐逻辑（模拟版）"""
    items = model_data.get("items", items_data)
    if not items:
        return []

    interacted_item_ids = set()
    if user_behaviors:
        for beh in user_behaviors:
            interacted_item_ids.add(beh.get("item_id"))

    candidates = []
    for idx, item in enumerate(items):
        if item.get("item_id") in interacted_item_ids:
            continue
        score = 0.5 + 0.5 * ((hash(f"{user_id}_{item.get('item_id')}") % 10000) / 10000.0)
        candidates.append({
            "item_id": item.get("item_id", ""),
            "title": item.get("title", ""),
            "score": round(score, 4),
            "recall_source": "popular",
            "category": item.get("category"),
        })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:top_n]


async def _log_api_call_async(
    api_key_id: Optional[int],
    scene_id: Optional[int],
    endpoint: str,
    request_params: Dict[str, Any],
    response_code: int,
    response_time_ms: float,
    ip: Optional[str],
    user_agent: Optional[str],
    tenant_id: int,
):
    """异步记录API调用日志"""
    try:
        async with AsyncSessionLocal() as db:
            from saas.models.api_log import ApiLog
            log = ApiLog(
                api_key_id=api_key_id,
                scene_id=scene_id,
                endpoint=endpoint,
                request_params=request_params,
                response_code=response_code,
                response_time_ms=response_time_ms,
                ip_address=ip,
                user_agent=user_agent,
                tenant_id=tenant_id,
                created_at=datetime.utcnow(),
            )
            db.add(log)
            await db.commit()
    except Exception as e:
        logger.error(f"记录API日志失败: {str(e)}")


async def _save_feedback_async(
    tenant_id: int,
    scene_id: int,
    user_id: str,
    item_id: str,
    action: str,
    context: Optional[Dict[str, Any]],
    rating: Optional[float],
):
    """异步保存反馈行为"""
    try:
        async with AsyncSessionLocal() as db:
            user_result = await db.execute(
                select(CUser).where(
                    CUser.tenant_id == tenant_id,
                    CUser.scene_id == scene_id,
                    CUser.user_id == user_id,
                )
            )
            cuser = user_result.scalar_one_or_none()
            if not cuser:
                cuser = CUser(
                    user_id=user_id,
                    scene_id=scene_id,
                    tenant_id=tenant_id,
                    profile={},
                    registered_at=datetime.utcnow(),
                    last_active_at=datetime.utcnow(),
                )
                db.add(cuser)
            else:
                cuser.last_active_at = datetime.utcnow()
                db.add(cuser)

            behavior = Behavior(
                scene_id=scene_id,
                tenant_id=tenant_id,
                user_id=user_id,
                item_id=item_id,
                behavior_type=action,
                timestamp=datetime.utcnow(),
                context=context or {},
                weight=1.0,
                rating=rating,
            )
            db.add(behavior)
            await db.commit()
    except Exception as e:
        logger.error(f"保存反馈失败: {str(e)}")


@router.post(
    "/recommend",
    summary="个性化推荐",
    description="执行完整推荐链路，支持JWT和API Key认证",
)
async def recommend(
    request: Request,
    req: RecommendRequest,
    auth_result: Tuple[Tenant, Optional[ApiKey], Optional[Any]] = Depends(get_api_key_tenant),
    db: AsyncSession = Depends(get_db),
) -> Any:
    start_time = time.time()
    request_id = str(uuid.uuid4())
    tenant, api_key, _user = auth_result
    tenant_id = tenant.id
    ip = request.client.host if request.client else None
    user_agent = request.headers.get("User-Agent")

    scene = await _get_scene_by_slug(db, tenant_id, req.scene_slug)
    if not scene:
        latency_ms = (time.time() - start_time) * 1000
        asyncio.create_task(_log_api_call_async(
            api_key.id if api_key else None, None, "/api/v1/saas/recommend",
            req.model_dump(), 404, latency_ms, ip, user_agent, tenant_id
        ))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": f"场景 '{req.scene_slug}' 不存在"},
        )

    model_data, error_msg = await _get_or_load_model(db, tenant_id, scene.id)
    if error_msg:
        latency_ms = (time.time() - start_time) * 1000
        asyncio.create_task(_log_api_call_async(
            api_key.id if api_key else None, scene.id, "/api/v1/saas/recommend",
            req.model_dump(), 503, latency_ms, ip, user_agent, tenant_id
        ))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": 503, "message": error_msg},
        )

    user_behaviors_result = await db.execute(
        select(Behavior).where(
            Behavior.tenant_id == tenant_id,
            Behavior.scene_id == scene.id,
            Behavior.user_id == req.user_id,
        ).order_by(Behavior.timestamp.desc()).limit(100)
    )
    user_behaviors = [
        {"item_id": b.item_id, "behavior_type": b.behavior_type}
        for b in user_behaviors_result.scalars().all()
    ]

    items_result = await db.execute(
        select(Item).where(
            Item.tenant_id == tenant_id,
            Item.scene_id == scene.id,
        ).limit(1000)
    )
    db_items = [
        {
            "item_id": i.item_id,
            "title": i.title,
            "category": i.category,
            "features": i.features,
        }
        for i in items_result.scalars().all()
    ]

    recommended = _simple_recommend(model_data, req.user_id, req.top_n, db_items, user_behaviors)

    latency_ms = (time.time() - start_time) * 1000

    asyncio.create_task(_log_api_call_async(
        api_key.id if api_key else None, scene.id, "/api/v1/saas/recommend",
        req.model_dump(), 200, latency_ms, ip, user_agent, tenant_id
    ))

    asyncio.create_task(_save_feedback_async(
        tenant_id, scene.id, req.user_id, "", "view", req.context, None
    )) if recommended else None

    return {
        "code": 0,
        "message": "success",
        "data": RecommendResponse(
            items=[RecommendItemInfo(**item) for item in recommended],
            request_id=request_id,
            latency_ms=round(latency_ms, 2),
        ).model_dump(),
    }


@router.post(
    "/recall",
    summary="多路召回",
    description="执行多路召回",
)
async def recall(
    request: Request,
    req: RecallRequest,
    auth_result: Tuple[Tenant, Optional[ApiKey], Optional[Any]] = Depends(get_api_key_tenant),
    db: AsyncSession = Depends(get_db),
) -> Any:
    start_time = time.time()
    request_id = str(uuid.uuid4())
    tenant, api_key, _user = auth_result
    tenant_id = tenant.id
    ip = request.client.host if request.client else None
    user_agent = request.headers.get("User-Agent")

    scene = await _get_scene_by_slug(db, tenant_id, req.scene_slug)
    if not scene:
        latency_ms = (time.time() - start_time) * 1000
        asyncio.create_task(_log_api_call_async(
            api_key.id if api_key else None, None, "/api/v1/saas/recall",
            req.model_dump(), 404, latency_ms, ip, user_agent, tenant_id
        ))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": f"场景 '{req.scene_slug}' 不存在"},
        )

    model_data, error_msg = await _get_or_load_model(db, tenant_id, scene.id)
    if error_msg:
        latency_ms = (time.time() - start_time) * 1000
        asyncio.create_task(_log_api_call_async(
            api_key.id if api_key else None, scene.id, "/api/v1/saas/recall",
            req.model_dump(), 503, latency_ms, ip, user_agent, tenant_id
        ))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": 503, "message": error_msg},
        )

    items_result = await db.execute(
        select(Item).where(
            Item.tenant_id == tenant_id,
            Item.scene_id == scene.id,
        ).limit(req.top_n * 5)
    )
    db_items = [
        {
            "item_id": i.item_id,
            "title": i.title,
            "category": i.category,
        }
        for i in items_result.scalars().all()
    ]

    recalled = _simple_recommend(model_data, req.user_id, req.top_n, db_items, None)
    for item in recalled:
        item["recall_source"] = req.methods[0] if req.methods else "multi"

    latency_ms = (time.time() - start_time) * 1000

    asyncio.create_task(_log_api_call_async(
        api_key.id if api_key else None, scene.id, "/api/v1/saas/recall",
        req.model_dump(), 200, latency_ms, ip, user_agent, tenant_id
    ))

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": [RecommendItemInfo(**item) for item in recalled],
            "request_id": request_id,
            "latency_ms": round(latency_ms, 2),
        },
    }


@router.post(
    "/rank",
    summary="精排打分",
    description="对给定物品列表进行精排打分",
)
async def rank(
    request: Request,
    req: RankRequest,
    auth_result: Tuple[Tenant, Optional[ApiKey], Optional[Any]] = Depends(get_api_key_tenant),
    db: AsyncSession = Depends(get_db),
) -> Any:
    start_time = time.time()
    request_id = str(uuid.uuid4())
    tenant, api_key, _user = auth_result
    tenant_id = tenant.id
    ip = request.client.host if request.client else None
    user_agent = request.headers.get("User-Agent")

    scene = await _get_scene_by_slug(db, tenant_id, req.scene_slug)
    if not scene:
        latency_ms = (time.time() - start_time) * 1000
        asyncio.create_task(_log_api_call_async(
            api_key.id if api_key else None, None, "/api/v1/saas/rank",
            req.model_dump(), 404, latency_ms, ip, user_agent, tenant_id
        ))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": f"场景 '{req.scene_slug}' 不存在"},
        )

    model_data, error_msg = await _get_or_load_model(db, tenant_id, scene.id)
    if error_msg:
        latency_ms = (time.time() - start_time) * 1000
        asyncio.create_task(_log_api_call_async(
            api_key.id if api_key else None, scene.id, "/api/v1/saas/rank",
            req.model_dump(), 503, latency_ms, ip, user_agent, tenant_id
        ))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": 503, "message": error_msg},
        )

    items_result = await db.execute(
        select(Item).where(
            Item.tenant_id == tenant_id,
            Item.scene_id == scene.id,
            Item.item_id.in_(req.item_ids),
        )
    )
    item_map = {i.item_id: i for i in items_result.scalars().all()}

    ranked_items = []
    for item_id in req.item_ids:
        item = item_map.get(item_id)
        if item:
            score = 0.5 + 0.5 * ((hash(f"{req.user_id}_{item_id}") % 10000) / 10000.0)
            ranked_items.append({
                "item_id": item.item_id,
                "title": item.title,
                "score": round(score, 4),
                "recall_source": "rank",
                "category": item.category,
            })

    ranked_items.sort(key=lambda x: x["score"], reverse=True)

    latency_ms = (time.time() - start_time) * 1000

    asyncio.create_task(_log_api_call_async(
        api_key.id if api_key else None, scene.id, "/api/v1/saas/rank",
        req.model_dump(), 200, latency_ms, ip, user_agent, tenant_id
    ))

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": [RecommendItemInfo(**item) for item in ranked_items],
            "request_id": request_id,
            "latency_ms": round(latency_ms, 2),
        },
    }


@router.post(
    "/feedback",
    summary="行为反馈",
    description="异步记录用户行为反馈",
)
async def feedback(
    request: Request,
    req: FeedbackRequest,
    auth_result: Tuple[Tenant, ApiKey] = Depends(get_api_key_tenant),
    db: AsyncSession = Depends(get_db),
) -> Any:
    start_time = time.time()
    tenant, api_key = auth_result
    tenant_id = tenant.id
    ip = request.client.host if request.client else None
    user_agent = request.headers.get("User-Agent")

    scene = await _get_scene_by_slug(db, tenant_id, req.scene_slug)
    scene_id = scene.id if scene else None

    if scene_id:
        asyncio.create_task(_save_feedback_async(
            tenant_id, scene_id, req.user_id, req.item_id, req.action, req.context, req.rating
        ))

    latency_ms = (time.time() - start_time) * 1000

    asyncio.create_task(_log_api_call_async(
        api_key.id if api_key else None, scene_id, "/api/v1/saas/feedback",
        req.model_dump(), 200, latency_ms, ip, user_agent, tenant_id
    ))

    return {"code": 0, "message": "反馈已记录", "data": None}
