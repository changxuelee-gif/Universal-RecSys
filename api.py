"""商业化通用多媒体内容个性化推荐系统 - FastAPI推理服务入口

提供RESTful API接口，支持：
- 个性化推荐（召回+精排+冷启动）
- 单独召回
- 单独精排
- 用户行为反馈
- 健康检查
- 模型状态查询

使用方法：
    python api.py
    # 或
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any, Dict, List, Optional

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from universal_recsys.inference import UniversalRecommender
from universal_recsys.item_metadata import ItemMetadataStore
from universal_recsys.utils import (
    get_logger,
    load_default_config,
    setup_service_logger,
)

from saas.auth.router import router as auth_router
from saas.api.api_keys import router as api_keys_router
from saas.api.scenes import router as scenes_router
from saas.api.items import router as items_router
from saas.api.behaviors import router as behaviors_router
from saas.api.training import router as training_router
from saas.api.recommend import router as saas_recommend_router
from saas.api.admin import router as admin_router
from saas.core.middleware import TenantContextMiddleware

service_logger = setup_service_logger()
logger = get_logger(__name__)


class SceneEnum(str, Enum):
    """推荐场景枚举"""
    ECOMMERCE = "ecommerce"
    NEWS = "news"
    VIDEO = "video"


class ActionEnum(str, Enum):
    """用户行为枚举"""
    CLICK = "click"
    ADD_TO_CART = "add_to_cart"
    PURCHASE = "purchase"
    READ_LIKE = "read_like"
    PLAY_COMPLETE = "play_complete"
    LIKE = "like"
    SHARE = "share"
    COMMENT = "comment"


class ItemInfo(BaseModel):
    """推荐物品信息模型"""
    item_id: int = Field(..., description="物品ID")
    scores: Dict[str, float] = Field(
        default_factory=dict,
        description="各任务预测分数，如click/add_to_cart/purchase概率"
    )
    rank_score: float = Field(default=0.0, description="融合排序分数")
    is_coldstart: bool = Field(default=False, description="是否冷启动推荐")
    reason: str = Field(default="", description="推荐理由")


class RecommendRequest(BaseModel):
    """个性化推荐请求模型"""
    user_id: int = Field(..., description="用户ID", gt=0)
    scene: SceneEnum = Field(..., description="推荐场景：ecommerce/news/video")
    top_n: int = Field(default=20, description="返回推荐数量", ge=1, le=200)
    context: Optional[Dict[str, Any]] = Field(
        default=None,
        description="上下文信息，如时间、设备、网络类型等"
    )
    filter_items: Optional[List[int]] = Field(
        default=None,
        description="需要过滤的物品ID列表（如已曝光、已购买物品）"
    )


class RecommendResponse(BaseModel):
    """个性化推荐响应模型"""
    user_id: int = Field(..., description="用户ID")
    scene: str = Field(..., description="推荐场景")
    recommendations: List[ItemInfo] = Field(
        default_factory=list,
        description="推荐结果列表"
    )
    recall_count: int = Field(default=0, description="召回候选数量")
    coldstart_count: int = Field(default=0, description="冷启动推荐数量")
    latency_ms: float = Field(default=0.0, description="总延迟（毫秒）")
    request_id: str = Field(..., description="请求ID，用于问题排查")


class RecallItemInfo(BaseModel):
    """召回结果物品信息"""
    item_id: int = Field(..., description="物品ID")
    score: float = Field(..., description="召回得分")


class RecallRequest(BaseModel):
    """单独召回请求模型"""
    user_id: int = Field(..., description="用户ID", gt=0)
    scene: SceneEnum = Field(..., description="推荐场景")
    top_n: int = Field(default=100, description="返回召回数量", ge=1, le=500)
    strategy: Optional[str] = Field(
        default=None,
        description="指定召回策略，如user_cf/item_cf/hot/dssm，为None则使用多路融合"
    )


class RecallResponse(BaseModel):
    """单独召回响应模型"""
    user_id: int = Field(..., description="用户ID")
    scene: str = Field(..., description="推荐场景")
    results: List[RecallItemInfo] = Field(default_factory=list, description="召回结果列表")
    latency_ms: float = Field(default=0.0, description="延迟（毫秒）")
    request_id: str = Field(..., description="请求ID")


class RankItemInfo(BaseModel):
    """精排结果物品信息"""
    item_id: int = Field(..., description="物品ID")
    scores: Dict[str, float] = Field(default_factory=dict, description="各任务预测分数")
    rank_score: float = Field(..., description="融合排序分数")


class RankRequest(BaseModel):
    """单独精排请求模型"""
    user_id: int = Field(..., description="用户ID", gt=0)
    item_ids: List[int] = Field(..., description="待排序物品ID列表", min_length=1)
    scene: SceneEnum = Field(..., description="推荐场景")
    context: Optional[Dict[str, Any]] = Field(default=None, description="上下文信息")

    @field_validator('item_ids')
    @classmethod
    def check_item_ids_length(cls, v: List[int]) -> List[int]:
        if len(v) > 500:
            raise ValueError("item_ids数量不能超过500")
        return v


class RankResponse(BaseModel):
    """单独精排响应模型"""
    user_id: int = Field(..., description="用户ID")
    scene: str = Field(..., description="推荐场景")
    results: List[RankItemInfo] = Field(default_factory=list, description="排序结果列表（降序）")
    latency_ms: float = Field(default=0.0, description="延迟（毫秒）")
    request_id: str = Field(..., description="请求ID")


class FeedbackRequest(BaseModel):
    """用户行为反馈请求模型"""
    user_id: int = Field(..., description="用户ID", gt=0)
    item_id: int = Field(..., description="物品ID", gt=0)
    scene: SceneEnum = Field(..., description="推荐场景")
    action: ActionEnum = Field(..., description="用户行为类型")
    context: Optional[Dict[str, Any]] = Field(default=None, description="上下文信息")


class FeedbackResponse(BaseModel):
    """用户行为反馈响应模型"""
    success: bool = Field(default=True, description="是否成功")
    message: str = Field(default="反馈已记录", description="消息")
    request_id: str = Field(..., description="请求ID")


class HealthResponse(BaseModel):
    """健康检查响应模型"""
    status: str = Field(..., description="服务状态：ok/error")
    model_loaded: Dict[str, bool] = Field(
        default_factory=dict,
        description="各模型加载状态"
    )
    latency_ms: float = Field(default=0.0, description="健康检查延迟（毫秒）")
    version: str = Field(default="1.0.0", description="服务版本")


class ModelStatusResponse(BaseModel):
    """模型状态详情响应模型"""
    version: str = Field(..., description="服务版本")
    device: str = Field(..., description="计算设备")
    loaded_scenes: List[str] = Field(default_factory=list, description="已加载场景列表")
    scene_models: Dict[str, Any] = Field(default_factory=dict, description="各场景模型详细状态")
    feedback_count: int = Field(default=0, description="已记录反馈数")
    user_count: int = Field(default=0, description="已服务用户数")


class ErrorResponse(BaseModel):
    """统一错误响应模型"""
    code: int = Field(..., description="错误码")
    message: str = Field(..., description="错误信息")
    request_id: str = Field(..., description="请求ID")


config = load_default_config()
recommender = UniversalRecommender(config=config)
item_store = ItemMetadataStore()

app = FastAPI(
    title="千寻 (QianXun) - 企业级推荐云平台 API",
    description="""
## 千寻 (QianXun) 推荐云平台 API

提供电商、新闻、短视频多场景的个性化推荐能力，支持SaaS多租户模式：

### 功能特性
- **个性化推荐**：整合多路召回、精排打分、冷启动策略的完整推荐流程
- **SaaS多租户**：完整的租户隔离、API Key管理、场景管理能力
- **超级管理员后台**：跨租户数据聚合查询、全局管理
- **租户管理后台**：租户自助管理物品、场景、用户行为
- **行为反馈**：记录用户行为，用于模型迭代和冷启动策略更新
- **健康检查**：服务健康状态和模型加载情况
- **模型状态**：详细的模型版本、加载时间、状态信息

### 推荐场景
- **ecommerce**: 电商商品推荐（点击、加购、购买多目标优化）
- **news**: 新闻资讯推荐（点击、阅读时长、点赞优化）
- **video**: 短视频推荐（点击、完播、点赞分享优化）
    """,
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(TenantContextMiddleware)

app.include_router(auth_router)
app.include_router(api_keys_router)
app.include_router(scenes_router)
app.include_router(items_router)
app.include_router(behaviors_router)
app.include_router(training_router)
app.include_router(saas_recommend_router)
app.include_router(admin_router)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """HTTPException统一格式处理"""
    detail = exc.detail
    if isinstance(detail, dict) and "code" in detail:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": detail.get("code", exc.status_code), "message": detail.get("message", str(exc)), "data": None},
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.status_code, "message": str(detail), "data": None},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """全局异常处理器"""
    if isinstance(exc, HTTPException):
        return await http_exception_handler(request, exc)
    logger.error(f"未捕获异常: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"code": 500, "message": f"服务器内部错误: {str(exc)}", "data": None},
    )


# 挂载静态文件目录
STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

SAAS_ADMIN_DIR = STATIC_DIR / "saas-admin"
if SAAS_ADMIN_DIR.exists():
    app.mount("/saas-admin/static", StaticFiles(directory=str(SAAS_ADMIN_DIR)), name="saas-admin-static")


@app.get("/admin", include_in_schema=False)
@app.get("/admin/", include_in_schema=False)
async def admin_page():
    """后台管理页面"""
    admin_html = STATIC_DIR / "admin" / "index.html"
    if admin_html.exists():
        return FileResponse(str(admin_html))
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={"code": 404, "message": "管理页面文件不存在"}
    )


@app.get("/saas-admin", include_in_schema=False)
@app.get("/saas-admin/", include_in_schema=False)
async def saas_admin_page():
    """SaaS多租户管理后台页面"""
    saas_admin_html = SAAS_ADMIN_DIR / "index.html"
    if saas_admin_html.exists():
        return FileResponse(str(saas_admin_html))
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={"code": 404, "message": "SaaS管理后台页面文件不存在"}
    )


@app.middleware("http")
async def request_middleware(request: Request, call_next):
    """请求中间件

    功能：
    1. 生成请求ID（UUID）
    2. 记录请求开始时间
    3. 记录请求日志（路径、方法、参数、耗时、状态码）
    4. 统一异常捕获和错误响应格式
    """
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start_time = time.time()

    logger.info(
        f"[{request_id}] 请求开始: {request.method} {request.url.path}"
    )

    try:
        response = await call_next(request)
        latency_ms = (time.time() - start_time) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time"] = f"{latency_ms:.2f}ms"

        logger.info(
            f"[{request_id}] 请求完成: {request.method} {request.url.path} "
            f"status={response.status_code} latency={latency_ms:.2f}ms"
        )
        return response

    except ValueError as e:
        latency_ms = (time.time() - start_time) * 1000
        logger.warning(
            f"[{request_id}] 参数错误: {request.method} {request.url.path} "
            f"error={str(e)} latency={latency_ms:.2f}ms"
        )
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                code=400,
                message=f"参数错误: {str(e)}",
                request_id=request_id,
            ).model_dump(),
        )
    except FileNotFoundError as e:
        latency_ms = (time.time() - start_time) * 1000
        logger.error(
            f"[{request_id}] 模型/资源不存在: {request.method} {request.url.path} "
            f"error={str(e)} latency={latency_ms:.2f}ms"
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ErrorResponse(
                code=503,
                message=f"服务不可用: {str(e)}",
                request_id=request_id,
            ).model_dump(),
        )
    except Exception as e:
        latency_ms = (time.time() - start_time) * 1000
        logger.error(
            f"[{request_id}] 服务器内部错误: {request.method} {request.url.path} "
            f"error={str(e)} latency={latency_ms:.2f}ms",
            exc_info=True,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                code=500,
                message=f"服务器内部错误: {str(e)}",
                request_id=request_id,
            ).model_dump(),
        )


@app.on_event("startup")
async def startup_event():
    """服务启动事件

    启动时依次加载ecommerce、news、video三个场景的模型，单个失败不影响其他场景。
    """
    scenes_to_load = ["ecommerce", "news", "video"]
    logger.info("服务启动，开始加载各场景模型...")

    for scene in scenes_to_load:
        try:
            recommender.load_models(scene)
            logger.info(f"场景 [{scene}] 模型加载成功")
        except Exception as e:
            logger.warning(f"场景 [{scene}] 模型加载失败（服务仍可启动，请求时会自动加载）: {e}")

    logger.info("服务启动完成，等待请求...")


@app.post(
    "/api/v1/recommend",
    response_model=RecommendResponse,
    summary="个性化推荐",
    description="""
执行完整的个性化推荐流程：

1. **冷启动检测**：判断是否为新用户，是否需要冷启动策略
2. **多路召回**：从全量物品库中快速筛选候选集（默认top_n*20个候选）
3. **特征构建**：为候选物品构建实时特征
4. **精排打分**：使用DeepFM模型对候选集进行多目标打分（点击/加购/购买概率）
5. **结果混合**：混合个性化推荐和冷启动探索结果
6. **过滤截断**：过滤已交互物品，返回TopN结果

**服务降级**：如果精排模型不可用，自动降级为按召回分数排序的粗排结果。
    """,
    tags=["推荐接口"],
)
async def api_recommend(request: Request, req: RecommendRequest):
    """个性化推荐接口"""
    request_id = request.state.request_id

    result = recommender.recommend(
        user_id=req.user_id,
        scene=req.scene.value,
        top_n=req.top_n,
        context=req.context,
        filter_items=req.filter_items,
    )

    response = RecommendResponse(
        user_id=result["user_id"],
        scene=result["scene"],
        recommendations=[
            ItemInfo(**item) for item in result["recommendations"]
        ],
        recall_count=result["recall_count"],
        coldstart_count=result["coldstart_count"],
        latency_ms=result["latency_ms"],
        request_id=request_id,
    )

    return response


@app.post(
    "/api/v1/recall",
    response_model=RecallResponse,
    summary="单独召回",
    description="""
单独执行召回阶段，不经过精排。

支持：
- 指定具体召回策略（user_cf/item_cf/hot/dssm）
- 多路召回融合（不指定strategy时）
- 自定义返回数量

适用于：候选集分析、召回通道调试、A/B测试等场景。
    """,
    tags=["推荐接口"],
)
async def api_recall(request: Request, req: RecallRequest):
    """单独召回接口"""
    request_id = request.state.request_id
    start_time = time.time()

    results = recommender.recall_only(
        user_id=req.user_id,
        scene=req.scene.value,
        top_n=req.top_n,
        strategy=req.strategy,
    )

    latency_ms = (time.time() - start_time) * 1000

    response = RecallResponse(
        user_id=req.user_id,
        scene=req.scene.value,
        results=[RecallItemInfo(**item) for item in results],
        latency_ms=round(latency_ms, 2),
        request_id=request_id,
    )

    return response


@app.post(
    "/api/v1/rank",
    response_model=RankResponse,
    summary="单独精排",
    description="""
对给定的物品列表进行精排打分。

使用训练好的DeepFM模型，预测每个物品的：
- 点击概率（click）
- 加购概率（add_to_cart）
- 购买概率（purchase）

并按融合后的rank_score降序返回结果。

**注意**：此接口需要精排模型已加载，否则返回503错误。
    """,
    tags=["推荐接口"],
)
async def api_rank(request: Request, req: RankRequest):
    """单独精排接口"""
    request_id = request.state.request_id
    start_time = time.time()

    results = recommender.rank_only(
        user_id=req.user_id,
        item_ids=req.item_ids,
        scene=req.scene.value,
        context=req.context,
    )

    latency_ms = (time.time() - start_time) * 1000

    response = RankResponse(
        user_id=req.user_id,
        scene=req.scene.value,
        results=[RankItemInfo(**item) for item in results],
        latency_ms=round(latency_ms, 2),
        request_id=request_id,
    )

    return response


@app.post(
    "/api/v1/feedback",
    response_model=FeedbackResponse,
    summary="行为反馈",
    description="""
记录用户行为反馈数据。

支持的行为类型：
- **click**: 点击
- **add_to_cart**: 加购
- **purchase**: 购买
- **read_like**: 阅读/点赞
- **play_complete**: 视频完播
- **like**: 点赞
- **share**: 分享
- **comment**: 评论

这些反馈数据将用于：
1. 更新用户交互历史（用于过滤已推荐物品）
2. 更新冷启动Bandit策略参数
3. 为后续模型增量更新准备数据
    """,
    tags=["反馈接口"],
)
async def api_feedback(request: Request, req: FeedbackRequest):
    """用户行为反馈接口"""
    request_id = request.state.request_id

    recommender.feedback(
        user_id=req.user_id,
        item_id=req.item_id,
        scene=req.scene.value,
        action=req.action.value,
        context=req.context,
    )

    return FeedbackResponse(
        success=True,
        message="反馈已记录",
        request_id=request_id,
    )


@app.get(
    "/api/v1/items/{scene}/batch",
    summary="批量获取物品详情",
    description="根据场景和物品ID列表批量获取物品详细信息",
    tags=["物品数据接口"],
)
async def api_get_items_batch(request: Request, scene: str, ids: str):
    """批量获取物品详情接口"""
    request_id = request.state.request_id

    if scene not in ItemMetadataStore.VALID_SCENES:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"code": 400, "message": f"不支持的场景: {scene}", "request_id": request_id},
        )

    try:
        item_ids = [int(id_str.strip()) for id_str in ids.split(",") if id_str.strip()]
    except ValueError:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"code": 400, "message": "ids参数格式错误，应为逗号分隔的数字", "request_id": request_id},
        )

    items = item_store.get_items_batch(scene, item_ids)
    return {"items": items}


@app.get(
    "/api/v1/items/{scene}",
    summary="物品列表搜索",
    description="按关键词和分类筛选物品列表，支持分页限制",
    tags=["物品数据接口"],
)
async def api_search_items(
    request: Request,
    scene: str,
    keyword: str = "",
    category: str = None,
    limit: int = 50,
):
    """物品列表搜索接口"""
    request_id = request.state.request_id

    if scene not in ItemMetadataStore.VALID_SCENES:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"code": 400, "message": f"不支持的场景: {scene}", "request_id": request_id},
        )

    items = item_store.search_items(scene, keyword=keyword, category=category, limit=limit)
    return {"items": items, "total": len(items)}


@app.get(
    "/api/v1/items/{scene}/{item_id}",
    summary="获取单个物品详情",
    description="根据场景和物品ID获取物品详细信息",
    tags=["物品数据接口"],
)
async def api_get_item(request: Request, scene: str, item_id: int):
    """获取单个物品详情接口"""
    request_id = request.state.request_id

    if scene not in ItemMetadataStore.VALID_SCENES:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"code": 400, "message": f"不支持的场景: {scene}", "request_id": request_id},
        )

    item = item_store.get_item(scene, item_id)
    if item is None:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"code": 404, "message": "物品不存在", "request_id": request_id},
        )

    return item


@app.get(
    "/api/v1/stats/{scene}",
    summary="获取场景统计数据",
    description="获取指定场景的统计信息，包括用户数、物品数、行为数、热门分类、最新物品等",
    tags=["物品数据接口"],
)
async def api_get_scene_stats(request: Request, scene: str):
    """获取场景统计数据接口"""
    request_id = request.state.request_id

    if scene not in ItemMetadataStore.VALID_SCENES:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"code": 400, "message": f"不支持的场景: {scene}", "request_id": request_id},
        )

    stats = item_store.get_stats(scene)
    return stats


@app.get(
    "/api/v1/health",
    response_model=HealthResponse,
    summary="健康检查",
    description="""
检查服务健康状态。

返回：
- 服务状态（ok/error）
- 各模型加载状态
- 响应延迟
- 服务版本号

可用于负载均衡健康检查、监控告警等。
    """,
    tags=["系统接口"],
)
async def api_health(request: Request):
    """健康检查接口"""
    request_id = request.state.request_id
    start_time = time.time()

    model_status = recommender.get_model_status()
    model_loaded = {}
    for scene, status_info in model_status.get("scene_models", {}).items():
        model_loaded[scene] = all([
            status_info.get("feature_pipeline", False),
            status_info.get("recall", False),
            status_info.get("coldstart", False),
        ])

    latency_ms = (time.time() - start_time) * 1000

    return HealthResponse(
        status="ok",
        model_loaded=model_loaded,
        latency_ms=round(latency_ms, 2),
        version=model_status.get("version", "1.0.0"),
    )


@app.get(
    "/api/v1/model/status",
    response_model=ModelStatusResponse,
    summary="模型状态详情",
    description="""
查询详细的模型加载状态信息。

包括：
- 服务版本号
- 使用的计算设备（CPU/CUDA/MPS）
- 已加载的场景列表
- 各场景模型的详细状态（特征Pipeline/召回/精排/冷启动）
- 模型加载时间
- 已记录的反馈数量和服务用户数
    """,
    tags=["系统接口"],
)
async def api_model_status(request: Request):
    """模型状态详情接口"""
    request_id = request.state.request_id

    status_info = recommender.get_model_status()

    return ModelStatusResponse(
        version=status_info["version"],
        device=status_info["device"],
        loaded_scenes=status_info["loaded_scenes"],
        scene_models=status_info["scene_models"],
        feedback_count=status_info["feedback_count"],
        user_count=status_info["user_count"],
    )


@app.get("/", tags=["系统接口"], include_in_schema=False)
async def root():
    """根路径返回服务信息"""
    return {
        "service": "千寻 (QianXun) - 企业级推荐云平台",
        "version": "2.0.0",
        "docs": "/docs",
        "admin": "/admin",
        "saas_admin": "/saas-admin",
        "health": "/api/v1/health",
    }


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="推荐系统推理服务")
    parser.add_argument(
        "--host",
        type=str,
        default=config.service.host,
        help=f"服务监听地址（默认: {config.service.host}）"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=config.service.port,
        help=f"服务监听端口（默认: {config.service.port}）"
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="是否启用热重载（开发模式）"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="工作进程数"
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("千寻 (QianXun) - 企业级推荐云平台")
    logger.info("=" * 60)
    logger.info(f"服务地址: http://{args.host}:{args.port}")
    logger.info(f"超级管理员后台: http://{args.host}:{args.port}/admin")
    logger.info(f"租户管理后台: http://{args.host}:{args.port}/saas-admin")
    logger.info(f"API文档: http://{args.host}:{args.port}/docs")
    logger.info(f"健康检查: http://{args.host}:{args.port}/api/v1/health")
    logger.info("=" * 60)

    uvicorn.run(
        "api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers if not args.reload else 1,
        log_level="info",
    )
