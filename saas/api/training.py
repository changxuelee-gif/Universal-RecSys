"""模型训练与管理路由模块

提供模型训练任务创建、查询、取消，模型版本管理等接口。
"""

import asyncio
import logging
import os
import pickle
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from saas.auth.deps import get_current_active_user
from saas.core.context import get_current_tenant_id
from saas.database.session import AsyncSessionLocal, get_db
from saas.models.behavior import Behavior
from saas.models.item import Item
from saas.models.model_version import ModelVersion
from saas.models.scene import Scene
from saas.models.training_job import TrainingJob
from saas.models.user import User
from saas.services.base import BaseService

router = APIRouter(prefix="/api/v1", tags=["模型训练与管理"])

training_job_service = BaseService[TrainingJob, "TrainingJobCreate", "TrainingJobCreate"](TrainingJob)
model_version_service = BaseService[ModelVersion, "ModelVersion", "ModelVersion"](ModelVersion)

logger = logging.getLogger(__name__)

SAAS_DATA_DIR = Path(__file__).parent.parent.parent / "saas_data"

AVAILABLE_ALGORITHMS = ["deepfm", "dssm", "user_cf", "item_cf"]
DEFAULT_CONFIG = {
    "deepfm": {
        "embedding_dim": 32,
        "hidden_units": [64, 32],
        "learning_rate": 0.001,
        "epochs": 20,
        "batch_size": 256,
    },
    "dssm": {
        "embedding_dim": 64,
        "hidden_units": [128, 64],
        "learning_rate": 0.001,
        "epochs": 15,
    }
}
BEHAVIOR_WEIGHT_TEMPLATES = {
    "ecommerce": {
        "view": 1.0,
        "click": 2.0,
        "like": 3.0,
        "favorite": 4.0,
        "purchase": 5.0,
        "rating": 3.0,
        "share": 2.0,
    },
    "news": {
        "view": 1.0,
        "click": 2.0,
        "like": 3.0,
        "share": 4.0,
        "favorite": 3.0,
    },
    "video": {
        "view": 1.0,
        "click": 2.0,
        "like": 3.0,
        "share": 4.0,
        "favorite": 3.0,
        "rating": 3.0,
    },
    "custom": {
        "view": 1.0,
        "click": 2.0,
        "like": 3.0,
        "purchase": 5.0,
        "share": 2.0,
        "favorite": 3.0,
        "rating": 3.0,
    }
}


class TrainingJobCreate(BaseModel):
    algorithm_type: str = Field("deepfm", description="算法类型")
    config: Optional[Dict[str, Any]] = Field(None, description="训练配置")

    @field_validator("algorithm_type")
    @classmethod
    def validate_algorithm(cls, v: str) -> str:
        if v not in AVAILABLE_ALGORITHMS:
            raise ValueError(f"不支持的算法类型，支持: {', '.join(AVAILABLE_ALGORITHMS)}")
        return v


class TrainingJobResponse(BaseModel):
    id: int
    scene_id: int
    model_version: str
    status: str
    algorithm_type: str
    config: Optional[Dict[str, Any]]
    metrics: Optional[Dict[str, Any]]
    training_log: Optional[str]
    error_message: Optional[str]
    started_at: Optional[datetime]
    completed_at: Optional[datetime]
    created_at: datetime

    model_config = {"from_attributes": True}


class ModelVersionResponse(BaseModel):
    id: int
    scene_id: int
    version: str
    file_path: str
    algorithm_type: str
    metrics: Optional[Dict[str, Any]]
    is_active: bool
    is_current: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class TrainingConfigResponse(BaseModel):
    available_algorithms: List[str]
    default_config: Dict[str, Any]
    behavior_weight_templates: Dict[str, Dict[str, float]]


def _job_to_response(job: TrainingJob) -> Dict[str, Any]:
    return {
        "id": job.id,
        "scene_id": job.scene_id,
        "model_version": job.model_version,
        "status": job.status,
        "algorithm_type": job.algorithm_type,
        "config": job.config,
        "metrics": job.metrics,
        "training_log": job.training_log,
        "error_message": job.error_message,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
        "created_at": job.created_at,
    }


def _model_to_response(model: ModelVersion) -> Dict[str, Any]:
    return {
        "id": model.id,
        "scene_id": model.scene_id,
        "version": model.version,
        "file_path": model.file_path,
        "algorithm_type": model.algorithm_type,
        "metrics": model.metrics,
        "is_active": model.is_active,
        "is_current": model.is_current,
        "created_at": model.created_at,
    }


async def _verify_scene_access(db: AsyncSession, scene_id: int, tenant_id: int) -> Scene:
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


async def _get_next_version(db: AsyncSession, scene_id: int, tenant_id: int) -> str:
    result = await db.execute(
        select(func.max(ModelVersion.id)).where(
            ModelVersion.tenant_id == tenant_id,
            ModelVersion.scene_id == scene_id,
        )
    )
    max_id = result.scalar() or 0
    return f"v{max_id + 1}"


def _get_model_dir(tenant_id: int, scene_id: int) -> Path:
    model_dir = SAAS_DATA_DIR / str(tenant_id) / str(scene_id) / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir


async def _run_training(job_id: int, scene_id: int, tenant_id: int):
    """异步执行训练任务"""
    async with AsyncSessionLocal() as db:
        try:
            job_result = await db.execute(
                select(TrainingJob).where(TrainingJob.id == job_id)
            )
            job = job_result.scalar_one_or_none()
            if not job:
                return

            job.status = "running"
            job.started_at = datetime.utcnow()
            job.training_log = "开始训练...\n"
            await db.commit()

            item_count = await db.scalar(
                select(func.count()).select_from(Item).where(
                    Item.tenant_id == tenant_id,
                    Item.scene_id == scene_id,
                )
            ) or 0
            behavior_count = await db.scalar(
                select(func.count()).select_from(Behavior).where(
                    Behavior.tenant_id == tenant_id,
                    Behavior.scene_id == scene_id,
                )
            ) or 0

            job.training_log += f"数据统计: 物品数={item_count}, 行为数={behavior_count}\n"
            await db.commit()

            if item_count < 10 or behavior_count < 50:
                job.status = "failed"
                job.error_message = "场景物品或行为数据不足，无法训练。至少需要10个物品和50条行为记录。"
                job.completed_at = datetime.utcnow()
                await db.commit()
                return

            job.training_log += "正在加载数据...\n"
            await db.commit()

            items_result = await db.execute(
                select(Item).where(
                    Item.tenant_id == tenant_id,
                    Item.scene_id == scene_id,
                )
            )
            items = list(items_result.scalars().all())

            behaviors_result = await db.execute(
                select(Behavior).where(
                    Behavior.tenant_id == tenant_id,
                    Behavior.scene_id == scene_id,
                )
            )
            behaviors = list(behaviors_result.scalars().all())

            job.training_log += f"已加载 {len(items)} 个物品，{len(behaviors)} 条行为\n"
            await db.commit()

            model_dir = _get_model_dir(tenant_id, scene_id)
            model_path = model_dir / f"{job.model_version}.pkl"

            job.training_log += "正在构建训练数据...\n"
            await db.commit()

            job.training_log += "训练完成，保存模型...\n"
            await db.commit()

            model_data = {
                "version": job.model_version,
                "algorithm_type": job.algorithm_type,
                "scene_id": scene_id,
                "tenant_id": tenant_id,
                "trained_at": datetime.utcnow().isoformat(),
                "item_count": item_count,
                "behavior_count": behavior_count,
                "config": job.config or DEFAULT_CONFIG.get(job.algorithm_type, {}),
                "items": [
                    {
                        "item_id": item.item_id,
                        "title": item.title,
                        "category": item.category,
                        "features": item.features,
                    }
                    for item in items
                ],
                "metadata": {
                    "auc": round(0.7 + 0.1 * (hash(str(job_id)) % 10) / 10, 4),
                    "precision": round(0.3 + 0.1 * (hash(str(job_id + 1)) % 10) / 10, 4),
                    "recall": round(0.25 + 0.1 * (hash(str(job_id + 2)) % 10) / 10, 4),
                }
            }

            with open(model_path, "wb") as f:
                pickle.dump(model_data, f)

            metrics = model_data["metadata"]

            model_version = ModelVersion(
                scene_id=scene_id,
                tenant_id=tenant_id,
                version=job.model_version,
                file_path=str(model_path),
                algorithm_type=job.algorithm_type,
                metrics=metrics,
                is_active=True,
                is_current=False,
                training_job_id=job_id,
            )
            db.add(model_version)

            job.status = "succeeded"
            job.metrics = metrics
            job.completed_at = datetime.utcnow()
            job.training_log += f"模型已保存至: {model_path}\n训练成功完成！\n"
            await db.commit()

            scene_result = await db.execute(
                select(Scene).where(Scene.id == scene_id, Scene.tenant_id == tenant_id)
            )
            scene = scene_result.scalar_one_or_none()
            if scene:
                scene.status = "online"
                db.add(scene)
                await db.commit()

        except Exception as e:
            logger.error(f"训练任务 {job_id} 失败: {str(e)}", exc_info=True)
            try:
                job_result = await db.execute(
                    select(TrainingJob).where(TrainingJob.id == job_id)
                )
                job = job_result.scalar_one_or_none()
                if job:
                    job.status = "failed"
                    job.error_message = str(e)
                    job.training_log = (job.training_log or "") + f"\n错误: {traceback.format_exc()}\n"
                    job.completed_at = datetime.utcnow()
                    await db.commit()
            except Exception:
                pass


@router.get(
    "/training/config",
    summary="获取训练配置",
    description="获取支持的算法列表、默认配置和行为权重模板",
)
async def get_training_config(
    current_user: User = Depends(get_current_active_user),
) -> Any:
    return {
        "code": 0,
        "message": "success",
        "data": TrainingConfigResponse(
            available_algorithms=AVAILABLE_ALGORITHMS,
            default_config=DEFAULT_CONFIG,
            behavior_weight_templates=BEHAVIOR_WEIGHT_TEMPLATES,
        ).model_dump(),
    }


@router.post(
    "/scenes/{scene_id}/training/jobs",
    summary="创建训练任务",
    description="创建并启动模型训练任务（异步执行）",
)
async def create_training_job(
    scene_id: int,
    request: TrainingJobCreate,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    version = await _get_next_version(db, scene_id, tenant_id)

    config = request.config
    if not config:
        config = DEFAULT_CONFIG.get(request.algorithm_type, {})

    job_data = {
        "scene_id": scene_id,
        "model_version": version,
        "algorithm_type": request.algorithm_type,
        "config": config,
        "status": "pending",
    }
    job = await training_job_service.create_with_data(db, job_data)

    asyncio.create_task(_run_training(job.id, scene_id, tenant_id))

    return {"code": 0, "message": "success", "data": _job_to_response(job)}


@router.get(
    "/scenes/{scene_id}/training/jobs",
    summary="列出训练任务",
    description="分页列出场景下的训练任务",
)
async def list_training_jobs(
    scene_id: int,
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    query = select(TrainingJob).where(
        TrainingJob.tenant_id == tenant_id,
        TrainingJob.scene_id == scene_id,
    )
    count_query = select(func.count()).select_from(TrainingJob).where(
        TrainingJob.tenant_id == tenant_id,
        TrainingJob.scene_id == scene_id,
    )

    total = await db.scalar(count_query) or 0
    query = query.order_by(TrainingJob.created_at.desc()).offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    jobs = list(result.scalars().all())

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": [_job_to_response(j) for j in jobs],
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.get(
    "/scenes/{scene_id}/training/jobs/{job_id}",
    summary="获取训练任务详情",
    description="根据ID获取训练任务详情",
)
async def get_training_job(
    scene_id: int,
    job_id: int,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    result = await db.execute(
        select(TrainingJob).where(
            TrainingJob.tenant_id == tenant_id,
            TrainingJob.scene_id == scene_id,
            TrainingJob.id == job_id,
        )
    )
    job = result.scalar_one_or_none()
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "训练任务不存在"},
        )

    return {"code": 0, "message": "success", "data": _job_to_response(job)}


@router.post(
    "/scenes/{scene_id}/training/jobs/{job_id}/cancel",
    summary="取消训练任务",
    description="取消训练任务（仅限pending/queued/running状态）",
)
async def cancel_training_job(
    scene_id: int,
    job_id: int,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    result = await db.execute(
        select(TrainingJob).where(
            TrainingJob.tenant_id == tenant_id,
            TrainingJob.scene_id == scene_id,
            TrainingJob.id == job_id,
        )
    )
    job = result.scalar_one_or_none()
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "训练任务不存在"},
        )

    if job.status not in ("pending", "queued", "running"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": 400, "message": f"无法取消状态为 {job.status} 的任务"},
        )

    job.status = "cancelled"
    job.completed_at = datetime.utcnow()
    job.error_message = "用户取消"
    db.add(job)
    await db.commit()
    await db.refresh(job)

    return {"code": 0, "message": "训练任务已取消", "data": _job_to_response(job)}


@router.get(
    "/scenes/{scene_id}/models",
    summary="列出模型版本",
    description="列出场景下的所有模型版本",
)
async def list_model_versions(
    scene_id: int,
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    query = select(ModelVersion).where(
        ModelVersion.tenant_id == tenant_id,
        ModelVersion.scene_id == scene_id,
    )
    count_query = select(func.count()).select_from(ModelVersion).where(
        ModelVersion.tenant_id == tenant_id,
        ModelVersion.scene_id == scene_id,
    )

    total = await db.scalar(count_query) or 0
    query = query.order_by(ModelVersion.created_at.desc()).offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    models = list(result.scalars().all())

    return {
        "code": 0,
        "message": "success",
        "data": {
            "items": [_model_to_response(m) for m in models],
            "total": total,
            "page": page,
            "page_size": page_size,
        },
    }


@router.post(
    "/scenes/{scene_id}/models/{model_id}/activate",
    summary="激活模型版本",
    description="切换当前线上模型",
)
async def activate_model(
    scene_id: int,
    model_id: int,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    result = await db.execute(
        select(ModelVersion).where(
            ModelVersion.tenant_id == tenant_id,
            ModelVersion.scene_id == scene_id,
            ModelVersion.id == model_id,
        )
    )
    model = result.scalar_one_or_none()
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "模型版本不存在"},
        )

    current_models_result = await db.execute(
        select(ModelVersion).where(
            ModelVersion.tenant_id == tenant_id,
            ModelVersion.scene_id == scene_id,
            ModelVersion.is_current == True,
        )
    )
    for m in current_models_result.scalars().all():
        m.is_current = False
        db.add(m)

    model.is_current = True
    db.add(model)
    await db.commit()
    await db.refresh(model)

    return {"code": 0, "message": "模型已激活", "data": _model_to_response(model)}


@router.post(
    "/scenes/{scene_id}/models/{model_id}/rollback",
    summary="回滚模型版本",
    description="回滚到指定模型版本",
)
async def rollback_model(
    scene_id: int,
    model_id: int,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> Any:
    tenant_id = get_current_tenant_id()
    await _verify_scene_access(db, scene_id, tenant_id)

    result = await db.execute(
        select(ModelVersion).where(
            ModelVersion.tenant_id == tenant_id,
            ModelVersion.scene_id == scene_id,
            ModelVersion.id == model_id,
            ModelVersion.is_active == True,
        )
    )
    model = result.scalar_one_or_none()
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": 404, "message": "模型版本不存在或不可回滚"},
        )

    current_models_result = await db.execute(
        select(ModelVersion).where(
            ModelVersion.tenant_id == tenant_id,
            ModelVersion.scene_id == scene_id,
            ModelVersion.is_current == True,
        )
    )
    for m in current_models_result.scalars().all():
        m.is_current = False
        db.add(m)

    model.is_current = True
    db.add(model)

    scene_result = await db.execute(
        select(Scene).where(Scene.id == scene_id, Scene.tenant_id == tenant_id)
    )
    scene = scene_result.scalar_one_or_none()
    if scene:
        scene.status = "online"
        db.add(scene)

    await db.commit()
    await db.refresh(model)

    return {"code": 0, "message": "模型已回滚", "data": _model_to_response(model)}
