"""API日志服务模块

提供API调用日志的异步记录和统计查询功能。
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from saas.models.api_log import ApiLog

logger = logging.getLogger(__name__)


async def async_log_call(
    api_key_id: Optional[int],
    scene_id: Optional[int],
    endpoint: str,
    request_params: Dict[str, Any],
    response_code: int,
    response_time_ms: float,
    ip: Optional[str],
    user_agent: Optional[str],
    tenant_id: int,
) -> None:
    """异步记录API调用

    使用异步任务不阻塞请求。

    Args:
        api_key_id: API Key ID
        scene_id: 场景ID
        endpoint: API端点
        request_params: 请求参数
        response_code: 响应状态码
        response_time_ms: 响应时间（毫秒）
        ip: 客户端IP
        user_agent: 客户端User-Agent
        tenant_id: 租户ID
    """
    def _log_sync():
        pass

    try:
        from saas.database.session import AsyncSessionLocal

        async def _do_log():
            try:
                async with AsyncSessionLocal() as db:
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

        asyncio.create_task(_do_log())
    except Exception as e:
        logger.error(f"创建日志任务失败: {str(e)}")


async def get_stats(
    db: AsyncSession,
    tenant_id: int,
    api_key_id: Optional[int] = None,
) -> Dict[str, Any]:
    """获取API用量统计

    Args:
        db: 数据库会话
        tenant_id: 租户ID
        api_key_id: 可选的API Key ID过滤

    Returns:
        统计数据字典
    """
    now = datetime.utcnow()
    today_start = datetime(now.year, now.month, now.day)
    week_start = today_start - timedelta(days=today_start.weekday())
    month_start = datetime(now.year, now.month, 1)

    base_filters = [ApiLog.tenant_id == tenant_id]
    if api_key_id is not None:
        base_filters.append(ApiLog.api_key_id == api_key_id)

    async def _count_in_range(start_time: datetime) -> int:
        query = select(func.count()).select_from(ApiLog).where(
            *base_filters,
            ApiLog.created_at >= start_time,
        )
        result = await db.execute(query)
        return result.scalar() or 0

    today_count = await _count_in_range(today_start)
    week_count = await _count_in_range(week_start)
    month_count = await _count_in_range(month_start)

    endpoint_query = select(
        ApiLog.endpoint,
        func.count(ApiLog.id).label("count"),
        func.avg(ApiLog.response_time_ms).label("avg_time"),
    ).where(
        *base_filters,
        ApiLog.created_at >= month_start,
    ).group_by(ApiLog.endpoint)
    endpoint_result = await db.execute(endpoint_query)
    by_endpoint = {}
    total_time = 0.0
    total_count = 0
    error_count = 0
    for endpoint, cnt, avg_time in endpoint_result.all():
        by_endpoint[endpoint] = {
            "count": cnt,
            "avg_response_time_ms": round(float(avg_time or 0), 2),
        }
        total_time += float(avg_time or 0) * cnt
        total_count += cnt

    error_query = select(func.count()).select_from(ApiLog).where(
        *base_filters,
        ApiLog.created_at >= today_start,
        ApiLog.response_code >= 400,
    )
    error_count = (await db.execute(error_query)).scalar() or 0

    today_total_query = select(func.count()).select_from(ApiLog).where(
        *base_filters,
        ApiLog.created_at >= today_start,
    )
    today_total = (await db.execute(today_total_query)).scalar() or 0

    error_rate = round(error_count / today_total * 100, 2) if today_total > 0 else 0.0
    avg_response_time = round(total_time / total_count, 2) if total_count > 0 else 0.0

    daily_quota = 10000
    quota_usage = round(today_count / daily_quota * 100, 2) if daily_quota > 0 else 0.0

    return {
        "today_calls": today_count,
        "week_calls": week_count,
        "month_calls": month_count,
        "by_endpoint": by_endpoint,
        "avg_response_time_ms": avg_response_time,
        "today_error_rate_percent": error_rate,
        "daily_quota": daily_quota,
        "quota_usage_percent": min(quota_usage, 100.0),
    }


async def get_logs(
    db: AsyncSession,
    tenant_id: int,
    page: int = 1,
    page_size: int = 20,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    endpoint: Optional[str] = None,
    response_code: Optional[int] = None,
    api_key_id: Optional[int] = None,
) -> tuple[List[Dict[str, Any]], int]:
    """查询API调用日志

    Args:
        db: 数据库会话
        tenant_id: 租户ID
        page: 页码
        page_size: 每页数量
        start_time: 开始时间
        end_time: 结束时间
        endpoint: API端点过滤
        response_code: 状态码过滤
        api_key_id: API Key ID过滤

    Returns:
        (日志列表, 总数)
    """
    filters = [ApiLog.tenant_id == tenant_id]

    if start_time:
        filters.append(ApiLog.created_at >= start_time)
    if end_time:
        filters.append(ApiLog.created_at <= end_time)
    if endpoint:
        filters.append(ApiLog.endpoint == endpoint)
    if response_code is not None:
        filters.append(ApiLog.response_code == response_code)
    if api_key_id is not None:
        filters.append(ApiLog.api_key_id == api_key_id)

    count_query = select(func.count()).select_from(ApiLog).where(*filters)
    total = (await db.execute(count_query)).scalar() or 0

    query = select(ApiLog).where(*filters).order_by(
        ApiLog.created_at.desc()
    ).offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    logs = list(result.scalars().all())

    log_list = []
    for log in logs:
        log_list.append({
            "id": log.id,
            "api_key_id": log.api_key_id,
            "scene_id": log.scene_id,
            "endpoint": log.endpoint,
            "request_params": log.request_params,
            "response_code": log.response_code,
            "response_time_ms": log.response_time_ms,
            "ip_address": log.ip_address,
            "user_agent": log.user_agent,
            "created_at": log.created_at,
        })

    return log_list, total
