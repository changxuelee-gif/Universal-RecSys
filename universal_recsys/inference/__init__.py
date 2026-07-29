"""推理服务模块

提供高性能的推荐推理服务：
- 在线推理服务：FastAPI接口、gRPC接口
- 批量推理：离线批量召回、批量打分
- 特征服务：实时特征获取、特征缓存
- 模型服务：模型版本管理、模型热更新
- 多级缓存：召回缓存、排序结果缓存、用户画像缓存
- 性能优化：批量请求合并、异步推理、模型量化

支持的API场景：
- 首页推荐feed流
- 相关推荐（看了又看、猜你喜欢）
- 热门榜单
- 个性化Push

核心类：
- UniversalRecommender: 通用推荐系统主类，整合特征工程、召回、精排、冷启动全流程
"""

from .recommender import UniversalRecommender

__all__ = [
    'UniversalRecommender',
]
