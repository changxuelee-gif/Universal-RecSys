"""商业化通用多媒体内容个性化推荐系统

Universal Recommender System - 支持电商、新闻、短视频等多场景的
通用个性化推荐框架，包含召回、粗排、精排、重排全链路，
以及冷启动、A/B测试、在线服务等完整工程能力。

核心模块:
- features: 特征工程模块（特征处理、特征编码、特征选择）
- recall: 召回模块（多路召回：协同过滤、向量召回、热门召回等）
- ranking: 精排模块（DeepFM、Wide&Deep、DIN等排序模型）
- coldstart: 冷启动模块（新用户、新物品冷启动策略）
- evaluation: 评估模块（AUC、NDCG、HitRate等推荐指标）
- inference: 推理服务模块（FastAPI在线服务、批量推理）
- utils: 工具模块（配置、日志、设备、随机种子等）
"""

__version__ = "0.1.0"
__author__ = "Universal RecSys Team"
