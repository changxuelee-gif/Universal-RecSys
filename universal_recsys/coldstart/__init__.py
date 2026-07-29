"""冷启动模块

解决推荐系统中的冷启动问题：
- 用户冷启动：新用户、低活跃用户
- 物品冷启动：新物品、长尾物品
- 系统冷启动：系统初期无数据场景、新场景接入

冷启动策略：
- 基于人口统计学的推荐（新用户）
- 基于内容属性的推荐（新物品）
- 热门兜底策略
- Bandit探索利用算法（UCB、Thompson Sampling）
- 迁移学习跨域推荐（新场景）
- 主动学习快速收集数据

模块导出：
- ColdStartManager: 冷启动管理器（核心入口）
- BaseColdStartStrategy: 冷启动策略基类
- NewUserColdStart: 新用户冷启动策略
- NewItemColdStart: 新内容冷启动策略（商品/资讯/视频）
- NewScenarioColdStart: 新场景冷启动策略
- UCB1: UCB1 Bandit算法
- ThompsonSampling: Thompson Sampling Bandit算法
- create_bandit: Bandit工厂函数
"""

from .bandit import UCB1, BaseBandit, ThompsonSampling, create_bandit
from .base_coldstart import BaseColdStartStrategy, RecommendationResult
from .coldstart_manager import ColdStartManager, ManagerRecommendationResult
from .new_item_coldstart import NewItemColdStart
from .new_scenario_coldstart import NewScenarioColdStart
from .new_user_coldstart import NewUserColdStart

__all__ = [
    'ColdStartManager',
    'ManagerRecommendationResult',
    'BaseColdStartStrategy',
    'RecommendationResult',
    'NewUserColdStart',
    'NewItemColdStart',
    'NewScenarioColdStart',
    'BaseBandit',
    'UCB1',
    'ThompsonSampling',
    'create_bandit',
]
