"""Bandit算法实现模块

解决推荐系统中的EE问题（Exploration and Exploitation，探索与利用）：
- 利用（Exploitation）：选择当前已知回报最高的物品/策略
- 探索（Exploration）：尝试不确定的物品/策略，发现潜在优质内容

本模块实现两种经典Bandit算法：
1. UCB1 (Upper Confidence Bound)：基于置信上界的算法
2. Thompson Sampling：基于贝叶斯后验采样的算法

核心原理说明：
Bandit问题是一个序列决策问题：每一轮选择一个arm（内容/策略），
获得一个reward（点击/转化等正反馈），目标是在多轮决策中最大化累计回报。
"""

from __future__ import annotations

import math
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from ..utils import get_logger

logger = get_logger(__name__)


class BaseBandit(ABC):
    """Bandit算法抽象基类

    定义Bandit算法的统一接口，管理多个arm（老虎机臂，代表待探索的内容/策略）。
    每个arm维护自身的统计信息（尝试次数、累计回报等）。

    Attributes:
        n_arms (int): arm的数量
        arm_stats (Dict[Any, Dict[str, float]]): arm统计信息字典
        total_pulls (int): 总尝试次数
        is_initialized (bool): 是否已经初始化
    """

    def __init__(self, arm_ids: Optional[List[Any]] = None) -> None:
        """初始化Bandit基类

        Args:
            arm_ids: arm ID列表，可以是物品ID、策略ID等
        """
        self.n_arms: int = 0
        self.arm_stats: Dict[Any, Dict[str, float]] = {}
        self.total_pulls: int = 0
        self.is_initialized: bool = False

        if arm_ids is not None:
            self.add_arms(arm_ids)
            self.is_initialized = True

        logger.debug(f"初始化Bandit算法: {self.__class__.__name__}")

    def add_arm(self, arm_id: Any) -> None:
        """添加一个arm

        Args:
            arm_id: arm的唯一标识
        """
        if arm_id not in self.arm_stats:
            self.arm_stats[arm_id] = self._init_arm_stats()
            self.n_arms += 1
            logger.debug(f"添加arm: {arm_id}")

    def add_arms(self, arm_ids: List[Any]) -> None:
        """批量添加arm

        Args:
            arm_ids: arm ID列表
        """
        for arm_id in arm_ids:
            self.add_arm(arm_id)

    def remove_arm(self, arm_id: Any) -> None:
        """移除一个arm

        Args:
            arm_id: 要移除的arm ID
        """
        if arm_id in self.arm_stats:
            del self.arm_stats[arm_id]
            self.n_arms -= 1
            logger.debug(f"移除arm: {arm_id}")

    def _init_arm_stats(self) -> Dict[str, float]:
        """初始化单个arm的统计信息

        Returns:
            arm统计信息字典
        """
        return {
            'pulls': 0.0,
            'reward_sum': 0.0,
            'reward_mean': 0.0
        }

    @abstractmethod
    def select_arm(self) -> Any:
        """选择一个arm进行曝光

        Returns:
            选中的arm ID
        """
        pass

    @abstractmethod
    def update(self, arm_id: Any, reward: float) -> None:
        """更新arm的统计信息

        Args:
            arm_id: arm ID
            reward: 获得的回报值，通常为0或1（未点击/点击）
        """
        pass

    def batch_update(self, updates: List[tuple[Any, float]]) -> None:
        """批量更新arm统计信息

        Args:
            updates: (arm_id, reward)元组列表
        """
        for arm_id, reward in updates:
            self.update(arm_id, reward)

    def get_arm_stats(self, arm_id: Any) -> Dict[str, float]:
        """获取指定arm的统计信息

        Args:
            arm_id: arm ID

        Returns:
            arm统计信息字典
        """
        return self.arm_stats.get(arm_id, self._init_arm_stats())

    def get_all_arm_stats(self) -> Dict[Any, Dict[str, float]]:
        """获取所有arm的统计信息

        Returns:
            所有arm的统计信息字典
        """
        return self.arm_stats.copy()

    def get_best_arm(self) -> Any:
        """获取当前已知回报最高的arm（纯利用，不探索）

        Returns:
            平均回报最高的arm ID
        """
        if not self.arm_stats:
            return None

        best_arm = None
        best_mean = -float('inf')

        for arm_id, stats in self.arm_stats.items():
            if stats['pulls'] > 0 and stats['reward_mean'] > best_mean:
                best_mean = stats['reward_mean']
                best_arm = arm_id

        return best_arm

    def save(self, path: Union[str, Path]) -> None:
        """保存Bandit模型到磁盘

        Args:
            path: 模型保存路径
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            'n_arms': self.n_arms,
            'arm_stats': self.arm_stats,
            'total_pulls': self.total_pulls,
            'is_initialized': self.is_initialized,
            'algorithm': self.__class__.__name__,
            'model_params': self._get_model_params()
        }

        with open(path, 'wb') as f:
            pickle.dump(save_dict, f)

        logger.info(f"Bandit模型已保存到: {path}")

    def load(self, path: Union[str, Path]) -> 'BaseBandit':
        """从磁盘加载Bandit模型

        Args:
            path: 模型文件路径

        Returns:
            self: 返回自身，支持链式调用

        Raises:
            FileNotFoundError: 模型文件不存在时抛出
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"模型文件不存在: {path}")

        with open(path, 'rb') as f:
            save_dict = pickle.load(f)

        self.n_arms = save_dict['n_arms']
        self.arm_stats = save_dict['arm_stats']
        self.total_pulls = save_dict['total_pulls']
        self.is_initialized = save_dict['is_initialized']
        self._set_model_params(save_dict['model_params'])

        logger.info(f"Bandit模型已从{path}加载完成，共{self.n_arms}个arm")
        return self

    def _get_model_params(self) -> Dict[str, Any]:
        """获取模型需要保存的参数

        Returns:
            模型参数字典
        """
        return {}

    def _set_model_params(self, params: Dict[str, Any]) -> None:
        """设置加载的模型参数

        Args:
            params: 模型参数字典
        """
        pass

    def reset(self) -> None:
        """重置所有arm的统计信息"""
        for arm_id in self.arm_stats:
            self.arm_stats[arm_id] = self._init_arm_stats()
        self.total_pulls = 0
        logger.info("Bandit统计信息已重置")

    def __repr__(self) -> str:
        """返回模型的字符串表示"""
        return (f"{self.__class__.__name__}(n_arms={self.n_arms}, "
                f"total_pulls={self.total_pulls}, initialized={self.is_initialized})")


class UCB1(BaseBandit):
    """UCB1 (Upper Confidence Bound) 算法实现

    算法原理：
    UCB1基于"面对不确定性保持乐观"的思想，每个arm的得分由两部分组成：
    score = mean_reward + c * sqrt(ln(t) / n_i)

    其中：
    - mean_reward: 该arm的历史平均回报（利用项）
    - c: 探索系数，控制探索程度，默认值为sqrt(2) ≈ 1.414
    - t: 总尝试次数
    - n_i: 该arm的尝试次数
    - sqrt(ln(t) / n_i): 置信区间宽度，不确定性越大，该项越大（探索项）

    核心思想：
    - 尝试次数少的arm，置信区间宽，探索项大，会被优先选择
    - 尝试次数多的arm，如果平均回报低，置信区间窄，得分会低
    - 随着尝试次数增加，置信区间收窄，逐渐收敛到最优arm

    理论保证：
    UCB1算法的累积遗憾（regret）增长为O(log T)，是最优的理论界。

    Attributes:
        c (float): 探索系数
    """

    def __init__(self, arm_ids: Optional[List[Any]] = None, c: float = math.sqrt(2)) -> None:
        """初始化UCB1算法

        Args:
            arm_ids: arm ID列表
            c: 探索系数，默认sqrt(2)≈1.414，值越大越倾向于探索
        """
        self.c: float = c
        super().__init__(arm_ids)

        logger.info(f"UCB1初始化完成，探索系数c={c:.4f}")

    def _init_arm_stats(self) -> Dict[str, float]:
        """初始化单个arm的统计信息

        Returns:
            arm统计信息字典，包含UCB所需字段
        """
        return {
            'pulls': 0.0,
            'reward_sum': 0.0,
            'reward_mean': 0.0
        }

    def select_arm(self) -> Any:
        """选择一个arm进行曝光

        选择策略：
        1. 如果有未尝试过的arm（pulls=0），优先选择（保证初始探索）
        2. 否则计算每个arm的UCB分数，选择分数最高的

        Returns:
            选中的arm ID

        Raises:
            ValueError: 没有可用arm时抛出
        """
        if not self.arm_stats:
            raise ValueError("没有可用的arm，请先添加arm")

        # 优先选择未尝试过的arm
        for arm_id, stats in self.arm_stats.items():
            if stats['pulls'] == 0:
                return arm_id

        # 计算每个arm的UCB分数
        ucb_scores: Dict[Any, float] = {}
        log_total = math.log(self.total_pulls)

        for arm_id, stats in self.arm_stats.items():
            # 利用项：平均回报
            exploitation = stats['reward_mean']
            # 探索项：置信上界
            exploration = self.c * math.sqrt(log_total / stats['pulls'])
            # UCB分数 = 利用 + 探索
            ucb_scores[arm_id] = exploitation + exploration

        # 选择分数最高的arm
        best_arm = max(ucb_scores.keys(), key=lambda x: ucb_scores[x])
        logger.debug(f"UCB选择arm {best_arm}, 分数={ucb_scores[best_arm]:.4f}")

        return best_arm

    def update(self, arm_id: Any, reward: float) -> None:
        """更新arm的统计信息

        Args:
            arm_id: arm ID
            reward: 回报值，通常为0（未点击/负反馈）或1（点击/正反馈）
        """
        if arm_id not in self.arm_stats:
            logger.warning(f"arm {arm_id}不存在，自动添加")
            self.add_arm(arm_id)

        stats = self.arm_stats[arm_id]
        stats['pulls'] += 1
        stats['reward_sum'] += reward
        stats['reward_mean'] = stats['reward_sum'] / stats['pulls']
        self.total_pulls += 1

        logger.debug(f"更新arm {arm_id}: reward={reward}, pulls={stats['pulls']}, "
                     f"mean={stats['reward_mean']:.4f}")

    def _get_model_params(self) -> Dict[str, Any]:
        """获取UCB1模型需要保存的参数

        Returns:
            模型参数字典
        """
        return {'c': self.c}

    def _set_model_params(self, params: Dict[str, Any]) -> None:
        """设置加载的UCB1模型参数

        Args:
            params: 模型参数字典
        """
        self.c = params.get('c', math.sqrt(2))


class ThompsonSampling(BaseBandit):
    """Thompson Sampling (汤普森采样) 算法实现

    算法原理：
    Thompson Sampling是一种基于贝叶斯思想的Bandit算法，核心是：
    - 假设每个arm的回报服从Beta分布（Bernoulli回报的共轭先验）
    - 对每个arm的Beta分布进行随机采样
    - 选择采样值最大的arm进行曝光
    - 根据实际回报更新Beta分布的参数

    Beta分布说明：
    Beta(alpha, beta)是定义在[0,1]区间上的概率分布，常用于建模概率的不确定性：
    - alpha: 成功次数（点击/正反馈数）+ 1
    - beta: 失败次数（未点击/负反馈数）+ 1
    - 初始alpha=1, beta=1对应均匀分布（完全不确定）

    采样公式：
    theta_i ~ Beta(alpha_i, beta_i)
    选择argmax_i(theta_i)的arm进行曝光

    更新规则：
    - 获得正反馈(reward=1): alpha_i += 1
    - 获得负反馈(reward=0): beta_i += 1

    算法优势：
    1. 天然处理不确定性：后验分布方差大时，采样随机性高，倾向探索
    2. 后验分布方差小时，采样集中在均值附近，倾向利用
    3. 实证表现优异，在很多场景下优于UCB
    4. 易于扩展到非Bernoulli回报场景

    Attributes:
        alpha_prior (float): alpha先验参数，默认1.0
        beta_prior (float): beta先验参数，默认1.0
    """

    def __init__(
        self,
        arm_ids: Optional[List[Any]] = None,
        alpha_prior: float = 1.0,
        beta_prior: float = 1.0
    ) -> None:
        """初始化Thompson Sampling算法

        Args:
            arm_ids: arm ID列表
            alpha_prior: alpha先验参数，默认1.0（均匀分布）
            beta_prior: beta先验参数，默认1.0（均匀分布）
        """
        self.alpha_prior: float = alpha_prior
        self.beta_prior: float = beta_prior
        super().__init__(arm_ids)

        logger.info(f"Thompson Sampling初始化完成，alpha_prior={alpha_prior}, beta_prior={beta_prior}")

    def _init_arm_stats(self) -> Dict[str, float]:
        """初始化单个arm的统计信息

        Returns:
            arm统计信息字典，包含Beta分布参数
        """
        return {
            'pulls': 0.0,
            'reward_sum': 0.0,
            'reward_mean': 0.0,
            'alpha': self.alpha_prior,
            'beta': self.beta_prior
        }

    def select_arm(self) -> Any:
        """选择一个arm进行曝光

        对每个arm从Beta(alpha, beta)分布中采样一个theta值，
        选择采样值最大的arm。

        Returns:
            选中的arm ID

        Raises:
            ValueError: 没有可用arm时抛出
        """
        if not self.arm_stats:
            raise ValueError("没有可用的arm，请先添加arm")

        sampled_theta: Dict[Any, float] = {}

        for arm_id, stats in self.arm_stats.items():
            # 从Beta分布采样
            # numpy的beta分布参数为(a, b)，对应我们的(alpha, beta)
            theta = np.random.beta(stats['alpha'], stats['beta'])
            sampled_theta[arm_id] = theta

        # 选择采样值最大的arm
        best_arm = max(sampled_theta.keys(), key=lambda x: sampled_theta[x])
        logger.debug(f"Thompson Sampling选择arm {best_arm}, 采样theta={sampled_theta[best_arm]:.4f}")

        return best_arm

    def update(self, arm_id: Any, reward: float) -> None:
        """更新arm的Beta分布参数

        根据实际回报更新alpha和beta：
        - reward=1（正反馈）：alpha += 1
        - reward=0（负反馈）：beta += 1

        Args:
            arm_id: arm ID
            reward: 回报值，通常为0或1
        """
        if arm_id not in self.arm_stats:
            logger.warning(f"arm {arm_id}不存在，自动添加")
            self.add_arm(arm_id)

        stats = self.arm_stats[arm_id]
        stats['pulls'] += 1
        stats['reward_sum'] += reward
        stats['reward_mean'] = stats['reward_sum'] / stats['pulls']

        # 更新Beta分布参数
        if reward >= 0.5:
            # 正反馈：增加alpha（成功次数）
            stats['alpha'] += 1.0
        else:
            # 负反馈：增加beta（失败次数）
            stats['beta'] += 1.0

        self.total_pulls += 1

        logger.debug(f"更新arm {arm_id}: reward={reward}, alpha={stats['alpha']:.1f}, "
                     f"beta={stats['beta']:.1f}, mean={stats['reward_mean']:.4f}")

    def get_arm_estimated_ctr(self, arm_id: Any) -> float:
        """获取arm的估计CTR（Beta分布均值）

        Beta分布均值 = alpha / (alpha + beta)

        Args:
            arm_id: arm ID

        Returns:
            估计的CTR值
        """
        stats = self.get_arm_stats(arm_id)
        total = stats['alpha'] + stats['beta']
        if total == 0:
            return 0.0
        return stats['alpha'] / total

    def get_arm_uncertainty(self, arm_id: Any) -> float:
        """获取arm的不确定性（Beta分布标准差）

        Beta分布标准差 = sqrt(alpha*beta / ((alpha+beta)^2 * (alpha+beta+1)))

        标准差越大表示不确定性越高，越需要探索。

        Args:
            arm_id: arm ID

        Returns:
            标准差（不确定性度量）
        """
        stats = self.get_arm_stats(arm_id)
        alpha = stats['alpha']
        beta = stats['beta']
        total = alpha + beta

        if total <= 1:
            return 0.5

        variance = (alpha * beta) / (total * total * (total + 1))
        return math.sqrt(max(variance, 0.0))

    def _get_model_params(self) -> Dict[str, Any]:
        """获取Thompson Sampling模型需要保存的参数

        Returns:
            模型参数字典
        """
        return {
            'alpha_prior': self.alpha_prior,
            'beta_prior': self.beta_prior
        }

    def _set_model_params(self, params: Dict[str, Any]) -> None:
        """设置加载的Thompson Sampling模型参数

        Args:
            params: 模型参数字典
        """
        self.alpha_prior = params.get('alpha_prior', 1.0)
        self.beta_prior = params.get('beta_prior', 1.0)


def create_bandit(
    algorithm: str = 'thompson',
    arm_ids: Optional[List[Any]] = None,
    **kwargs: Any
) -> BaseBandit:
    """工厂函数：创建指定类型的Bandit算法

    Args:
        algorithm: 算法类型，可选'ucb1'或'thompson'（默认）
        arm_ids: arm ID列表
        **kwargs: 传递给算法构造函数的其他参数

    Returns:
        BaseBandit实例

    Raises:
        ValueError: 不支持的算法类型时抛出
    """
    algorithm = algorithm.lower()

    if algorithm == 'ucb1':
        return UCB1(arm_ids=arm_ids, **kwargs)
    elif algorithm in ['thompson', 'thompson_sampling', 'ts']:
        return ThompsonSampling(arm_ids=arm_ids, **kwargs)
    else:
        raise ValueError(f"不支持的Bandit算法类型: {algorithm}，可选: 'ucb1', 'thompson'")
