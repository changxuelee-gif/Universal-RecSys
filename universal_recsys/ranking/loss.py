"""DeepFM多任务损失函数模块

提供多任务学习的损失函数，支持点击、加购、转化三个任务的加权损失计算。
使用BCEWithLogitsLoss，数值稳定性更好。

损失函数说明：
多任务学习中，不同任务的损失量级和重要性不同，通过任务权重平衡各任务的梯度贡献：
- 点击(click)：最基础的行为，正样本比例相对较高，权重可设低一些
- 加购(add_to_cart)：深度行为，正样本较少，权重可设高一些
- 购买(purchase)：最终转化，正样本最少但价值最高，权重通常最高
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from ..utils import get_logger

logger = get_logger(__name__)


class MultiTaskLoss(nn.Module):
    """多任务加权BCE损失函数

    对每个任务独立使用BCEWithLogitsLoss（数值稳定版本，内部包含sigmoid），
    然后按权重加权求和得到总损失。

    BCEWithLogitsLoss说明：
    等价于BCEWithLogitsLoss = BCE(sigmoid(logits), targets)，但数值计算更稳定：
    - 避免sigmoid在logits很大/很小时出现梯度消失
    - 内部使用log-sum-exp技巧提升稳定性

    数学公式（单个样本）：
    loss = -w * [y * log(sigmoid(x)) + (1-y) * log(1-sigmoid(x))]
         = w * [max(x, 0) - x*y + log(1+exp(-|x|))]
    其中x是logits，y是标签(0/1)，w是pos_weight权重。
    """

    TASKS = ['click', 'add_to_cart', 'purchase']

    def __init__(
        self,
        weight_click: float = 1.0,
        weight_add: float = 1.0,
        weight_purchase: float = 1.0,
        pos_weight_click: Optional[float] = None,
        pos_weight_add: Optional[float] = None,
        pos_weight_purchase: Optional[float] = None
    ) -> None:
        """初始化多任务损失函数

        Args:
            weight_click: 点击任务损失权重，默认为1.0
            weight_add: 加购任务损失权重，默认为1.0
            weight_purchase: 购买任务损失权重，默认为1.0
            pos_weight_click: 点击任务正样本权重（用于类别不平衡），None则为1.0
            pos_weight_add: 加购任务正样本权重，None则为1.0
            pos_weight_purchase: 购买任务正样本权重，None则为1.0
        """
        super().__init__()

        self.task_weights = {
            'click': weight_click,
            'add_to_cart': weight_add,
            'purchase': weight_purchase
        }

        self.loss_fns = nn.ModuleDict()

        for task, pos_w in [
            ('click', pos_weight_click),
            ('add_to_cart', pos_weight_add),
            ('purchase', pos_weight_purchase)
        ]:
            if pos_w is not None:
                pos_weight_tensor = torch.tensor([pos_w], dtype=torch.float32)
                self.loss_fns[task] = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor, reduction='mean')
            else:
                self.loss_fns[task] = nn.BCEWithLogitsLoss(reduction='mean')

        total_w = weight_click + weight_add + weight_purchase
        logger.info(f"多任务损失函数初始化完成")
        logger.info(f"  任务权重: click={weight_click:.2f}, add_to_cart={weight_add:.2f}, purchase={weight_purchase:.2f}")
        logger.info(f"  正样本权重: click={pos_weight_click}, add={pos_weight_add}, purchase={pos_weight_purchase}")

    def forward(
        self,
        logits: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """计算多任务损失

        Args:
            logits: 模型输出的logits字典，包含'click', 'add_to_cart', 'purchase'三个key
                    每个value形状为(batch_size, 1)或(batch_size,)
            labels: 标签字典，格式同logits，值为0/1的float tensor

        Returns:
            包含总损失和各任务损失的字典：
            {
                'loss': total_loss,           # 标量tensor，加权总损失（用于反向传播）
                'click': loss_click,          # 标量tensor，点击任务损失
                'add_to_cart': loss_add,      # 标量tensor，加购任务损失
                'purchase': loss_purchase     # 标量tensor，购买任务损失
            }
        """
        losses = {}
        total_loss = torch.tensor(0.0, device=next(iter(logits.values())).device)

        for task in self.TASKS:
            if task in logits and task in labels:
                task_logit = logits[task].squeeze(-1)
                task_label = labels[task].squeeze(-1).float()

                if task_logit.shape != task_label.shape:
                    task_logit = task_logit.view_as(task_label)

                task_loss = self.loss_fns[task](task_logit, task_label)
                losses[task] = task_loss
                total_loss = total_loss + self.task_weights[task] * task_loss
            else:
                losses[task] = torch.tensor(0.0, device=total_loss.device)

        losses['loss'] = total_loss
        return losses

    @classmethod
    def from_config(cls, config: 'Config') -> 'MultiTaskLoss':
        """从配置对象创建损失函数

        Args:
            config: 配置对象

        Returns:
            初始化好的MultiTaskLoss
        """
        loss_cfg = config.get('loss', {}) if isinstance(config, dict) else {}

        weight_click = loss_cfg.get('weight_click', 1.0)
        weight_add = loss_cfg.get('weight_add', 1.0)
        weight_purchase = loss_cfg.get('weight_purchase', 1.0)

        return cls(
            weight_click=weight_click,
            weight_add=weight_add,
            weight_purchase=weight_purchase
        )
