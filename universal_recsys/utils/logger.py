"""统一日志模块

提供项目统一的日志设置，同时输出到控制台和文件。
日志格式包含时间、级别、消息，支持按日期命名日志文件。
使用pathlib处理路径，跨平台兼容。
针对推荐系统场景，支持推荐请求、模型训练、在线服务等不同模块的日志分类。
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Union


def setup_logger(
    name: str = 'universal_recsys',
    log_dir: Optional[Union[str, Path]] = None,
    level: int = logging.INFO,
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    log_filename: Optional[str] = None,
) -> logging.Logger:
    """设置并返回logger对象

    创建一个同时输出到控制台和文件的logger。日志格式包含：
    - 时间戳（精确到毫秒）
    - 日志级别
    - 模块名称
    - 日志消息

    原理说明：
    - 使用双handler设计：控制台输出INFO及以上级别，方便实时查看
    - 文件输出DEBUG及以上级别，保留完整日志用于问题排查
    - 自动检测是否已配置handler，避免重复添加导致日志重复打印

    Args:
        name: logger名称，默认为'universal_recsys'
        log_dir: 日志文件目录，默认为项目根目录下的logs/
        level: logger的根级别，默认为INFO
        console_level: 控制台输出级别，默认为INFO
        file_level: 文件输出级别，默认为DEBUG（记录所有详细信息）
        log_filename: 日志文件名，默认按当前日期生成（如：recsys_2024-01-15.log）

    Returns:
        配置好的logging.Logger对象

    Examples:
        >>> logger = setup_logger()
        >>> logger.info("训练开始")
        [2024-01-15 10:30:45,123] [INFO] [universal_recsys] 训练开始
    """
    # 获取logger
    logger = logging.getLogger(name)

    # 如果logger已经配置过handler，直接返回，避免重复添加
    if logger.handlers:
        return logger

    # 设置logger根级别
    logger.setLevel(level)

    # 防止日志传播到父logger，避免重复输出
    logger.propagate = False

    # 定义日志格式
    # 格式说明：
    # %(asctime)s: 时间戳
    # %(levelname)s: 日志级别
    # %(name)s: logger名称
    # %(filename)s:%(lineno)d: 文件名和行号（方便定位问题）
    # %(message)s: 日志消息
    formatter = logging.Formatter(
        fmt='[%(asctime)s] [%(levelname)s] [%(name)s] [%(filename)s:%(lineno)d] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # ========== 控制台处理器 ==========
    # 输出到stdout，支持彩色显示（如果终端支持）
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # ========== 文件处理器 ==========
    if log_dir is None:
        # 默认日志目录：项目根目录/logs
        # 当前文件: universal_recsys/utils/logger.py -> 向上3级到项目根目录
        current_file = Path(__file__).resolve()
        project_root = current_file.parent.parent.parent
        log_dir = project_root / 'logs'

    log_dir = Path(log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    # 生成日志文件名
    if log_filename is None:
        current_date = datetime.now().strftime('%Y-%m-%d')
        log_filename = f'recsys_{current_date}.log'

    log_file_path = log_dir / log_filename

    # 使用UTF-8编码，支持中文日志
    file_handler = logging.FileHandler(
        filename=log_file_path,
        encoding='utf-8',
        mode='a'
    )
    file_handler.setLevel(file_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 输出初始化信息
    logger.debug(f"日志初始化完成，日志文件: {log_file_path}")

    return logger


def get_logger(name: str = 'universal_recsys') -> logging.Logger:
    """获取已配置的logger

    如果logger尚未配置，会使用默认配置自动初始化。
    这是一个便捷函数，各模块直接调用get_logger(__name__)即可获取子logger。

    Args:
        name: logger名称，默认为'universal_recsys'
              推荐使用模块名作为logger名称，如get_logger(__name__)

    Returns:
        logging.Logger对象

    Examples:
        >>> # 在recall模块中
        >>> logger = get_logger(__name__)
        >>> logger.info("召回通道初始化完成")
    """
    logger = logging.getLogger(name)

    # 如果没有handler，使用默认配置初始化父logger
    # 子logger会继承父logger的配置
    if not logger.handlers and not logging.getLogger('universal_recsys').handlers:
        setup_logger(name='universal_recsys')

    return logger


class LoggerWriter:
    """将logger伪装成文件对象的适配器类

    用于重定向stdout/stderr到日志系统，例如捕获print输出、
    第三方库的标准输出等。常用于训练过程中捕获模型输出。
    """

    def __init__(self, logger: logging.Logger, level: int = logging.INFO) -> None:
        """初始化LoggerWriter

        Args:
            logger: 要写入的logger对象
            level: 日志级别，默认为INFO
        """
        self.logger = logger
        self.level = level
        self._buffer = ''

    def write(self, message: str) -> None:
        """写入消息（文件对象接口）

        按行缓冲，遇到换行符时才写入日志，避免每行被拆分成多条日志。

        Args:
            message: 要写入的消息
        """
        # 处理换行缓冲
        if message.endswith('\n'):
            self._buffer += message[:-1]
            if self._buffer:
                self.logger.log(self.level, self._buffer)
            self._buffer = ''
        else:
            self._buffer += message

    def flush(self) -> None:
        """刷新缓冲区（文件对象接口）

        将缓冲区中剩余的消息写入日志。
        """
        if self._buffer:
            self.logger.log(self.level, self._buffer)
            self._buffer = ''


def setup_train_logger(log_dir: Optional[Union[str, Path]] = None) -> logging.Logger:
    """设置训练专用日志器

    训练日志单独保存到train子目录，包含更详细的训练指标信息。
    每个训练任务创建一个带时间戳的日志文件，方便回溯不同实验。

    Args:
        log_dir: 日志目录，默认为logs/train/

    Returns:
        训练专用logger对象
    """
    if log_dir is None:
        current_file = Path(__file__).resolve()
        project_root = current_file.parent.parent.parent
        log_dir = project_root / 'logs' / 'train'

    # 生成带时间戳的日志文件名
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'train_{timestamp}.log'

    return setup_logger(
        name='universal_recsys.train',
        log_dir=log_dir,
        log_filename=log_filename
    )


def setup_service_logger(log_dir: Optional[Union[str, Path]] = None) -> logging.Logger:
    """设置在线服务专用日志器

    服务日志单独保存到service子目录，包含请求信息、响应时间等。
    用于线上服务的监控和问题排查。

    Args:
        log_dir: 日志目录，默认为logs/service/

    Returns:
        服务专用logger对象
    """
    if log_dir is None:
        current_file = Path(__file__).resolve()
        project_root = current_file.parent.parent.parent
        log_dir = project_root / 'logs' / 'service'

    return setup_logger(
        name='universal_recsys.service',
        log_dir=log_dir,
        log_filename='service.log'
    )
