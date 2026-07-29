"""物品元数据管理模块

负责加载和管理三个场景(ecommerce/news/video)的物品元数据，
提供物品查询、批量获取、统计信息、分类列表、搜索等接口。
"""

import csv
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional


class ItemMetadataStore:
    """物品元数据存储类

    加载并管理所有场景的物品元数据，提供统一的查询接口。
    统计信息在初始化时一次性加载到内存。
    """

    VALID_SCENES = {"ecommerce", "news", "video"}

    def __init__(self, data_dir: Path = None):
        """初始化物品元数据存储

        Args:
            data_dir: 数据根目录，默认为项目根目录下的data文件夹
        """
        if data_dir is None:
            data_dir = Path(__file__).parent.parent / "data"
        self.data_dir = Path(data_dir)
        self._items: Dict[str, Dict[int, dict]] = {}
        self._stats: Dict[str, dict] = {}
        self._categories: Dict[str, List[str]] = {}
        self._load_all_scenes()

    def _load_all_scenes(self):
        """加载所有场景的数据"""
        for scene in self.VALID_SCENES:
            try:
                self._load_scene(scene)
            except Exception as e:
                print(f"加载场景 [{scene}] 数据失败: {e}")

    def _load_scene(self, scene: str):
        """加载单个场景的数据

        Args:
            scene: 场景名称
        """
        scene_dir = self.data_dir / scene
        items_path = scene_dir / "items.csv"
        users_path = scene_dir / "users.csv"
        behaviors_path = scene_dir / "behaviors.csv"

        items = {}
        category_counter = Counter()
        category_field = "category" if scene in ("ecommerce", "video") else "topic"

        with open(items_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                item = self._parse_item_row(scene, row)
                item_id = item["item_id"]
                items[item_id] = item
                cat = item.get(category_field)
                if cat:
                    category_counter[cat] += 1

        self._items[scene] = items

        user_count = self._count_csv_lines(users_path)
        behavior_count = self._count_csv_lines(behaviors_path)

        top_categories = category_counter.most_common(5)

        sorted_items = sorted(
            items.values(),
            key=lambda x: x.get("publish_time", ""),
            reverse=True
        )
        latest_items = sorted_items[:5]

        self._stats[scene] = {
            "user_count": user_count,
            "item_count": len(items),
            "behavior_count": behavior_count,
            "top_categories": top_categories,
            "latest_items": latest_items,
        }

        self._categories[scene] = sorted(category_counter.keys())

    def _parse_item_row(self, scene: str, row: dict) -> dict:
        """解析CSV行数据为物品字典

        Args:
            scene: 场景名称
            row: CSV行数据字典

        Returns:
            解析后的物品字典
        """
        if scene == "ecommerce":
            return {
                "item_id": int(row["item_id"]),
                "category": row["category"],
                "price": float(row["price"]),
                "sales": int(row["sales"]),
                "rating": float(row["rating"]),
                "title": row["title"],
                "publish_time": row["publish_time"],
            }
        elif scene == "news":
            tags_str = row.get("tags", "")
            tags = [t.strip() for t in tags_str.split(",") if t.strip()] if tags_str else []
            return {
                "item_id": int(row["item_id"]),
                "topic": row["topic"],
                "title": row["title"],
                "tags": tags,
                "publish_time": row["publish_time"],
                "heat": float(row["heat"]),
                "read_count": int(row["read_count"]),
                "author_level": int(row["author_level"]),
            }
        elif scene == "video":
            tags_str = row.get("tags", "")
            tags = [t.strip() for t in tags_str.split(",") if t.strip()] if tags_str else []
            return {
                "item_id": int(row["item_id"]),
                "category": row["category"],
                "tags": tags,
                "duration": int(row["duration"]),
                "cover_quality": float(row["cover_quality"]),
                "publish_time": row["publish_time"],
                "play_count": int(row["play_count"]),
                "like_count": int(row["like_count"]),
            }
        else:
            raise ValueError(f"不支持的场景: {scene}")

    def _count_csv_lines(self, file_path: Path) -> int:
        """统计CSV文件的数据行数（扣除表头）

        Args:
            file_path: CSV文件路径

        Returns:
            数据行数
        """
        if not file_path.exists():
            return 0
        count = 0
        with open(file_path, "r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            next(reader, None)
            for _ in reader:
                count += 1
        return count

    def get_item(self, scene: str, item_id: int) -> Optional[dict]:
        """获取单个物品详情

        Args:
            scene: 场景名称
            item_id: 物品ID

        Returns:
            物品详情字典，不存在返回None
        """
        if not self.is_scene_loaded(scene):
            return None
        return self._items[scene].get(item_id)

    def get_items_batch(self, scene: str, item_ids: List[int]) -> Dict[int, dict]:
        """批量获取物品详情

        Args:
            scene: 场景名称
            item_ids: 物品ID列表

        Returns:
            {item_id: item_dict} 字典
        """
        result = {}
        if not self.is_scene_loaded(scene):
            return result
        scene_items = self._items[scene]
        for item_id in item_ids:
            if item_id in scene_items:
                result[item_id] = scene_items[item_id]
        return result

    def get_stats(self, scene: str) -> dict:
        """获取场景统计信息

        Args:
            scene: 场景名称

        Returns:
            统计信息字典，包含user_count/item_count/behavior_count/top_categories/latest_items
        """
        return self._stats.get(scene, {})

    def get_categories(self, scene: str) -> List[str]:
        """获取场景所有分类列表

        Args:
            scene: 场景名称

        Returns:
            分类名称列表
        """
        return self._categories.get(scene, [])

    def search_items(
        self,
        scene: str,
        keyword: str = "",
        category: str = None,
        limit: int = 50
    ) -> List[dict]:
        """搜索物品

        Args:
            scene: 场景名称
            keyword: 关键词（title模糊匹配）
            category: 分类筛选
            limit: 返回数量限制

        Returns:
            匹配的物品列表
        """
        if not self.is_scene_loaded(scene):
            return []

        results = []
        keyword_lower = keyword.lower() if keyword else ""
        category_field = "category" if scene in ("ecommerce", "video") else "topic"

        for item in self._items[scene].values():
            if category and item.get(category_field) != category:
                continue
            if keyword_lower:
                title = item.get("title", "").lower()
                if keyword_lower not in title:
                    continue
            results.append(item)
            if len(results) >= limit:
                break

        return results

    def is_scene_loaded(self, scene: str) -> bool:
        """检查场景数据是否加载成功

        Args:
            scene: 场景名称

        Returns:
            是否加载成功
        """
        return scene in self._items and len(self._items[scene]) > 0
