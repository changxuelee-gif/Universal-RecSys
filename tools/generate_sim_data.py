#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推荐系统模拟数据生成工具
支持电商、新闻资讯、短视频三个场景的用户、内容、行为数据生成
"""

import os
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from tqdm import tqdm
import random

# 设置随机种子保证可复现
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ==================== 配置常量 ====================

# 场景配置
SCENES = ['ecommerce', 'news', 'video']
SCENE_NAMES = {
    'ecommerce': '电商',
    'news': '新闻资讯',
    'video': '短视频'
}

# 电商场景配置
ECOMMERCE_CATEGORIES = ['数码', '服饰', '食品', '家居', '美妆']
ECOMMERCE_CATEGORY_BRANDS = {
    '数码': ['华为', '小米', '苹果', '三星', '索尼', '戴尔', '联想', '罗技'],
    '服饰': ['耐克', '阿迪达斯', '优衣库', 'ZARA', 'H&M', '李宁', '安踏', '海澜之家'],
    '食品': ['三只松鼠', '良品铺子', '百草味', '旺旺', '蒙牛', '伊利', '康师傅', '统一'],
    '家居': ['宜家', '无印良品', '网易严选', '小米', '全友', '顾家', '欧普', '美的'],
    '美妆': ['欧莱雅', '雅诗兰黛', '兰蔻', '资生堂', '完美日记', '花西子', 'SK-II', 'MAC']
}
ECOMMERCE_FEATURES = ['旗舰', '新款', '热销', '限量', '经典', '便携', '高端', '性价比', '轻薄', '大容量', '简约', '耐用']

# 新闻资讯场景配置
NEWS_TOPICS = ['科技', '财经', '体育', '娱乐', '教育', '健康']
NEWS_TAGS_MAP = {
    '科技': ['AI', '人工智能', '芯片', '5G', '云计算', '大数据', '区块链', '元宇宙'],
    '财经': ['股市', '基金', '理财', '房产', '创业', '投资', '经济', '金融'],
    '体育': ['足球', '篮球', 'NBA', '世界杯', '奥运', '网球', '电竞', '马拉松'],
    '娱乐': ['明星', '电影', '电视剧', '综艺', '音乐', '八卦', '时尚', '网红'],
    '教育': ['高考', '考研', '留学', '职业教育', 'K12', '英语', '编程', '公务员'],
    '健康': ['养生', '减肥', '健身', '饮食', '睡眠', '心理', '中医', '体检']
}
NEWS_TITLE_TEMPLATES = [
    '震惊！{}领域最新突破：{}',
    '{}行业大事件：{}引发热议',
    '专家解读：{}未来发展趋势{}',
    '深度分析：{}背后的秘密{}',
    '必看！{}的{}个真相',
    '重磅！{}发布{}引发关注',
    '{}：一场{}的革命',
    '揭秘{}为什么{}'
]

# 短视频场景配置
VIDEO_CATEGORIES = ['搞笑', '知识', '美食', '旅行', '游戏', '音乐']
VIDEO_TAGS_MAP = {
    '搞笑': ['沙雕', '爆笑', '段子', '恶搞', '整蛊', '萌宠', '喜剧', '吐槽'],
    '知识': ['科普', '干货', '教学', '冷知识', '历史', '人文', '科技', '职场'],
    '美食': ['探店', '烹饪', '食谱', '吃货', '小吃', '家常菜', '甜品', '烧烤'],
    '旅行': ['风景', '攻略', 'vlog', '自驾游', '出国', '民宿', '打卡', '海岛'],
    '游戏': ['王者荣耀', '原神', '吃鸡', '英雄联盟', '攻略', '解说', '电竞', '手游'],
    '音乐': ['翻唱', '原创', '吉他', '钢琴', '说唱', '民谣', '流行', '古风']
}
VIDEO_PREFERENCES = ['短视频', '中视频', '长视频']

# 默认数据规模
DEFAULT_N_USERS = 10000
DEFAULT_N_ITEMS = 5000
DEFAULT_N_BEHAVIORS = 100000

# 数据集划分比例
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# ==================== 通用工具函数 ====================

def sigmoid(x):
    """Sigmoid函数，用于概率计算"""
    return 1 / (1 + np.exp(-x))


def random_date(start_date, end_date):
    """生成指定范围内的随机日期"""
    delta = end_date - start_date
    random_days = random.randint(0, delta.days)
    random_seconds = random.randint(0, 86400)
    return start_date + timedelta(days=random_days, seconds=random_seconds)


def ensure_dir(path):
    """确保目录存在"""
    if not os.path.exists(path):
        os.makedirs(path)


def random_select_tags(tag_list, n=None):
    """从标签列表中随机选择n个，逗号分隔"""
    if n is None:
        n = random.randint(2, 4)
    n = min(n, len(tag_list))
    selected = random.sample(tag_list, n)
    return ','.join(selected)


# ==================== 电商场景数据生成 ====================

def generate_ecommerce_users(n_users):
    """生成电商场景用户数据"""
    users = []
    for user_id in tqdm(range(n_users), desc="生成电商用户"):
        user = {
            'user_id': user_id,
            'age': int(np.clip(np.random.normal(35, 12), 18, 65)),
            'gender': random.randint(0, 1),
            'city_level': random.randint(1, 5),
            'activity_level': round(random.random(), 4),
            'price_sensitivity': round(random.random(), 4),
            'preferred_categories': random_select_tags(ECOMMERCE_CATEGORIES, random.randint(1, 3))
        }
        users.append(user)
    return pd.DataFrame(users)


def generate_ecommerce_items(n_items):
    """生成电商场景商品数据"""
    items = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)
    
    for item_id in tqdm(range(n_items), desc="生成电商商品"):
        category = random.choice(ECOMMERCE_CATEGORIES)
        brand = random.choice(ECOMMERCE_CATEGORY_BRANDS[category])
        feature = random.choice(ECOMMERCE_FEATURES)
        
        # 价格对数正态分布，不同类目有不同价格区间
        category_price_params = {
            '数码': (6, 1.0, 100, 8000),
            '服饰': (5, 0.8, 50, 2000),
            '食品': (3.5, 0.8, 10, 300),
            '家居': (5, 1.0, 20, 3000),
            '美妆': (5, 1.0, 30, 2000)
        }
        mu, sigma, p_min, p_max = category_price_params[category]
        log_price = np.random.normal(mu, sigma)
        price = round(np.clip(np.exp(log_price), p_min, p_max), 2)
        
        item = {
            'item_id': item_id,
            'category': category,
            'price': price,
            'sales': int(np.clip(np.random.lognormal(6, 1.5), 0, 10000)),
            'rating': round(np.clip(np.random.normal(4.2, 0.5), 1, 5), 1),
            'title': f'{brand} {feature}{category}',
            'publish_time': random_date(start_date, end_date).strftime('%Y-%m-%d %H:%M:%S')
        }
        items.append(item)
    return pd.DataFrame(items)


def generate_ecommerce_behaviors(n_behaviors, users_df, items_df):
    """生成电商场景用户行为数据"""
    behaviors = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    user_categories = {row['user_id']: set(row['preferred_categories'].split(',')) for _, row in users_df.iterrows()}
    user_price_sens = {row['user_id']: row['price_sensitivity'] for _, row in users_df.iterrows()}
    user_activity = {row['user_id']: row['activity_level'] for _, row in users_df.iterrows()}
    item_info = {row['item_id']: row for _, row in items_df.iterrows()}
    
    user_ids = users_df['user_id'].values
    item_ids = items_df['item_id'].values
    
    for i in tqdm(range(n_behaviors), desc="生成电商行为"):
        user_id = random.choice(user_ids)
        item_id = random.choice(item_ids)
        
        user_pref_cats = user_categories[user_id]
        price_sens = user_price_sens[user_id]
        activity = user_activity[user_id]
        item = item_info[item_id]
        
        # 计算偏好匹配分数
        category_match = 1.0 if item['category'] in user_pref_cats else 0.0
        price_score = 1.0 - price_sens * (item['price'] / 8000)
        quality_score = (item['rating'] - 1) / 4
        popularity_score = min(item['sales'] / 5000, 1.0)
        
        # 综合点击概率（电商真实点击率约5-15%）
        base_click_prob = 0.02 + activity * 0.08
        click_score = base_click_prob + category_match * 0.25 + price_score * 0.08 + quality_score * 0.08 + popularity_score * 0.05
        click_prob = sigmoid(click_score * 6 - 3)
        click = 1 if random.random() < click_prob else 0
        
        add_to_cart = 0
        purchase = 0
        view_duration = 0
        
        if click:
            view_duration = int(np.clip(np.random.exponential(60), 5, 600))
            # 加购概率
            cart_prob = 0.15 + category_match * 0.25 + price_score * 0.15
            add_to_cart = 1 if random.random() < cart_prob else 0
            
            if add_to_cart:
                # 购买概率
                purchase_prob = 0.2 + category_match * 0.2 - price_sens * (item['price'] / 10000)
                purchase_prob = np.clip(purchase_prob, 0.02, 0.6)
                purchase = 1 if random.random() < purchase_prob else 0
        
        # 上下文特征
        hour = random.randint(0, 23)
        device = random.choices([1, 2, 3], weights=[0.3, 0.6, 0.1])[0]
        network = random.choices([1, 2, 3], weights=[0.5, 0.2, 0.3])[0]
        
        # 数据集划分
        r = random.random()
        if r < TRAIN_RATIO:
            split = 'train'
        elif r < TRAIN_RATIO + VAL_RATIO:
            split = 'val'
        else:
            split = 'test'
        
        behavior = {
            'user_id': user_id,
            'item_id': item_id,
            'timestamp': random_date(start_date, end_date).strftime('%Y-%m-%d %H:%M:%S'),
            'click': click,
            'add_to_cart': add_to_cart,
            'purchase': purchase,
            'view_duration': view_duration,
            'hour': hour,
            'device': device,
            'network': network,
            'split': split
        }
        behaviors.append(behavior)
    
    return pd.DataFrame(behaviors)


# ==================== 新闻资讯场景数据生成 ====================

def generate_news_users(n_users):
    """生成新闻资讯场景用户数据"""
    users = []
    for user_id in tqdm(range(n_users), desc="生成资讯用户"):
        pref_topics = random.sample(NEWS_TOPICS, random.randint(2, 4))
        user = {
            'user_id': user_id,
            'age': int(np.clip(np.random.normal(35, 12), 18, 65)),
            'gender': random.randint(0, 1),
            'city_level': random.randint(1, 5),
            'activity_level': round(random.random(), 4),
            'preferred_topics': ','.join(pref_topics),
            'reading_depth': round(random.random(), 4)
        }
        users.append(user)
    return pd.DataFrame(users)


def generate_news_title(topic):
    """生成新闻标题"""
    templates_simple = [
        '{}领域最新突破：{}',
        '{}行业大事件：{}引发热议',
        '专家解读：{}未来发展趋势',
        '深度分析：{}背后的秘密',
        '必看！关于{}的几个真相',
        '重磅！{}发布{}引发关注',
        '{}：一场新的革命',
        '揭秘{}为什么这么火'
    ]
    template = random.choice(templates_simple)
    tag = random.choice(NEWS_TAGS_MAP[topic])
    if template.count('{}') == 2:
        return template.format(topic, tag)
    else:
        return template.format(topic)


def generate_news_items(n_items):
    """生成新闻资讯内容数据"""
    items = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=7)
    
    for item_id in tqdm(range(n_items), desc="生成资讯内容"):
        topic = random.choice(NEWS_TOPICS)
        tags = random_select_tags(NEWS_TAGS_MAP[topic], random.randint(2, 4))
        
        item = {
            'item_id': item_id,
            'topic': topic,
            'title': generate_news_title(topic),
            'tags': tags,
            'publish_time': random_date(start_date, end_date).strftime('%Y-%m-%d %H:%M:%S'),
            'heat': round(np.clip(np.random.lognormal(5, 1.2), 0, 1000), 1),
            'read_count': int(np.clip(np.random.lognormal(8, 1.5), 0, 100000)),
            'author_level': random.choices([1, 2, 3, 4, 5], weights=[0.3, 0.25, 0.2, 0.15, 0.1])[0]
        }
        items.append(item)
    return pd.DataFrame(items)


def generate_news_behaviors(n_behaviors, users_df, items_df):
    """生成新闻资讯场景用户行为数据"""
    behaviors = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=7)
    
    user_topics = {row['user_id']: set(row['preferred_topics'].split(',')) for _, row in users_df.iterrows()}
    user_depth = {row['user_id']: row['reading_depth'] for _, row in users_df.iterrows()}
    user_activity = {row['user_id']: row['activity_level'] for _, row in users_df.iterrows()}
    item_info = {row['item_id']: row for _, row in items_df.iterrows()}
    
    user_ids = users_df['user_id'].values
    item_ids = items_df['item_id'].values
    
    for i in tqdm(range(n_behaviors), desc="生成资讯行为"):
        user_id = random.choice(user_ids)
        item_id = random.choice(item_ids)
        
        user_pref_topics = user_topics[user_id]
        reading_depth = user_depth[user_id]
        activity = user_activity[user_id]
        item = item_info[item_id]
        
        # 计算偏好匹配分数
        topic_match = 1.0 if item['topic'] in user_pref_topics else 0.0
        heat_score = min(item['heat'] / 500, 1.0)
        author_score = (item['author_level'] - 1) / 4
        read_popularity = min(item['read_count'] / 50000, 1.0)
        
        # 综合点击概率（资讯真实点击率约8-20%）
        base_click_prob = 0.03 + activity * 0.1
        click_score = base_click_prob + topic_match * 0.3 + heat_score * 0.08 + author_score * 0.06 + read_popularity * 0.04
        click_prob = sigmoid(click_score * 5 - 2.5)
        click = 1 if random.random() < click_prob else 0
        
        read_complete = 0
        like = 0
        collect = 0
        forward = 0
        stay_duration = 0
        
        if click:
            base_stay = 30 + reading_depth * 120
            stay_duration = int(np.clip(np.random.exponential(base_stay), 3, 600))
            
            # 阅读完成概率与停留时长和阅读深度相关
            complete_prob = 0.2 + reading_depth * 0.4 + (stay_duration / 300) * 0.3
            read_complete = 1 if random.random() < complete_prob else 0
            
            if read_complete or stay_duration > 30:
                like_prob = 0.1 + topic_match * 0.15
                like = 1 if random.random() < like_prob else 0
                
                collect_prob = 0.05 + topic_match * 0.1 + reading_depth * 0.1
                collect = 1 if random.random() < collect_prob else 0
                
                forward_prob = 0.03 + topic_match * 0.07 + heat_score * 0.05
                forward = 1 if random.random() < forward_prob else 0
        
        hour = random.randint(0, 23)
        device = random.choices([1, 2, 3], weights=[0.35, 0.55, 0.1])[0]
        network = random.choices([1, 2, 3], weights=[0.55, 0.2, 0.25])[0]
        
        r = random.random()
        if r < TRAIN_RATIO:
            split = 'train'
        elif r < TRAIN_RATIO + VAL_RATIO:
            split = 'val'
        else:
            split = 'test'
        
        behavior = {
            'user_id': user_id,
            'item_id': item_id,
            'timestamp': random_date(start_date, end_date).strftime('%Y-%m-%d %H:%M:%S'),
            'click': click,
            'read_complete': read_complete,
            'like': like,
            'collect': collect,
            'forward': forward,
            'stay_duration': stay_duration,
            'hour': hour,
            'device': device,
            'network': network,
            'split': split
        }
        behaviors.append(behavior)
    
    return pd.DataFrame(behaviors)


# ==================== 短视频场景数据生成 ====================

def generate_video_users(n_users):
    """生成短视频场景用户数据"""
    users = []
    for user_id in tqdm(range(n_users), desc="生成视频用户"):
        pref_cats = random.sample(VIDEO_CATEGORIES, random.randint(2, 4))
        user = {
            'user_id': user_id,
            'age': int(np.clip(np.random.normal(30, 10), 18, 65)),
            'gender': random.randint(0, 1),
            'city_level': random.randint(1, 5),
            'activity_level': round(random.random(), 4),
            'preferred_tags': ','.join(pref_cats),
            'video_preference': random.choice(VIDEO_PREFERENCES)
        }
        users.append(user)
    return pd.DataFrame(users)


def generate_video_items(n_items):
    """生成短视频内容数据"""
    items = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    for item_id in tqdm(range(n_items), desc="生成视频内容"):
        category = random.choice(VIDEO_CATEGORIES)
        tags = random_select_tags(VIDEO_TAGS_MAP[category], random.randint(2, 5))
        
        # 时长对数正态分布（5秒-10分钟）
        log_duration = np.random.normal(3, 1)
        duration = int(np.clip(np.exp(log_duration), 5, 600))
        
        play_count = int(np.clip(np.random.lognormal(8, 2), 0, 1000000))
        # 点赞率通常在1%-10%之间
        like_ratio = np.clip(np.random.beta(2, 20), 0.005, 0.15)
        like_count = int(play_count * like_ratio)
        
        item = {
            'item_id': item_id,
            'tags': tags,
            'duration': duration,
            'cover_quality': round(np.random.beta(2, 2), 4),
            'publish_time': random_date(start_date, end_date).strftime('%Y-%m-%d %H:%M:%S'),
            'play_count': play_count,
            'like_count': like_count,
            'category': category
        }
        items.append(item)
    return pd.DataFrame(items)


def generate_video_behaviors(n_behaviors, users_df, items_df):
    """生成短视频场景用户行为数据"""
    behaviors = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    user_cats = {row['user_id']: set(row['preferred_tags'].split(',')) for _, row in users_df.iterrows()}
    user_pref = {row['user_id']: row['video_preference'] for _, row in users_df.iterrows()}
    user_activity = {row['user_id']: row['activity_level'] for _, row in users_df.iterrows()}
    item_info = {row['item_id']: row for _, row in items_df.iterrows()}
    
    user_ids = users_df['user_id'].values
    item_ids = items_df['item_id'].values
    
    for i in tqdm(range(n_behaviors), desc="生成视频行为"):
        user_id = random.choice(user_ids)
        item_id = random.choice(item_ids)
        
        user_pref_cats = user_cats[user_id]
        video_pref = user_pref[user_id]
        activity = user_activity[user_id]
        item = item_info[item_id]
        
        # 视频时长匹配
        duration = item['duration']
        if video_pref == '短视频':
            duration_match = 1.0 if duration < 60 else 0.3
        elif video_pref == '中视频':
            duration_match = 1.0 if 60 <= duration < 300 else 0.5
        else:
            duration_match = 1.0 if duration >= 300 else 0.4
        
        category_match = 1.0 if item['category'] in user_pref_cats else 0.0
        cover_score = item['cover_quality']
        play_popularity = min(item['play_count'] / 500000, 1.0)
        like_ratio = min(item['like_count'] / max(item['play_count'], 1) * 20, 1.0)
        
        # 点击概率（短视频真实点击率约15-30%）
        base_click_prob = 0.08 + activity * 0.15
        click_score = base_click_prob + category_match * 0.25 + cover_score * 0.12 + duration_match * 0.1 + play_popularity * 0.05
        click_prob = sigmoid(click_score * 4 - 1.5)
        click = 1 if random.random() < click_prob else 0
        
        play = 0
        complete_play = 0
        like = 0
        comment = 0
        share = 0
        play_duration = 0
        
        if click:
            play = 1
            # 播放时长
            play_ratio = np.clip(np.random.beta(2, 1) if category_match else np.random.beta(1.5, 1.5), 0, 1)
            play_duration = int(duration * play_ratio)
            
            complete_play = 1 if play_ratio > 0.9 else 0
            
            if complete_play or play_ratio > 0.5:
                like_prob = 0.08 + category_match * 0.12 + like_ratio * 0.1
                like = 1 if random.random() < like_prob else 0
                
                comment_prob = 0.02 + category_match * 0.05
                comment = 1 if random.random() < comment_prob else 0
                
                share_prob = 0.01 + category_match * 0.04 + play_popularity * 0.03
                share = 1 if random.random() < share_prob else 0
        
        hour = random.randint(0, 23)
        device = random.choices([1, 2, 3], weights=[0.3, 0.65, 0.05])[0]
        network = random.choices([1, 2, 3], weights=[0.4, 0.35, 0.25])[0]
        
        r = random.random()
        if r < TRAIN_RATIO:
            split = 'train'
        elif r < TRAIN_RATIO + VAL_RATIO:
            split = 'val'
        else:
            split = 'test'
        
        behavior = {
            'user_id': user_id,
            'item_id': item_id,
            'timestamp': random_date(start_date, end_date).strftime('%Y-%m-%d %H:%M:%S'),
            'click': click,
            'play': play,
            'complete_play': complete_play,
            'like': like,
            'comment': comment,
            'share': share,
            'play_duration': play_duration,
            'hour': hour,
            'device': device,
            'network': network,
            'split': split
        }
        behaviors.append(behavior)
    
    return pd.DataFrame(behaviors)


# ==================== 数据统计与输出 ====================

def print_stats(scene, users_df, items_df, behaviors_df):
    """打印数据统计信息"""
    print(f'\n{"="*60}')
    print(f'  {SCENE_NAMES[scene]}场景数据统计')
    print(f'{"="*60}')
    print(f'  用户数: {len(users_df)}')
    print(f'  内容数: {len(items_df)}')
    print(f'  行为数: {len(behaviors_df)}')
    
    # 数据集划分
    train_count = len(behaviors_df[behaviors_df['split'] == 'train'])
    val_count = len(behaviors_df[behaviors_df['split'] == 'val'])
    test_count = len(behaviors_df[behaviors_df['split'] == 'test'])
    print(f'  训练集: {train_count} ({train_count/len(behaviors_df)*100:.1f}%)')
    print(f'  验证集: {val_count} ({val_count/len(behaviors_df)*100:.1f}%)')
    print(f'  测试集: {test_count} ({test_count/len(behaviors_df)*100:.1f}%)')
    
    # 行为转化率
    print(f'\n  行为转化率:')
    total = len(behaviors_df)
    
    if scene == 'ecommerce':
        click_count = behaviors_df['click'].sum()
        cart_count = behaviors_df['add_to_cart'].sum()
        purchase_count = behaviors_df['purchase'].sum()
        print(f'    点击率: {click_count/total*100:.2f}%')
        print(f'    加购率: {cart_count/total*100:.2f}% (点击用户中: {cart_count/click_count*100:.2f}%)' if click_count > 0 else '    加购率: N/A')
        print(f'    购买率: {purchase_count/total*100:.2f}% (加购用户中: {purchase_count/cart_count*100:.2f}%)' if cart_count > 0 else '    购买率: N/A')
        avg_view = behaviors_df[behaviors_df['click'] == 1]['view_duration'].mean()
        print(f'    平均浏览时长(点击用户): {avg_view:.1f}秒')
    
    elif scene == 'news':
        click_count = behaviors_df['click'].sum()
        complete_count = behaviors_df['read_complete'].sum()
        like_count = behaviors_df['like'].sum()
        collect_count = behaviors_df['collect'].sum()
        forward_count = behaviors_df['forward'].sum()
        print(f'    点击率: {click_count/total*100:.2f}%')
        print(f'    完读率: {complete_count/click_count*100:.2f}%' if click_count > 0 else '    完读率: N/A')
        print(f'    点赞率: {like_count/click_count*100:.2f}%' if click_count > 0 else '    点赞率: N/A')
        print(f'    收藏率: {collect_count/click_count*100:.2f}%' if click_count > 0 else '    收藏率: N/A')
        print(f'    转发率: {forward_count/click_count*100:.2f}%' if click_count > 0 else '    转发率: N/A')
        avg_stay = behaviors_df[behaviors_df['click'] == 1]['stay_duration'].mean()
        print(f'    平均停留时长(点击用户): {avg_stay:.1f}秒')
    
    elif scene == 'video':
        click_count = behaviors_df['click'].sum()
        play_count = behaviors_df['play'].sum()
        complete_count = behaviors_df['complete_play'].sum()
        like_count = behaviors_df['like'].sum()
        comment_count = behaviors_df['comment'].sum()
        share_count = behaviors_df['share'].sum()
        print(f'    点击率: {click_count/total*100:.2f}%')
        print(f'    播放率: {play_count/total*100:.2f}%')
        print(f'    完播率: {complete_count/play_count*100:.2f}%' if play_count > 0 else '    完播率: N/A')
        print(f'    点赞率: {like_count/play_count*100:.2f}%' if play_count > 0 else '    点赞率: N/A')
        print(f'    评论率: {comment_count/play_count*100:.2f}%' if play_count > 0 else '    评论率: N/A')
        print(f'    分享率: {share_count/play_count*100:.2f}%' if play_count > 0 else '    分享率: N/A')
        avg_play = behaviors_df[behaviors_df['play'] == 1]['play_duration'].mean()
        avg_duration = items_df['duration'].mean()
        print(f'    平均播放时长(播放用户): {avg_play:.1f}秒 (视频平均时长: {avg_duration:.1f}秒)')
    
    print(f'{"="*60}\n')


def save_data(scene, users_df, items_df, behaviors_df, base_dir):
    """保存数据到CSV文件"""
    data_dir = os.path.join(base_dir, 'data', scene)
    ensure_dir(data_dir)
    
    users_path = os.path.join(data_dir, 'users.csv')
    items_path = os.path.join(data_dir, 'items.csv')
    behaviors_path = os.path.join(data_dir, 'behaviors.csv')
    
    users_df.to_csv(users_path, index=False, encoding='utf-8-sig')
    items_df.to_csv(items_path, index=False, encoding='utf-8-sig')
    behaviors_df.to_csv(behaviors_path, index=False, encoding='utf-8-sig')
    
    print(f'  数据已保存到: {data_dir}/')
    print(f'    - users.csv ({len(users_df)} 条)')
    print(f'    - items.csv ({len(items_df)} 条)')
    print(f'    - behaviors.csv ({len(behaviors_df)} 条)')


def generate_scene_data(scene, n_users, n_items, n_behaviors, base_dir):
    """生成单个场景的全部数据"""
    print(f'\n开始生成{SCENE_NAMES[scene]}场景模拟数据...')
    
    # 重置随机种子保证各场景独立可复现
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    
    # 生成用户数据
    if scene == 'ecommerce':
        users_df = generate_ecommerce_users(n_users)
        items_df = generate_ecommerce_items(n_items)
        behaviors_df = generate_ecommerce_behaviors(n_behaviors, users_df, items_df)
    elif scene == 'news':
        users_df = generate_news_users(n_users)
        items_df = generate_news_items(n_items)
        behaviors_df = generate_news_behaviors(n_behaviors, users_df, items_df)
    elif scene == 'video':
        users_df = generate_video_users(n_users)
        items_df = generate_video_items(n_items)
        behaviors_df = generate_video_behaviors(n_behaviors, users_df, items_df)
    else:
        raise ValueError(f'不支持的场景: {scene}')
    
    # 保存数据
    save_data(scene, users_df, items_df, behaviors_df, base_dir)
    
    # 打印统计信息
    print_stats(scene, users_df, items_df, behaviors_df)
    
    return users_df, items_df, behaviors_df


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description='推荐系统模拟数据生成工具')
    parser.add_argument('--scene', type=str, default='all', 
                        choices=['all', 'ecommerce', 'news', 'video'],
                        help='指定生成场景，默认生成全部三个场景')
    parser.add_argument('--n_users', type=int, default=DEFAULT_N_USERS,
                        help=f'用户数量，默认{DEFAULT_N_USERS}')
    parser.add_argument('--n_items', type=int, default=DEFAULT_N_ITEMS,
                        help=f'内容数量，默认{DEFAULT_N_ITEMS}')
    parser.add_argument('--n_behaviors', type=int, default=DEFAULT_N_BEHAVIORS,
                        help=f'行为记录数量，默认{DEFAULT_N_BEHAVIORS}')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录，默认为项目根目录')
    
    args = parser.parse_args()
    
    # 确定输出目录
    if args.output_dir:
        base_dir = args.output_dir
    else:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    print('=' * 60)
    print('  推荐系统模拟数据生成工具')
    print('=' * 60)
    print(f'  输出目录: {base_dir}')
    print(f'  用户数: {args.n_users}')
    print(f'  内容数: {args.n_items}')
    print(f'  行为数: {args.n_behaviors}')
    print('=' * 60)
    
    # 确定要生成的场景
    if args.scene == 'all':
        scenes_to_generate = SCENES
    else:
        scenes_to_generate = [args.scene]
    
    # 生成数据
    for scene in scenes_to_generate:
        generate_scene_data(scene, args.n_users, args.n_items, args.n_behaviors, base_dir)
    
    print('所有数据生成完成！')


if __name__ == '__main__':
    main()
