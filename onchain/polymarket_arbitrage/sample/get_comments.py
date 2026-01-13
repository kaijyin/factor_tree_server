"""
测试 Polymarket Get Comments API
API 文档: https://docs.polymarket.com/api-reference/comments/get-comments-by-user-address
"""

import requests
import json
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env_config import PROXY_ADDRESS

# Gamma API base URL
GAMMA_API_BASE = "https://gamma-api.polymarket.com"


def get_comments_by_user_address(
    user_address: str,
    limit: int = 10,
    offset: int = 0,
    order: str = None,
    ascending: bool = False,
) -> dict:
    """
    获取指定用户地址的评论

    Args:
        user_address: 用户钱包地址
        limit: 返回结果数量限制 (>= 0)
        offset: 偏移量 (>= 0)
        order: 排序字段，逗号分隔
        ascending: 是否升序排列

    Returns:
        评论列表
    """
    url = f"{GAMMA_API_BASE}/comments/user_address/{user_address}"

    params = {
        "limit": limit,
        "offset": offset,
    }

    if order:
        params["order"] = order

    if ascending:
        params["ascending"] = "true"

    response = requests.get(url, params=params)
    response.raise_for_status()

    return response.json()


def get_comments_by_comment_id(comment_id: str) -> dict:
    """
    根据评论 ID 获取评论详情

    Args:
        comment_id: 评论 ID

    Returns:
        评论详情
    """
    url = f"{GAMMA_API_BASE}/comments/{comment_id}"

    response = requests.get(url)
    response.raise_for_status()

    return response.json()


def main():
    # 使用配置中的 proxy_address 或者一个已知有评论的地址
    # 你可以替换为任意有效的用户地址
    test_address = PROXY_ADDRESS

    print(f"测试地址: {test_address}")
    print("=" * 60)

    # 测试获取用户评论

    try:
        comments = get_comments_by_user_address(
            user_address=test_address,
            limit=5,
            offset=0,
        )

        if comments:
            print(f"获取到 {len(comments)} 条评论:\n")
            for i, comment in enumerate(comments, 1):
                print(f"评论 #{i}:")
                print(f"  ID: {comment.get('id')}")
                print(f"  内容: {comment.get('body', '')[:100]}...")
                print(f"  创建时间: {comment.get('createdAt')}")
                print(f"  点赞数: {comment.get('reactionCount', 0)}")

                profile = comment.get("profile", {})
                if profile:
                    print(
                        f"  用户名: {profile.get('name') or profile.get('pseudonym')}"
                    )
                print()
        else:
            print("该用户没有评论记录")

        print("\n完整响应 (JSON):")
        print(json.dumps(comments, indent=2, ensure_ascii=False))

    except requests.exceptions.HTTPError as e:
        print(f"HTTP 错误: {e}")
        print(f"响应内容: {e.response.text if e.response else 'N/A'}")
    except Exception as e:
        print(f"请求失败: {e}")


if __name__ == "__main__":
    main()
