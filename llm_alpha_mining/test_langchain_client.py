"""测试 Langchain 实现的 LLM Client。"""

import sys
from pathlib import Path

# 添加父目录到 sys.path，以便能够导入 llm_alpha_mining 包
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import logging
from llm_alpha_mining.llm_client import LLMClient

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def test_simple_chat():
    """测试简单的对话功能。"""
    print("\n" + "=" * 60)
    print("测试 1: 简单对话功能")
    print("=" * 60)

    client = LLMClient()

    system = "你是一个量化因子研究专家。"
    user = "请简单解释什么是夏普比率？"

    try:
        logger.info("发送请求...")
        response = client.chat(system, user)

        print(f"\n✓ 简单对话测试成功")
        print(f"\n问题: {user}")
        print(f"\n回复: {response}")
        return True
    except Exception as e:
        logger.error(f"简单对话测试失败: {e}", exc_info=True)
        print(f"\n✗ 简单对话测试失败: {e}")
        return False


def test_chat_with_tools():
    """测试带工具调用的对话功能。"""
    print("\n" + "=" * 60)
    print("测试 2: 工具调用功能")
    print("=" * 60)

    client = LLMClient()

    system = "你是一个量化因子生成助手。请根据用户要求生成因子表达式。"
    user = "生成3个基于价格动量的因子表达式。"

    # 定义工具
    tools = [
        {
            "type": "function",
            "function": {
                "name": "generate_factors",
                "description": "生成多个量化因子表达式",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "factors": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "expression": {
                                        "type": "string",
                                        "description": "因子表达式",
                                    },
                                    "reasoning": {
                                        "type": "string",
                                        "description": "因子背后的逻辑",
                                    },
                                },
                                "required": ["expression", "reasoning"],
                            },
                            "description": "生成的因子列表",
                        }
                    },
                    "required": ["factors"],
                },
            },
        }
    ]

    try:
        logger.info("发送工具调用请求...")
        result = client.chat_with_tools(system, user, tools, tool_choice="required")

        print(f"\n✓ 工具调用测试成功")
        print(f"\n工具名称: {result['name']}")
        print(f"\n参数内容:")

        if "factors" in result["arguments"]:
            factors = result["arguments"]["factors"]
            for i, factor in enumerate(factors, 1):
                print(f"\n  因子 {i}:")
                print(f"    表达式: {factor.get('expression', 'N/A')}")
                print(f"    逻辑: {factor.get('reasoning', 'N/A')}")
        else:
            print(f"  {result['arguments']}")

        return True
    except Exception as e:
        logger.error(f"工具调用测试失败: {e}", exc_info=True)
        print(f"\n✗ 工具调用测试失败: {e}")
        return False


def test_client_initialization():
    """测试客户端初始化。"""
    print("\n" + "=" * 60)
    print("测试 0: 客户端初始化")
    print("=" * 60)

    try:
        # 测试默认初始化
        client1 = LLMClient()
        print(f"\n✓ 默认初始化成功")
        print(f"  - 模型: {client1.model}")
        print(f"  - Base URL: {client1.base_url}")
        print(f"  - Temperature: {client1.temperature}")
        print(f"  - Timeout: {client1.timeout}")

        # 测试自定义初始化
        client2 = LLMClient(temperature=0.7, timeout=120.0)
        print(f"\n✓ 自定义初始化成功")
        print(f"  - Temperature: {client2.temperature}")
        print(f"  - Timeout: {client2.timeout}")

        return True
    except Exception as e:
        logger.error(f"客户端初始化失败: {e}", exc_info=True)
        print(f"\n✗ 客户端初始化失败: {e}")
        return False


def main():
    """运行所有测试。"""
    print("\n" + "=" * 60)
    print("Langchain 实现的 LLM Client 测试套件")
    print("=" * 60)

    results = []

    # 测试 0: 客户端初始化
    results.append(("客户端初始化", test_client_initialization()))

    # 测试 1: 简单对话
    results.append(("简单对话", test_simple_chat()))

    # 测试 2: 工具调用
    results.append(("工具调用", test_chat_with_tools()))

    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)

    for test_name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{status} - {test_name}")

    total = len(results)
    passed = sum(1 for _, p in results if p)

    print(f"\n总计: {passed}/{total} 个测试通过")
    print("=" * 60 + "\n")

    return all(p for _, p in results)


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
