#!/usr/bin/env python3
"""
重新运行useful目录下的所有有用参数组合
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

# 添加模块路径
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
import config

# 设置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def run_single_param_rerun(
    json_file_path: str,
    useful_dir_path: str,
    start_month: str,
    end_month: str,
    symbols: List[str],
) -> Optional[Dict]:
    """
    运行单个参数组合的重新测试（独立函数，可被多进程序列化）

    Args:
        json_file_path: JSON配置文件路径
        useful_dir_path: useful目录路径
        start_month: 开始月份
        end_month: 结束月份
        symbols: 交易对列表

    Returns:
        Dict: 包含运行结果的字典，失败时返回None
    """
    import os
    import sys
    import json
    from pathlib import Path

    # 添加模块路径
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

    from trades_factor_strategy import TradesFactorStrategy
    from util.helper import serialize_for_json

    try:
        # 读取参数配置
        with open(json_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 获取原始参数
        original_params = data.get("params", {})
        original_result = data.get("result", {})

        # 提取关键参数
        file_id = Path(json_file_path).stem  # 文件名不带扩展名

        # 创建新的参数字典
        new_params = original_params.copy()
        new_params["output_dir"] = useful_dir_path
        new_params["id"] = file_id

        factor_name = original_params.get("factor_name", "unknown")
        factor_wrap_func = original_params.get("factor_wrap_func", "none")
        factor_window = original_params.get("factor_window", "N/A")

        # 运行策略
        strategy = TradesFactorStrategy(**new_params)

        # 使用传入的参数
        frequency = original_result.get("frequency", "1m")

        result = strategy.run_combined_strategy(
            symbols=symbols,
            start_month=start_month,
            end_month=end_month,
            frequency=frequency,
        )

        if result:
            # 保存新的结果
            result_record = {
                "params": new_params,
                "result": result,
                "original_params": original_params,  # 保留原始参数用于对比
                "original_result": original_result,  # 保留原始结果用于对比
            }

            result_js = serialize_for_json(result_record)
            new_result_path = Path(useful_dir_path) / f"rerun_{file_id}.json"

            with open(new_result_path, "w", encoding="utf-8") as f:
                json.dump(result_js, f, indent=2, ensure_ascii=False)

            new_sharpe = result.get("metrics", {}).get("Sharpe Ratio", 0)
            original_sharpe = original_result.get("metrics", {}).get("Sharpe Ratio", 0)
            sharpe_diff = new_sharpe - original_sharpe

            return {
                "success": True,
                "file_id": file_id,
                "factor_name": factor_name,
                "factor_wrap_func": factor_wrap_func,
                "factor_window": factor_window,
                "original_sharpe": original_sharpe,
                "new_sharpe": new_sharpe,
                "sharpe_diff": sharpe_diff,
                "params": f"{factor_wrap_func}(window={factor_window})",
                "result_path": str(new_result_path),
            }
        else:
            return {
                "success": False,
                "file_id": file_id,
                "factor_name": factor_name,
                "error": "无有效结果",
            }

    except json.JSONDecodeError as e:
        return {
            "success": False,
            "file_path": json_file_path,
            "error": f"解析JSON文件失败: {e}",
        }
    except Exception as e:
        return {
            "success": False,
            "file_path": json_file_path,
            "error": f"运行失败: {e}",
        }


def rerun_useful_params(base_dir: str, start_month: str, end_month: str):
    """
    重新运行useful目录下的所有参数组合，使用多进程并行处理

    Args:
        base_dir: 基础目录路径
        start_month: 起始月份
        end_month: 结束月份
    """
    base_path = Path(base_dir)

    if not base_path.exists():
        logger.error(f"基础目录不存在: {base_dir}")
        return

    # 收集所有需要重新运行的参数文件
    all_tasks = []
    symbol_file_mapping = {}  # 用于追踪文件属于哪个symbol

    # 遍历所有symbol目录，收集任务
    for symbol_dir in sorted(base_path.iterdir()):
        if not symbol_dir.is_dir():
            continue

        symbol = symbol_dir.name
        useful_dir = symbol_dir / "useful"

        if not useful_dir.exists():
            logger.info(f"跳过 {symbol}: 没有useful目录")
            continue

        # 遍历useful目录下的所有JSON文件
        symbol_tasks = []
        for json_file in sorted(useful_dir.glob("*.json")):
            # 跳过已经重新运行的文件
            if json_file.name.startswith("rerun_"):
                continue

            # 获取symbols配置
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                original_result = data.get("result", {})
                symbols = original_result.get(
                    "symbols", ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]
                )
            except:
                symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]

            task = (str(json_file), str(useful_dir), start_month, end_month, symbols)
            all_tasks.append(task)
            symbol_tasks.append(task)
            symbol_file_mapping[str(json_file)] = symbol

        if symbol_tasks:
            logger.info(f"收集到 {symbol}: {len(symbol_tasks)} 个任务")

    if not all_tasks:
        logger.warning("没有找到需要重新运行的参数文件")
        return

    logger.info(f"总共收集到 {len(all_tasks)} 个重新运行任务")
    logger.info(f"使用 {config.max_workers} 个进程并行处理...")

    # 使用ProcessPool并行处理
    results_by_symbol = {}
    success_count = 0
    total_count = len(all_tasks)

    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        # 提交所有任务
        future_to_task = {
            executor.submit(run_single_param_rerun, *task): task for task in all_tasks
        }

        # 处理完成的任务
        for completed_count, future in enumerate(as_completed(future_to_task), 1):
            task = future_to_task[future]
            json_file_path = task[0]
            symbol = symbol_file_mapping[json_file_path]

            try:
                result = future.result()

                if result and result.get("success", False):
                    success_count += 1

                    if symbol not in results_by_symbol:
                        results_by_symbol[symbol] = []

                    results_by_symbol[symbol].append(
                        {
                            "file_id": result["file_id"],
                            "factor_name": result["factor_name"],
                            "original_sharpe": result["original_sharpe"],
                            "new_sharpe": result["new_sharpe"],
                            "sharpe_diff": result["sharpe_diff"],
                            "params": result["params"],
                        }
                    )

                    logger.info(
                        f"[{completed_count}/{total_count}] ✓ {symbol}/{result['file_id']} - "
                        f"{result['factor_name']} - 原Sharpe: {result['original_sharpe']:.4f}, "
                        f"新Sharpe: {result['new_sharpe']:.4f}, 差异: {result['sharpe_diff']:+.4f}"
                    )
                else:
                    error_msg = (
                        result.get("error", "未知错误") if result else "无结果返回"
                    )
                    file_id = (
                        result.get("file_id", Path(json_file_path).stem)
                        if result
                        else Path(json_file_path).stem
                    )
                    logger.warning(
                        f"[{completed_count}/{total_count}] ✗ {symbol}/{file_id} 失败: {error_msg}"
                    )

            except Exception as e:
                file_id = Path(json_file_path).stem
                logger.error(
                    f"[{completed_count}/{total_count}] ✗ {symbol}/{file_id} 处理异常: {e}"
                )

    # 将结果转换为原有格式
    results_summary = []
    for symbol, symbol_results in results_by_symbol.items():
        if symbol_results:
            results_summary.append(
                {
                    "symbol": symbol,
                    "results": symbol_results,
                    "count": len(symbol_results),
                }
            )

    # 输出详细总结
    logger.info("=" * 80)
    logger.info("重新运行结果总结:")
    logger.info(f"总共重新运行: {total_count} 个参数组合")
    logger.info(f"成功运行: {success_count} 个")
    logger.info(
        f"成功率: {success_count/total_count*100:.1f}%"
        if total_count > 0
        else "成功率: 0%"
    )
    logger.info("=" * 80)

    # 按symbol输出详细结果
    for symbol_summary in results_summary:
        symbol = symbol_summary["symbol"]
        results = symbol_summary["results"]

        logger.info(f"\n=== {symbol} 详细结果 ({len(results)} 个) ===")

        # 按新Sharpe排序
        sorted_results = sorted(results, key=lambda x: x["new_sharpe"], reverse=True)

        for result in sorted_results:
            logger.info(
                f"{result['file_id']:>6} | {result['factor_name']:>20} | "
                f"原:{result['original_sharpe']:>7.4f} | 新:{result['new_sharpe']:>7.4f} | "
                f"差异:{result['sharpe_diff']:>+7.4f} | {result['params']}"
            )


def main():
    """主函数"""

    base_dir = (
        "/home/yinqiang/code/factor_tree_server/output/optimize_trades_fields_upgrade"
    )
    start_month = "202404"
    end_month = "202507"

    rerun_useful_params(base_dir, start_month, end_month)
    logger.info("重新运行完成!")


if __name__ == "__main__":
    main()
