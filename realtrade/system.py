"""实盘交易系统主类"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Dict
import json
import os

from .core import TimeAligner, CrossSectionNormalizer, SymbolInfoManager
from .factory import MarketDataSourceFactory, OrderExecutorFactory, PredictorFactory
from .modules import (
    DataCollector,
    FieldAggregator,
    FactorTreeManager,
    SignalGenerator,
    PositionManager,
    OrderManager,
    WarmupManager,
    analyze_warmup_requirements,
)

logger = logging.getLogger(__name__)


class RealtimeTradingSystem:
    """
    实盘交易系统（解耦合版本）

    高度解耦的交易系统，支持多交易所、多模型。
    """

    def __init__(self, config: dict):
        """
        初始化

        Args:
            config: 配置字典
        """
        self.config = config
        model_path = config["model_path"]

        symbol_idx_dict = json.load(
            open(os.path.join(model_path, "symbol_idx_dict.json"))
        )
        factor_idx_dict = json.load(
            open(os.path.join(model_path, "factor_idx_dict.json"))
        )
        model_config = json.load(open(os.path.join(model_path, "model_config.json")))

        self.symbols = [
            s for s, _ in sorted(symbol_idx_dict.items(), key=lambda x: x[1])
        ]
        self.factor_expressions = [
            f for f, _ in sorted(factor_idx_dict.items(), key=lambda x: x[1])
        ]
        self.period_minutes = config.get("period_minutes", 30)

        # 创建行情数据源（通过工厂）
        market_source_type = config.get("market_data_source", "binance")
        testnet = config.get("testnet", False)
        self.market_data_source = MarketDataSourceFactory.create(
            market_source_type, testnet=testnet
        )

        # 创建订单执行器（通过工厂）
        order_executor_type = config.get("order_executor", "binance")
        self.order_executor = OrderExecutorFactory.create(
            order_executor_type, testnet=testnet
        )

        # 创建预测器（通过工厂）
        model_type = config.get("model_type", "lgbm")
        self.predictor = PredictorFactory.create(model_type)

        # 加载模型
        self.predictor.load_model(model_path, model_config)

        # 初始化核心模块
        from .core.bucket_threshold import BucketThresholdLoader

        self.data_collector = DataCollector(
            self.symbols,
            self.market_data_source,
            buffer_minutes=config.get("buffer_minutes", 35),
        )

        self.threshold_loader = BucketThresholdLoader(config["bucket_threshold_file"])
        self.field_aggregator = FieldAggregator(self.threshold_loader)

        self.factor_tree_manager = FactorTreeManager(
            self.factor_expressions,
            self.symbols,
            state_dir=config.get("state_dir", "cache/factor_tree_states"),
        )

        self.normalizer = CrossSectionNormalizer()
        self.norm_func = model_config.get("norm_func", "rank")

        self.signal_generator = SignalGenerator(
            self.predictor, self.factor_expressions, self.symbols
        )

        self.position_manager = PositionManager(
            seg_num=config.get("seg_num", 20),
            long_segments=config.get("long_segments"),
            short_segments=config.get("short_segments"),
            max_position_per_symbol=config.get("max_position_per_symbol", 0.1),
        )

        # 初始化Symbol信息管理器（从API动态获取）
        market_source = config.get("market_data_source", "binance")
        logger.info(f"从 {market_source.upper()} API 动态获取Symbol交易规则...")
        self.symbol_info_manager = SymbolInfoManager(
            source=market_source, symbols=self.symbols
        )

        self.order_manager = OrderManager(
            self.order_executor,
            self.symbol_info_manager,
            total_capital=config.get("total_capital", 10000.0),
            market_data_source=self.market_data_source,
            use_limit_order=config.get("use_limit_order", True),
            use_maker_only=config.get("use_maker_only", True),
            limit_order_timeout=config.get("limit_order_timeout", 30),
            order_retry_num=config.get("order_retry_num", 3),
            order_timeout=config.get("order_timeout", "ignore"),
        )

        # Warmup管理器
        # 优先使用配置的warmup_rounds，否则自动分析因子表达式计算
        warmup_periods = config.get("warmup_rounds")
        if warmup_periods is None:
            warmup_periods = analyze_warmup_requirements(self.factor_expressions)
            logger.info(f"自动分析得到warmup周期数: {warmup_periods}")
        else:
            logger.info(f"使用配置的warmup周期数: {warmup_periods}")

        self.warmup_manager = WarmupManager(warmup_periods)

        # 内存状态
        self.current_positions: Dict[str, float] = {}
        self.running = False

        logger.info("=" * 80)
        logger.info("实盘交易系统初始化完成")
        logger.info(f"行情数据源: {self.market_data_source.get_source_name()}")
        logger.info(f"订单执行器: {self.order_executor.get_executor_name()}")
        logger.info(f"预测模型: {self.predictor.get_model_type()}")
        logger.info(f"标准化方法: {self.norm_func}")
        logger.info(f"Symbol数量: {len(self.symbols)}")
        logger.info(f"因子数量: {len(self.factor_expressions)}")
        logger.info(f"周期: {self.period_minutes}分钟")
        logger.info("=" * 80)

    async def run(self):
        """主循环"""
        try:
            # 初始化订单执行器
            logger.info("初始化订单执行器...")
            await self.order_executor.initialize(
                self.config["api_key"],
                self.config["api_secret"],
                passphrase=self.config.get("passphrase"),  # OKX需要
            )

            # 启动数据采集
            logger.info("启动数据采集...")
            await self.data_collector.start()

            # 等待数据稳定
            # NOTE:这里是否应该等待period_minutes的时间？
            stabilization_minutes = self.config.get("stabilization_minutes", 5)
            logger.info(f"等待数据采集稳定（{stabilization_minutes}分钟）...")
            await asyncio.sleep(stabilization_minutes * 60)

            # 检查数据状态
            buffer_info = self.data_collector.get_buffer_info()
            logger.info(
                f"数据缓冲区状态: {len([s for s in buffer_info.values() if s.get('count', 0) > 0])} 个symbol有数据"
            )

            logger.info("开始主循环")
            self.running = True

            while self.running:
                try:
                    # 等待下一个周期整点
                    cycle_start, period_start, period_end = (
                        await self._wait_for_next_cycle()
                    )

                    logger.info(
                        f"开始处理周期: {period_start.isoformat()}-{period_end.isoformat()}"
                    )

                    # 执行交易逻辑
                    await self._process_period(period_start, period_end, cycle_start)

                except Exception as e:
                    logger.error(f"❌ 周期执行失败: {e}", exc_info=True)

                await asyncio.sleep(1)

        except KeyboardInterrupt:
            logger.info("收到中断信号，正在停止...")
        finally:
            await self.stop()

    async def _process_period(
        self, period_start: datetime, period_end: datetime, cycle_start: datetime
    ):
        """处理单个周期"""
        import time

        step_times = {}  # 记录各步骤耗时
        self.current_positions = await self.order_executor.get_positions()
        logger.info(f"当前持仓: {len(self.current_positions)} 个symbol")

        # 1. 收集trades
        logger.info("📊 收集trades数据...")
        step_start = time.time()
        period_trades = {}
        for symbol in self.symbols:
            trades = self.data_collector.get_trades_for_period(
                symbol, period_start, period_end
            )
            if trades:
                period_trades[symbol] = trades
        step_times["1_collect_trades"] = time.time() - step_start
        logger.info(
            f"收集到 {len(period_trades)} 个symbol的trades数据 [耗时: {step_times['1_collect_trades']:.3f}s]"
        )

        # 2. 聚合字段
        logger.info("⚙️  聚合字段...")
        step_start = time.time()
        latest_fields = {}
        for symbol, trades in period_trades.items():
            try:
                field_df = self.field_aggregator.aggregate_period(
                    symbol, trades, period_start
                )
                if field_df is not None:
                    latest_fields[symbol] = field_df
            except Exception as e:
                logger.error(f"聚合字段失败 {symbol}: {e}")
        step_times["2_aggregate_fields"] = time.time() - step_start
        logger.info(
            f"聚合完成: {len(latest_fields)} 个symbol [耗时: {step_times['2_aggregate_fields']:.3f}s]"
        )

        # 3. 计算因子
        logger.info("🧮 计算因子...")
        step_start = time.time()
        factor_matrix = self.factor_tree_manager.compute_all_factors(latest_fields)
        valid_factors = (~np.isnan(factor_matrix)).sum()
        step_times["3_compute_factors"] = time.time() - step_start
        logger.info(
            f"因子计算完成: {valid_factors}/{factor_matrix.size} 个有效值 [耗时: {step_times['3_compute_factors']:.3f}s]"
        )

        # 定期保存状态
        if period_start.hour % 1 == 0 and period_start.minute == 0:
            logger.info("💾 保存FactorTree状态...")
            step_start = time.time()
            self.factor_tree_manager.save_states()
            step_times["3.5_save_states"] = time.time() - step_start
            logger.info(f"状态保存完成 [耗时: {step_times['3.5_save_states']:.3f}s]")

        # 4. 截面标准化
        logger.info(f"📐 截面标准化（方法: {self.norm_func}）...")
        step_start = time.time()
        normalized_factors = self.normalizer.normalize_factors(
            factor_matrix, method=self.norm_func
        )
        step_times["4_normalize"] = time.time() - step_start
        logger.info(f"标准化完成 [耗时: {step_times['4_normalize']:.3f}s]")

        # 5. 生成信号
        logger.info("🤖 生成信号...")
        step_start = time.time()
        predictions = self.signal_generator.generate_signals(normalized_factors)
        step_times["5_generate_signals"] = time.time() - step_start
        logger.info(f"信号生成完成 [耗时: {step_times['5_generate_signals']:.3f}s]")

        # 6. Warmup检查
        self.warmup_manager.on_period_completed()

        if not self.warmup_manager.can_trade():
            logger.info("⏳ Warmup中，本周期不交易")
            # 打印各步骤耗时统计
            self._log_step_times(step_times)
            return

        # 7. 计算目标仓位
        logger.info("📊 计算目标仓位...")
        step_start = time.time()
        target_positions = self.position_manager.calculate_target_positions(
            predictions, self.symbols
        )
        step_times["6_calculate_positions"] = time.time() - step_start
        logger.info(
            f"目标仓位计算完成 [耗时: {step_times['6_calculate_positions']:.3f}s]"
        )

        # 8. 执行调仓
        logger.info("💰 执行调仓...")
        step_start = time.time()
        orders = await self.order_manager.execute_rebalance(
            target_positions, self.current_positions
        )
        step_times["7_execute_rebalance"] = time.time() - step_start
        logger.info(
            f"调仓完成: {len(orders)} 个订单 [耗时: {step_times['7_execute_rebalance']:.3f}s]"
        )

        elapsed = (datetime.now(timezone.utc) - cycle_start).total_seconds()
        logger.info(f"✅ 周期完成: {len(orders)} 个订单, 总耗时 {elapsed:.1f}秒")

        # 打印各步骤耗时统计
        self._log_step_times(step_times)

    def _log_step_times(self, step_times: dict):
        """打印各步骤耗时统计"""
        logger.info("=" * 60)
        logger.info("⏱️  各步骤耗时统计:")
        total_time = sum(step_times.values())

        # 按步骤顺序排列
        for step_name, duration in sorted(step_times.items()):
            percentage = (duration / total_time * 100) if total_time > 0 else 0
            logger.info(f"  {step_name:<25} {duration:>6.3f}s  ({percentage:>5.1f}%)")

        logger.info(f"  {'TOTAL':<25} {total_time:>6.3f}s  (100.0%)")
        logger.info("=" * 60)

    async def _wait_for_next_cycle(self):
        """等待下一个周期整点"""
        cycle_start = datetime.now(timezone.utc)
        period_start = TimeAligner.get_current_period_timestamp(
            cycle_start, self.period_minutes
        )
        period_end = TimeAligner.get_next_period_timestamp(
            cycle_start, self.period_minutes
        )
        wait_seconds = (period_end - cycle_start).total_seconds()

        logger.info(f"⏰ 等待 {wait_seconds:.0f}秒 到 {period_end.isoformat()}")
        await asyncio.sleep(wait_seconds)
        return cycle_start, period_start, period_end

    async def stop(self):
        """停止系统"""
        logger.info("正在停止实盘交易系统...")
        self.running = False

        # 保存最终状态
        try:
            self.factor_tree_manager.save_states()
        except Exception as e:
            logger.error(f"保存最终状态失败: {e}")

        # 停止数据采集
        try:
            await self.data_collector.stop()
        except Exception as e:
            logger.error(f"停止数据采集失败: {e}")

        # 断开订单执行器
        try:
            await self.order_executor.disconnect()
        except Exception as e:
            logger.error(f"断开订单执行器失败: {e}")

        logger.info("实盘交易系统已停止")


# 导入numpy用于因子矩阵计算
import numpy as np
