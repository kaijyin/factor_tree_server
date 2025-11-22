"""测试核心数据类型"""

import pytest
from datetime import datetime
import pytz

import sys
import os

# 添加项目根路径到 sys.path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, project_root)

from realtrade.core.data_types import Trade, OrderSide, OrderType, OrderStatus, Order


class TestTrade:
    """Trade数据类型测试"""

    def test_create_trade(self):
        """测试创建Trade对象"""
        timestamp = datetime.now(pytz.UTC)
        trade = Trade(
            timestamp=timestamp,
            price=100.0,
            qty=1.5,
            amount=150.0,
            is_buyer_maker=False,
        )

        assert trade.timestamp == timestamp
        assert trade.price == 100.0
        assert trade.qty == 1.5
        assert trade.amount == 150.0
        assert trade.is_buyer_maker == False

    def test_trade_with_different_sides(self):
        """测试不同买卖方向的Trade"""
        timestamp = datetime.now(pytz.UTC)

        # 买方Trade
        buy_trade = Trade(timestamp, 100.0, 1.0, 100.0, False)
        assert buy_trade.is_buyer_maker == False

        # 卖方Trade
        sell_trade = Trade(timestamp, 100.0, 1.0, 100.0, True)
        assert sell_trade.is_buyer_maker == True

    def test_trade_amount_calculation(self):
        """测试amount计算"""
        timestamp = datetime.now(pytz.UTC)
        trade = Trade(timestamp, 50.0, 2.0, 100.0, False)

        assert trade.amount == pytest.approx(trade.price * trade.qty)


class TestOrder:
    """Order数据类型测试"""

    def test_create_order(self):
        """测试创建Order对象"""
        order = Order(
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=1.0,
            price=50000.0,
        )

        assert order.symbol == "BTCUSDT"
        assert order.side == OrderSide.BUY
        assert order.order_type == OrderType.LIMIT
        assert order.quantity == 1.0
        assert order.price == 50000.0
        assert order.status == OrderStatus.NEW

    def test_market_order(self):
        """测试市价单"""
        order = Order(
            symbol="ETHUSDT",
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            quantity=2.0,
        )

        assert order.order_type == OrderType.MARKET
        assert order.price is None

    def test_order_status_transition(self):
        """测试订单状态转换"""
        order = Order("BTCUSDT", OrderSide.BUY, OrderType.LIMIT, 1.0, 50000.0)

        assert order.status == OrderStatus.NEW

        order.status = OrderStatus.PARTIALLY_FILLED
        assert order.status == OrderStatus.PARTIALLY_FILLED

        order.status = OrderStatus.FILLED
        assert order.status == OrderStatus.FILLED

    def test_order_with_id(self):
        """测试带订单ID的Order"""
        order = Order("BTCUSDT", OrderSide.BUY, OrderType.LIMIT, 1.0, 50000.0)
        order.order_id = "12345"

        assert order.order_id == "12345"

    def test_order_with_timestamp(self):
        """测试带时间戳的Order"""
        order = Order("BTCUSDT", OrderSide.BUY, OrderType.LIMIT, 1.0, 50000.0)
        create_time = datetime.now(pytz.UTC)
        order.create_time = create_time

        assert order.create_time == create_time


class TestEnums:
    """枚举类型测试"""

    def test_order_side_enum(self):
        """测试OrderSide枚举"""
        assert OrderSide.BUY.value == "BUY"
        assert OrderSide.SELL.value == "SELL"

    def test_order_type_enum(self):
        """测试OrderType枚举"""
        assert OrderType.LIMIT.value == "LIMIT"
        assert OrderType.MARKET.value == "MARKET"

    def test_order_status_enum(self):
        """测试OrderStatus枚举"""
        assert OrderStatus.NEW.value == "NEW"
        assert OrderStatus.PARTIALLY_FILLED.value == "PARTIALLY_FILLED"
        assert OrderStatus.FILLED.value == "FILLED"
        assert OrderStatus.CANCELED.value == "CANCELED"
        assert OrderStatus.REJECTED.value == "REJECTED"

    def test_enum_comparison(self):
        """测试枚举比较"""
        assert OrderSide.BUY == OrderSide.BUY
        assert OrderSide.BUY != OrderSide.SELL

        assert OrderType.LIMIT == OrderType.LIMIT
        assert OrderType.LIMIT != OrderType.MARKET


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
