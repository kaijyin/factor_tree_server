"""统一的数据结构定义"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional


class OrderSide(Enum):
    """订单方向"""

    BUY = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    """订单类型"""

    MARKET = "MARKET"
    LIMIT = "LIMIT"


class OrderStatus(Enum):
    """订单状态"""

    NEW = "NEW"
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"


@dataclass
class Trade:
    """统一的Trade数据结构"""

    timestamp: datetime
    price: float
    qty: float
    amount: float
    is_buyer_maker: bool

    def __post_init__(self):
        """验证数据有效性"""
        if self.price <= 0:
            raise ValueError(f"Invalid price: {self.price}")
        if self.qty <= 0:
            raise ValueError(f"Invalid qty: {self.qty}")
        if self.amount <= 0:
            raise ValueError(f"Invalid amount: {self.amount}")


@dataclass
class Order:
    """统一的订单结构"""

    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    price: Optional[float] = None  # 限价单需要
    order_id: Optional[str] = None
    status: OrderStatus = OrderStatus.NEW
    filled_qty: float = 0.0
    avg_price: float = 0.0
    create_time: Optional[datetime] = None
    update_time: Optional[datetime] = None

    def __post_init__(self):
        """验证数据有效性"""
        if self.quantity <= 0:
            raise ValueError(f"Invalid quantity: {self.quantity}")
        if self.order_type == OrderType.LIMIT and self.price is None:
            raise ValueError("Limit order requires price")
        if self.price is not None and self.price <= 0:
            raise ValueError(f"Invalid price: {self.price}")
