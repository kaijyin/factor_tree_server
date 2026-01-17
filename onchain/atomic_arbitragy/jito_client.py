#!/usr/bin/env python3
"""
Jito MEV Bundle 客户端示例

Jito 服务原理：
1. Jito-Solana Validator: 修改版验证者，支持原子执行 bundles
2. Block Engine: 中心化拍卖引擎，每 50ms 拍卖一次
3. Bundle: 最多 5 笔交易的原子包，顺序执行，全部成功或全部失败

使用方式:
    pip install solana solders httpx base58
    python jito_client.py
"""

import httpx
import json
import base64
import base58
import asyncio
import random
from typing import Optional, List, Dict, Any
from dataclasses import dataclass


# Jito Block Engine 端点
JITO_ENDPOINTS = {
    "mainnet": "https://mainnet.block-engine.jito.wtf",
    "amsterdam": "https://amsterdam.mainnet.block-engine.jito.wtf",
    "frankfurt": "https://frankfurt.mainnet.block-engine.jito.wtf",
    "ny": "https://ny.mainnet.block-engine.jito.wtf",
    "tokyo": "https://tokyo.mainnet.block-engine.jito.wtf",
    "testnet": "https://testnet.block-engine.jito.wtf",
}

# Jito Tip 账户（用于支付 MEV 小费）
# 建议随机选择一个以减少竞争
TIP_ACCOUNTS = [
    "96gYZGLnJYVFmbjzopPSU6QiEV5fGqZNyN9nmNhvrZU5",
    "HFqU5x63VTqvQss8hp11i4wVV8bD44PvwucfZ2bU7gRe",
    "Cw8CFyM9FkoMi7K7Crf6HNQqf4uEMzpKw6QNghXLvLkY",
    "ADaUMid9yfUytqMBgopwjb2DTLSokTSzL1zt6iGPaS49",
    "DfXygSm4jCyNCybVYYK6DwvWqjKee8pbDmJGcLWNDXjh",
    "ADuUkR4vqLUMWXxW9gh6D6L8pMSawimctcNZ5pGwDcEt",
    "DttWaMuVvTiduZRnguLF7jNxTgiMBZ1hyAumKUiL2KRL",
    "3AVi9Tg9Uo68tJfuvoKvqKNWKkC5wPdSSdeBnizKZ6jT",
]


@dataclass
class TipInfo:
    """Tip 信息"""

    percentile_25: float
    percentile_50: float
    percentile_75: float
    percentile_95: float
    percentile_99: float
    ema_50: float


class JitoClient:
    """
    Jito MEV Bundle 客户端

    功能:
    - 发送单笔交易 (带 MEV 保护)
    - 发送 Bundle (最多 5 笔交易原子执行)
    - 查询 Bundle 状态
    - 获取 Tip 账户和建议金额
    """

    def __init__(
        self,
        endpoint: str = "mainnet",
        api_key: Optional[str] = None,
        timeout: float = 30.0,
    ):
        """
        初始化 Jito 客户端

        Args:
            endpoint: 端点名称或完整 URL
            api_key: 可选的 API key (UUID)，用于提升速率限制
            timeout: 请求超时时间
        """
        if endpoint in JITO_ENDPOINTS:
            self.base_url = JITO_ENDPOINTS[endpoint]
        else:
            self.base_url = endpoint

        self.api_key = api_key
        self.timeout = timeout
        self._request_id = 0

    def _get_headers(self) -> Dict[str, str]:
        """获取请求头"""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-jito-auth"] = self.api_key
        return headers

    def _next_id(self) -> int:
        """生成请求 ID"""
        self._request_id += 1
        return self._request_id

    async def _rpc_call(
        self, method: str, params: List[Any], path: str = "/api/v1/bundles"
    ) -> Dict[str, Any]:
        """
        发送 JSON-RPC 请求

        Args:
            method: RPC 方法名
            params: 参数列表
            path: API 路径

        Returns:
            RPC 响应
        """
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
            "params": params,
        }

        url = f"{self.base_url}{path}"

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                url,
                headers=self._get_headers(),
                json=payload,
            )
            response.raise_for_status()
            result = response.json()

            if "error" in result:
                raise Exception(f"RPC Error: {result['error']}")

            return result

    # ==================== Tip 相关 API ====================

    async def get_tip_accounts(self) -> List[str]:
        """
        获取 Jito tip 账户列表

        建议随机选择一个账户以减少竞争

        Returns:
            Tip 账户地址列表
        """
        result = await self._rpc_call("getTipAccounts", [])
        return result.get("result", TIP_ACCOUNTS)

    def get_random_tip_account(self) -> str:
        """随机获取一个 tip 账户"""
        return random.choice(TIP_ACCOUNTS)

    async def get_tip_floor(self) -> TipInfo:
        """
        获取当前 tip 价格信息

        Returns:
            TipInfo 包含各百分位的 tip 金额（单位: SOL）
        """
        url = "https://bundles.jito.wtf/api/v1/bundles/tip_floor"

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(url)
            response.raise_for_status()
            data = response.json()

            if isinstance(data, list) and len(data) > 0:
                tip_data = data[0]
                return TipInfo(
                    percentile_25=tip_data.get("landed_tips_25th_percentile", 0),
                    percentile_50=tip_data.get("landed_tips_50th_percentile", 0),
                    percentile_75=tip_data.get("landed_tips_75th_percentile", 0),
                    percentile_95=tip_data.get("landed_tips_95th_percentile", 0),
                    percentile_99=tip_data.get("landed_tips_99th_percentile", 0),
                    ema_50=tip_data.get("ema_landed_tips_50th_percentile", 0),
                )
            raise Exception("Failed to get tip floor")

    # ==================== 交易发送 API ====================

    async def send_transaction(
        self,
        signed_tx: bytes,
        encoding: str = "base64",
        bundle_only: bool = False,
    ) -> str:
        """
        发送单笔交易（带 MEV 保护）

        这个方法会将交易直接转发给验证者，提供 MEV 保护。

        Args:
            signed_tx: 已签名的交易字节
            encoding: 编码方式 ("base64" 推荐, "base58" 已废弃)
            bundle_only: True 则只作为单交易 bundle 发送（提供回滚保护）

        Returns:
            交易签名
        """
        if encoding == "base64":
            tx_str = base64.b64encode(signed_tx).decode("utf-8")
        else:
            tx_str = base58.b58encode(signed_tx).decode("utf-8")

        params = [tx_str, {"encoding": encoding}]

        path = "/api/v1/transactions"
        if bundle_only:
            path += "?bundleOnly=true"

        result = await self._rpc_call("sendTransaction", params, path)
        return result.get("result")

    async def send_bundle(
        self,
        signed_txs: List[bytes],
        encoding: str = "base64",
    ) -> str:
        """
        发送 Bundle（最多 5 笔交易）

        Bundle 特性:
        - 原子执行：全部成功或全部失败
        - 顺序执行：按列表顺序执行
        - 需要 tip：最后一笔交易需包含给 tip 账户的转账

        Args:
            signed_txs: 已签名交易列表（最多 5 笔）
            encoding: 编码方式

        Returns:
            Bundle ID (用于查询状态)
        """
        if len(signed_txs) > 5:
            raise ValueError("Bundle 最多包含 5 笔交易")

        if encoding == "base64":
            tx_strs = [base64.b64encode(tx).decode("utf-8") for tx in signed_txs]
        else:
            tx_strs = [base58.b58encode(tx).decode("utf-8") for tx in signed_txs]

        params = [tx_strs, {"encoding": encoding}]
        result = await self._rpc_call("sendBundle", params)
        return result.get("result")

    # ==================== 状态查询 API ====================

    async def get_bundle_statuses(self, bundle_ids: List[str]) -> Dict[str, Any]:
        """
        查询 Bundle 状态

        Args:
            bundle_ids: Bundle ID 列表（最多 5 个）

        Returns:
            状态信息字典
        """
        if len(bundle_ids) > 5:
            raise ValueError("最多查询 5 个 bundle")

        result = await self._rpc_call("getBundleStatuses", [bundle_ids])
        return result.get("result")

    async def get_inflight_bundle_statuses(
        self, bundle_ids: List[str]
    ) -> Dict[str, Any]:
        """
        查询正在处理中的 Bundle 状态（5 分钟内）

        状态说明:
        - Invalid: Bundle 不在系统中
        - Pending: 等待处理
        - Failed: 所有区域都标记为失败
        - Landed: 已上链

        Args:
            bundle_ids: Bundle ID 列表（最多 5 个）

        Returns:
            状态信息字典
        """
        if len(bundle_ids) > 5:
            raise ValueError("最多查询 5 个 bundle")

        result = await self._rpc_call("getInflightBundleStatuses", [bundle_ids])
        return result.get("result")


class JitoSyncClient:
    """同步版本的 Jito 客户端（便于简单使用）"""

    def __init__(self, endpoint: str = "mainnet", api_key: Optional[str] = None):
        self._async_client = JitoClient(endpoint, api_key)

    def _run(self, coro):
        """运行协程"""
        return asyncio.get_event_loop().run_until_complete(coro)

    def get_tip_accounts(self) -> List[str]:
        return self._run(self._async_client.get_tip_accounts())

    def get_tip_floor(self) -> TipInfo:
        return self._run(self._async_client.get_tip_floor())

    def get_random_tip_account(self) -> str:
        return self._async_client.get_random_tip_account()

    def send_transaction(self, signed_tx: bytes, bundle_only: bool = False) -> str:
        return self._run(
            self._async_client.send_transaction(signed_tx, bundle_only=bundle_only)
        )

    def send_bundle(self, signed_txs: List[bytes]) -> str:
        return self._run(self._async_client.send_bundle(signed_txs))

    def get_bundle_statuses(self, bundle_ids: List[str]) -> Dict[str, Any]:
        return self._run(self._async_client.get_bundle_statuses(bundle_ids))

    def get_inflight_bundle_statuses(self, bundle_ids: List[str]) -> Dict[str, Any]:
        return self._run(self._async_client.get_inflight_bundle_statuses(bundle_ids))


# ==================== 使用示例 ====================


async def example_get_tip_info():
    """示例：获取 Tip 信息"""
    client = JitoClient("mainnet")

    # 获取 tip 账户
    print("📋 Tip 账户列表:")
    accounts = await client.get_tip_accounts()
    for acc in accounts:
        print(f"  - {acc}")

    # 获取当前 tip 价格
    print("\n💰 当前 Tip 价格 (SOL):")
    tip_info = await client.get_tip_floor()
    print(f"  25th percentile: {tip_info.percentile_25:.6f}")
    print(f"  50th percentile: {tip_info.percentile_50:.6f}")
    print(f"  75th percentile: {tip_info.percentile_75:.6f}")
    print(f"  95th percentile: {tip_info.percentile_95:.6f}")
    print(f"  EMA 50th:        {tip_info.ema_50:.6f}")

    # 随机选择一个 tip 账户
    random_tip = client.get_random_tip_account()
    print(f"\n🎲 随机 Tip 账户: {random_tip}")


async def example_send_bundle_flow():
    """
    示例：发送 Bundle 的完整流程

    注意：这只是演示流程，实际使用需要:
    1. 配置真实的私钥
    2. 构建真实的交易（包括 tip 转账）
    3. 正确签名
    """
    print("\n" + "=" * 60)
    print("📦 Bundle 发送流程示例 (伪代码)")
    print("=" * 60)

    code_example = """
# 1. 初始化客户端和钱包
from solders.keypair import Keypair
from solders.transaction import Transaction
from solana.rpc.async_api import AsyncClient

client = JitoClient("mainnet")
wallet = Keypair.from_seed(bytes([...]))  # 你的私钥

# 2. 获取当前 tip 价格
tip_info = await client.get_tip_floor()
tip_amount = int(tip_info.percentile_75 * 1e9)  # 转为 lamports

# 3. 获取随机 tip 账户
tip_account = client.get_random_tip_account()

# 4. 构建你的交易（例如：套利交易）
# tx1: 在 DEX A 买入
# tx2: 在 DEX B 卖出
# tx3: tip 转账（必须包含！）

from solders.system_program import TransferParams, transfer
tip_ix = transfer(TransferParams(
    from_pubkey=wallet.pubkey(),
    to_pubkey=Pubkey.from_string(tip_account),
    lamports=tip_amount,
))

# 5. 签名并发送 bundle
signed_txs = [
    sign_transaction(tx1, wallet),
    sign_transaction(tx2, wallet),
    sign_transaction(tx3_with_tip, wallet),
]

bundle_id = await client.send_bundle(signed_txs)
print(f"Bundle 已提交: {bundle_id}")

# 6. 查询状态
import asyncio
for i in range(10):
    await asyncio.sleep(2)
    status = await client.get_inflight_bundle_statuses([bundle_id])
    print(f"状态: {status}")
    if status and status.get("value"):
        bundle_status = status["value"][0]["status"]
        if bundle_status == "Landed":
            print("✅ Bundle 已上链!")
            break
        elif bundle_status == "Failed":
            print("❌ Bundle 失败")
            break
"""
    print(code_example)


async def main():
    """主函数 - 运行示例"""
    print("=" * 60)
    print("🚀 Jito MEV Bundle 客户端示例")
    print("=" * 60)

    try:
        # 示例 1: 获取 Tip 信息
        await example_get_tip_info()

        # 示例 2: 展示发送流程
        await example_send_bundle_flow()

    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
