#!/usr/bin/env python3
"""
Solana交易监控流程演示
展示从地址到交易详情的完整流程
"""

import asyncio
import aiohttp
import json
from typing import List, Dict, Optional


class SolanaTransactionFlowDemo:
    def __init__(
        self,
        rpc_url: str = "https://api.mainnet-beta.solana.com",
        proxy_url: str = "http://127.0.0.1:7890",
    ):
        self.rpc_url = rpc_url
        self.proxy_url = proxy_url

    async def demo_complete_flow(self, address: str):
        """演示完整的监控流程"""
        print(f"🔍 开始监控地址: {address}")
        print("=" * 60)

        # 步骤1: 获取地址的最新交易签名
        print("📋 步骤1: 获取交易签名列表")
        signatures = await self.get_signatures_for_address(address)
        print(f"找到 {len(signatures)} 个交易签名")

        if signatures:
            # 取第一个签名作为示例
            signature = signatures[0]
            print(f"示例签名: {signature}")
            print()

            # 步骤2: 通过签名获取完整交易详情
            print("📄 步骤2: 获取完整交易详情")
            transaction = await self.get_transaction(signature)

            if transaction:
                # 步骤3: 解析交易数据
                print("🔍 步骤3: 解析交易数据")
                self.parse_transaction(transaction)
            else:
                print("❌ 无法获取交易详情")
        else:
            print("❌ 没有找到交易签名")

    async def get_signatures_for_address(
        self, address: str, limit: int = 5
    ) -> List[str]:
        """获取地址的交易签名列表"""
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "getSignaturesForAddress",
            "params": [address, {"limit": limit}],
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(
                self.rpc_url, json=payload, proxy=self.proxy_url
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    if "result" in data:
                        return [sig["signature"] for sig in data["result"]]
                return []

    async def get_transaction(self, signature: str) -> Optional[Dict]:
        """通过签名获取完整交易详情"""
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "getTransaction",
            "params": [
                signature,
                {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 0},
            ],
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(
                self.rpc_url, json=payload, proxy=self.proxy_url
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    if "result" in data and data["result"]:
                        return data["result"]
                return None

    def parse_transaction(self, transaction: Dict):
        """解析交易数据"""
        print("📊 交易数据结构分析:")
        print("-" * 40)

        # 基本信息
        slot = transaction.get("slot")
        print(f"区块槽位: {slot}")

        # 交易信息
        tx_data = transaction.get("transaction", {})
        signatures = tx_data.get("signatures", [])
        print(f"交易签名: {signatures[0] if signatures else 'N/A'}")

        # 账户密钥
        message = tx_data.get("message", {})
        account_keys = message.get("accountKeys", [])
        print(f"涉及账户数量: {len(account_keys)}")

        # 显示前几个账户
        print("主要账户:")
        for i, account in enumerate(account_keys[:5]):
            pubkey = account.get("pubkey", "")
            signer = account.get("signer", False)
            writable = account.get("writable", False)
            print(
                f"  {i}: {pubkey[:8]}...{pubkey[-8:]} (签名者: {signer}, 可写: {writable})"
            )

        # 指令信息
        instructions = message.get("instructions", [])
        print(f"指令数量: {len(instructions)}")

        # 显示指令详情
        print("指令详情:")
        for i, instruction in enumerate(instructions[:3]):
            program_id = instruction.get("programId", "")
            accounts = instruction.get("accounts", [])
            print(
                f"  指令 {i}: 程序 {program_id[:8]}...{program_id[-8:]} (账户: {len(accounts)})"
            )

        # 元数据
        meta = transaction.get("meta", {})
        fee = meta.get("fee", 0)
        err = meta.get("err")
        print(f"交易费用: {fee / 1e9:.6f} SOL")
        print(f"交易状态: {'成功' if err is None else '失败'}")

        # 余额变化
        pre_balances = meta.get("preBalances", [])
        post_balances = meta.get("postBalances", [])
        if pre_balances and post_balances:
            sol_change = (post_balances[0] - pre_balances[0]) / 1e9
            print(f"SOL余额变化: {sol_change:+.6f} SOL")

        # 代币余额变化
        pre_token_balances = meta.get("preTokenBalances", [])
        post_token_balances = meta.get("postTokenBalances", [])
        print(
            f"代币余额变化: {len(post_token_balances) - len(pre_token_balances)} 个代币"
        )

        # 检查是否包含DEX程序
        dex_programs = [
            "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4",  # Jupiter
            "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P",  # Pump.fun
            "675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8",  # Raydium
            "9xQeWvG816bUx9EPa2uD3D6vE6k1tF5o5jH1FVLtZL6t",  # Serum
            "C6oFsE8nXRDThzrMEQ5LXP6jh8A6A6b9uGgxWh5K5jAy",  # Orca
            "SwaPpUoQeZk3bK6Q1r6uJ7y6bXGkz5Q7F5Qk5Qk5Qk5",  # Orca Swap (旧)
            "Saberq5bG9h9NP7VDaRhfvsRrHBpjz2uVH54camz1G",  # Saber
            "DeMMaKk5Qk5Qk5Qk5Qk5Qk5Qk5Qk5Qk5Qk5Qk5Qk5Qk",  # Meteora
            "ALRZtGzQpV5FRCGDpa2BkLomPvKgJo6vvArkH5vWXXPX",  # Lifinity
            "5quB8zpTUN324j6nUdfHThgVwVFvBBusfvEvF4LmSpa7",  # Phoenix
            "DqQeWvG816bUx9EPa2uD3D6vE6k1tF5o5jH1FVLtZL6t",  # OpenBook
        ]

        account_keys_str = [acc.get("pubkey", "") for acc in account_keys]
        found_dex = [dex for dex in dex_programs if dex in account_keys_str]

        if found_dex:
            print(f"🎯 发现DEX交易: {found_dex}")
        else:
            print("❌ 未发现DEX交易")


async def main():
    """主函数"""
    demo = SolanaTransactionFlowDemo()

    # 使用一个实际的聪明钱地址
    smart_money_address = "HrSn9RNzohs43msGuvwTWKsNFj2Ez2o9jinbQTQNfVHa"

    try:
        await demo.demo_complete_flow(smart_money_address)
    except Exception as e:
        print(f"❌ 演示过程中出现错误: {e}")


if __name__ == "__main__":
    asyncio.run(main())
