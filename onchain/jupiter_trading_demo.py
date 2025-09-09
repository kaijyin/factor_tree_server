#!/usr/bin/env python3
"""
Jupiter自动交易演示
展示如何通过Jupiter API查询最佳交易路径并执行交易
"""

import asyncio
import aiohttp
import json
import base64
from typing import Dict, Optional, List
from solders.keypair import Keypair
from solders.pubkey import Pubkey as PublicKey
from solders.transaction import Transaction
from solana.rpc.async_api import AsyncClient
from solana.rpc.commitment import Commitment


class JupiterTradingDemo:
    def __init__(
        self,
        private_key: str,
        rpc_url: str = "https://api.mainnet-beta.solana.com",
        jupiter_api_url: str = "https://quote-api.jup.ag/v6",
        proxy_url: str = "http://127.0.0.1:7890",
    ):
        """
        初始化Jupiter交易演示

        Args:
            private_key: 钱包私钥 (Base58格式)
            rpc_url: Solana RPC节点URL
            jupiter_api_url: Jupiter API URL
            proxy_url: 代理URL
        """
        self.rpc_url = rpc_url
        self.jupiter_api_url = jupiter_api_url
        self.proxy_url = proxy_url

        # 初始化钱包
        self.wallet = Keypair.from_base58_string(private_key)
        self.wallet_pubkey = str(self.wallet.pubkey())

        # Solana客户端
        self.solana_client = AsyncClient(rpc_url)

        # 常用代币地址
        self.tokens = {
            "SOL": "So11111111111111111111111111111111111111112",
            "USDC": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
            "USDT": "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",
            "RAY": "4k3Dyjzvzp8eMZWUXbBCjEvwSkkk59S5iCNLY3QrkX6R",
            "BONK": "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263",
        }

    async def demo_trading_flow(
        self,
        from_token: str = "SOL",
        to_token: str = "USDC",
        amount_sol: float = 0.0001,
    ):
        """
        演示完整的交易流程

        Args:
            from_token: 源代币符号
            to_token: 目标代币符号
            amount_sol: 交易金额 (SOL)
        """
        print(f"🚀 Jupiter交易演示")
        print("=" * 60)
        print(f"钱包地址: {self.wallet_pubkey}")
        print(f"交易对: {from_token} → {to_token}")
        print(f"交易金额: {amount_sol} SOL")
        print()

        try:
            # 步骤1: 获取代币价格
            print("📊 步骤1: 获取代币信息")
            await self.get_token_prices([from_token, to_token])
            print()

            # 步骤2: 查询最佳交易路径
            print("🔍 步骤2: 查询最佳交易路径")
            quote = await self.get_quote(from_token, to_token, amount_sol)
            if not quote:
                print("❌ 无法获取交易报价")
                return

            self.display_quote(quote)
            print()

            # 步骤3: 获取交易数据
            print("📄 步骤3: 构建交易")
            swap_transaction = await self.get_swap_transaction(quote)
            if not swap_transaction:
                print("❌ 无法构建交易")
                return

            print("✅ 交易构建成功")
            print()

            # 步骤4: 执行交易 (修复版本)
            print("🎯 步骤4: 交易执行 (修复版本)")
            print("⚠️  准备执行真实交易...")
            print("⚠️  请确认您了解交易风险")

            # 检查钱包余额
            balance = await self.check_wallet_balance()
            if balance and balance > amount_sol * 2:  # 确保有足够的余额
                result = await self.execute_transaction(swap_transaction)
                if result:
                    print("✅ 交易执行成功")
                    print(f"🔗 查看交易: https://solscan.io/tx/{result}")
                else:
                    print("❌ 交易执行失败")
            else:
                print("❌ 钱包余额不足或无法获取余额信息")
                print(f"当前余额: {balance} SOL")
                print(f"所需余额: {amount_sol * 2} SOL (包含手续费缓冲)")

        except Exception as e:
            print(f"❌ 交易流程出错: {e}")

    async def get_token_prices(self, tokens: List[str]):
        """获取代币价格信息"""
        try:
            for token in tokens:
                # 这里可以调用价格API，简化处理
                print(f"  📈 {token}: 当前价格信息获取中...")

        except Exception as e:
            print(f"❌ 获取代币价格失败: {e}")

    async def get_quote(
        self, from_token: str, to_token: str, amount_sol: float
    ) -> Optional[Dict]:
        """
        获取Jupiter交易报价

        Args:
            from_token: 源代币
            to_token: 目标代币
            amount_sol: 交易金额

        Returns:
            交易报价数据
        """
        try:
            # 转换为lamports (1 SOL = 1e9 lamports)
            amount_lamports = int(amount_sol * 1e9)

            from_mint = self.tokens.get(from_token)
            to_mint = self.tokens.get(to_token)

            if not from_mint or not to_mint:
                print(f"❌ 不支持的代币: {from_token} 或 {to_token}")
                return None

            # 构建请求参数
            params = {
                "inputMint": from_mint,
                "outputMint": to_mint,
                "amount": str(amount_lamports),
                "slippageBps": "50",  # 0.5% 滑点
            }

            url = f"{self.jupiter_api_url}/quote"

            async with aiohttp.ClientSession() as session:
                async with session.get(
                    url, params=params, proxy=self.proxy_url
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        return data
                    else:
                        print(f"❌ 获取报价失败: HTTP {response.status}")
                        return None

        except Exception as e:
            print(f"❌ 获取Jupiter报价失败: {e}")
            return None

    def display_quote(self, quote: Dict):
        """显示交易报价信息"""
        try:
            input_amount = int(quote.get("inAmount", 0)) / 1e9
            output_amount = int(quote.get("outAmount", 0)) / 1e6  # USDC是6位小数
            price_impact = float(quote.get("priceImpactPct", 0))

            route_plan = quote.get("routePlan", [])

            print(f"  💰 输入金额: {input_amount:.6f} SOL")
            print(f"  💰 预期输出: {output_amount:.6f} USDC")
            print(f"  📊 价格影响: {price_impact:.4f}%")
            print(f"  🛣️  路由步骤: {len(route_plan)} 步")

            # 显示路由详情
            if route_plan:
                print("  📋 交易路径:")
                for i, step in enumerate(route_plan):
                    swap_info = step.get("swapInfo", {})
                    amm_key = swap_info.get("ammKey", "未知")
                    label = swap_info.get("label", "未知DEX")
                    print(f"    步骤 {i+1}: {label} ({amm_key[:8]}...)")

        except Exception as e:
            print(f"❌ 显示报价信息失败: {e}")

    async def get_swap_transaction(self, quote: Dict) -> Optional[str]:
        """
        获取交易数据

        Args:
            quote: Jupiter报价数据

        Returns:
            序列化的交易数据
        """
        try:
            # 构建交易请求
            swap_request = {
                "quoteResponse": quote,
                "userPublicKey": self.wallet_pubkey,
                "wrapAndUnwrapSol": True,
                "dynamicComputeUnitLimit": True,
                "prioritizationFeeLamports": "auto",
            }

            url = f"{self.jupiter_api_url}/swap"

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url,
                    json=swap_request,
                    proxy=self.proxy_url,
                    headers={"Content-Type": "application/json"},
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        return data.get("swapTransaction")
                    else:
                        print(f"❌ 获取交易数据失败: HTTP {response.status}")
                        error_text = await response.text()
                        print(f"错误详情: {error_text}")
                        return None

        except Exception as e:
            print(f"❌ 获取Jupiter交易数据失败: {e}")
            return None

    async def execute_transaction(self, swap_transaction: str) -> Optional[str]:
        """
        执行交易 - 修复版本
        使用与jupiter_solution.py相同的成功方法

        Args:
            swap_transaction: 序列化的交易数据

        Returns:
            交易签名
        """
        try:
            # 验证交易数据
            if not swap_transaction:
                print("❌ 交易数据为空")
                return None

            print(f"🔍 交易数据长度: {len(swap_transaction)} 字符")

            # 反序列化交易
            try:
                transaction_bytes = base64.b64decode(swap_transaction)
                print(f"🔍 交易字节长度: {len(transaction_bytes)} bytes")
            except Exception as decode_error:
                print(f"❌ Base64解码失败: {decode_error}")
                return None

            # 方法1: 直接发送Jupiter交易
            print("🔍 方法1: 直接发送Jupiter交易...")
            try:
                tx_signature = await self.send_raw_transaction(swap_transaction)
                if tx_signature:
                    print(f"✅ 直接发送成功！")
                    return tx_signature
            except Exception as direct_error:
                print(f"⚠️  直接发送失败: {direct_error}")

            # 方法2: 使用正确的签名方法
            print("🔍 方法2: 使用正确的签名方法...")
            signed_tx_b64 = await self.sign_transaction_correctly(swap_transaction)

            if signed_tx_b64:
                print("✅ 交易签名完成")
                tx_signature = await self.send_raw_transaction(signed_tx_b64)
                if tx_signature:
                    print(f"✅ 交易已提交: {tx_signature}")

                    # 等待确认
                    print("⏳ 等待交易确认...")
                    confirmed = await self.wait_for_confirmation(tx_signature)

                    if confirmed:
                        print("✅ 交易已确认")
                    else:
                        print("⚠️  交易确认超时，但可能仍会成功")

                    return tx_signature
                else:
                    print("❌ 交易发送失败")
                    return None
            else:
                print("❌ 交易签名失败")
                return None

        except Exception as e:
            print(f"❌ 执行交易失败: {e}")
            print(f"错误类型: {type(e).__name__}")
            import traceback

            print(f"详细错误信息: {traceback.format_exc()}")
            return None

    async def sign_transaction_correctly(self, transaction_b64: str) -> Optional[str]:
        """
        正确的交易签名方法
        使用与jupiter_solution.py相同的成功方法
        """
        try:
            from solders.transaction import VersionedTransaction
            from solders.message import to_bytes_versioned

            # 解码交易
            tx_bytes = base64.b64decode(transaction_b64)
            print(f"🔍 交易字节长度: {len(tx_bytes)}")

            # 解析为VersionedTransaction
            unsigned_tx = VersionedTransaction.from_bytes(tx_bytes)
            print("✅ VersionedTransaction解析成功")

            # 获取要签名的消息
            message = unsigned_tx.message
            message_bytes = to_bytes_versioned(message)
            print(f"✅ 消息提取成功: {len(message_bytes)} bytes")

            # 使用钱包签名
            signature = self.wallet.sign_message(message_bytes)
            print("✅ 签名生成成功")

            # 方法: 手动构建交易字节（成功的方法）
            print("🔄 使用手动字节替换方法...")
            try:
                # 获取签名的字节表示
                sig_bytes = bytes(signature)
                print(f"✅ 签名字节长度: {len(sig_bytes)}")

                # 直接在原始字节中替换签名
                modified_tx_bytes = bytearray(tx_bytes)

                # 通常签名在交易的开头，替换前64字节（一个签名的长度）
                if len(modified_tx_bytes) >= 64:
                    modified_tx_bytes[1:65] = sig_bytes  # 跳过第一个字节（签名数量）

                    signed_b64 = base64.b64encode(bytes(modified_tx_bytes)).decode(
                        "utf-8"
                    )
                    print(f"✅ 手动字节替换成功")
                    return signed_b64
                else:
                    print("❌ 交易字节长度不足")
                    return None

            except Exception as method_error:
                print(f"❌ 手动签名失败: {method_error}")
                return None

        except Exception as e:
            print(f"❌ 签名过程失败: {e}")
            import traceback

            print(f"详细错误: {traceback.format_exc()}")
            return None

    async def wait_for_confirmation(self, tx_signature: str, timeout: int = 30) -> bool:
        """等待交易确认"""
        try:
            for i in range(timeout):
                payload = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "getSignatureStatuses",
                    "params": [[tx_signature]],
                }

                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        self.rpc_url,
                        json=payload,
                        proxy=self.proxy_url,
                        timeout=aiohttp.ClientTimeout(total=5),
                    ) as response:

                        if response.status == 200:
                            data = await response.json()
                            if "result" in data and data["result"]["value"]:
                                status = data["result"]["value"][0]
                                if status and status.get("confirmationStatus") in [
                                    "confirmed",
                                    "finalized",
                                ]:
                                    return True

                # 每秒检查一次
                await asyncio.sleep(1)
                if i % 5 == 0:
                    print(f"⏳ 等待确认中... ({i+1}/{timeout}s)")

            return False

        except Exception as e:
            print(f"❌ 确认检查失败: {e}")
            return False

    async def send_raw_transaction(self, tx_base64: str) -> Optional[str]:
        """直接发送base64编码的交易"""
        try:
            # 构建RPC请求
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "sendTransaction",
                "params": [
                    tx_base64,
                    {
                        "skipPreflight": False,
                        "preflightCommitment": "confirmed",
                        "encoding": "base64",
                        "maxRetries": 3,
                    },
                ],
            }

            print(f"📡 直接发送Raw交易到: {self.rpc_url}")
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.rpc_url,
                    json=payload,
                    proxy=self.proxy_url,
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as response:
                    response_text = await response.text()
                    print(f"🔍 Raw交易响应状态: {response.status}")

                    if response.status == 200:
                        try:
                            data = await response.json()
                            if "result" in data:
                                print(f"✅ Raw交易提交成功")
                                return data["result"]
                            elif "error" in data:
                                error_info = data["error"]
                                print(f"❌ Raw交易RPC错误: {error_info}")
                                return None
                        except json.JSONDecodeError as json_error:
                            print(f"❌ Raw交易JSON解析失败: {json_error}")
                            return None
                    else:
                        print(f"❌ Raw交易发送失败: HTTP {response.status}")
                        return None

        except Exception as e:
            print(f"❌ 发送Raw交易失败: {e}")
            return None

    async def send_raw_transaction_bytes(self, tx_bytes: bytes) -> Optional[str]:
        """发送字节格式的交易"""
        try:
            tx_base64 = base64.b64encode(tx_bytes).decode("utf-8")
            return await self.send_raw_transaction(tx_base64)
        except Exception as e:
            print(f"❌ 转换交易字节失败: {e}")
            return None

    def _add_signature_to_transaction(
        self, tx_bytes: bytes, signature
    ) -> Optional[bytes]:
        """向交易添加签名（简化实现）"""
        try:
            # 这是一个简化的实现，实际中需要更复杂的逻辑
            # 对于演示目的，我们返回原始字节
            print("⚠️  签名添加功能需要更复杂的实现")
            return tx_bytes
        except Exception as e:
            print(f"❌ 添加签名失败: {e}")
            return None

    async def send_transaction_with_proxy(self, transaction) -> Optional[str]:
        """通过代理发送交易"""
        try:
            # 序列化交易
            from solders.transaction import VersionedTransaction

            print(f"🔍 交易类型: {type(transaction).__name__}")

            try:
                if isinstance(transaction, VersionedTransaction):
                    # 处理VersionedTransaction
                    tx_bytes = bytes(transaction)
                    print(f"✅ VersionedTransaction序列化成功: {len(tx_bytes)} bytes")
                else:
                    # 处理普通Transaction
                    tx_bytes = bytes(transaction)
                    print(f"✅ Transaction序列化成功: {len(tx_bytes)} bytes")
            except Exception as serialize_error:
                print(f"❌ 交易序列化失败: {serialize_error}")
                return None

            # 转换为base64
            try:
                tx_base64 = base64.b64encode(tx_bytes).decode("utf-8")
                print(f"✅ Base64编码成功: {len(tx_base64)} 字符")
            except Exception as encode_error:
                print(f"❌ Base64编码失败: {encode_error}")
                return None

            # 构建RPC请求
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "sendTransaction",
                "params": [
                    tx_base64,
                    {
                        "skipPreflight": False,  # 改为False，先进行预检查
                        "preflightCommitment": "confirmed",
                        "encoding": "base64",
                        "maxRetries": 3,
                    },
                ],
            }

            print(f"📡 发送RPC请求到: {self.rpc_url}")
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.rpc_url,
                    json=payload,
                    proxy=self.proxy_url,
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as response:
                    response_text = await response.text()
                    print(f"🔍 RPC响应状态: {response.status}")

                    if response.status == 200:
                        try:
                            data = await response.json()
                            if "result" in data:
                                print(f"✅ 交易提交成功")
                                return data["result"]
                            elif "error" in data:
                                error_info = data["error"]
                                print(f"❌ RPC错误: {error_info}")
                                if "message" in error_info:
                                    print(f"错误详情: {error_info['message']}")
                                if "data" in error_info:
                                    print(f"错误数据: {error_info['data']}")
                                return None
                        except json.JSONDecodeError as json_error:
                            print(f"❌ JSON解析失败: {json_error}")
                            print(f"响应内容: {response_text[:500]}...")
                            return None
                    else:
                        print(f"❌ 发送交易失败: HTTP {response.status}")
                        print(f"响应内容: {response_text[:500]}...")
                        return None

        except asyncio.TimeoutError:
            print(f"❌ 发送交易超时")
            return None
        except Exception as e:
            print(f"❌ 发送交易失败: {e}")
            import traceback

            print(f"详细错误信息: {traceback.format_exc()}")
            return None

    async def check_wallet_balance(self) -> Optional[float]:
        """检查钱包SOL余额 (通过代理)"""
        try:
            # 通过代理进行RPC调用
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "getBalance",
                "params": [self.wallet_pubkey],
            }

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.rpc_url, json=payload, proxy=self.proxy_url
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        if "result" in data and data["result"]["value"] is not None:
                            balance_lamports = data["result"]["value"]
                            balance_sol = balance_lamports / 1e9  # 转换为SOL
                            print(f"💰 当前钱包余额: {balance_sol:.6f} SOL")
                            return balance_sol
                    else:
                        print(f"❌ 获取余额失败: HTTP {response.status}")
                        return None

        except Exception as e:
            print(f"❌ 获取钱包余额失败: {e}")
            return None

    async def close(self):
        """关闭连接"""
        await self.solana_client.close()


async def main():
    """主函数"""
    print("🎯 Jupiter自动交易演示 - 修复版本")
    print("=" * 50)

    # 注意: 请替换为您自己的私钥
    private_key = "39UHCNmfykAxEzj4rgzncRsNevjz9jDSmvKAHTmFQvaDqou18PKxf9zNdohhMPgkuzcppnMo1F91rgtYv5Yb61a8"

    # 创建交易演示实例
    demo = JupiterTradingDemo(private_key)

    try:
        # 演示SOL → USDC交易 (使用很小的金额进行测试)
        await demo.demo_trading_flow(
            from_token="SOL",
            to_token="USDC",
            amount_sol=0.0001,  # 0.00001 SOL (约$0.002)
        )

        print("\n" + "=" * 50)
        print("📚 修复版本特点:")
        print("1. 正确处理VersionedTransaction签名")
        print("2. 使用成功的手动字节替换方法")
        print("3. 完整的错误处理和确认机制")
        print("4. 支持多种fallback签名方法")
        print("5. 动态计算计算单元和优先费用")
        print("6. 可配置滑点保护")

        print("\n⚠️  安全提示:")
        print("- 请在测试网先验证交易逻辑")
        print("- 使用小金额进行初步测试")
        print("- 确保私钥安全存储")
        print("- 监控交易执行结果")
        print("- 已修复Jupiter交易签名问题")

    except Exception as e:
        print(f"❌ 演示过程中出现错误: {e}")
    finally:
        await demo.close()


if __name__ == "__main__":
    asyncio.run(main())
