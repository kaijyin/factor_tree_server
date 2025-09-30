import os
from web3 import Web3
from eth_account import Account
import time
from env_config import PRIVATE_KEY

# ==== Basic Config ====
rpc_url = "https://polygon-rpc.com"  # Polygon rpc url
private_key = PRIVATE_KEY

# Initialize Web3
w3 = Web3(Web3.HTTPProvider(rpc_url))

# Create account from private key
account = Account.from_key(private_key)
print(f"🔑 Using account: {account.address}")

# ==== ABI ====
erc20_abi = [
    {
        "inputs": [
            {"internalType": "address", "name": "spender", "type": "address"},
            {"internalType": "uint256", "name": "value", "type": "uint256"},
        ],
        "name": "approve",
        "outputs": [{"internalType": "bool", "name": "", "type": "bool"}],
        "stateMutability": "nonpayable",
        "type": "function",
    }
]

erc1155_abi = [
    {
        "inputs": [
            {"internalType": "address", "name": "operator", "type": "address"},
            {"internalType": "bool", "name": "approved", "type": "bool"},
        ],
        "name": "setApprovalForAll",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    }
]

# ==== Contract Addresses ====
usdc = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"
ctf = "0x4D97DCd97eC945f40cF65F87097ACe5EA0476045"

targets = [
    "0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E",  # CTF Exchange
    "0xC5d563A36AE78145C45a50134d48A1215220f80a",  # Neg Risk CTF Exchange
    "0xd91E80cF2E7be2e162c6513ceD06f1dD0dA35296",  # Neg Risk Adapter
]

# Maximum uint256 value
MAX_UINT256 = 2**256 - 1


def send_transaction(contract, function_name, args, account, w3):
    """Helper function to send a transaction"""
    # Get current gas price and increase it significantly for replacement
    current_gas_price = w3.eth.gas_price
    # Use 200% of current gas price to ensure replacement goes through
    boosted_gas_price = int(current_gas_price * 2.0)

    # Get nonce including pending transactions
    nonce = w3.eth.get_transaction_count(account.address, "pending")

    print(f"📊 Gas price: {w3.from_wei(boosted_gas_price, 'gwei'):.2f} Gwei")
    print(f"📊 Using nonce: {nonce}")

    # Build transaction
    transaction = contract.functions[function_name](*args).build_transaction(
        {
            "from": account.address,
            "nonce": nonce,
            "gas": 80000,  # Gas limit for approve transactions
            "gasPrice": boosted_gas_price,
        }
    )

    # Sign transaction
    signed_txn = account.sign_transaction(transaction)

    # Send transaction
    tx_hash = w3.eth.send_raw_transaction(signed_txn.raw_transaction)

    # Wait for transaction receipt
    tx_receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

    return tx_receipt


def check_balance(account_address, w3):
    """Check account balance in MATIC"""
    balance_wei = w3.eth.get_balance(account_address)
    balance_matic = w3.from_wei(balance_wei, "ether")
    return balance_matic


def check_pending_transactions(account_address, w3):
    """Check for pending transactions"""
    confirmed_nonce = w3.eth.get_transaction_count(account_address, "latest")
    pending_nonce = w3.eth.get_transaction_count(account_address, "pending")

    pending_count = pending_nonce - confirmed_nonce
    if pending_count > 0:
        print(f"⚠️  Warning: {pending_count} pending transaction(s) detected")
        print(f"📊 Confirmed nonce: {confirmed_nonce}, Pending nonce: {pending_nonce}")
        return True
    return False


def main():
    # Check account balance first
    balance = check_balance(account.address, w3)
    print(f"💰 Account balance: {balance:.6f} MATIC")

    if balance < 0.01:  # Need at least 0.01 MATIC for gas
        print("❌ Insufficient MATIC balance for gas fees!")
        print(f"📋 Please send at least 0.05 MATIC to: {account.address}")
        print("🌐 Network: Polygon (MATIC)")
        return

    # Check for pending transactions
    has_pending = check_pending_transactions(account.address, w3)
    if has_pending:
        print(
            "💡 Tip: Wait for pending transactions to confirm, or use higher gas price"
        )
        time.sleep(5)  # Brief pause

    # Create contract instances
    usdc_contract = w3.eth.contract(address=usdc, abi=erc20_abi)
    ctf_contract = w3.eth.contract(address=ctf, abi=erc1155_abi)

    for target in targets:
        print(f"🔑 Granting approvals to {target}...")

        try:
            # --- 1. ERC20 approve ---
            print("📝 Sending USDC approve transaction...")
            approve_receipt = send_transaction(
                usdc_contract, "approve", [target, MAX_UINT256], account, w3
            )
            print(f"✅ USDC approve tx: {approve_receipt['transactionHash'].hex()}")

            # Small delay between transactions
            time.sleep(2)

            # --- 2. ERC1155 setApprovalForAll ---
            print("📝 Sending CTF setApprovalForAll transaction...")
            set_approval_receipt = send_transaction(
                ctf_contract, "setApprovalForAll", [target, True], account, w3
            )
            print(
                f"✅ CTF setApproval tx: {set_approval_receipt['transactionHash'].hex()}"
            )

            # Small delay between targets
            time.sleep(2)

        except Exception as e:
            print(f"❌ Error processing target {target}: {e}")
            continue

    print("🎉 All approvals completed!")


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"❌ Error: {err}")
