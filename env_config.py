"""
Polymarket environment configuration management
使用python-dotenv加载.env文件中的环境变量
"""

import os


def load_env():
    """
    Load environment variables from .env file
    如果.env文件不存在，将使用默认值或系统环境变量
    """
    try:
        from dotenv import load_dotenv

        env_path = ".env"
        load_dotenv(env_path)
        print(f"✅ Loaded environment from {env_path}")
    except ImportError:
        print(
            "💡 python-dotenv not installed. Using system environment variables only."
        )
    except Exception as e:
        print(f"⚠️  Could not load .env file: {e}")


# Load environment variables
load_env()

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")

PRIVATE_KEY = os.getenv("PRIVATE_KEY")
POLY_PRIVATE_KEY = os.getenv("POLY_PRIVATE_KEY")

PROXY_ADDRESS = os.getenv("PROXY_ADDRESS")

# Polymarket API Configuration
API_KEY = os.getenv("API_KEY")
API_SECRET = os.getenv("API_SECRET")
API_PASSPHRASE = os.getenv("API_PASSPHRASE")

BINANCE_API_KEY = os.getenv("BINANCE_API_KEY")
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET")
