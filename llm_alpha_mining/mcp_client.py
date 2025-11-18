"""MCP client for evaluating factors."""

import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


class MCPClient:
    """Client to evaluate factors by directly calling the evaluation function."""

    def evaluate_factor(self, expression: str, reason: str) -> Dict[str, Any]:
        """
        Evaluate a factor by calling MCP server.

        Args:
            expression: Factor expression
            reason: Factor reasoning/description

        Returns:
            Dictionary containing backtest results
        """
        logger.info(
            f"Calling MCP server to evaluate factor: {expression} reason: {reason}"
        )

        try:
            # Import the evaluation function directly
            # This is more reliable than calling through subprocess
            from feature_bt_cs import evaluate_cs_factor
            import config

            reason = reason + " [llm_alpha_mining v2.0]"
            start_month = "202401"
            end_month = "202412"
            fee_rate = 0.0000
            seg_num = 10
            delay_month = 3

            ret_frequency = "15m"
            frequency = "5m"
            symbol_file_path = config.binance_symbols_file_path
            result = evaluate_cs_factor(
                expression=expression,
                reason=reason,
                symbols_file_path=symbol_file_path,
                start_month=start_month,
                end_month=end_month,
                frequency=frequency,
                ret_frequency=ret_frequency,
                fee_rate=fee_rate,
                seg_num=seg_num,
                append_symbols=False,
                delay_month=delay_month,
                parallel=True,
                if_draw=False,
                force_bt=True,
            )

            return result

        except Exception as e:
            logger.error(f"MCP evaluation failed: {e}")
            return {"error": str(e)}
