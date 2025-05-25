# factor_tree_py.pyi
from typing import Dict, List, Optional, Union, Any
import numpy as np
from numpy.typing import NDArray

class InitArgs:
    """Initialization arguments for FactorTree."""

    nstock: int
    """Number of stocks to process."""

    batch_per_day: int
    """Number of batches per day."""

    def __init__(self, nstock: int = 0, batch_per_day: int = 0) -> None: ...

class FactorTree:
    """Factor calculation tree for financial time series data."""

    def __init__(
        self, nstock_or_args: Union[int, InitArgs], expression: Optional[str] = None
    ) -> None: ...
    @staticmethod
    def parse_expression(expression: str) -> str:
        """
        Parse an expression and return its standardized form.

        Args:
            expression: Factor expression string.

        Returns:
            Standardized expression string.
        """

    @staticmethod
    def get_input_names(expression: str) -> List[str]:
        """
        Get names of input variables used in an expression.

        Args:
            expression: Factor expression string.

        Returns:
            List of input variable names without @ prefix.
        """

    def create_tree(self, expression: str) -> None:
        """
        Create a calculation tree from the given expression.

        Args:
            expression: Factor expression string.
                        Example: "ts_mean(@open, 5)"
        """

    def update(self, data: Dict[str, NDArray[np.float64]]) -> NDArray[np.float64]:
        """
        Update calculation with new data and return results.

        Args:
            data: Dictionary of input data.
                 Keys are data names (without @ prefix),
                 Values are numpy arrays of shape (nstock,).

        Returns:
            Numpy array of shape (nstock,) containing calculation results.
        """

    def to_string(self) -> str:
        """Get string representation of the calculation tree."""

    def on_day_begin(self) -> None:
        """Signal the beginning of a trading day."""

    def on_day_end(self) -> None:
        """Signal the end of a trading day."""

    def save_checkpoint(self, filename: str) -> None:
        """Save the current state to a checkpoint file."""

    def load_checkpoint(self, filename: str) -> None:
        """Load state from a checkpoint file."""
