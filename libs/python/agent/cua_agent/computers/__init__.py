"""
Computer handler factory and interface definitions.

This module provides a factory function to create computer handlers from different
computer interface types, supporting both the ComputerHandler protocol and the
Computer library interface.
"""

from typing import Any, cast

__all__ = [
    "AsyncComputerHandler",
    "CustomComputerHandler",
    "SandboxComputerHandler",
    "is_agent_computer",
    "make_computer_handler",
]

cuaComputer: type[Any] | None = None
cuaComputerHandler: type[Any] | None = None

try:
    from computer import Computer as _cuaComputer

    from .cua import cuaComputerHandler as _cuaComputerHandler

    cuaComputer = _cuaComputer
    cuaComputerHandler = _cuaComputerHandler
except ImportError:
    pass

cuaSandbox: type[Any] | None = None

try:
    from cua_sandbox import Sandbox as _cuaSandbox

    cuaSandbox = _cuaSandbox
except ImportError:
    try:
        from cua_sandbox.sandbox import Sandbox as _cuaSandbox

        cuaSandbox = _cuaSandbox
    except ImportError:
        pass

cuaLocalhost: type[Any] | None = None

try:
    from cua_sandbox import Localhost as _cuaLocalhost

    cuaLocalhost = _cuaLocalhost
except ImportError:
    try:
        from cua_sandbox.localhost import Localhost as _cuaLocalhost

        cuaLocalhost = _cuaLocalhost
    except ImportError:
        pass

from .base import AsyncComputerHandler
from .custom import CustomComputerHandler
from .sandbox import SandboxComputerHandler


def is_agent_computer(computer: object) -> bool:
    """Check if the given computer is a ComputerHandler or Cua Computer."""
    return (
        isinstance(computer, AsyncComputerHandler)
        or (cuaComputer is not None and isinstance(computer, cuaComputer))
        or (cuaSandbox is not None and isinstance(computer, cuaSandbox))
        or (cuaLocalhost is not None and isinstance(computer, cuaLocalhost))
        or (isinstance(computer, dict))
    )  # and "screenshot" in computer)


async def make_computer_handler(computer: object) -> AsyncComputerHandler:
    """
    Create a computer handler from a computer interface.

    Args:
        computer: Either a ComputerHandler instance, Computer instance,
                  Sandbox instance, or dict of functions

    Returns:
        ComputerHandler: A computer handler instance

    Raises:
        ValueError: If the computer type is not supported
    """
    if isinstance(computer, AsyncComputerHandler):
        return computer
    if (
        cuaComputer is not None
        and cuaComputerHandler is not None
        and isinstance(computer, cuaComputer)
    ):
        computer_handler = cast(AsyncComputerHandler, cuaComputerHandler(computer))
        await cast(Any, computer_handler)._initialize()
        return computer_handler
    if cuaSandbox is not None and isinstance(computer, cuaSandbox):
        return SandboxComputerHandler(computer)
    if cuaLocalhost is not None and isinstance(computer, cuaLocalhost):
        return SandboxComputerHandler(computer)
    if isinstance(computer, dict):
        return CustomComputerHandler(computer)
    raise ValueError(f"Unsupported computer type: {type(computer)}")
