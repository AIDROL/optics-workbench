"""Atomic, agent-callable gateway over the synthetic optics workbench.

Everything this package returns is a simulation: ``source`` is ``algorithm_v1``,
``physical_verified`` is false, and no tool can sign a human approval.
"""

from .gateway import Gateway

__all__ = ["Gateway"]
