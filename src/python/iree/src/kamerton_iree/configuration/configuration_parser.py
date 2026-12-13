"""Shared backend-free authenticated configuration parser; no python_iree wire dialect."""

from kamerton_canonical.configuration import parse_configuration
from kamerton_canonical.configuration.records import CONFIGURATION_CONTRACT_ID

__all__ = ["CONFIGURATION_CONTRACT_ID", "parse_configuration"]
