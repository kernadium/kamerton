"""Public `./kamerton bench run-benchmark` coordinator package."""

from .cli import register_benchmark_campaign_command
from .coordinator import CampaignHooks, CampaignOptions, run_benchmark_campaign
from .selection import CampaignRoute, discover_all_benchmark_routes, select_campaign_routes

__all__ = [
    "CampaignHooks",
    "CampaignOptions",
    "CampaignRoute",
    "discover_all_benchmark_routes",
    "register_benchmark_campaign_command",
    "run_benchmark_campaign",
    "select_campaign_routes",
]
