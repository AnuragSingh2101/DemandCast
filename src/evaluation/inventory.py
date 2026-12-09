"""
Prescriptive inventory planning utilities derived from demand forecasts.

Translates forecast accuracy (MAE/RMSE) and expected weekly demand into
actionable safety stock, reorder point, and service-level metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import norm


@dataclass(frozen=True)
class InventoryPlan:
    """Computed inventory policy metrics for a product category or SKU."""

    avg_weekly_demand: float
    forecast_mae: float
    lead_time_weeks: float
    service_level: float
    z_score: float
    demand_std_estimate: float
    safety_stock: float
    reorder_point: float
    cycle_stock: float


def compute_inventory_plan(
    avg_weekly_demand: float,
    forecast_mae: float,
    lead_time_weeks: float = 2.0,
    service_level: float = 0.95,
) -> InventoryPlan:
    """Compute safety stock and reorder point from forecast error.

    Uses the standard normal approximation ``sigma ≈ 1.25 * MAE`` for weekly
    forecast error and scales by ``sqrt(lead_time_weeks)``.

    Args:
        avg_weekly_demand: Expected weekly demand (units).
        forecast_mae: Mean Absolute Error of the forecasting model (units/week).
        lead_time_weeks: Replenishment lead time in weeks (must be > 0).
        service_level: Target cycle service level in (0.5, 0.9999).

    Returns:
        InventoryPlan with safety stock, reorder point, and cycle stock.
    """
    if avg_weekly_demand < 0:
        raise ValueError("avg_weekly_demand must be non-negative")
    if forecast_mae < 0:
        raise ValueError("forecast_mae must be non-negative")
    if lead_time_weeks <= 0:
        raise ValueError("lead_time_weeks must be positive")
    if not (0.5 < service_level < 1.0):
        raise ValueError("service_level must be strictly between 0.5 and 1.0")

    z_score = float(norm.ppf(service_level))
    # For normal errors, MAD/MAE ≈ sqrt(2/pi) * sigma -> sigma ≈ 1.2533 * MAE
    demand_std_estimate = 1.2533 * forecast_mae
    safety_stock = z_score * demand_std_estimate * math.sqrt(lead_time_weeks)
    cycle_stock = avg_weekly_demand * lead_time_weeks
    reorder_point = cycle_stock + safety_stock

    return InventoryPlan(
        avg_weekly_demand=round(avg_weekly_demand, 2),
        forecast_mae=round(forecast_mae, 2),
        lead_time_weeks=round(lead_time_weeks, 2),
        service_level=round(service_level, 4),
        z_score=round(z_score, 3),
        demand_std_estimate=round(demand_std_estimate, 2),
        safety_stock=round(safety_stock, 1),
        reorder_point=round(reorder_point, 1),
        cycle_stock=round(cycle_stock, 1),
    )
