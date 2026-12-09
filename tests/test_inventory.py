"""Unit tests for prescriptive inventory planning metrics."""

import pytest

from src.evaluation.inventory import InventoryPlan, compute_inventory_plan


class TestComputeInventoryPlan:
    """Tests for compute_inventory_plan."""

    def test_basic_plan_values(self):
        plan = compute_inventory_plan(
            avg_weekly_demand=100.0,
            forecast_mae=40.1,
            lead_time_weeks=2.0,
            service_level=0.95,
        )
        assert isinstance(plan, InventoryPlan)
        assert plan.cycle_stock == 200.0
        assert plan.safety_stock > 0
        assert plan.reorder_point == pytest.approx(
            plan.cycle_stock + plan.safety_stock, abs=0.2
        )

    def test_higher_service_level_increases_safety_stock(self):
        plan_90 = compute_inventory_plan(100.0, 40.0, lead_time_weeks=2.0, service_level=0.90)
        plan_99 = compute_inventory_plan(100.0, 40.0, lead_time_weeks=2.0, service_level=0.99)
        assert plan_99.safety_stock > plan_90.safety_stock
        assert plan_99.reorder_point > plan_90.reorder_point

    def test_zero_mae_gives_zero_safety_stock(self):
        plan = compute_inventory_plan(50.0, 0.0, lead_time_weeks=3.0, service_level=0.95)
        assert plan.safety_stock == 0.0
        assert plan.reorder_point == 150.0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"avg_weekly_demand": -1.0, "forecast_mae": 10.0},
            {"avg_weekly_demand": 10.0, "forecast_mae": -5.0},
            {"avg_weekly_demand": 10.0, "forecast_mae": 5.0, "lead_time_weeks": 0.0},
            {"avg_weekly_demand": 10.0, "forecast_mae": 5.0, "service_level": 0.5},
            {"avg_weekly_demand": 10.0, "forecast_mae": 5.0, "service_level": 1.0},
        ],
    )
    def test_invalid_inputs_raise_value_error(self, kwargs):
        with pytest.raises(ValueError):
            compute_inventory_plan(**kwargs)
