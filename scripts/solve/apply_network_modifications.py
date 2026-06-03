"""
Pre-solve network modification utilities.

This module applies optional scenario-driven network modifications immediately
before optimization and, where needed, provides an ``extra_functionality``
callback for custom PyPSA/Linopy constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import re
from typing import Any, Callable

import pandas as pd
import pypsa
import xarray as xr


@dataclass(frozen=True)
class DCBusConfig:
    """Configured DC load-bus demand values for one parent bus."""

    configured_parent_bus: str
    parent_bus_name: str
    nameplate_demand_mw: float
    inflexible_demand_mw: float
    flexible_demand_mw: float
    solar_p_nom_mw: float
    battery_p_nom_mw: float
    backup_load_shedding_p_nom_mw: float
    parent_bus_solar_p_nom_mw: float
    parent_bus_battery_p_nom_mw: float
    parent_bus_battery_max_hours: float


@dataclass
class FlexibleDemandConstraint:
    """Metadata required to add periodic flexible-demand energy-shift constraints."""

    recovery_generator_name: str
    relief_generator_name: str
    parent_bus: str
    dc_bus: str
    balance_period: str
    balance_snapshots: dict[pd.Timestamp, tuple[pd.Timestamp, ...]]


@dataclass
class NetworkModificationState:
    """Container for modifications and custom-constraint state."""

    applied_modifications: list[str] = field(default_factory=list)
    flexible_demand_constraints: list[FlexibleDemandConstraint] = field(default_factory=list)

    @property
    def has_custom_constraints(self) -> bool:
        return bool(self.flexible_demand_constraints)


LOAD_SHEDDING_CARRIER_NAMES = frozenset({"load_shedding", "load shedding", "voll"})
RELIEF_ACTIVATION_RENEWABLE_CARRIER_NAMES = frozenset(
    {
        "wind_onshore",
        "wind_offshore",
        "solar_pv",
    }
)


def _normalize_identifier(value: str) -> str:
    """Convert a bus name into a stable lowercase identifier suffix."""

    cleaned = re.sub(r"[^0-9A-Za-z]+", "_", str(value).strip())
    cleaned = cleaned.strip("_")
    return cleaned.lower()


def _coerce_non_negative_float(value: Any, context: str) -> float:
    """Parse a numeric config value and ensure it is non-negative."""

    try:
        parsed_value = float(value if value is not None else 0.0)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be numeric") from exc

    if parsed_value < 0:
        raise ValueError(f"{context} must be non-negative")
    return parsed_value


def _coerce_unit_interval_float(value: Any, context: str) -> float:
    """Parse a numeric config value and ensure it lies in the inclusive [0, 1] range."""

    parsed_value = _coerce_non_negative_float(value, context)
    if parsed_value > 1:
        raise ValueError(f"{context} must be less than or equal to 1")
    return parsed_value


def _coerce_optional_unit_interval_float(value: Any, context: str) -> float | None:
    """Parse an optional numeric config value in the inclusive [0, 1] range."""

    if value is None:
        return None
    return _coerce_unit_interval_float(value, context)


def _coerce_hour_list(value: Any, context: str) -> tuple[int, ...]:
    """Parse an optional list of hour integers in the inclusive [0, 23] range."""

    if value in (None, "", [], (), set()):
        return ()
    if not isinstance(value, (list, tuple, set)):
        raise ValueError(f"{context} must be a list of hour integers")

    normalized_hours: set[int] = set()
    for raw_hour in value:
        if isinstance(raw_hour, bool):
            raise ValueError(f"{context} must contain hour integers, not booleans")
        parsed_hour = _coerce_non_negative_float(raw_hour, context)
        hour = int(parsed_hour)
        if hour != parsed_hour or hour > 23:
            raise ValueError(f"{context} entries must be integers between 0 and 23")
        normalized_hours.add(hour)

    return tuple(sorted(normalized_hours))


def _coerce_choice(value: Any, allowed_values: tuple[str, ...], context: str) -> str:
    """Parse a string config value and ensure it matches one of the allowed choices."""

    if not isinstance(value, str):
        raise ValueError(f"{context} must be one of: {', '.join(allowed_values)}")

    normalized_value = value.strip().lower()
    if normalized_value not in allowed_values:
        raise ValueError(f"{context} must be one of: {', '.join(allowed_values)}")
    return normalized_value


def _load_reference_demand_signal(
    reference_network_path: str,
    target_snapshots: pd.DatetimeIndex,
) -> pd.Series:
    """Load a system demand time series from a reference network and align it to target snapshots."""

    reference_path = Path(reference_network_path).expanduser()
    if not reference_path.is_absolute():
        reference_path = Path.cwd() / reference_path
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Flexible relief activation reference network not found: {reference_path}"
        )

    reference_network = pypsa.Network(reference_path)
    if not isinstance(reference_network.snapshots, pd.DatetimeIndex):
        raise ValueError(
            "Flexible relief activation reference network must use DatetimeIndex snapshots"
        )
    if reference_network.loads_t.p_set.empty:
        raise ValueError(
            "Flexible relief activation reference network has no load time series"
        )

    demand_signal = reference_network.loads_t.p_set.sum(axis=1).astype(float)
    aligned_signal = demand_signal.reindex(target_snapshots)
    if aligned_signal.isna().any():
        missing_count = int(aligned_signal.isna().sum())
        raise ValueError(
            "Flexible relief activation reference network does not cover all target snapshots "
            f"({missing_count} missing timestamps)"
        )
    return aligned_signal


def _load_reference_parent_bus_net_load_signals(
    reference_network_path: str,
    target_snapshots: pd.DatetimeIndex,
    parent_bus_names: tuple[str, ...],
) -> dict[str, pd.Series]:
    """Load per-parent-bus net-load signals from a reference network and align them to target snapshots."""

    reference_path = Path(reference_network_path).expanduser()
    if not reference_path.is_absolute():
        reference_path = Path.cwd() / reference_path
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Flexible relief activation reference network not found: {reference_path}"
        )

    reference_network = pypsa.Network(reference_path)
    if not isinstance(reference_network.snapshots, pd.DatetimeIndex):
        raise ValueError(
            "Flexible relief activation reference network must use DatetimeIndex snapshots"
        )
    if reference_network.loads_t.p_set.empty and reference_network.loads_t.p.empty:
        raise ValueError(
            "Flexible relief activation reference network has no load time series"
        )

    reference_loads = reference_network.loads_t.p_set.copy()
    if reference_loads.empty:
        reference_loads = reference_network.loads_t.p.copy()
    load_bus_map = reference_network.loads.bus.reindex(reference_loads.columns).dropna()
    load_by_bus = pd.DataFrame(index=reference_network.snapshots, dtype=float)
    if not load_bus_map.empty:
        grouped_loads = reference_loads.loc[:, load_bus_map.index].copy()
        grouped_loads.columns = load_bus_map.to_numpy()
        load_by_bus = grouped_loads.T.groupby(level=0).sum().T

    renewable_gen_names = reference_network.generators.index[
        reference_network.generators["carrier"]
        .fillna("")
        .astype(str)
        .str.strip()
        .isin(RELIEF_ACTIVATION_RENEWABLE_CARRIER_NAMES)
    ]
    renewable_available_by_bus = pd.DataFrame(index=reference_network.snapshots, dtype=float)
    if len(renewable_gen_names) > 0:
        renewable_bus_map = reference_network.generators.bus.reindex(renewable_gen_names).dropna()
        if not renewable_bus_map.empty:
            renewable_p_nom = reference_network.generators.p_nom.reindex(renewable_bus_map.index).astype(float)
            if reference_network.generators_t.p_max_pu.empty:
                renewable_p_max_pu = pd.DataFrame(
                    1.0,
                    index=reference_network.snapshots,
                    columns=renewable_bus_map.index,
                    dtype=float,
                )
            else:
                renewable_p_max_pu = (
                    reference_network.generators_t.p_max_pu
                    .reindex(index=reference_network.snapshots, columns=renewable_bus_map.index)
                    .fillna(1.0)
                    .astype(float)
                )
            renewable_available = renewable_p_max_pu.mul(renewable_p_nom, axis=1)
            renewable_available.columns = renewable_bus_map.to_numpy()
            renewable_available_by_bus = renewable_available.T.groupby(level=0).sum().T

    aligned_signals: dict[str, pd.Series] = {}
    zero_signal = pd.Series(0.0, index=reference_network.snapshots, dtype=float)
    for parent_bus_name in parent_bus_names:
        resolved_parent_bus = _resolve_bus_name(reference_network, parent_bus_name)
        load_signal = (
            load_by_bus[resolved_parent_bus]
            if resolved_parent_bus in load_by_bus.columns
            else zero_signal
        )
        renewable_signal = (
            renewable_available_by_bus[resolved_parent_bus]
            if resolved_parent_bus in renewable_available_by_bus.columns
            else zero_signal
        )
        net_load_signal = (load_signal - renewable_signal).astype(float)
        aligned_signal = net_load_signal.reindex(target_snapshots)
        if aligned_signal.isna().any():
            missing_count = int(aligned_signal.isna().sum())
            raise ValueError(
                "Flexible relief activation reference network does not cover all target snapshots "
                f"for parent bus '{parent_bus_name}' ({missing_count} missing timestamps)"
            )
        aligned_signals[parent_bus_name] = aligned_signal.astype(float)

    return aligned_signals


def _build_flexible_relief_activation_profile(
    snapshots: pd.DatetimeIndex,
    dc_config: dict[str, Any],
    parent_bus_names: tuple[str, ...],
    logger: logging.Logger,
) -> tuple[dict[str, pd.Series] | None, dict[str, Any]]:
    """Build optional per-parent-bus binary profiles that prescribe full flex relief in peak net-load hours."""

    activation_mode_raw = dc_config.get("flexible_relief_activation_mode")
    if activation_mode_raw in (None, "", False):
        return None, {}

    activation_mode = _coerce_choice(
        activation_mode_raw,
        ("top_hours_fraction",),
        "DC flexible relief activation mode",
    )
    reference_network_path = dc_config.get("flexible_relief_activation_reference_network")
    if not isinstance(reference_network_path, str) or not reference_network_path.strip():
        raise ValueError(
            "DC flexible relief activation reference network must be a non-empty path string"
        )

    parent_bus_signals = _load_reference_parent_bus_net_load_signals(
        reference_network_path,
        snapshots,
        parent_bus_names,
    )
    active_profiles: dict[str, pd.Series] = {}
    metadata: dict[str, Any] = {
        "mode": activation_mode,
        "reference_network": str(reference_network_path),
        "dispatch_mode": "fixed_full_relief",
        "scope": "per_parent_bus_net_load",
    }
    active_hours_count_by_parent_bus: dict[str, int] = {}
    demand_signal_mean_mw_by_parent_bus: dict[str, float] = {}

    top_hour_fraction = _coerce_unit_interval_float(
        dc_config.get("flexible_relief_activation_top_hour_fraction"),
        "DC flexible relief activation top hour fraction",
    )
    if top_hour_fraction <= 0:
        raise ValueError(
            "DC flexible relief activation top hour fraction must be greater than zero"
        )
    metadata["top_hour_fraction"] = top_hour_fraction

    for parent_bus_name, net_load_signal in parent_bus_signals.items():
        active_hours = max(1, math.ceil(len(net_load_signal) * top_hour_fraction))
        demand_rank = net_load_signal.rank(method="first", ascending=False)
        active_mask = demand_rank <= active_hours

        active_hours_count = int(active_mask.sum())
        active_profiles[parent_bus_name] = active_mask.astype(float)
        active_hours_count_by_parent_bus[parent_bus_name] = active_hours_count
        demand_signal_mean_mw_by_parent_bus[parent_bus_name] = float(net_load_signal.mean())

        if active_hours_count == 0:
            logger.warning(
                "DC flexible relief activation mode '%s' selected zero active snapshots for parent bus %s; flex relief will remain unavailable there.",
                activation_mode,
                parent_bus_name,
            )
        else:
            logger.info(
                "DC flexible relief activation mode '%s' selected %d / %d active snapshots for parent bus %s from %s",
                activation_mode,
                active_hours_count,
                len(active_mask),
                parent_bus_name,
                reference_network_path,
            )

    metadata["active_hours_count_by_parent_bus"] = dict(active_hours_count_by_parent_bus)
    metadata["demand_signal_mean_mw_by_parent_bus"] = dict(demand_signal_mean_mw_by_parent_bus)
    return active_profiles, metadata


def _build_flexible_recovery_activation_profile(
    snapshots: pd.DatetimeIndex,
    dc_config: dict[str, Any],
    logger: logging.Logger,
) -> tuple[pd.Series | None, dict[str, Any]]:
    """Build an optional binary profile that restricts flex recovery to selected low-demand hours."""

    activation_mode_raw = dc_config.get("flexible_recovery_activation_mode")
    if activation_mode_raw in (None, "", False):
        return None, {}

    activation_mode = _coerce_choice(
        activation_mode_raw,
        ("bottom_hours_fraction",),
        "DC flexible recovery activation mode",
    )
    reference_network_path = dc_config.get(
        "flexible_recovery_activation_reference_network",
        dc_config.get("flexible_relief_activation_reference_network"),
    )
    if not isinstance(reference_network_path, str) or not reference_network_path.strip():
        raise ValueError(
            "DC flexible recovery activation reference network must be a non-empty path string"
        )

    demand_signal = _load_reference_demand_signal(reference_network_path, snapshots)
    active_mask = pd.Series(False, index=snapshots, dtype=bool)
    metadata: dict[str, Any] = {
        "mode": activation_mode,
        "reference_network": str(reference_network_path),
        "dispatch_mode": "restricted_recovery_window",
    }

    bottom_hour_fraction = _coerce_unit_interval_float(
        dc_config.get("flexible_recovery_activation_bottom_hour_fraction"),
        "DC flexible recovery activation bottom hour fraction",
    )
    if bottom_hour_fraction <= 0:
        raise ValueError(
            "DC flexible recovery activation bottom hour fraction must be greater than zero"
        )
    active_hours = max(1, math.ceil(len(demand_signal) * bottom_hour_fraction))
    demand_rank = demand_signal.rank(method="first", ascending=True)
    active_mask = demand_rank <= active_hours
    metadata["bottom_hour_fraction"] = bottom_hour_fraction

    active_hours_count = int(active_mask.sum())
    if active_hours_count == 0:
        logger.warning(
            "DC flexible recovery activation mode '%s' selected zero active snapshots; flex recovery will remain unavailable.",
            activation_mode,
        )
    else:
        logger.info(
            "DC flexible recovery activation mode '%s' selected %d / %d active snapshots from %s",
            activation_mode,
            active_hours_count,
            len(active_mask),
            reference_network_path,
        )

    metadata["active_hours_count"] = active_hours_count
    metadata["demand_signal_mean_mw"] = float(demand_signal.mean())
    return active_mask.astype(float), metadata



def _should_apply_dc_load_buses(scenario_config: dict[str, Any], dc_config: dict[str, Any]) -> bool:
    """Return True when the DC load-bus modification should run for a scenario."""
    if not dc_config.get("enabled", False):
        return False
    if scenario_config.get("modelled_year", 0) < 2024:
        return False
    return True


def _resolve_bus_name(network: pypsa.Network, configured_bus: str) -> str:
    """Resolve a configured bus name against network buses with light normalization."""

    if configured_bus in network.buses.index:
        return configured_bus

    lowered = {str(bus).lower(): bus for bus in network.buses.index}
    match = lowered.get(str(configured_bus).lower())
    if match is not None:
        return match

    normalized = _normalize_identifier(configured_bus)
    normalized_lookup = {_normalize_identifier(bus): bus for bus in network.buses.index}
    match = normalized_lookup.get(normalized)
    if match is not None:
        return match

    raise ValueError(
        f"Configured DC parent bus '{configured_bus}' was not found in the network. "
        f"Available buses include: {list(network.buses.index[:10])}"
    )


def _get_dc_bus_overrides(
    dc_config: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], tuple[str, ...]]:
    """Return normalized per-bus override configs and their original bus names."""

    raw_overrides = dc_config.get("bus_overrides", {}) or {}
    if not isinstance(raw_overrides, dict):
        raise ValueError(
            "DC load-bus bus_overrides must be a mapping of bus name -> demand overrides"
        )

    normalized_overrides: dict[str, dict[str, Any]] = {}
    override_bus_names: list[str] = []
    for configured_bus, override in raw_overrides.items():
        if not isinstance(override, dict):
            raise ValueError(
                f"DC load-bus override for '{configured_bus}' must be a mapping of demand values"
            )

        normalized_bus = _normalize_identifier(configured_bus)
        if not normalized_bus:
            raise ValueError("DC load-bus override keys must not be empty")
        if normalized_bus in normalized_overrides:
            raise ValueError(
                f"Duplicate DC load-bus override configured for '{configured_bus}'"
            )

        normalized_overrides[normalized_bus] = override
        override_bus_names.append(str(configured_bus))

    return normalized_overrides, tuple(override_bus_names)


def _get_configured_parent_buses(
    dc_config: dict[str, Any],
    override_bus_names: tuple[str, ...],
) -> list[str]:
    """Return the ordered union of explicit parent buses and per-bus override keys."""

    raw_parent_buses = dc_config.get("parent_buses", []) or []
    if isinstance(raw_parent_buses, str):
        raw_parent_buses = [raw_parent_buses]
    if not isinstance(raw_parent_buses, (list, tuple)):
        raise ValueError("DC load-bus parent_buses must be a list of bus names")

    configured_parent_buses: list[str] = []
    seen_buses: set[str] = set()
    for configured_bus in [*raw_parent_buses, *override_bus_names]:
        normalized_bus = _normalize_identifier(configured_bus)
        if not normalized_bus or normalized_bus in seen_buses:
            continue
        seen_buses.add(normalized_bus)
        configured_parent_buses.append(str(configured_bus))

    return configured_parent_buses


def _build_dc_bus_configs(
    network: pypsa.Network,
    dc_config: dict[str, Any],
) -> tuple[
    list[DCBusConfig],
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    dict[str, dict[str, Any]],
    list[str],
]:
    """Resolve configured parent buses and merge defaults with per-bus demand overrides."""

    default_inflexible_demand_mw = _coerce_non_negative_float(
        dc_config.get("inflexible_demand_mw", 0.0),
        "Default DC inflexible demand",
    )
    default_flexible_demand_mw = _coerce_non_negative_float(
        dc_config.get("flexible_demand_mw", 0.0),
        "Default DC flexible demand",
    )
    default_solar_p_nom_mw = _coerce_non_negative_float(
        dc_config.get("solar_p_nom_mw", 0.0),
        "Default DC solar capacity",
    )
    default_battery_p_nom_mw = _coerce_non_negative_float(
        dc_config.get("battery_p_nom_mw", 0.0),
        "Default DC battery power capacity",
    )
    default_backup_load_shedding_p_nom_mw = _coerce_non_negative_float(
        dc_config.get("backup_load_shedding_p_nom_mw", 0.0),
        "Default DC backup load shedding power capacity",
    )
    default_parent_bus_solar_p_nom_mw = _coerce_non_negative_float(
        dc_config.get("parent_bus_solar_p_nom_mw", 0.0),
        "Default parent-bus solar capacity",
    )
    default_parent_bus_battery_p_nom_mw = _coerce_non_negative_float(
        dc_config.get("parent_bus_battery_p_nom_mw", 0.0),
        "Default parent-bus battery power capacity",
    )
    default_parent_bus_battery_max_hours = _coerce_non_negative_float(
        dc_config.get(
            "parent_bus_battery_max_hours",
            dc_config.get("battery_max_hours", 2.0),
        ),
        "Default parent-bus battery max hours",
    )
    bus_overrides, override_bus_names = _get_dc_bus_overrides(dc_config)
    configured_parent_buses = _get_configured_parent_buses(dc_config, override_bus_names)

    dc_bus_configs: list[DCBusConfig] = []
    seen_parent_buses: set[str] = set()
    for configured_parent in configured_parent_buses:
        parent_bus_name = _resolve_bus_name(network, configured_parent)
        normalized_parent_bus = _normalize_identifier(parent_bus_name)
        if normalized_parent_bus in seen_parent_buses:
            raise ValueError(
                f"DC load-bus configuration resolves multiple entries to '{parent_bus_name}'"
            )
        seen_parent_buses.add(normalized_parent_bus)

        override = bus_overrides.get(
            _normalize_identifier(configured_parent),
            bus_overrides.get(normalized_parent_bus, {}),
        )
        inflexible_demand_mw = _coerce_non_negative_float(
            override.get("inflexible_demand_mw", default_inflexible_demand_mw),
            f"DC inflexible demand for '{parent_bus_name}'",
        )
        flexible_demand_mw = _coerce_non_negative_float(
            override.get("flexible_demand_mw", default_flexible_demand_mw),
            f"DC flexible demand for '{parent_bus_name}'",
        )
        solar_p_nom_mw = _coerce_non_negative_float(
            override.get("solar_p_nom_mw", default_solar_p_nom_mw),
            f"DC solar capacity for '{parent_bus_name}'",
        )
        battery_p_nom_mw = _coerce_non_negative_float(
            override.get("battery_p_nom_mw", default_battery_p_nom_mw),
            f"DC battery power capacity for '{parent_bus_name}'",
        )
        backup_load_shedding_p_nom_mw = _coerce_non_negative_float(
            override.get(
                "backup_load_shedding_p_nom_mw",
                default_backup_load_shedding_p_nom_mw,
            ),
            f"DC backup load shedding power capacity for '{parent_bus_name}'",
        )
        parent_bus_solar_p_nom_mw = _coerce_non_negative_float(
            override.get("parent_bus_solar_p_nom_mw", default_parent_bus_solar_p_nom_mw),
            f"Parent-bus solar capacity for '{parent_bus_name}'",
        )
        parent_bus_battery_p_nom_mw = _coerce_non_negative_float(
            override.get("parent_bus_battery_p_nom_mw", default_parent_bus_battery_p_nom_mw),
            f"Parent-bus battery power capacity for '{parent_bus_name}'",
        )
        parent_bus_battery_max_hours = _coerce_non_negative_float(
            override.get("parent_bus_battery_max_hours", default_parent_bus_battery_max_hours),
            f"Parent-bus battery max hours for '{parent_bus_name}'",
        )
        dc_bus_configs.append(
            DCBusConfig(
                configured_parent_bus=str(configured_parent),
                parent_bus_name=parent_bus_name,
                nameplate_demand_mw=inflexible_demand_mw + flexible_demand_mw,
                inflexible_demand_mw=inflexible_demand_mw,
                flexible_demand_mw=flexible_demand_mw,
                solar_p_nom_mw=solar_p_nom_mw,
                battery_p_nom_mw=battery_p_nom_mw,
                backup_load_shedding_p_nom_mw=backup_load_shedding_p_nom_mw,
                parent_bus_solar_p_nom_mw=parent_bus_solar_p_nom_mw,
                parent_bus_battery_p_nom_mw=parent_bus_battery_p_nom_mw,
                parent_bus_battery_max_hours=parent_bus_battery_max_hours,
            )
        )

    return (
        dc_bus_configs,
        default_inflexible_demand_mw,
        default_flexible_demand_mw,
        default_solar_p_nom_mw,
        default_battery_p_nom_mw,
        default_backup_load_shedding_p_nom_mw,
        default_parent_bus_solar_p_nom_mw,
        default_parent_bus_battery_p_nom_mw,
        default_parent_bus_battery_max_hours,
        bus_overrides,
        configured_parent_buses,
    )


def _get_snapshot_weightings(network: pypsa.Network, snapshots: pd.Index) -> pd.Series:
    """Return operational snapshot weightings in hours for the provided snapshots."""

    if hasattr(network, "snapshot_weightings") and "generators" in network.snapshot_weightings.columns:
        weights = network.snapshot_weightings.loc[snapshots, "generators"]
        if not weights.empty:
            return weights.astype(float)

    dt_hours = 1.0
    if len(snapshots) > 1 and isinstance(snapshots, pd.DatetimeIndex):
        inferred = (snapshots[1] - snapshots[0]).total_seconds() / 3600.0
        if inferred > 0:
            dt_hours = inferred
    return pd.Series(dt_hours, index=snapshots, dtype=float)


def build_daily_flexible_demand_targets(
    snapshots: pd.Index,
    snapshot_weightings: pd.Series,
    flexible_demand_mw: float,
) -> tuple[dict[pd.Timestamp, tuple[pd.Timestamp, ...]], dict[pd.Timestamp, float]]:
    """
    Build per-day snapshot groups and fixed daily energy targets in MWh.

    The flexible demand parameter is interpreted as an average MW level over the
    represented hours of each day. For partial solve periods, the target scales
    with the included weighted hours.
    """

    if not isinstance(snapshots, pd.DatetimeIndex):
        raise ValueError("Flexible DC demand requires a DatetimeIndex snapshots axis")

    snapshot_series = pd.Series(snapshots, index=snapshots)
    daily_snapshots: dict[pd.Timestamp, tuple[pd.Timestamp, ...]] = {}
    daily_targets: dict[pd.Timestamp, float] = {}

    for day, day_series in snapshot_series.groupby(snapshot_series.dt.normalize()):
        day_snapshots = tuple(day_series.tolist())
        day_weight_hours = float(snapshot_weightings.loc[list(day_snapshots)].sum())
        daily_snapshots[day] = day_snapshots
        daily_targets[day] = flexible_demand_mw * day_weight_hours

    return daily_snapshots, daily_targets


def build_weekly_flexible_demand_targets(
    snapshots: pd.Index,
    snapshot_weightings: pd.Series,
    flexible_demand_mw: float,
) -> tuple[dict[pd.Timestamp, tuple[pd.Timestamp, ...]], dict[pd.Timestamp, float]]:
    """
    Build per-week snapshot groups and fixed weekly energy targets in MWh.

    Weeks follow calendar Monday-Sunday windows in model time. For partial solve
    periods, the target scales with the included weighted hours of each week.
    """

    if not isinstance(snapshots, pd.DatetimeIndex):
        raise ValueError("Flexible DC demand requires a DatetimeIndex snapshots axis")

    snapshot_series = pd.Series(snapshots, index=snapshots)
    weekly_snapshots: dict[pd.Timestamp, tuple[pd.Timestamp, ...]] = {}
    weekly_targets: dict[pd.Timestamp, float] = {}

    for week, week_series in snapshot_series.groupby(snapshot_series.dt.to_period("W-SUN")):
        week_snapshots = tuple(week_series.tolist())
        week_weight_hours = float(snapshot_weightings.loc[list(week_snapshots)].sum())
        week_start = week.start_time
        weekly_snapshots[week_start] = week_snapshots
        weekly_targets[week_start] = flexible_demand_mw * week_weight_hours

    return weekly_snapshots, weekly_targets


def build_two_day_flexible_demand_targets(
    snapshots: pd.Index,
    snapshot_weightings: pd.Series,
    flexible_demand_mw: float,
) -> tuple[dict[pd.Timestamp, tuple[pd.Timestamp, ...]], dict[pd.Timestamp, float]]:
    """
    Build consecutive two-day snapshot groups and fixed energy targets in MWh.

    Two-day windows are anchored to the first modeled calendar day at midnight.
    For partial solve periods, the target scales with the included weighted hours
    of each two-day block.
    """

    if not isinstance(snapshots, pd.DatetimeIndex):
        raise ValueError("Flexible DC demand requires a DatetimeIndex snapshots axis")

    if snapshots.empty:
        return {}, {}

    snapshot_series = pd.Series(snapshots, index=snapshots)
    first_day = snapshot_series.iloc[0].normalize()
    two_day_snapshots: dict[pd.Timestamp, tuple[pd.Timestamp, ...]] = {}
    two_day_targets: dict[pd.Timestamp, float] = {}

    grouped_days = (
        ((snapshot_series.dt.normalize() - first_day).dt.days // 2)
        .astype(int)
    )
    for block_index, block_series in snapshot_series.groupby(grouped_days):
        block_snapshots = tuple(block_series.tolist())
        block_weight_hours = float(snapshot_weightings.loc[list(block_snapshots)].sum())
        block_start = first_day + pd.Timedelta(days=int(block_index) * 2)
        two_day_snapshots[block_start] = block_snapshots
        two_day_targets[block_start] = flexible_demand_mw * block_weight_hours

    return two_day_snapshots, two_day_targets


def build_whole_solve_flexible_demand_targets(
    snapshots: pd.Index,
    snapshot_weightings: pd.Series,
    flexible_demand_mw: float,
) -> tuple[dict[pd.Timestamp, tuple[pd.Timestamp, ...]], dict[pd.Timestamp, float]]:
    """
    Build a single flexible-demand target spanning the entire solve period.

    The flexible demand parameter is interpreted as an average MW level over the
    represented hours of the full solve period.
    """

    if not isinstance(snapshots, pd.DatetimeIndex):
        raise ValueError("Flexible DC demand requires a DatetimeIndex snapshots axis")

    if snapshots.empty:
        return {}, {}

    whole_period_snapshots = tuple(snapshots.tolist())
    whole_period_weight_hours = float(snapshot_weightings.loc[list(whole_period_snapshots)].sum())
    whole_period_start = snapshots[0]

    return (
        {whole_period_start: whole_period_snapshots},
        {whole_period_start: flexible_demand_mw * whole_period_weight_hours},
    )


def build_periodic_flexible_demand_targets(
    snapshots: pd.Index,
    snapshot_weightings: pd.Series,
    flexible_demand_mw: float,
    balance_period: str,
) -> tuple[dict[pd.Timestamp, tuple[pd.Timestamp, ...]], dict[pd.Timestamp, float]]:
    """Build grouped flexible-demand targets for the configured balance period."""

    if balance_period == "daily":
        return build_daily_flexible_demand_targets(
            snapshots,
            snapshot_weightings,
            flexible_demand_mw,
        )
    if balance_period == "2_days":
        return build_two_day_flexible_demand_targets(
            snapshots,
            snapshot_weightings,
            flexible_demand_mw,
        )
    if balance_period == "weekly":
        return build_weekly_flexible_demand_targets(
            snapshots,
            snapshot_weightings,
            flexible_demand_mw,
        )
    if balance_period == "whole_solve_period":
        return build_whole_solve_flexible_demand_targets(
            snapshots,
            snapshot_weightings,
            flexible_demand_mw,
        )
    raise ValueError(f"Unsupported DC flexible energy balance period: {balance_period}")


def _get_coordinate_span(network: pypsa.Network, coordinate_keys: tuple[str, ...]) -> float:
    """Return the maximum span across the provided coordinate columns."""

    spans: list[float] = []
    for key in coordinate_keys:
        if key not in network.buses.columns:
            continue
        values = pd.to_numeric(network.buses[key], errors="coerce").dropna()
        if values.empty:
            continue
        span = float(values.max() - values.min())
        if span > 0:
            spans.append(span)
    return max(spans, default=0.0)


def _get_dc_bus_coordinate_offsets(
    network: pypsa.Network,
    dc_config: dict[str, Any],
) -> dict[str, float]:
    """Build bus-coordinate offsets used to separate DC buses in visualisations."""

    offset_fraction = _coerce_non_negative_float(
        dc_config.get("visualization_offset_fraction", 0.005),
        "DC bus visualization offset fraction",
    )
    xy_span = _get_coordinate_span(network, ("x", "y"))
    geo_span = _get_coordinate_span(network, ("lon", "lat"))

    defaults = {
        "x": xy_span * offset_fraction if xy_span > 0 else 1.0,
        "y": xy_span * offset_fraction if xy_span > 0 else 1.0,
        "lon": geo_span * offset_fraction if geo_span > 0 else 0.05,
        "lat": geo_span * offset_fraction if geo_span > 0 else 0.05,
    }

    coordinate_offsets: dict[str, float] = {}
    for key in ["x", "y", "lon", "lat"]:
        config_key = f"visualization_offset_{key}"
        if config_key in dc_config:
            coordinate_offsets[key] = _coerce_non_negative_float(
                dc_config[config_key],
                f"DC bus visualization offset for {key}",
            )
        else:
            coordinate_offsets[key] = defaults[key]

    return coordinate_offsets


def _select_bus_attrs(
    parent_bus: pd.Series,
    coordinate_offsets: dict[str, float],
) -> dict[str, Any]:
    """Carry through only the bus attributes that are relevant for the new DC bus."""

    attrs: dict[str, Any] = {}
    for key in ["v_nom", "x", "y", "carrier", "country", "sub_network", "lon", "lat"]:
        if key in parent_bus.index and pd.notna(parent_bus[key]):
            value = parent_bus[key]
            if key in coordinate_offsets:
                value = float(value) + coordinate_offsets[key]
            attrs[key] = value
    return attrs


def _scale_coordinate_offsets(
    coordinate_offsets: dict[str, float],
    factor: float,
) -> dict[str, float]:
    """Scale bus-coordinate offsets by a constant factor."""

    return {key: float(value) * factor for key, value in coordinate_offsets.items()}


def _ensure_carrier(network: pypsa.Network, carrier_name: str) -> None:
    """Add a carrier row if it does not already exist."""

    if carrier_name not in network.carriers.index:
        network.add("Carrier", carrier_name)


def _carrier_matches_solar(carrier_name: Any) -> bool:
    """Return True when a carrier name looks like solar generation."""

    return "solar" in str(carrier_name).strip().lower()


def _build_dc_solar_profile(
    network: pypsa.Network,
    parent_bus_name: str,
    logger: logging.Logger,
) -> pd.Series:
    """Build a DC solar availability profile using existing network solar generators."""

    zero_profile = pd.Series(0.0, index=network.snapshots, dtype=float)
    if network.generators.empty or network.generators_t.p_max_pu.empty:
        logger.warning(
            "No existing generator profiles available to seed DC solar at %s; using a zero profile.",
            parent_bus_name,
        )
        return zero_profile

    solar_generators = network.generators[
        network.generators["carrier"].map(_carrier_matches_solar)
    ]
    if solar_generators.empty:
        logger.warning(
            "No existing solar generators found to seed DC solar at %s; using a zero profile.",
            parent_bus_name,
        )
        return zero_profile

    profiled_generators = [
        gen_name
        for gen_name in solar_generators.index
        if gen_name in network.generators_t.p_max_pu.columns
        and not str(gen_name).startswith(("DC_solar_", "DC_parent_solar_"))
    ]
    if not profiled_generators:
        logger.warning(
            "Solar generators exist but have no p_max_pu profiles for DC solar at %s; using a zero profile.",
            parent_bus_name,
        )
        return zero_profile

    bus_specific_generators = [
        gen_name
        for gen_name in profiled_generators
        if network.generators.loc[gen_name, "bus"] == parent_bus_name
    ]
    selected_generators = bus_specific_generators or profiled_generators
    profile = (
        network.generators_t.p_max_pu.reindex(index=network.snapshots)[selected_generators]
        .mean(axis=1)
        .fillna(0.0)
        .clip(lower=0.0, upper=1.0)
        .astype(float)
    )
    return profile


def _get_flexible_p_nom_mw(
    period_targets_mwh: dict[pd.Timestamp, float],
    snapshot_weightings: pd.Series,
) -> float:
    """Set a high enough p_nom to shift an entire balance-period energy target into one timestep."""

    positive_weights = snapshot_weightings[snapshot_weightings > 0]
    min_weight = float(positive_weights.min()) if not positive_weights.empty else 1.0
    max_period_energy = max(period_targets_mwh.values(), default=0.0)
    if max_period_energy <= 0:
        return 0.0
    return max_period_energy / min_weight


def _build_flexible_recovery_p_max_pu(
    snapshots: pd.DatetimeIndex,
    base_recovery_p_nom_mw: float,
    recovery_dispatch_cap_mw: float,
    activation_profile: pd.Series | None = None,
) -> pd.Series:
    """Build a recovery availability profile that enforces dispatch caps."""

    if base_recovery_p_nom_mw <= 0 or recovery_dispatch_cap_mw <= 0:
        return pd.Series(0.0, index=snapshots, dtype=float)

    cap_pu = min(recovery_dispatch_cap_mw / base_recovery_p_nom_mw, 1.0)
    availability = pd.Series(1.0, index=snapshots, dtype=float)
    if activation_profile is not None:
        availability = availability * activation_profile.reindex(snapshots).fillna(0.0).astype(float)
    return availability * cap_pu


def _carrier_matches_load_shedding(carrier_name: Any) -> bool:
    """Return True when a carrier name corresponds to load shedding / VOLL."""

    return str(carrier_name).strip().lower() in LOAD_SHEDDING_CARRIER_NAMES


def _lower_load_shedding_cost_at_bus(
    network: pypsa.Network,
    bus_name: str,
    marginal_cost: float,
) -> list[str]:
    """Lower the marginal cost of any existing load-shedding generators at one bus."""

    if network.generators.empty:
        return []

    mask = (
        network.generators["bus"].astype(str).eq(bus_name)
        & network.generators["carrier"].map(_carrier_matches_load_shedding)
    )
    generator_names = list(network.generators.index[mask])
    if not generator_names:
        return []

    existing_costs = pd.to_numeric(
        network.generators.loc[generator_names, "marginal_cost"],
        errors="coerce",
    )
    lowered_costs = existing_costs.fillna(marginal_cost).clip(upper=marginal_cost)
    network.generators.loc[generator_names, "marginal_cost"] = lowered_costs.astype(float)
    return generator_names


def apply_network_modifications(
    network: pypsa.Network,
    scenario_config: dict[str, Any],
    logger: logging.Logger,
) -> NetworkModificationState:
    """Apply all configured pre-solve network modifications."""

    modifications = NetworkModificationState()
    network_modifications = scenario_config.get("network_modifications", {}) or {}
    dc_config = network_modifications.get("dc_load_buses", {}) or {}

    if not _should_apply_dc_load_buses(scenario_config, dc_config):
        if dc_config.get("enabled", False):
            logger.info(
                "Skipping DC load-bus modification because it only applies to future years."
            )
        return modifications

    (
        dc_bus_configs,
        default_inflexible_demand_mw,
        default_flexible_demand_mw,
        default_solar_p_nom_mw,
        default_battery_p_nom_mw,
        default_backup_load_shedding_p_nom_mw,
        default_parent_bus_solar_p_nom_mw,
        default_parent_bus_battery_p_nom_mw,
        default_parent_bus_battery_max_hours,
        bus_overrides,
        configured_parent_buses,
    ) = _build_dc_bus_configs(network, dc_config)
    if not configured_parent_buses:
        logger.warning("DC load-bus modification enabled but no parent_buses were configured.")
        return modifications

    if not isinstance(network.snapshots, pd.DatetimeIndex):
        raise ValueError("DC load-bus modification requires DatetimeIndex network snapshots")

    active_dc_bus_configs = [
        config
        for config in dc_bus_configs
        if (
            config.inflexible_demand_mw > 0
            or config.flexible_demand_mw > 0
            or config.solar_p_nom_mw > 0
            or config.battery_p_nom_mw > 0
            or config.backup_load_shedding_p_nom_mw > 0
            or config.parent_bus_solar_p_nom_mw > 0
            or config.parent_bus_battery_p_nom_mw > 0
        )
    ]
    if not active_dc_bus_configs:
        logger.warning(
            "DC load-bus modification enabled but all configured bus demands and local assets are zero."
        )
        return modifications

    link_p_nom_mw = _coerce_non_negative_float(
        dc_config.get("link_p_nom_mw", 10000.0),
        "DC feeder link capacity",
    )
    flexible_shift_marginal_cost = _coerce_non_negative_float(
        dc_config.get("flexible_shift_marginal_cost", 0.0),
        "DC flexible shift marginal cost",
    )
    per_direction_shift_marginal_cost = flexible_shift_marginal_cost / 2.0
    raw_flexible_recovery_max_fraction = dc_config.get(
        "flexible_recovery_max_fraction_of_flexible_demand"
    )
    flexible_recovery_max_fraction = (
        None
        if raw_flexible_recovery_max_fraction is None
        else _coerce_non_negative_float(
            raw_flexible_recovery_max_fraction,
            "DC flexible recovery max fraction of flexible demand",
        )
    )
    flexible_recovery_activation_profile, flexible_recovery_activation_metadata = (
        _build_flexible_recovery_activation_profile(
            network.snapshots,
            dc_config,
            logger,
        )
    )
    flexible_relief_activation_profiles, flexible_relief_activation_metadata = (
        _build_flexible_relief_activation_profile(
            network.snapshots,
            dc_config,
            tuple(config.parent_bus_name for config in active_dc_bus_configs),
            logger,
        )
    )
    flexible_energy_balance_period = _coerce_choice(
        dc_config.get("flexible_energy_balance_period", "daily"),
        ("daily", "2_days", "weekly", "whole_solve_period"),
        "DC flexible energy balance period",
    )
    solar_marginal_cost = _coerce_non_negative_float(
        dc_config.get("solar_marginal_cost", 0.0),
        "DC solar marginal cost",
    )
    battery_max_hours = _coerce_non_negative_float(
        dc_config.get("battery_max_hours", 2.0),
        "DC battery max hours",
    )
    battery_rte = _coerce_unit_interval_float(
        dc_config.get("battery_round_trip_efficiency", 0.90),
        "DC battery round-trip efficiency",
    )
    battery_efficiency_store = _coerce_unit_interval_float(
        dc_config.get("battery_efficiency_store", math.sqrt(battery_rte)),
        "DC battery store efficiency",
    )
    battery_efficiency_dispatch = _coerce_unit_interval_float(
        dc_config.get("battery_efficiency_dispatch", math.sqrt(battery_rte)),
        "DC battery dispatch efficiency",
    )
    battery_marginal_cost = _coerce_non_negative_float(
        dc_config.get("battery_marginal_cost", 0.1),
        "DC battery marginal cost",
    )
    battery_standing_loss = _coerce_unit_interval_float(
        dc_config.get("battery_standing_loss", 0.0),
        "DC battery standing loss",
    )
    battery_cyclic_state_of_charge = bool(dc_config.get("battery_cyclic_state_of_charge", False))
    battery_charge_from_onsite_sources_only = bool(
        dc_config.get("battery_charge_from_onsite_sources_only", False)
    )
    flat_load_fraction_of_nameplate = _coerce_unit_interval_float(
        dc_config.get("flat_load_fraction_of_nameplate", 0.8),
        "DC flat load fraction of nameplate",
    )
    max_load_fraction_of_nameplate = _coerce_optional_unit_interval_float(
        dc_config.get("max_load_fraction_of_nameplate", 1.0),
        "DC max load fraction of nameplate",
    )
    if (
        max_load_fraction_of_nameplate is not None
        and max_load_fraction_of_nameplate < flat_load_fraction_of_nameplate
    ):
        raise ValueError(
            "DC max load fraction of nameplate must be greater than or equal to the flat load fraction"
        )
    backup_load_shedding_marginal_cost = _coerce_non_negative_float(
        dc_config.get("backup_load_shedding_marginal_cost", scenario_config.get("voll", 6000.0)),
        "DC backup load shedding marginal cost",
    )
    preferred_load_shedding_discount_per_mwh = _coerce_non_negative_float(
        dc_config.get("preferred_load_shedding_discount_per_mwh", 0.0),
        "Preferred DC / parent load shedding discount",
    )
    scenario_voll = _coerce_non_negative_float(
        scenario_config.get("voll", 6000.0),
        "Scenario VoLL",
    )
    if preferred_load_shedding_discount_per_mwh >= scenario_voll:
        raise ValueError(
            "Preferred DC / parent load shedding discount must be smaller than the scenario VoLL"
        )
    preferred_load_shedding_marginal_cost = (
        scenario_voll - preferred_load_shedding_discount_per_mwh
        if preferred_load_shedding_discount_per_mwh > 0
        else None
    )
    coordinate_offsets = _get_dc_bus_coordinate_offsets(network, dc_config)

    snapshot_weightings = _get_snapshot_weightings(network, network.snapshots)

    logger.info("=" * 80)
    logger.info("APPLYING DC LOAD-BUS MODIFICATION")
    logger.info("=" * 80)
    logger.info(
        "Configured parent buses: %s",
        ", ".join(map(str, configured_parent_buses)),
    )
    logger.info(
        "Default DC demand values: inflexible %.2f MW, flexible %.2f MW",
        default_inflexible_demand_mw,
        default_flexible_demand_mw,
    )
    logger.info(
        "Default DC local assets: solar %.2f MW, battery %.2f MW / %.2f h, backup load shedding %.2f MW",
        default_solar_p_nom_mw,
        default_battery_p_nom_mw,
        battery_max_hours,
        default_backup_load_shedding_p_nom_mw,
    )
    logger.info(
        "Default parent-bus local assets: solar %.2f MW, battery %.2f MW / %.2f h",
        default_parent_bus_solar_p_nom_mw,
        default_parent_bus_battery_p_nom_mw,
        default_parent_bus_battery_max_hours,
    )
    logger.info(
        "Battery charge from onsite sources only: %s",
        battery_charge_from_onsite_sources_only,
    )
    if max_load_fraction_of_nameplate is None:
        logger.info(
            "DC load shape: %.1f%% flat baseline, no max nameplate cap",
            flat_load_fraction_of_nameplate * 100.0,
        )
    else:
        logger.info(
            "DC load shape: %.1f%% flat baseline, %.1f%% max nameplate cap",
            flat_load_fraction_of_nameplate * 100.0,
            max_load_fraction_of_nameplate * 100.0,
        )
    logger.info(
        "DC flexible shift cost: %.3f £/MWh shifted (%.3f £/MWh per direction)",
        flexible_shift_marginal_cost,
        per_direction_shift_marginal_cost,
    )
    if preferred_load_shedding_marginal_cost is None:
        logger.info("Preferred DC / parent load shedding cost: disabled")
    else:
        logger.info(
            "Preferred DC / parent load shedding cost: £%.3f/MWh (discount £%.3f/MWh from VoLL)",
            preferred_load_shedding_marginal_cost,
            preferred_load_shedding_discount_per_mwh,
        )
    if flexible_recovery_max_fraction is None:
        logger.info("DC flexible recovery cap: unrestricted")
    else:
        logger.info(
            "DC flexible recovery cap: %.2f x flexible demand MW",
            flexible_recovery_max_fraction,
        )
    if flexible_recovery_activation_profile is None:
        logger.info("DC flexible recovery demand profile: unrestricted")
    else:
        logger.info(
            "DC flexible recovery demand profile: restricted to %d / %d low-demand snapshots (%s)",
            int(flexible_recovery_activation_profile.sum()),
            len(flexible_recovery_activation_profile),
            flexible_recovery_activation_metadata.get("mode", "unknown"),
        )
    if flexible_relief_activation_profiles is None:
        logger.info("DC flexible relief dispatch profile: unrestricted")
    else:
        active_counts = flexible_relief_activation_metadata.get(
            "active_hours_count_by_parent_bus",
            {},
        )
        logger.info(
            "DC flexible relief dispatch profile: fixed full relief in bus-specific peak net-load snapshots (%s; active hours by parent bus: %s)",
            flexible_relief_activation_metadata.get("mode", "unknown"),
            ", ".join(
                f"{parent_bus}={count}"
                for parent_bus, count in sorted(active_counts.items())
            ) or "none",
        )
    logger.info("DC flexible energy balance period: %s", flexible_energy_balance_period)
    logger.info(
        "DC bus visualization offsets: x +%.3f, y +%.3f, lon +%.5f, lat +%.5f",
        coordinate_offsets["x"],
        coordinate_offsets["y"],
        coordinate_offsets["lon"],
        coordinate_offsets["lat"],
    )
    for dc_bus_config in active_dc_bus_configs:
        logger.info(
            "%s values: nameplate %.2f MW, inflexible %.2f MW, flexible %.2f MW, DC solar %.2f MW, DC battery %.2f MW, DC backup %.2f MW, parent solar %.2f MW, parent battery %.2f MW / %.2f h",
            dc_bus_config.parent_bus_name,
            dc_bus_config.nameplate_demand_mw,
            dc_bus_config.inflexible_demand_mw,
            dc_bus_config.flexible_demand_mw,
            dc_bus_config.solar_p_nom_mw,
            dc_bus_config.battery_p_nom_mw,
            dc_bus_config.backup_load_shedding_p_nom_mw,
            dc_bus_config.parent_bus_solar_p_nom_mw,
            dc_bus_config.parent_bus_battery_p_nom_mw,
            dc_bus_config.parent_bus_battery_max_hours,
        )

    for carrier in ["dc_feeder", "dc_flexible_demand", "solar_pv", "Battery", "load_shedding"]:
        _ensure_carrier(network, carrier)

    preferred_parent_load_shedding_generators: list[str] = []

    for dc_bus_config in dc_bus_configs:
        if (
            dc_bus_config.inflexible_demand_mw == 0
            and dc_bus_config.flexible_demand_mw == 0
            and dc_bus_config.solar_p_nom_mw == 0
            and dc_bus_config.battery_p_nom_mw == 0
            and dc_bus_config.backup_load_shedding_p_nom_mw == 0
            and dc_bus_config.parent_bus_solar_p_nom_mw == 0
            and dc_bus_config.parent_bus_battery_p_nom_mw == 0
        ):
            logger.info(
                "Skipping DC bus for %s because demand and local asset values are zero",
                dc_bus_config.parent_bus_name,
            )
            continue

        parent_bus_name = dc_bus_config.parent_bus_name
        suffix = _normalize_identifier(parent_bus_name)
        dc_bus_name = f"DC_{suffix}"
        dc_link_name = f"DC_link_{suffix}"
        onsite_bus_name = f"DC_onsite_{suffix}"
        onsite_link_name = f"DC_onsite_link_{suffix}"
        fixed_load_name = f"DC_fixed_load_{suffix}"
        flexible_baseline_load_name = f"DC_flexible_baseline_{suffix}"
        flex_load_name = f"DC_flexible_load_{suffix}"
        flex_relief_name = f"DC_flexible_relief_{suffix}"
        solar_gen_name = f"DC_solar_{suffix}"
        backup_load_shedding_name = f"load_shedding_DC_onsite_{suffix}"
        battery_name = f"DC_battery_{suffix}"
        parent_solar_gen_name = f"DC_parent_solar_{suffix}"
        parent_battery_name = f"DC_parent_battery_{suffix}"
        inflexible_demand_mw = dc_bus_config.inflexible_demand_mw
        flexible_demand_mw = dc_bus_config.flexible_demand_mw
        nameplate_demand_mw = dc_bus_config.nameplate_demand_mw
        configured_flat_dc_load_mw = nameplate_demand_mw * flat_load_fraction_of_nameplate
        fixed_dc_load_mw = (
            configured_flat_dc_load_mw
            if flexible_demand_mw == 0
            else max(configured_flat_dc_load_mw, inflexible_demand_mw)
        )
        max_dc_load_mw = (
            None
            if max_load_fraction_of_nameplate is None
            else nameplate_demand_mw * max_load_fraction_of_nameplate
        )
        if flexible_demand_mw > 0 and configured_flat_dc_load_mw < inflexible_demand_mw:
            logger.warning(
                "DC flat load for %s (%.2f MW) is below inflexible demand (%.2f MW); clipping baseline to the inflexible floor.",
                parent_bus_name,
                configured_flat_dc_load_mw,
                inflexible_demand_mw,
            )
        relief_headroom_mw = max(fixed_dc_load_mw - inflexible_demand_mw, 0.0)
        recovery_headroom_mw = (
            float("inf")
            if max_dc_load_mw is None
            else max(max_dc_load_mw - fixed_dc_load_mw, 0.0)
        )
        solar_p_nom_mw = dc_bus_config.solar_p_nom_mw
        battery_p_nom_mw = dc_bus_config.battery_p_nom_mw
        backup_load_shedding_p_nom_mw = dc_bus_config.backup_load_shedding_p_nom_mw
        parent_bus_solar_p_nom_mw = dc_bus_config.parent_bus_solar_p_nom_mw
        parent_bus_battery_p_nom_mw = dc_bus_config.parent_bus_battery_p_nom_mw
        parent_bus_battery_max_hours = dc_bus_config.parent_bus_battery_max_hours

        if dc_bus_name in network.buses.index:
            raise ValueError(f"Cannot add DC bus '{dc_bus_name}' because it already exists")

        parent_bus = network.buses.loc[parent_bus_name]
        bus_attrs = _select_bus_attrs(parent_bus, coordinate_offsets)
        network.add("Bus", dc_bus_name, **bus_attrs)
        network.add(
            "Link",
            dc_link_name,
            bus0=parent_bus_name,
            bus1=dc_bus_name,
            p_nom=link_p_nom_mw,
            efficiency=1.0,
            p_min_pu=0.0,
            p_max_pu=1.0,
            marginal_cost=0.0,
            carrier="dc_feeder",
        )

        local_asset_bus_name = dc_bus_name
        use_onsite_asset_bus = battery_charge_from_onsite_sources_only and battery_p_nom_mw > 0
        if use_onsite_asset_bus:
            if onsite_bus_name in network.buses.index:
                raise ValueError(f"Cannot add onsite asset bus '{onsite_bus_name}' because it already exists")

            onsite_bus_attrs = _select_bus_attrs(
                parent_bus,
                _scale_coordinate_offsets(coordinate_offsets, 2.0),
            )
            network.add("Bus", onsite_bus_name, **onsite_bus_attrs)
            network.add(
                "Link",
                onsite_link_name,
                bus0=onsite_bus_name,
                bus1=dc_bus_name,
                p_nom=link_p_nom_mw,
                efficiency=1.0,
                p_min_pu=0.0,
                p_max_pu=1.0,
                marginal_cost=0.0,
                carrier="dc_feeder",
            )
            local_asset_bus_name = onsite_bus_name
            if solar_p_nom_mw <= 0 and backup_load_shedding_p_nom_mw <= 0:
                logger.warning(
                    "DC battery %s is restricted to onsite charging, but %s has no local solar or backup load shedding configured.",
                    battery_name,
                    parent_bus_name,
                )

        if fixed_dc_load_mw > 0:
            network.add("Load", fixed_load_name, bus=dc_bus_name, p_set=fixed_dc_load_mw)
            network.loads_t.p_set[fixed_load_name] = pd.Series(
                fixed_dc_load_mw,
                index=network.snapshots,
                dtype=float,
            )

        if flexible_demand_mw > 0 and relief_headroom_mw > 0 and recovery_headroom_mw > 0:
            network.add(
                "Load",
                flexible_baseline_load_name,
                bus=dc_bus_name,
                p_set=0.0,
            )
            network.loads_t.p_set[flexible_baseline_load_name] = pd.Series(
                0.0,
                index=network.snapshots,
                dtype=float,
            )
            balance_snapshots, balance_targets = build_periodic_flexible_demand_targets(
                network.snapshots,
                snapshot_weightings,
                flexible_demand_mw,
                flexible_energy_balance_period,
            )
            flexible_recovery_p_nom_mw = _get_flexible_p_nom_mw(
                balance_targets,
                snapshot_weightings,
            )
            recovery_dispatch_cap_mw = flexible_recovery_p_nom_mw
            if flexible_recovery_max_fraction is not None:
                recovery_dispatch_cap_mw = min(
                    recovery_dispatch_cap_mw,
                    flexible_demand_mw * flexible_recovery_max_fraction,
                )
            recovery_dispatch_cap_mw = min(
                recovery_dispatch_cap_mw,
                recovery_headroom_mw,
            )
            flexible_recovery_p_max_pu = _build_flexible_recovery_p_max_pu(
                network.snapshots,
                flexible_recovery_p_nom_mw,
                recovery_dispatch_cap_mw,
                flexible_recovery_activation_profile,
            )
            network.add(
                "Generator",
                flex_load_name,
                bus=dc_bus_name,
                p_nom=flexible_recovery_p_nom_mw,
                p_min_pu=0.0,
                p_max_pu=1.0,
                marginal_cost=per_direction_shift_marginal_cost,
                capital_cost=0.0,
                sign=-1.0,
                carrier="dc_flexible_demand",
                committable=False,
            )
            if not flexible_recovery_p_max_pu.eq(1.0).all():
                network.generators_t.p_max_pu[flex_load_name] = flexible_recovery_p_max_pu
            network.add(
                "Generator",
                flex_relief_name,
                bus=dc_bus_name,
                p_nom=relief_headroom_mw,
                p_min_pu=0.0,
                p_max_pu=1.0,
                marginal_cost=per_direction_shift_marginal_cost,
                capital_cost=0.0,
                sign=1.0,
                carrier="dc_flexible_demand",
                committable=False,
            )
            flexible_relief_activation_profile = None
            if flexible_relief_activation_profiles is not None:
                flexible_relief_activation_profile = flexible_relief_activation_profiles.get(
                    parent_bus_name
                )
            if flexible_relief_activation_profile is not None:
                network.generators_t.p_min_pu[flex_relief_name] = flexible_relief_activation_profile
                network.generators_t.p_max_pu[flex_relief_name] = flexible_relief_activation_profile
            modifications.flexible_demand_constraints.append(
                FlexibleDemandConstraint(
                    recovery_generator_name=flex_load_name,
                    relief_generator_name=flex_relief_name,
                    parent_bus=parent_bus_name,
                    dc_bus=dc_bus_name,
                    balance_period=flexible_energy_balance_period,
                    balance_snapshots=balance_snapshots,
                )
            )
        elif flexible_demand_mw > 0:
            logger.info(
                "Skipping flexible DC shifting at %s because the flat baseline has no feasible room to move within the configured min/max bounds.",
                parent_bus_name,
            )

        if preferred_load_shedding_marginal_cost is not None:
            preferred_parent_load_shedding_generators.extend(
                _lower_load_shedding_cost_at_bus(
                    network,
                    parent_bus_name,
                    preferred_load_shedding_marginal_cost,
                )
            )

        if solar_p_nom_mw > 0:
            network.add(
                "Generator",
                solar_gen_name,
                bus=local_asset_bus_name,
                p_nom=solar_p_nom_mw,
                p_min_pu=0.0,
                p_max_pu=1.0,
                marginal_cost=solar_marginal_cost,
                capital_cost=0.0,
                carrier="solar_pv",
                committable=False,
            )
            network.generators_t.p_max_pu[solar_gen_name] = _build_dc_solar_profile(
                network,
                parent_bus_name,
                logger,
            )

        if backup_load_shedding_p_nom_mw > 0:
            network.add(
                "Generator",
                backup_load_shedding_name,
                bus=local_asset_bus_name,
                p_nom=backup_load_shedding_p_nom_mw,
                p_min_pu=0.0,
                p_max_pu=1.0,
                marginal_cost=backup_load_shedding_marginal_cost,
                capital_cost=0.0,
                carrier="load_shedding",
                committable=False,
            )

        if parent_bus_solar_p_nom_mw > 0:
            network.add(
                "Generator",
                parent_solar_gen_name,
                bus=parent_bus_name,
                p_nom=parent_bus_solar_p_nom_mw,
                p_min_pu=0.0,
                p_max_pu=1.0,
                marginal_cost=solar_marginal_cost,
                capital_cost=0.0,
                carrier="solar_pv",
                committable=False,
            )
            network.generators_t.p_max_pu[parent_solar_gen_name] = _build_dc_solar_profile(
                network,
                parent_bus_name,
                logger,
            )

        if battery_p_nom_mw > 0:
            network.add(
                "StorageUnit",
                battery_name,
                bus=local_asset_bus_name,
                p_nom=battery_p_nom_mw,
                max_hours=battery_max_hours,
                efficiency_store=battery_efficiency_store,
                efficiency_dispatch=battery_efficiency_dispatch,
                standing_loss=battery_standing_loss,
                marginal_cost=battery_marginal_cost,
                capital_cost=0.0,
                carrier="Battery",
                cyclic_state_of_charge=battery_cyclic_state_of_charge,
            )

        if parent_bus_battery_p_nom_mw > 0:
            network.add(
                "StorageUnit",
                parent_battery_name,
                bus=parent_bus_name,
                p_nom=parent_bus_battery_p_nom_mw,
                max_hours=parent_bus_battery_max_hours,
                efficiency_store=battery_efficiency_store,
                efficiency_dispatch=battery_efficiency_dispatch,
                standing_loss=battery_standing_loss,
                marginal_cost=battery_marginal_cost,
                capital_cost=0.0,
                carrier="Battery",
                cyclic_state_of_charge=battery_cyclic_state_of_charge,
            )

        modifications.applied_modifications.append(dc_bus_name)
        logger.info(
            "Added %s connected to %s with one-way link, DC demand components, optional DC-bus solar/battery/backup load shedding, and optional parent-bus solar/battery",
            dc_bus_name,
            parent_bus_name,
        )

    network.meta = getattr(network, "meta", {}) or {}
    network.meta.setdefault("network_modifications", {})
    network.meta["network_modifications"]["dc_load_buses"] = {
        "enabled": True,
        "parent_buses": [config.parent_bus_name for config in active_dc_bus_configs],
        "applied_dc_buses": list(modifications.applied_modifications),
        "inflexible_demand_mw": default_inflexible_demand_mw,
        "flexible_demand_mw": default_flexible_demand_mw,
        "solar_p_nom_mw": default_solar_p_nom_mw,
        "solar_marginal_cost": solar_marginal_cost,
        "battery_p_nom_mw": default_battery_p_nom_mw,
        "backup_load_shedding_p_nom_mw": default_backup_load_shedding_p_nom_mw,
        "parent_bus_solar_p_nom_mw": default_parent_bus_solar_p_nom_mw,
        "parent_bus_battery_p_nom_mw": default_parent_bus_battery_p_nom_mw,
        "parent_bus_battery_max_hours": default_parent_bus_battery_max_hours,
        "battery_max_hours": battery_max_hours,
        "battery_efficiency_store": battery_efficiency_store,
        "battery_efficiency_dispatch": battery_efficiency_dispatch,
        "battery_marginal_cost": battery_marginal_cost,
        "battery_standing_loss": battery_standing_loss,
        "battery_cyclic_state_of_charge": battery_cyclic_state_of_charge,
        "battery_charge_from_onsite_sources_only": battery_charge_from_onsite_sources_only,
        "flat_load_fraction_of_nameplate": flat_load_fraction_of_nameplate,
        "max_load_fraction_of_nameplate": max_load_fraction_of_nameplate,
        "backup_load_shedding_marginal_cost": backup_load_shedding_marginal_cost,
        "preferred_load_shedding_discount_per_mwh": preferred_load_shedding_discount_per_mwh,
        "preferred_load_shedding_marginal_cost": preferred_load_shedding_marginal_cost,
        "preferred_parent_load_shedding_generators": sorted(
            set(preferred_parent_load_shedding_generators)
        ),
        "flexible_shift_marginal_cost": flexible_shift_marginal_cost,
        "flexible_energy_balance_period": flexible_energy_balance_period,
        "flexible_recovery_max_fraction_of_flexible_demand": flexible_recovery_max_fraction,
        "flexible_recovery_activation": dict(flexible_recovery_activation_metadata),
        "flexible_relief_activation": dict(flexible_relief_activation_metadata),
        "visualization_offsets": dict(coordinate_offsets),
        "bus_overrides": {
            bus_name: dict(bus_overrides[_normalize_identifier(bus_name)])
            for bus_name in configured_parent_buses
            if _normalize_identifier(bus_name) in bus_overrides
        },
        "applied_bus_demands_mw": {
            config.parent_bus_name: {
                "dc_bus": f"DC_{_normalize_identifier(config.parent_bus_name)}",
                "nameplate_demand_mw": config.nameplate_demand_mw,
                "fixed_dc_load_mw": (
                    config.nameplate_demand_mw * flat_load_fraction_of_nameplate
                    if config.flexible_demand_mw == 0
                    else max(
                        config.nameplate_demand_mw * flat_load_fraction_of_nameplate,
                        config.inflexible_demand_mw,
                    )
                ),
                "fixed_flat_load_mw": config.nameplate_demand_mw * flat_load_fraction_of_nameplate,
                "flexible_baseline_load_mw": 0.0,
                "max_load_mw": (
                    None
                    if max_load_fraction_of_nameplate is None
                    else config.nameplate_demand_mw * max_load_fraction_of_nameplate
                ),
                "inflexible_demand_mw": config.inflexible_demand_mw,
                "flexible_demand_mw": config.flexible_demand_mw,
                "solar_p_nom_mw": config.solar_p_nom_mw,
                "battery_p_nom_mw": config.battery_p_nom_mw,
                "backup_load_shedding_p_nom_mw": config.backup_load_shedding_p_nom_mw,
                "parent_bus_solar_p_nom_mw": config.parent_bus_solar_p_nom_mw,
                "parent_bus_battery_p_nom_mw": config.parent_bus_battery_p_nom_mw,
                "parent_bus_battery_max_hours": config.parent_bus_battery_max_hours,
            }
            for config in active_dc_bus_configs
        },
    }

    logger.info("Applied %d DC load-bus modification(s)", len(modifications.applied_modifications))
    logger.info("=" * 80)
    return modifications


def _get_generator_dispatch_variable(model: Any) -> Any:
    """Fetch the PyPSA/Linopy generator dispatch variable."""

    if hasattr(model, "__getitem__"):
        try:
            return model["Generator-p"]
        except Exception:
            pass
    if hasattr(model, "variables") and "Generator-p" in model.variables:
        return model.variables["Generator-p"]
    raise KeyError("Could not find 'Generator-p' in the optimization model")


def _select_named_variable(
    variable: Any,
    snapshots: tuple[pd.Timestamp, ...],
    component_name: str,
    component_label: str,
) -> Any:
    """Select rows for a single named component over a set of snapshots."""

    dims = list(getattr(variable, "dims", []))
    snapshot_dim = next((dim for dim in dims if "snapshot" in str(dim).lower()), None)
    component_dim = next(
        (dim for dim in dims if str(dim).lower() in {component_label.lower(), "name"}),
        None,
    )

    selectors: list[Callable[[], Any]] = []
    if snapshot_dim and component_dim:
        selectors.extend(
            [
                lambda: variable.sel({snapshot_dim: list(snapshots), component_dim: component_name}),
                lambda: variable.loc[{snapshot_dim: list(snapshots), component_dim: component_name}],
            ]
        )
    selectors.extend(
        [
            lambda: variable.loc[list(snapshots), component_name],
            lambda: variable.loc[:, component_name].loc[list(snapshots)],
        ]
    )

    last_error: Exception | None = None
    for selector in selectors:
        try:
            return selector()
        except Exception as exc:
            last_error = exc
            continue

    raise KeyError(
        f"Could not select variable for {component_label} '{component_name}' over snapshots "
        f"{snapshots[:3]}..."
    ) from last_error


def _select_generator_dispatch(dispatch_var: Any, snapshots: tuple[pd.Timestamp, ...], generator_name: str) -> Any:
    """Select generator dispatch rows for a single generator over a set of snapshots."""

    return _select_named_variable(dispatch_var, snapshots, generator_name, "generator")


def _sum_weighted_dispatch(dispatch: Any, snapshot_weightings: pd.Series) -> Any:
    """Return the weighted sum of a dispatch expression over its snapshot dimension."""

    dims = tuple(getattr(dispatch, "dims", ()))
    coord_dims = tuple(getattr(dispatch, "coord_dims", ()))
    snapshot_dim = next((dim for dim in coord_dims if "snapshot" in str(dim).lower()), None)
    if snapshot_dim is None:
        snapshot_dim = next((dim for dim in dims if "snapshot" in str(dim).lower()), None)
    if snapshot_dim is None:
        raise KeyError("Could not identify a snapshot dimension for weighted dispatch")

    dispatch_coords = getattr(dispatch, "coords", {})
    if snapshot_dim in dispatch_coords:
        snapshot_index = pd.Index(dispatch.coords[snapshot_dim].to_numpy())
    else:
        snapshot_index = snapshot_weightings.index

    weights = xr.DataArray(
        snapshot_weightings.loc[snapshot_index].to_numpy(dtype=float),
        coords={snapshot_dim: snapshot_index},
        dims=[snapshot_dim],
    )
    return (dispatch * weights).sum()


def build_network_modification_callback(
    modification_state: NetworkModificationState,
    logger: logging.Logger,
) -> Callable[[pypsa.Network, pd.Index], None] | None:
    """Create a PyPSA extra_functionality callback for custom modification constraints."""

    if not modification_state.has_custom_constraints:
        return None

    def extra_functionality(network: pypsa.Network, snapshots: pd.Index) -> None:
        dispatch_var = None
        snapshot_weightings = None

        if modification_state.flexible_demand_constraints:
            dispatch_var = _get_generator_dispatch_variable(network.model)
            snapshot_weightings = _get_snapshot_weightings(network, snapshots)
            for constraint in modification_state.flexible_demand_constraints:
                for period_start, period_snapshots in constraint.balance_snapshots.items():
                    relevant_snapshots = tuple(ts for ts in period_snapshots if ts in snapshots)
                    if not relevant_snapshots:
                        continue

                    recovery_dispatch = _select_generator_dispatch(
                        dispatch_var,
                        relevant_snapshots,
                        constraint.recovery_generator_name,
                    )
                    relief_dispatch = _select_generator_dispatch(
                        dispatch_var,
                        relevant_snapshots,
                        constraint.relief_generator_name,
                    )
                    relevant_weightings = snapshot_weightings.loc[list(relevant_snapshots)]
                    expr = _sum_weighted_dispatch(
                        recovery_dispatch - relief_dispatch,
                        relevant_weightings,
                    )
                    constraint_name = (
                        f"dc_{constraint.balance_period}_shift_balance_{_normalize_identifier(constraint.recovery_generator_name)}_{period_start.strftime('%Y%m%d')}"
                    )
                    network.model.add_constraints(expr == 0, name=constraint_name)

        logger.info(
            "Added %d periodic flexible-demand constraint set(s) for DC load buses",
            len(modification_state.flexible_demand_constraints),
        )

    return extra_functionality
