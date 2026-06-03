"""
Helpers for exact-match aggregation of identical network components.

These utilities merge components that are identical in both static attributes
and selected time-varying inputs, summing their capacity fields while leaving
the optimization formulation unchanged.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Tuple

import pandas as pd
import pypsa
from pandas.util import hash_pandas_object


DEFAULT_IGNORE_COLUMNS = {
    "name",
    "build_year",
    "lifetime",
    "lon",
    "lat",
    "longitude",
    "latitude",
    "x",
    "y",
    "x_osgb36",
    "y_osgb36",
    "data_source",
    "country",
    "source",
}

STORAGE_OUTPUT_TIME_FIELDS = {
    "p",
    "p_dispatch",
    "p_store",
    "q",
    "state_of_charge",
    "spill",
    "mu_upper",
    "mu_lower",
    "mu_state_of_charge_set",
    "mu_energy_balance",
}


def _get_logger(logger: logging.Logger | None) -> logging.Logger:
    """Return the provided logger or a module logger fallback."""
    return logger if logger is not None else logging.getLogger(__name__)


def _hash_series(series: pd.Series) -> int:
    """Stable hash for time series columns."""
    if series is None or series.empty:
        return 0
    return int(hash_pandas_object(series, index=True).sum())


def _normalize_value(value, tol: float):
    """Round floats to reduce false negatives when comparing attributes."""
    if pd.isna(value):
        return None
    if isinstance(value, float):
        if abs(value) < tol:
            return 0.0
        return round(value, 9)
    return value


def _build_signature(
    df: pd.DataFrame,
    name: str,
    static_cols: List[str],
    time_fields: Iterable[str],
    time_data: Dict[str, pd.DataFrame | None],
    tol: float,
    skip_committable: bool = True,
) -> Tuple:
    """Generate a comparison signature for one component."""
    committable = bool(df.at[name, "committable"]) if "committable" in df.columns else False
    if skip_committable and committable:
        # Keep committable units distinct to avoid altering UC formulations.
        return ("committable", name)

    static_part = tuple(
        (col, _normalize_value(df.at[name, col], tol))
        for col in static_cols
    )

    time_part = []
    for field in time_fields:
        tdf = time_data.get(field)
        if tdf is not None and name in tdf.columns:
            time_part.append((field, _hash_series(tdf[name])))
        else:
            time_part.append((field, None))

    return (static_part, tuple(time_part))


def aggregate_identical_components(
    network: pypsa.Network,
    component: str,
    capacity_fields: List[str],
    time_fields: Iterable[str],
    include_committable: bool,
    tol: float,
    ignore_columns: Iterable[str] = DEFAULT_IGNORE_COLUMNS,
    signature_columns: Iterable[str] | None = None,
    exclude_name_prefixes: Iterable[str] | None = None,
    logger: logging.Logger | None = None,
    return_mapping: bool = False,
):
    """
    Aggregate identical components by summing capacity fields.

    Parameters
    ----------
    network : pypsa.Network
        Network to modify in-place.
    component : str
        Component attribute name, e.g. ``"storage_units"``.
    capacity_fields : list[str]
        Capacity-like fields to sum when merging.
    time_fields : iterable[str]
        Time-varying input fields that must match exactly.
    include_committable : bool
        Whether committable units are allowed to merge.
    tol : float
        Float comparison tolerance for static attributes.
    ignore_columns : iterable[str], optional
        Static columns ignored when building signatures.
    signature_columns : iterable[str], optional
        Explicit static columns to compare instead of auto-detecting them.
    exclude_name_prefixes : iterable[str], optional
        Component-name prefixes that should be kept distinct and never merged.
    logger : logging.Logger, optional
        Logger to write progress messages to.
    return_mapping : bool, optional
        When True, also return an ``old_name -> aggregated_name`` mapping for
        merged groups.

    Returns
    -------
    int or tuple[int, dict[str, str]]
        Number of removed components, optionally with the merge mapping.
    """
    log = _get_logger(logger)
    df = getattr(network, component)
    if df.empty:
        if return_mapping:
            return 0, {}
        return 0

    time_fields = list(time_fields or [])
    time_container = getattr(network, f"{component}_t", None)
    time_data: Dict[str, pd.DataFrame | None] = {}
    for field in time_fields:
        if time_container is not None and hasattr(time_container, field):
            time_data[field] = getattr(time_container, field)
        else:
            time_data[field] = None

    ignore = set(ignore_columns or [])
    if signature_columns:
        static_cols = [c for c in signature_columns if c in df.columns]
    else:
        static_cols = [
            c for c in df.columns
            if c not in capacity_fields + ["name"] and c not in ignore
        ]
    excluded_prefixes = tuple(str(prefix) for prefix in (exclude_name_prefixes or ()))

    groups: Dict[Tuple, List[str]] = {}
    for name in df.index:
        if excluded_prefixes and str(name).startswith(excluded_prefixes):
            groups.setdefault(("excluded_name", name), []).append(name)
            continue
        signature = _build_signature(
            df,
            name,
            static_cols,
            time_fields,
            time_data,
            tol,
            skip_committable=not include_committable,
        )
        groups.setdefault(signature, []).append(name)

    if all(len(members) == 1 for members in groups.values()):
        log.info(f"No identical {component} found to aggregate.")
        if return_mapping:
            return 0, {}
        return 0

    new_rows = []
    grouped_members: List[Tuple[List[str], str]] = []
    mapping: dict[str, str] = {}
    for members in groups.values():
        primary = members[0]
        base = df.loc[primary].copy()
        for field in capacity_fields:
            if field in df.columns:
                base[field] = df.loc[members, field].sum(min_count=1)
        new_name = primary if len(members) == 1 else f"{primary}__agg{len(members)}"
        base.name = new_name
        new_rows.append(base)
        grouped_members.append((members, new_name))
        if len(members) > 1:
            mapping.update({member: new_name for member in members})

    new_df = pd.DataFrame(new_rows)
    new_df.index.name = df.index.name
    setattr(network, component, new_df)

    # Rebuild selected time-series tables with aggregated names.
    if time_container is not None:
        for field in time_fields:
            tdf = time_data.get(field)
            if tdf is None:
                continue
            if tdf.empty:
                setattr(time_container, field, tdf.copy())
                continue

            new_ts = {}
            for members, new_name in grouped_members:
                source = members[0]
                if source in tdf.columns:
                    new_ts[new_name] = tdf[source]

            setattr(
                time_container,
                field,
                pd.DataFrame(new_ts, index=tdf.index),
            )

    removed = sum(len(members) - 1 for members in groups.values())
    log.info(
        f"Aggregated {removed} {component} into {len(new_rows)} groups "
        f"(from {len(df)})."
    )
    if return_mapping:
        return removed, mapping
    return removed


def aggregate_loads_by_bus(
    network: pypsa.Network,
    logger: logging.Logger | None = None,
) -> int:
    """Aggregate loads on the same bus by summing their time series."""
    log = _get_logger(logger)
    if network.loads.empty:
        return 0

    original_index_name = network.loads.index.name
    removed = 0
    new_rows = []
    new_p_set = {}
    new_q_set = {}

    p_set = getattr(network.loads_t, "p_set", None)
    q_set = getattr(network.loads_t, "q_set", None)

    for bus, group in network.loads.groupby("bus"):
        names = list(group.index)
        base = group.iloc[0].copy()
        new_name = names[0] if len(names) == 1 else f"{bus}_load"
        base.name = new_name
        new_rows.append(base)

        if p_set is not None and not p_set.empty:
            cols = [c for c in names if c in p_set.columns]
            if cols:
                new_p_set[new_name] = p_set[cols].sum(axis=1)
        if q_set is not None and not q_set.empty:
            cols = [c for c in names if c in q_set.columns]
            if cols:
                new_q_set[new_name] = q_set[cols].sum(axis=1)

        removed += len(names) - 1

    network.loads = pd.DataFrame(new_rows)
    network.loads.index.name = original_index_name or "load"
    if new_p_set:
        network.loads_t.p_set = pd.DataFrame(new_p_set, index=p_set.index)
    if new_q_set:
        network.loads_t.q_set = pd.DataFrame(new_q_set, index=q_set.index)

    if removed > 0:
        log.info(f"Aggregated {removed} loads by bus.")
    return removed


def get_active_storage_time_fields(network: pypsa.Network) -> list[str]:
    """
    Return non-empty storage input time-series fields that must match exactly.

    The solve path uses this to avoid missing time-dependent inputs such as
    ``inflow`` or ``state_of_charge_set`` when deciding whether two storage
    units are truly identical.
    """
    if network.storage_units.empty:
        return []

    time_container = getattr(network, "storage_units_t", None)
    if time_container is None or not hasattr(time_container, "keys"):
        return []

    active_fields: list[str] = []
    for field in time_container.keys():
        if field in STORAGE_OUTPUT_TIME_FIELDS:
            continue
        time_df = getattr(time_container, field, None)
        if not isinstance(time_df, pd.DataFrame) or time_df.empty:
            continue
        if any(name in time_df.columns for name in network.storage_units.index):
            active_fields.append(field)

    return active_fields


def aggregate_storage_units(
    network: pypsa.Network,
    include_committable: bool = False,
    tol: float = 1e-9,
    time_fields: Iterable[str] | None = None,
    exclude_name_prefixes: Iterable[str] | None = None,
    logger: logging.Logger | None = None,
    return_mapping: bool = False,
):
    """Aggregate exact-match storage units, preserving all active input series."""
    fields_to_compare = list(time_fields) if time_fields is not None else get_active_storage_time_fields(network)
    return aggregate_identical_components(
        network,
        "storage_units",
        capacity_fields=["p_nom", "p_nom_min", "p_nom_max"],
        time_fields=fields_to_compare,
        include_committable=include_committable,
        tol=tol,
        exclude_name_prefixes=exclude_name_prefixes,
        logger=logger,
        return_mapping=return_mapping,
    )
