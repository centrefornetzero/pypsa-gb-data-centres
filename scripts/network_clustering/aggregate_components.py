"""
Aggregate identical network components to reduce problem size without
changing optimization results.

This merges generators/storage with identical attributes and time series,
summing their capacities. Intended to run after clustering as an optional
clean-up step.
"""

import logging
from pathlib import Path
from time import time

import pypsa

from scripts.utilities.network_io import load_network, save_network
from scripts.utilities.logging_config import setup_logging, log_execution_summary
from scripts.utilities.component_aggregation import (
    aggregate_identical_components,
    aggregate_loads_by_bus,
)

logger = setup_logging("aggregate_components", log_level="INFO")


def main():
    global logger
    if "snakemake" in globals() and hasattr(snakemake, "log") and snakemake.log:
        logger = setup_logging(snakemake.log[0])

    start_time = time()
    start_network_path = Path(snakemake.input.network)
    output_path = Path(snakemake.output.aggregated_network)
    agg_config = getattr(snakemake.params, "aggregation_config", {}) or {}

    if not agg_config.get("enabled", False):
        logger.info("Component aggregation disabled; copying clustered network.")
        network = load_network(start_network_path, custom_logger=logger)
        save_network(network, output_path, custom_logger=logger)
        return

    include_generators = agg_config.get("include_generators", True)
    include_storage_units = agg_config.get("include_storage_units", True)
    include_stores = agg_config.get("include_stores", False)
    include_loads = agg_config.get("include_loads", True)
    include_committable = agg_config.get("include_committable", False)
    tol = agg_config.get("tolerance", 1e-9)

    logger.info(f"Loading clustered network from {start_network_path}")
    network = load_network(start_network_path, custom_logger=logger)

    removed_total = 0
    if include_generators:
        removed_total += aggregate_identical_components(
            network,
            "generators",
            capacity_fields=["p_nom", "p_nom_min", "p_nom_max"],
            time_fields=["p_max_pu", "p_min_pu"],
            include_committable=include_committable,
            tol=tol,
            logger=logger,
        )

    if include_storage_units:
        removed_total += aggregate_identical_components(
            network,
            "storage_units",
            capacity_fields=["p_nom", "p_nom_min", "p_nom_max"],
            time_fields=["p_max_pu", "p_min_pu"],
            include_committable=include_committable,
            tol=tol,
            logger=logger,
        )

    if include_stores:
        removed_total += aggregate_identical_components(
            network,
            "stores",
            capacity_fields=["e_nom", "e_nom_min", "e_nom_max"],
            time_fields=["e_max_pu", "e_min_pu"],
            include_committable=include_committable,
            tol=tol,
            logger=logger,
        )

    if include_loads:
        removed_total += aggregate_loads_by_bus(network, logger=logger)

    logger.info(f"Total components removed via aggregation: {removed_total}")
    save_network(network, output_path, custom_logger=logger)

    log_execution_summary(
        logger,
        "Aggregate Identical Components",
        start_time,
        inputs={"network": str(start_network_path)},
        outputs={"aggregated_network": str(output_path)},
        context={
            "removed_components": removed_total,
            "include_generators": include_generators,
            "include_storage_units": include_storage_units,
            "include_stores": include_stores,
            "include_loads": include_loads,
        },
    )


if __name__ == "__main__":
    main()
