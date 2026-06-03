import logging
import os
import sys
from pathlib import Path

import pandas as pd
import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

try:
    from scripts.utilities.logging_config import setup_logging
    logger = setup_logging("FES_demand_summary")
except Exception:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger("FES_demand_summary")


API_URL = "https://api.neso.energy/api/3/action/datastore_search"
MAX_RECORDS = 50000

retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET", "HEAD", "OPTIONS"],
)
adapter = HTTPAdapter(max_retries=retry_strategy)
http = requests.Session()
http.mount("https://", adapter)
http.mount("http://", adapter)


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_resource_id(resource_ids: dict, requested_year: int) -> tuple[int, str]:
    """
    Determine the appropriate resource ID for the requested FES year, with fallback logic.

    If the exact year is not available, this function will select the closest previous year. 
    If no previous years are available, it will select the closest future year.

    Args:
        resource_ids (dict): A dictionary mapping FES years to resource IDs.
        requested_year (int): The FES year for which to resolve the resource ID.

    Returns:
        tuple[int, str]: A tuple containing the resolved year and the corresponding resource ID.
    """
    if not resource_ids:
        raise RuntimeError("No ED1 demand summary resource IDs configured")

    normalized_ids = {int(year): value for year, value in resource_ids.items()}
    available_years = sorted(normalized_ids.keys())
    if requested_year in normalized_ids:
        return requested_year, normalized_ids[requested_year]

    fallback_candidates = [year for year in available_years if year <= requested_year]
    if fallback_candidates:
        fallback_year = max(fallback_candidates)
    else:
        fallback_year = max(available_years)

    logger.warning(
        "ED1 demand summary resource for %s not configured; using %s instead",
        requested_year,
        fallback_year,
    )
    return fallback_year, normalized_ids[fallback_year]


def fetch_ed1_demand_summary(resource_id: str) -> pd.DataFrame:
    """Fetch ED1 demand summary data from the NESO datastore using the specified resource ID."""
    response = http.get(
        API_URL,
        params={"resource_id": resource_id, "limit": MAX_RECORDS},
        timeout=60,
    )
    response.raise_for_status()

    payload = response.json()
    if not payload.get("success"):
        raise RuntimeError(f"NESO datastore_search returned unsuccessful response: {payload}")

    records = payload.get("result", {}).get("records", [])
    if not records:
        raise RuntimeError(f"No ED1 demand summary records returned for resource {resource_id}")

    df = pd.DataFrame.from_records(records)
    logger.info("Fetched %d ED1 demand summary rows", len(df))
    return df


if __name__ == "__main__":
    snk = globals().get("snakemake")

    if snk and hasattr(snk, "log") and snk.log:
        logger = setup_logging(snk.log[0])

    config_path = snk.input.config_file if snk else os.path.join("data", "FES", "FES_api_urls.yaml")
    fes_year = int(snk.params.fes_year) if snk else 2025
    output_path = snk.output.demand_summary if snk else os.path.join("resources", "FES", f"FES_{fes_year}_demand_summary_ed1.csv")

    try:
        config = load_config(config_path)
        resource_ids = config.get("demand_summary_ed1", {})
        resolved_year, resource_id = resolve_resource_id(resource_ids, fes_year)
        logger.info("Downloading ED1 demand summary for requested year %s using resource year %s", fes_year, resolved_year)
        data = fetch_ed1_demand_summary(resource_id)
        logger.info("Writing ED1 demand summary to %s", output_path)
        data.to_csv(output_path, index=False)
    except Exception as exc:
        logger.exception("Failed to build ED1 demand summary for FES year %s: %s", fes_year, exc)
        raise
