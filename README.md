# PyPSA-GB Data Centre Flexibility

This repository is based on top of PyPSA-GB and includes the modifications required to model the impact 
of data centres on the GB electricity system. This version of PyPSA-GB allows you to replicate the work discussed in https://poweringai.centrefornetzero.org/. 


## Getting started
To install PyPSA-GB and get started, you can follow the [instructions](https://pypsa-gb.readthedocs.io/en/latest/getting_started/installation.html) for the main PyPSA-GB repository. 

## Downloading weather data
To run the scenarios you will need to download the ERA5 weather data for 2024. You can do this by running `snakemake -s Snakefile_cutouts --cores 1`. This should download weather data
to the folder `resources/atlite`. 


## Running the scenarios

All of the scenarios included in the modelling results are defined in `scenarios.yaml`. To obtain all of the results, you will need to uncomment and run all of the scenarios defined in `config.yaml`. To run a scenario, simply uncomment the desired scenario in `config.yaml` and run `snakemake -j 1`. 

**Note:** You will need to run the `AIGZ_high_growth_2030_full_year_holistic_transition` scenario before running the flexibility scenarios, as output data from the `AIGZ_high_growth_2030_full_year_holistic_transition` scenario is used as input to the flexibility scenarios.

It is possible to run multiple scenarios at once by uncommenting multiple scenarios in the `config.yaml`, however this may lead to out of memory (OOM) issues depending on available RAM. If this occurs, it is recommended to uncomment a single scenario and run simulations individually. 

## Analysing results
Once you have run all of the simulations, you can reproduce the figures in the paper by running `compare_simulations_FES_scenarios,ipynb` and `compare_simulations_peak_demand.ipynb`



## Additions for Data centre configuration

These are the changes compared to the original PyPSA-GB repo that were required to obtain the modelling results.

- Extra busses are added to represent data centre loads, using the `bus_overrides` in the config; 
```python
bus_overrides:
        Melksham:
          inflexible_demand_mw: 1200
          flexible_demand_mw: 0
```
- Downward flex (relief) is modelled as a negative generation source and is prescribed to only occur in the lowest peak net load hours of a reference scenario. 
- Reference net load for relief is:
  - local load
  - minus local renewable availability
- Upward flex (recovery) remains optimised by the solver.
- Recovery can be restricted to the lowest fraction of hours from a reference demand signal.
- Energy payback is enforced over the configured balance period - this can be over a week, over a few days or over the whole solve period.


## Miscellaneous Additions

- Nuclear is fixed to be 90% of it's historic output, to avoid the optimiser dispatching nuclear as a cheap and cycle-able generator
- A new rule for pulling in FES demand data from the ED1 file is added, so that existing data centre load can be removed from the total projected load (although currently this is commented out in src)
- Storage assets are aggregated up to the bus level when using the reduced network to reduce the number of constraints and variables, thus reducing solve time. 
- The option to constrain gas usage to a percentage of total demand is added. 
