# Running the scenarios

All of the scenarios included in the modelling results are defined in `scenarios.yaml`. To obtain all of the results, you will need to uncomment and run all of the scenarios defined in `config.yaml`. To run a scenario, simply uncomment the desired scenario in `config.yaml` and run `snakemake -j 1`. 

It is possible to run multiple scenarios at once by uncommenting multiple scenarios in the `config.yaml`, however this may lead to out of memory (OOM) issues depending on available RAM. If this occurs, it is recommended to uncomment a single scenario and run simulations individually. 

