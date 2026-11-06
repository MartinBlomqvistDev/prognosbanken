# Third-party data in this folder

The files here are archived copies of public data. They are not covered by the
repository's licence: each folder keeps the licence of its source.

## openmeteo_ifs/

ECMWF IFS forecast runs, fetched from Open-Meteo's single-runs API, model
`ecmwf_ifs`. [Weather data by Open-Meteo.com](https://open-meteo.com/), under
CC BY 4.0. They are fetched through Open-Meteo's free API, which is for
non-commercial use; this is a non-commercial personal project without
advertising or subscriptions.

Copyright "© 2024-2026 European Centre for Medium-Range Weather Forecasts
(ECMWF)". Source www.ecmwf.int.

Licence Statement: This data is published under a Creative Commons Attribution
4.0 International (CC BY 4.0). https://creativecommons.org/licenses/by/4.0/

Disclaimer: ECMWF does not accept any liability whatsoever for any error or
omission in the data, their availability, or for any loss or damage arising
from their use.

Changes: Open-Meteo serves the IFS output at points through its API. This
project keeps the 12 UTC run of each day at six points in and around SE4 and
eight variables, stored as one parquet file per month.

## entsoe_load_forecast/

Day-ahead total load forecast for SE4, from the ENTSO-E Transparency Platform
(https://transparency.entsoe.eu/), with Svenska kraftnät as the data provider,
under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

Changes: the documents are converted to one parquet file per month,
duplicates are removed, and a `first_seen_utc` column is added. That column is
when this pipeline first saw a value, not when it was published; a refetch
keeps the earliest sighting.
