#!/bin/sh
# Start the API in the serving container.
#
#   RECO_MIGRATE=1 (default)  apply database migrations first; set 0 when a release job does it
#   RECO_LOAD_CATALOG=1       also load the catalog into the database (needed once per database)
#   PORT                      the port to listen on (hosts such as Cloud Run and Render set it)
#
# One worker on purpose: canary windows, the shadow queue and the rate limiter live in the process
# (docs/mlops.md), and a 512 MB host has no room for a second copy of the models.
set -eu

if [ ! -f "${RECO_DATA_DIR}/processed/items.parquet" ]; then
    echo "No catalog under ${RECO_DATA_DIR}/processed: mount a serving pack at /srv (docs/deploy.md)." >&2
    exit 1
fi
if [ "${RECO_MIGRATE:-1}" = "1" ]; then
    python -m reco serve migrate
fi
if [ "${RECO_LOAD_CATALOG:-0}" = "1" ]; then
    python -m reco serve load-catalog
fi
exec python -m uvicorn recoapi.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1 --no-access-log
