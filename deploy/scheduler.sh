#!/usr/bin/env bash
# Create/update Cloud Scheduler triggers and pause the old ones that ran the broken jobs.
set -euo pipefail
PROJECT="${PROJECT:-ai-trading-bot-507921}"
REGION="${REGION:-us-central1}"
SA="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')-compute@developer.gserviceaccount.com"

upsert() {  # name schedule job
  local uri="https://$REGION-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/$PROJECT/jobs/$3:run"
  local verb=create
  gcloud scheduler jobs describe "$1" --project "$PROJECT" --location "$REGION" >/dev/null 2>&1 && verb=update
  gcloud scheduler jobs "$verb" http "$1" --project "$PROJECT" --location "$REGION" \
    --schedule "$2" --time-zone America/New_York --uri "$uri" --http-method POST \
    --oauth-service-account-email "$SA" --oauth-token-scope https://www.googleapis.com/auth/cloud-platform
}

upsert ict-premarket   "45 8 * * 1-5"       ai-trading-premarket
upsert ict-engine-open "30,45 9 * * 1-5"    ai-trading-engine
upsert ict-engine-day  "*/15 10-15 * * 1-5" ai-trading-engine
upsert ict-gex-archive "0 18 * * 1-5"       ai-trading-gexarchive
upsert ict-nightly     "15 18 * * 1-5"      ai-trading-nightly
# Biotech gap scanner (paper): schedules removed 2026-12-14 (0/3, -$1,057 since Jun 4; bio_paper off). The job
# ai-trading-biotech is still deployed. To bring it back:
#   upsert ict-biotech-scan   "0,30 7 * * 1-5"  ai-trading-biotech   # pre-market gap scan 07:00, 07:30
#   upsert ict-biotech-scan8  "0 8 * * 1-5"     ai-trading-biotech   # ... and 08:00
#   upsert ict-biotech-settle "30 16 * * 1-5"   ai-trading-biotech   # settle on the regular-session bar

