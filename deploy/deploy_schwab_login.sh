#!/usr/bin/env bash
# Build and deploy ONLY the Schwab auto-login job (src/schwab_autologin.py) and its daily 07:00 ET schedule.
# Does not touch the dashboard, engine or other jobs. Run deploy/schwab_vip_setup.sh once before this.
set -euo pipefail
PROJECT="${PROJECT:-ai-trading-bot-507921}"
REGION="${REGION:-us-central1}"
TAG="$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M%S)-login"
IMAGE="$REGION-docker.pkg.dev/$PROJECT/cloud-run-source-deploy/ict-schwab-login:$TAG"
cd "$(dirname "$0")/.."
[ -f env.yaml ] || { echo "env.yaml missing"; exit 1; }
for s in schwab-login-id schwab-password schwab-totp-secret; do
  gcloud secrets describe "$s" --project "$PROJECT" >/dev/null 2>&1 || { echo "secret $s missing: run deploy/schwab_vip_setup.sh"; exit 1; }
done

cat > /tmp/cloudbuild-schwab-login.yaml <<YAML
steps:
- name: gcr.io/cloud-builders/docker
  args: [build, -f, deploy/Dockerfile.schwab-login, -t, $IMAGE, .]
images: [$IMAGE]
YAML
gcloud builds submit --project "$PROJECT" --config /tmp/cloudbuild-schwab-login.yaml .

gcloud run jobs deploy ai-trading-schwab-login --project "$PROJECT" --region "$REGION" --image "$IMAGE" \
  --command python --args=-m,src.schwab_autologin --env-vars-file env.yaml \
  --set-secrets SCHWAB_LOGIN_ID=schwab-login-id:latest,SCHWAB_PASSWORD=schwab-password:latest,SCHWAB_TOTP_SECRET=schwab-totp-secret:latest \
  --memory 2Gi --cpu 1 --task-timeout 10m --max-retries 0

SA="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')-compute@developer.gserviceaccount.com"
URI="https://$REGION-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/$PROJECT/jobs/ai-trading-schwab-login:run"
verb=create
gcloud scheduler jobs describe ict-schwab-login --project "$PROJECT" --location "$REGION" >/dev/null 2>&1 && verb=update
gcloud scheduler jobs "$verb" http ict-schwab-login --project "$PROJECT" --location "$REGION" \
  --schedule "0 7 * * *" --time-zone America/New_York --uri "$URI" --http-method POST \
  --oauth-service-account-email "$SA" --oauth-token-scope https://www.googleapis.com/auth/cloud-platform

echo "Deployed $IMAGE. Test now (logs in even if the token is fresh):"
echo "  gcloud run jobs execute ai-trading-schwab-login --project $PROJECT --region $REGION --args=-m,src.schwab_autologin,--force --wait"
