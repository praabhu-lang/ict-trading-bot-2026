#!/usr/bin/env bash
# One-time setup for the Schwab auto-login. Run it yourself in Cloud Shell: bash deploy/schwab_vip_setup.sh
#  1. stores your Schwab login ID and password in Google Secret Manager (typed hidden, never printed or saved to disk)
#  2. creates a Symantec VIP security token, stores its secret in Secret Manager, and shows its Credential ID and
#     live 6-digit codes so you can register it in Schwab's Security Center
#  3. lets only the bot's Cloud Run service account read the three secrets
set -euo pipefail
PROJECT="${PROJECT:-ai-trading-bot-507921}"
SA="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')-compute@developer.gserviceaccount.com"
gcloud services enable secretmanager.googleapis.com --project "$PROJECT"

put() {  # name value-on-stdin
  if gcloud secrets describe "$1" --project "$PROJECT" >/dev/null 2>&1; then
    gcloud secrets versions add "$1" --project "$PROJECT" --data-file=- >/dev/null
  else
    gcloud secrets create "$1" --project "$PROJECT" --replication-policy=automatic --data-file=- >/dev/null
  fi
  gcloud secrets add-iam-policy-binding "$1" --project "$PROJECT" --member "serviceAccount:$SA" \
    --role roles/secretmanager.secretAccessor >/dev/null
  echo "saved secret $1"
}

read -r -p "Schwab login ID: " LOGIN_ID
read -r -s -p "Schwab password (hidden): " PASSWORD; echo
printf %s "$LOGIN_ID" | put schwab-login-id
printf %s "$PASSWORD" | put schwab-password
unset PASSWORD

WORK="$(mktemp -d)"; chmod 700 "$WORK"; trap 'rm -rf "$WORK"' EXIT
python3 -m venv "$WORK/venv" >/dev/null
"$WORK/venv/bin/pip" install -q python-vipaccess==0.14.2
"$WORK/venv/bin/vipaccess" provision -t VSMT -o "$WORK/vip" >/dev/null
SECRET="$(awk '$1=="secret"{print $2}' "$WORK/vip")"
CRED_ID="$(awk '$1=="id"{print $2}' "$WORK/vip")"
EXPIRY="$(awk '$1=="expiry"{print $2}' "$WORK/vip")"
printf %s "$SECRET" | put schwab-totp-secret
unset SECRET

cat <<MSG

Now register the token with Schwab (in a browser, logged in to schwab.com):
  Security Center -> two-step verification / Security token -> add "Symantec VIP" token
  Credential ID:  $CRED_ID          (token expires $EXPIRY)
  Schwab asks for the current code, sometimes two in a row. Codes below refresh every 30 s; Ctrl+C when done.
  After that, choose the security token as your verification method, and keep text/call as a backup.

MSG
while true; do
  printf '\r  code: %s   (%2ss left) ' "$("$WORK/venv/bin/vipaccess" show -f "$WORK/vip")" "$((30 - $(date +%s) % 30))"
  sleep 1
done
