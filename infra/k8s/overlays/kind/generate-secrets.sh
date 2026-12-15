#!/usr/bin/env bash
# Random credentials for a throwaway cluster. secrets.env is git-ignored.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -f secrets.env ]]; then
  # An existing cluster's database keeps the password it was created with.
  echo "secrets.env already exists, keeping it"
  exit 0
fi
umask 077
{
  # Hex, so the password needs no escaping inside DATABASE_URL.
  echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)"
  echo "JWT_SECRET=$(openssl rand -hex 32)"
} > secrets.env
echo "wrote secrets.env"
