#!/usr/bin/env bash
set -Eeuo pipefail

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  echo "This script is intended to be run, not sourced." >&2
  echo "Use: bash scripts/download_crem_db.sh" >&2
  return 1 2>/dev/null || exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BEFORE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEFAULT_DB_DIR="${BEFORE_DIR}/databases/crem"

DB_NAME="${CREM_DB_NAME:-chembl33_sa2_f5.db}"
DB_URL="${CREM_DB_URL:-https://zenodo.org/records/16909329/files/chembl33_sa2_f5.db.gz?download=1}"
DB_SHA256="${CREM_DB_SHA256:-e863c5de768df66d3bdf371895f24bf4fc0f1e0a534ca0fbde45fc0111f87283}"
UNCOMPRESSED_DB_SHA256="${CREM_DB_UNCOMPRESSED_SHA256:-ac43b0e9bf680dc4f213a5ecdc62d11f517476aeabba57f8921df9223ea1905b}"
DB_DIR="${CREM_DB_DIR:-${DEFAULT_DB_DIR}}"
FORCE=0

usage() {
  cat <<USAGE
Download and verify a CReM fragment database.

Usage:
  bash scripts/download_crem_db.sh [options]

Options:
  --db-name NAME             Output database name. Default: ${DB_NAME}
  --url URL                  Download URL. Default: ${DB_URL}
  --sha256 HEX               Expected SHA256 for the .gz file.
  --db-sha256 HEX            Expected SHA256 for the decompressed .db file.
  --db-dir DIR               Destination directory. Default: ${DB_DIR}
  --force                    Redownload and re-extract even if files exist.
  -h, --help                 Show this help.

Environment overrides:
  CREM_DB_NAME, CREM_DB_URL, CREM_DB_SHA256, CREM_DB_UNCOMPRESSED_SHA256, CREM_DB_DIR
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --db-name)
      DB_NAME="${2:?Missing value for --db-name}"
      shift 2
      ;;
    --url)
      DB_URL="${2:?Missing value for --url}"
      shift 2
      ;;
    --sha256)
      DB_SHA256="${2:?Missing value for --sha256}"
      shift 2
      ;;
    --db-sha256)
      UNCOMPRESSED_DB_SHA256="${2:?Missing value for --db-sha256}"
      shift 2
      ;;
    --db-dir)
      DB_DIR="${2:?Missing value for --db-dir}"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${DB_NAME}" ]]; then
  echo "DB name is empty." >&2
  exit 2
fi

if [[ "${DB_NAME}" == *.gz ]]; then
  GZ_NAME="${DB_NAME}"
  DB_NAME="${DB_NAME%.gz}"
else
  GZ_NAME="${DB_NAME}.gz"
fi

mkdir -p "${DB_DIR}"
GZ_PATH="${DB_DIR}/${GZ_NAME}"
DB_PATH="${DB_DIR}/${DB_NAME}"

require_command() {
  local cmd="$1"
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "Required command not found: ${cmd}" >&2
    exit 3
  fi
}

sha256_file() {
  sha256sum "$1" | awk '{print tolower($1)}'
}

verify_sha256() {
  local path="$1"
  local expected="$2"
  local label="$3"

  if [[ -z "${expected}" ]]; then
    echo "Skipping ${label} SHA256 verification because no expected hash was provided."
    return 0
  fi

  local actual
  actual="$(sha256_file "${path}")"
  if [[ "${actual}" != "$(echo "${expected}" | tr '[:upper:]' '[:lower:]')" ]]; then
    echo "${label} SHA256 mismatch." >&2
    echo "  file:     ${path}" >&2
    echo "  expected: ${expected}" >&2
    echo "  actual:   ${actual}" >&2
    return 1
  fi
  echo "${label} SHA256 OK: ${actual}"
}

require_command sha256sum
require_command gzip

if [[ ${FORCE} -eq 1 ]]; then
  rm -f "${GZ_PATH}" "${DB_PATH}"
fi

if [[ -f "${GZ_PATH}" ]]; then
  if verify_sha256 "${GZ_PATH}" "${DB_SHA256}" "compressed DB"; then
    echo "Using existing compressed DB: ${GZ_PATH}"
  else
    echo "Existing compressed DB is incomplete or stale; attempting resumable download."
  fi
fi

if [[ ! -f "${GZ_PATH}" ]] || ! verify_sha256 "${GZ_PATH}" "${DB_SHA256}" "compressed DB" >/dev/null 2>&1; then
  if command -v curl >/dev/null 2>&1; then
    echo "Downloading with curl resume support: ${DB_URL}"
    curl --fail --location --continue-at - --retry 5 --retry-delay 5 --output "${GZ_PATH}" "${DB_URL}"
  elif command -v wget >/dev/null 2>&1; then
    echo "Downloading with wget resume support: ${DB_URL}"
    wget --continue --output-document="${GZ_PATH}" "${DB_URL}"
  else
    echo "Neither curl nor wget is available." >&2
    exit 3
  fi
fi

verify_sha256 "${GZ_PATH}" "${DB_SHA256}" "compressed DB"

echo "Testing gzip integrity: ${GZ_PATH}"
gzip -t "${GZ_PATH}"

if [[ -f "${DB_PATH}" ]] && [[ ${FORCE} -eq 0 ]]; then
  if verify_sha256 "${DB_PATH}" "${UNCOMPRESSED_DB_SHA256}" "decompressed DB"; then
    echo "Using existing decompressed DB: ${DB_PATH}"
    exit 0
  fi
  echo "Existing decompressed DB failed verification; extracting again."
fi

echo "Extracting to: ${DB_PATH}"
gzip -dkf "${GZ_PATH}"

verify_sha256 "${DB_PATH}" "${UNCOMPRESSED_DB_SHA256}" "decompressed DB"

echo "CReM DB ready: ${DB_PATH}"