#!/usr/bin/env bash
set -euo pipefail

# Downloads the AnimalCLEF competition data to scratch using the Kaggle CLI.
# Usage: SCRATCHDIR=/path/to/scratch ./download_data.sh

SCRATCHDIR=${SCRATCHDIR:-$HOME/scratch/animalclef-2026}
mkdir -p "$SCRATCHDIR"
echo "Downloading AnimalCLEF dataset to $SCRATCHDIR"

# requires `kaggle` CLI and that you have configured credentials via `kaggle config` or env vars
kaggle competitions download -c animal-clef-2026 -p "$SCRATCHDIR" --force

# unzip any downloaded zips into the same folder
for z in "$SCRATCHDIR"/*.zip; do
  [ -e "$z" ] || continue
  echo "Unzipping $z"
  unzip -o "$z" -d "$SCRATCHDIR"
done

echo "Data available at: $SCRATCHDIR"