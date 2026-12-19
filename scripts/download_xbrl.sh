#!/usr/bin/env bash
# Downloads NSE Integrated-Filing XBRL files listed in data/raw/xbrl/xbrl_index.txt
# Line format:  SYMBOL:<C|S><id_timestamp>,...   (C = consolidated, S = standalone)
cd "$(dirname "$0")/.." || exit 1
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/140.0"
while IFS=: read -r sym ids; do
  [ -z "$ids" ] && continue
  mkdir -p "data/raw/xbrl/$sym"
  for x in ${ids//,/ }; do
    kind=${x:0:1}; id=${x:1}; out="data/raw/xbrl/$sym/${kind}_${id}.xml"
    [ -s "$out" ] && continue
    curl -sL -A "$UA" -H "Referer: https://www.nseindia.in/" -o "$out" \
      "https://nsearchives.nseindia.in/corporate/xbrl/INTEGRATED_FILING_INDAS_${id}_WEB.xml"
    head -c 5 "$out" | grep -q "<?xml" || { echo "BAD $out"; rm -f "$out"; }
  done
done < data/raw/xbrl/xbrl_index.txt
