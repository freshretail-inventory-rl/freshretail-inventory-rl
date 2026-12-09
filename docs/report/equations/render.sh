#!/bin/sh
# Render each equation .tex to .svg (needs tectonic and pdftocairo). Run from this directory.
set -e
for f in *.tex; do
  tectonic -c minimal "$f"
  pdftocairo -svg "${f%.tex}.pdf" "${f%.tex}.svg"
  rm "${f%.tex}.pdf"
done
