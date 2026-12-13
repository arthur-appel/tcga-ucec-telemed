#!/usr/bin/env bash
set -euo pipefail

# Baixa 6 amostras balanceadas (3 TP53=1, 3 TP53=0) do TCGA-UCEC via gdc-client

MANIFEST="data/ucec/gdc_manifest_sample6.txt"
SLIDES_DIR="data/ucec/slides"
TMP_DIR="data/ucec/_gdc_tmp"
GDC_BIN="./tools/gdc-client"

if [ ! -x "$GDC_BIN" ]; then
    echo "Erro: $GDC_BIN não encontrado ou sem permissão de execução."
    exit 1
fi

mkdir -p "$SLIDES_DIR" "$TMP_DIR"

echo "==> Baixando 6 amostras balanceadas do TCGA-UCEC (~616 MB)..."
"$GDC_BIN" download -m "$MANIFEST" -d "$TMP_DIR"

echo "==> Movendo arquivos .svs para $SLIDES_DIR..."
find "$TMP_DIR" -type f -name "*.svs" -exec mv -n {} "$SLIDES_DIR/" \;
rm -rf "$TMP_DIR"

echo "==> Concluído! Arquivos em $SLIDES_DIR:"
ls -lh "$SLIDES_DIR"
