#!/usr/bin/env bash
set -euo pipefail

# Baixa amostras .svs do TCGA Pulmão usando o gdc-client e organiza os .svs direto em data/tcga/slides/

MANIFEST="data/tcga/gdc_manifest.txt"
SLIDES_DIR="data/tcga/slides"
TMP_DIR="data/tcga/_gdc_tmp"
GDC_BIN="./tools/gdc-client"

if [ ! -x "$GDC_BIN" ]; then
    echo "Erro: $GDC_BIN não encontrado ou sem permissão de execução."
    exit 1
fi

mkdir -p "$SLIDES_DIR" "$TMP_DIR"

echo "==> Baixando amostras TCGA via gdc-client..."
"$GDC_BIN" download -m "$MANIFEST" -d "$TMP_DIR"

echo "==> Movendo arquivos .svs para $SLIDES_DIR..."
find "$TMP_DIR" -type f -name "*.svs" -exec mv -n {} "$SLIDES_DIR/" \;
rm -rf "$TMP_DIR"

echo "==> Concluído! Arquivos em $SLIDES_DIR:"
ls -lh "$SLIDES_DIR"
