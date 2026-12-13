#!/usr/bin/env bash
set -euo pipefail

# Baixa metadados (train.csv) e 5 amostras .tiff do dataset PANDA (Kaggle)
# Pré-requisito: credenciais em ~/.kaggle/kaggle.json (chmod 600)

BASE_DIR="data/panda"
SLIDES_DIR="$BASE_DIR/slides"
COMPETITION="prostate-cancer-grade-assessment"
KAGGLE_BIN=".venv/bin/kaggle"

if [ ! -x "$KAGGLE_BIN" ]; then
    KAGGLE_BIN="kaggle"
fi

mkdir -p "$SLIDES_DIR"

if [ ! -f "$BASE_DIR/train.csv" ]; then
    echo "==> Baixando train.csv do PANDA..."
    "$KAGGLE_BIN" competitions download -c "$COMPETITION" -f train.csv -p "$BASE_DIR"
    if [ -f "$BASE_DIR/train.csv.zip" ]; then
        unzip -o "$BASE_DIR/train.csv.zip" -d "$BASE_DIR"
        rm -f "$BASE_DIR/train.csv.zip"
    fi
else
    echo "==> Já existe: $BASE_DIR/train.csv (pulando)"
fi

SAMPLES=(
    "001d865e65ef5d2579c190a0e0350d8f"
    "002a4db09dad406c85505a00fb6f6144"
    "00a7fb880dc12c5de82df39b30533da9"
    "08b92dd5bd510ff336949f1042c11991"
    "07106a451fdebeaa73f2db13f295bfb1"
)

for id in "${SAMPLES[@]}"; do
    tif_path="$SLIDES_DIR/${id}.tiff"
    if [ -f "$tif_path" ]; then
        echo "==> Já existe: $tif_path (pulando)"
        continue
    fi

    echo "==> Baixando amostra ${id}.tiff..."
    "$KAGGLE_BIN" competitions download -c "$COMPETITION" -f "train_images/${id}.tiff" -p "$SLIDES_DIR"

    if [ -f "$SLIDES_DIR/train_images/${id}.tiff.zip" ]; then
        unzip -o "$SLIDES_DIR/train_images/${id}.tiff.zip" -d "$SLIDES_DIR"
        rm -f "$SLIDES_DIR/train_images/${id}.tiff.zip"
    elif [ -f "$SLIDES_DIR/${id}.tiff.zip" ]; then
        unzip -o "$SLIDES_DIR/${id}.tiff.zip" -d "$SLIDES_DIR"
        rm -f "$SLIDES_DIR/${id}.tiff.zip"
    fi
done

rmdir "$SLIDES_DIR/train_images" 2>/dev/null || true

echo "==> Concluído! Arquivos em $SLIDES_DIR:"
ls -lh "$SLIDES_DIR"
