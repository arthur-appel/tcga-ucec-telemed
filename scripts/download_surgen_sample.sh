#!/usr/bin/env bash
set -euo pipefail

# Baixa amostras .czi do dataset SurGen (BioStudies S-BIAD1285)
# Uso:
#   bash scripts/download_surgen_sample.sh        # baixa todas as 9 amostras
#   bash scripts/download_surgen_sample.sh 2      # baixa apenas as 2 primeiras

OUT_DIR="data/surgen/slides"
LIMIT="${1:-0}"

URLS=(
    # Ordenado do menor para o maior (T166 tem ~0.49 GB, ideal para teste rápido)
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR1482_WSIs/SR1482_40X_HE_T166_01.czi"
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR1482_WSIs/SR1482_40X_HE_T081_01.czi"
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR1482_WSIs/SR1482_40X_HE_T016_01.czi"
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR1482_WSIs/SR1482_40X_HE_T292_01.czi"
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR1482_WSIs/SR1482_40X_HE_T132_01.czi"
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR1482_WSIs/SR1482_40X_HE_T434_01.czi"
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR1482_WSIs/SR1482_40X_HE_T338_01.czi"
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR1482_WSIs/SR1482_40X_HE_T280_01.czi"
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR1482_WSIs/SR1482_40X_HE_T421_01.czi"
)

mkdir -p "$OUT_DIR"

count=0
for url in "${URLS[@]}"; do
    if [ "$LIMIT" -gt 0 ] && [ "$count" -ge "$LIMIT" ]; then
        break
    fi

    filename="$(basename "$url")"
    dest="$OUT_DIR/$filename"
    echo "==> Baixando SurGen: $filename..."
    # -4 força IPv4; -c continua download interrompido
    wget -4 -c -O "$dest" "$url"
    count=$((count + 1))
done

echo "==> Concluído! Arquivos em $OUT_DIR:"
ls -lh "$OUT_DIR"
