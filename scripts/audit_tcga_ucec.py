"""Auditoria rápida do TCGA-UCEC via API pública do GDC (sem baixar imagens).

Consulta:
1. Lâminas diagnósticas (DX, SVS, acesso aberto) do projeto TCGA-UCEC.
2. Casos com dados de mutação somática (SSM) disponíveis no GDC.
3. Quais desses casos possuem mutação no gene TP53.

Gera um CSV limpo em data/ucec/tcga_ucec_tp53_metadata.csv cruzando
lâmina <-> paciente <-> label TP53 (0 = wild-type, 1 = mutado).
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import requests

GDC_API = "https://api.gdc.cancer.gov"
OUT_DIR = Path("data/ucec")


def gdc_post(endpoint: str, payload: dict) -> dict:
    resp = requests.post(f"{GDC_API}/{endpoint}", json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()


def fetch_diagnostic_svs() -> list[dict]:
    filters = {
        "op": "and",
        "content": [
            {"op": "=", "content": {"field": "cases.project.project_id", "value": "TCGA-UCEC"}},
            {"op": "=", "content": {"field": "data_type", "value": "Slide Image"}},
            {"op": "=", "content": {"field": "data_format", "value": "SVS"}},
            {"op": "=", "content": {"field": "access", "value": "open"}},
            {"op": "=", "content": {"field": "experimental_strategy", "value": "Diagnostic Slide"}},
        ],
    }
    payload = {
        "filters": filters,
        "fields": "file_id,file_name,file_size,md5sum,cases.case_id,cases.submitter_id",
        "format": "JSON",
        "size": 2000,
    }
    data = gdc_post("files", payload)
    return data["data"]["hits"]


def fetch_cases_with_ssm() -> set[str]:
    """Retorna submitter_ids de pacientes TCGA-UCEC que possuem dados de mutação (Masked Somatic Mutation)."""
    filters = {
        "op": "and",
        "content": [
            {"op": "=", "content": {"field": "project.project_id", "value": "TCGA-UCEC"}},
            {"op": "=", "content": {"field": "files.data_type", "value": "Masked Somatic Mutation"}},
        ],
    }
    payload = {
        "filters": filters,
        "fields": "case_id,submitter_id",
        "format": "JSON",
        "size": 2000,
    }
    data = gdc_post("cases", payload)
    return {hit["submitter_id"] for hit in data["data"]["hits"]}


def fetch_tp53_mutated_cases() -> set[str]:
    """Retorna submitter_ids de pacientes TCGA-UCEC com mutação somática em TP53."""
    filters = {
        "op": "and",
        "content": [
            {"op": "=", "content": {"field": "case.project.project_id", "value": "TCGA-UCEC"}},
            {"op": "=", "content": {"field": "ssm.consequence.transcript.gene.symbol", "value": "TP53"}},
        ],
    }
    payload = {
        "filters": filters,
        "fields": "case.submitter_id",
        "format": "JSON",
        "size": 5000,
    }
    data = gdc_post("ssm_occurrences", payload)
    return {
        hit["case"]["submitter_id"]
        for hit in data["data"]["hits"]
        if hit.get("case") and hit["case"].get("submitter_id")
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1/3 Consultando lâminas diagnósticas (DX, SVS, open) no GDC...")
    slides = fetch_diagnostic_svs()

    print("2/3 Consultando casos TCGA-UCEC com dados de mutação (SSM)...")
    ssm_cases = fetch_cases_with_ssm()

    print("3/3 Consultando casos TCGA-UCEC com mutação em TP53...")
    tp53_cases = fetch_tp53_mutated_cases()

    rows = []
    for hit in slides:
        cases = hit.get("cases") or []
        patient_id = cases[0]["submitter_id"] if cases else None
        if not patient_id:
            continue
        has_ssm = patient_id in ssm_cases
        label = (1 if patient_id in tp53_cases else 0) if has_ssm else None
        rows.append(
            {
                "patient_id": patient_id,
                "file_id": hit["file_id"],
                "file_name": hit["file_name"],
                "md5": hit.get("md5sum", ""),
                "size_bytes": hit.get("file_size", 0),
                "size_mb": round(hit.get("file_size", 0) / (1024 * 1024), 1),
                "has_ssm": has_ssm,
                "tp53_mutated": label,
            }
        )

    df = pd.DataFrame(rows).sort_values(["patient_id", "file_name"]).reset_index(drop=True)
    df_labeled = df.dropna(subset=["tp53_mutated"]).copy()
    df_labeled["tp53_mutated"] = df_labeled["tp53_mutated"].astype(int)

    out_csv = OUT_DIR / "tcga_ucec_tp53_metadata.csv"
    df_labeled.to_csv(out_csv, index=False)

    # Estatísticas por lâmina e por paciente
    pat_df = df_labeled.drop_duplicates(subset=["patient_id"])
    n_pos_pat = int((pat_df["tp53_mutated"] == 1).sum())
    n_neg_pat = int((pat_df["tp53_mutated"] == 0).sum())
    total_gb = df_labeled["size_bytes"].sum() / (1024**3)
    multi_slide_pats = int((df_labeled.groupby("patient_id").size() > 1).sum())

    print("\n" + "=" * 68)
    print("RESUMO DA AUDITORIA — TCGA-UCEC (Lâminas Diagnósticas DX + TP53)")
    print("=" * 68)
    print(f"Total de lâminas DX (.svs abertas):          {len(df)}")
    print(f"Pacientes únicos com lâmina DX:              {df['patient_id'].nunique()}")
    print(f"Casos TCGA-UCEC com sequenciamento (SSM):    {len(ssm_cases)}")
    print(f"Lâminas DX com label TP53 válido:            {len(df_labeled)}")
    print(f"Pacientes únicos com lâmina DX + TP53:       {len(pat_df)}")
    print(f"  -> TP53 Mutado    (1): {n_pos_pat:4d} pacientes ({100 * n_pos_pat / max(len(pat_df), 1):.1f}%)")
    print(f"  -> TP53 Wild-type (0): {n_neg_pat:4d} pacientes ({100 * n_neg_pat / max(len(pat_df), 1):.1f}%)")
    print(f"Pacientes com mais de 1 lâmina DX:           {multi_slide_pats}")
    print(f"Tamanho total das lâminas rotuladas:         {total_gb:.1f} GB")
    print(f"CSV salvo em:                                {out_csv}")


if __name__ == "__main__":
    main()
