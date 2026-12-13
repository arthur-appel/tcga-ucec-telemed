"""Auditoria rápida do CPTAC-UCEC (útero/endométrio dentro do projeto CPTAC-3 no GDC).

Consulta via API pública do GDC:
1. Casos de útero/endométrio no projeto CPTAC-3 com dados de mutação (SSM).
2. Quais desses casos têm mutação no gene TP53.
3. Quais lâminas SVS estão indexadas no GDC (nota: as 887 lâminas SVS completas
   do CPTAC-UCEC ficam hospedadas no TCIA/IDC, ligadas pelo mesmo patient_id).

Salva a tabela de labels em data/ucec/cptac_ucec_tp53_labels.csv.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import requests

GDC_API = "https://api.gdc.cancer.gov"
OUT_DIR = Path("data/ucec")


def gdc_post(endpoint: str, payload: dict) -> dict:
    resp = requests.post(f"{GDC_API}/{endpoint}", json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()


def fetch_cptac_uterus_cases() -> list[dict]:
    filters = {
        "op": "and",
        "content": [
            {"op": "=", "content": {"field": "project.project_id", "value": "CPTAC-3"}},
            {
                "op": "in",
                "content": {
                    "field": "primary_site",
                    "value": ["Uterus, NOS", "Corpus uteri"],
                },
            },
        ],
    }
    payload = {
        "filters": filters,
        "fields": "case_id,submitter_id,primary_site,disease_type",
        "format": "JSON",
        "size": 2000,
    }
    return gdc_post("cases", payload)["data"]["hits"]


def fetch_cptac_uterus_ssm_cases() -> set[str]:
    filters = {
        "op": "and",
        "content": [
            {"op": "=", "content": {"field": "project.project_id", "value": "CPTAC-3"}},
            {
                "op": "in",
                "content": {
                    "field": "primary_site",
                    "value": ["Uterus, NOS", "Corpus uteri"],
                },
            },
            {"op": "=", "content": {"field": "files.data_type", "value": "Masked Somatic Mutation"}},
        ],
    }
    payload = {
        "filters": filters,
        "fields": "submitter_id",
        "format": "JSON",
        "size": 2000,
    }
    return {h["submitter_id"] for h in gdc_post("cases", payload)["data"]["hits"]}


def fetch_cptac_uterus_tp53_cases() -> set[str]:
    filters = {
        "op": "and",
        "content": [
            {"op": "=", "content": {"field": "case.project.project_id", "value": "CPTAC-3"}},
            {
                "op": "in",
                "content": {
                    "field": "case.primary_site",
                    "value": ["Uterus, NOS", "Corpus uteri"],
                },
            },
            {"op": "=", "content": {"field": "ssm.consequence.transcript.gene.symbol", "value": "TP53"}},
        ],
    }
    payload = {
        "filters": filters,
        "fields": "case.submitter_id",
        "format": "JSON",
        "size": 5000,
    }
    hits = gdc_post("ssm_occurrences", payload)["data"]["hits"]
    return {
        h["case"]["submitter_id"]
        for h in hits
        if h.get("case") and h["case"].get("submitter_id")
    }


def fetch_cptac_uterus_gdc_svs() -> list[dict]:
    filters = {
        "op": "and",
        "content": [
            {"op": "=", "content": {"field": "cases.project.project_id", "value": "CPTAC-3"}},
            {
                "op": "in",
                "content": {
                    "field": "cases.primary_site",
                    "value": ["Uterus, NOS", "Corpus uteri"],
                },
            },
            {"op": "=", "content": {"field": "data_type", "value": "Slide Image"}},
            {"op": "=", "content": {"field": "data_format", "value": "SVS"}},
            {"op": "=", "content": {"field": "access", "value": "open"}},
        ],
    }
    payload = {
        "filters": filters,
        "fields": "file_id,file_name,file_size,cases.submitter_id",
        "format": "JSON",
        "size": 2000,
    }
    return gdc_post("files", payload)["data"]["hits"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Consultando casos CPTAC-3 (útero/endométrio) no GDC...")
    cases = fetch_cptac_uterus_cases()

    print("2/4 Consultando casos com sequenciamento de mutação (SSM)...")
    ssm_cases = fetch_cptac_uterus_ssm_cases()

    print("3/4 Consultando casos com mutação em TP53...")
    tp53_cases = fetch_cptac_uterus_tp53_cases()

    print("4/4 Verificando lâminas SVS indexadas diretamente no GDC...")
    gdc_svs = fetch_cptac_uterus_gdc_svs()

    rows = []
    for c in cases:
        pid = c["submitter_id"]
        if pid not in ssm_cases:
            continue
        rows.append(
            {
                "patient_id": pid,
                "primary_site": c.get("primary_site", ""),
                "disease_type": c.get("disease_type", ""),
                "tp53_mutated": 1 if pid in tp53_cases else 0,
            }
        )

    df = pd.DataFrame(rows).drop_duplicates(subset=["patient_id"]).sort_values("patient_id")
    out_csv = OUT_DIR / "cptac_ucec_tp53_labels.csv"
    df.to_csv(out_csv, index=False)

    n_pos = int((df["tp53_mutated"] == 1).sum())
    n_neg = int((df["tp53_mutated"] == 0).sum())

    print("\n" + "=" * 68)
    print("RESUMO DA AUDITORIA — CPTAC-UCEC (CPTAC-3 Útero/Endométrio + TP53)")
    print("=" * 68)
    print(f"Total de casos CPTAC-3 (útero) no GDC:       {len(cases)}")
    print(f"Pacientes com sequenciamento (SSM) + TP53:   {len(df)}")
    print(f"  -> TP53 Mutado    (1): {n_pos:4d} pacientes ({100 * n_pos / max(len(df), 1):.1f}%)")
    print(f"  -> TP53 Wild-type (0): {n_neg:4d} pacientes ({100 * n_neg / max(len(df), 1):.1f}%)")
    print(f"Lâminas SVS abertas direto no GDC:           {len(gdc_svs)}")
    print("  (Nota: no TCIA/IDC constam 887 lâminas SVS de 250 pacientes, 154 GB)")
    print(f"CSV de labels salvo em:                      {out_csv}")


if __name__ == "__main__":
    main()
