# -*- coding: utf-8 -*-
"""Clusters visuais de rota (k=4) e churn real por cluster — grupo 06.

PASSO 1.2 e PASSO 2 do prompt do Prof. César, na versão executável deste
ambiente: em vez de embeddings OpenCLIP (sem GPU aqui; código conceitual no
relatório), o K-Means roda sobre as variáveis visuais extraídas — cobertura
de tinta, intensidade, forma e frações de zona — que carregam a mesma
semântica dos 4 perfis esperados: *Circuitos no parque*, *Orla e praia*,
*Rotas pelas ruas* e *Pouca rota*.

Rotulagem dos clusters: pelo perfil médio (zona dominante e volume de tinta),
nunca pelo churn — a segmentação não pode ser escolhida pelo desfecho
(mesma regra da decisão 44 do grupo).

Churn por cluster: lote de 31/07 com rótulo REAL de saída em 60 dias
(até 29/09). Teste global: qui-quadrado de independência; por cluster,
IC95% de Wilson.

Uso:
    python src/heatmaps_clusters.py
Saídas: dados/processados/heatmaps_clusters_{jul,set}.parquet + resumo.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

SEED = 2026
CORTE_JUL = pd.Timestamp("2026-07-31")
FIM_JANELA = CORTE_JUL + pd.Timedelta(days=60)   # 2026-09-29

FEATS = ["share_tinta", "share_tinta_forte", "n_componentes", "dispersao",
         "elongacao", "pct_rota_parque", "pct_rota_avenida",
         "pct_rota_praia", "pct_rota_agua"]


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    z, p = 1.96, k / n
    den = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / den
    meia = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centro - meia, centro + meia)


def montar(lote: str) -> pd.DataFrame:
    pix = pd.read_parquet(f"dados/processados/heatmaps_pixel_vars{'_jul' if lote == 'jul' else ''}.parquet")
    zon = pd.read_parquet(f"dados/processados/heatmaps_zonas_{lote}.parquet")
    df = pix.merge(zon, on="user_id", validate="one_to_one")
    for c in FEATS:
        df[c] = df[c].fillna(0)
    return df


def nomear(perfil: pd.DataFrame) -> dict[int, str]:
    """Atribui os 4 nomes pelo perfil médio, uma vez cada (sem olhar churn)."""
    nomes = {}
    livres = set(perfil.index)
    pouca = perfil.loc[list(livres), "share_tinta"].idxmin()
    nomes[pouca] = "Pouca rota"
    livres.discard(pouca)
    orla = (perfil.loc[list(livres), "pct_rota_praia"]
            + perfil.loc[list(livres), "pct_rota_agua"]).idxmax()
    nomes[orla] = "Orla e praia"
    livres.discard(orla)
    parque = perfil.loc[list(livres), "pct_rota_parque"].idxmax()
    nomes[parque] = "Circuitos no parque"
    livres.discard(parque)
    nomes[livres.pop()] = "Rotas pelas ruas"
    return nomes


def main() -> None:
    jul, set_ = montar("jul"), montar("set")

    # Ajusta o K-Means no lote de 31/07 e aplica o MESMO modelo em 30/09
    sc = StandardScaler().fit(jul[FEATS])
    km = KMeans(n_clusters=4, random_state=SEED, n_init=10).fit(sc.transform(jul[FEATS]))
    jul["cluster"] = km.labels_
    set_["cluster"] = km.predict(sc.transform(set_[FEATS]))

    perfil = jul.groupby("cluster")[FEATS].mean()
    nomes = nomear(perfil)
    jul["perfil"] = jul.cluster.map(nomes)
    set_["perfil"] = set_.cluster.map(nomes)
    print("Perfil médio por cluster (lote 31/07):")
    print(perfil.round(3).rename(index=nomes).to_string())

    # ---- churn real por cluster (31/07) ----------------------------------
    ass = pd.read_csv("dados/brutos/assinaturas.csv", parse_dates=["inicio", "data_fim"])
    ass_pag = ass[ass.plano_atual != "cortesia"]
    ativos = ass_pag[(ass_pag.inicio <= CORTE_JUL)
                     & (ass_pag.data_fim.isna() | (ass_pag.data_fim > CORTE_JUL))]
    rot = ativos.set_index("user_id").assign(
        saiu_60d=lambda d: (d.data_fim.notna() & (d.data_fim <= FIM_JANELA)).astype(int))
    base = jul.set_index("user_id").join(rot[["saiu_60d"]], how="inner")
    print(f"\nCasadas com ativos de 31/07: {len(base):,}")

    tab = (base.groupby("perfil")
           .agg(n=("saiu_60d", "size"), saidas=("saiu_60d", "sum"),
                churn_60d=("saiu_60d", "mean")))
    tab[["ic_low", "ic_high"]] = [wilson(int(k), int(n))
                                  for k, n in zip(tab.saidas, tab.n)]
    tab = tab.sort_values("churn_60d", ascending=False).round(4)
    print("\nChurn REAL em 60 dias por perfil visual (31/07):")
    print(tab.to_string())
    media = base.saiu_60d.mean()
    print(f"Média da coorte com imagem: {media:.2%}")

    cont = pd.crosstab(base.perfil, base.saiu_60d)
    chi2, pval, gl, _ = chi2_contingency(cont)
    print(f"Qui-quadrado de independência: χ²={chi2:.2f}, gl={gl}, p={pval:.4f}"
          f" → {'diferença significativa entre perfis' if pval < 0.05 else 'sem diferença significativa entre perfis'}")

    print("\nTamanho dos perfis no lote 30/09 (uso em produto):")
    print(set_.perfil.value_counts().to_string())

    jul.to_parquet("dados/processados/heatmaps_clusters_jul.parquet", index=False)
    set_.to_parquet("dados/processados/heatmaps_clusters_set.parquet", index=False)
    tab.to_csv("dados/processados/heatmaps_churn_por_cluster.csv")
    print("\nSalvo: heatmaps_clusters_{jul,set}.parquet e heatmaps_churn_por_cluster.csv")


if __name__ == "__main__":
    main()
