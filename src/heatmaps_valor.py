# -*- coding: utf-8 -*-
"""Valor incremental das variáveis de imagem — Vitaliza grupo 06 (Objetivo 5).

Pergunta do enunciado: a imagem vale o custo? Dois testes, nesta ordem:

1. REDUNDÂNCIA — quanto de cada variável de pixel já é explicado pelas
   variáveis tabulares (uso, treinos, plano)? R² alto = a imagem repete o
   que as tabelas já dizem.
2. ABLAÇÃO — um modelo com (tabular + pixel) supera o modelo só tabular ao
   prever um sinal de risco? AUC comparada em validação cruzada 5-fold
   estratificada, com IC bootstrap da diferença.

Desfecho da ablação: `renov_auto_off_eventos` (renovação automática
desligada no corte, reconstruída do log de eventos). Motivos: (a) é o sinal
observável mais forte de pré-churn no corte; (b) NÃO existe desfecho real
pós-30/09 nos dados — prever "sair em 60 dias" exigiria informação depois do
corte, que o case proíbe. Essa limitação fica registrada no relatório.
Variáveis de renovação/snapshot ficam FORA dos preditores (sem circularidade).

Uso:
    python src/heatmaps_valor.py
Pré-requisitos: dados/processados/heatmaps_pixel_vars.parquet (heatmaps_extracao)
e saidas/base_analitica_corte.csv (base_analitica).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RNG = np.random.default_rng(2026)

PIXEL = ["share_tinta", "share_tinta_forte", "n_componentes", "dispersao",
         "elongacao", "share_tinta_no_verde", "share_verde_mapa", "share_agua_mapa"]
TABULAR = ["n_treinos_90d", "n_outdoor_90d", "minutos_90d", "n_treinos_companhia_90d",
           "atividades_ult3m", "ar_livre_ult3m", "minutos_ult3m", "dias_ativos_ult3m",
           "sessoes_ult3m", "tendencia_atividades_jul_set", "dias_desde_ultimo_treino",
           "meses_de_casa", "n_recusas_12m", "n_tickets_12m", "seguidores",
           "n_posts_90d", "plano_anual"]


def auc_cv(X: pd.DataFrame, y: pd.Series) -> tuple[float, np.ndarray]:
    """AUC em 5-fold estratificado; devolve também as probabilidades out-of-fold."""
    mod = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=2000, C=1.0))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    p = cross_val_predict(mod, X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p), p


def main() -> None:
    pix = pd.read_parquet("dados/processados/heatmaps_pixel_vars.parquet")
    base = pd.read_csv("saidas/base_analitica_corte.csv")
    base["plano_anual"] = (base.plano == "anual").astype(int)
    base["dias_desde_ultimo_treino"] = base.dias_desde_ultimo_treino.fillna(999)

    df = base.merge(pix, on="user_id", how="inner", validate="one_to_one")
    print(f"Coorte da análise: {len(df):,} pagantes ativos com imagem "
          f"(de {len(pix):,} imagens; {len(pix) - len(df)} sem pagante ativo)")
    df = df[df.px_tinta > 0].copy()
    print(f"Com tinta na imagem (entram nos testes): {len(df):,}")

    # ------------------------------------------------ 1. redundância
    print("\n1. REDUNDÂNCIA — R² de cada variável de pixel explicada pelas tabulares:")
    Xt = df[TABULAR].astype(float).values
    linhas = []
    for v in PIXEL:
        y = df[v].astype(float).fillna(0).values
        r2 = LinearRegression().fit(Xt, y).score(Xt, y)
        corr_top = (df[TABULAR + [v]].corr(numeric_only=True)[v]
                    .drop(v).abs().sort_values(ascending=False))
        linhas.append({"variavel_pixel": v, "r2_sobre_tabular": round(r2, 3),
                       "maior_correlacao_com": corr_top.index[0],
                       "corr_abs": round(corr_top.iloc[0], 3)})
    red = pd.DataFrame(linhas)
    print(red.to_string(index=False))
    red.to_csv("dados/processados/heatmaps_redundancia.csv", index=False)

    # ------------------------------------------------ 2. ablação
    y = df["renov_auto_off_eventos"].astype(bool).astype(int)
    print(f"\n2. ABLAÇÃO — desfecho: renovação automática desligada no corte "
          f"({y.sum()} positivos de {len(y)}; taxa {y.mean():.1%})")
    Xa = df[TABULAR].astype(float)
    Xc = df[TABULAR + PIXEL].astype(float).fillna(0)
    Xd = df[PIXEL].astype(float).fillna(0)
    auc_a, pa = auc_cv(Xa, y)
    auc_c, pc = auc_cv(Xc, y)
    auc_d, _ = auc_cv(Xd, y)
    print(f"AUC só tabular      : {auc_a:.4f}")
    print(f"AUC tabular + pixel : {auc_c:.4f}  (Δ = {auc_c - auc_a:+.4f})")
    print(f"AUC só pixel        : {auc_d:.4f}")

    # IC bootstrap da diferença de AUC (mesmas previsões out-of-fold)
    n, deltas = len(y), []
    yv = y.values
    for _ in range(2000):
        ix = RNG.integers(0, n, n)
        if yv[ix].min() == yv[ix].max():
            continue
        deltas.append(roc_auc_score(yv[ix], pc[ix]) - roc_auc_score(yv[ix], pa[ix]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    print(f"ΔAUC IC95% bootstrap (2.000 reamostras): [{lo:+.4f}, {hi:+.4f}]"
          f" → {'ganho indistinguível de zero' if lo <= 0 <= hi else 'diferença significativa'}")

    # ------------------------------------------------ 3. ângulo prescritivo
    print("\n3. PRESCRITIVO — perfil de imagem dentro do grupo de risco (renov. desligada):")
    risco = df[df.renov_auto_off_eventos.astype(bool)]
    if len(risco) >= 20:
        q = risco[["share_tinta", "share_tinta_forte", "share_tinta_no_verde",
                   "n_componentes"]].describe().loc[["25%", "50%", "75%"]].round(3)
        print(q.to_string())
        corte_mediana = risco.share_tinta.median()
        alto = risco[risco.share_tinta >= corte_mediana]
        baixo = risco[risco.share_tinta < corte_mediana]
        print(f"Risco com rota ATIVA (tinta ≥ mediana): {len(alto)} — "
              f"treinos 90d mediana {alto.n_treinos_90d.median():.0f}")
        print(f"Risco com rota APAGADA (tinta < mediana): {len(baixo)} — "
              f"treinos 90d mediana {baixo.n_treinos_90d.median():.0f}")
    else:
        print(f"Só {len(risco)} casos de risco na amostra — seção reportada como indicativa.")

    pd.DataFrame({"modelo": ["tabular", "tabular+pixel", "pixel"],
                  "auc": [auc_a, auc_c, auc_d]}).to_csv(
        "dados/processados/heatmaps_ablacao_auc.csv", index=False)
    print("\nSalvo: dados/processados/heatmaps_redundancia.csv e heatmaps_ablacao_auc.csv")


if __name__ == "__main__":
    main()
