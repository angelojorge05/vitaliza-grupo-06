# -*- coding: utf-8 -*-
"""Ablação com CHURN REAL — heatmaps de 31/07 e saída em 60 dias (grupo 06).

O lote de 31/07 permite o teste definitivo do Objetivo 5 (imagem): o desfecho
"assinatura encerrada em até 60 dias" (até 29/09/2026) cabe INTEIRO dentro da
janela de dados do case, sem desfecho-proxy.

Regras anti-vazamento: todo preditor usa apenas informação até 31/07/2026
(treinos de 02/05–31/07, uso de mai–jul, pagamentos/tickets/social até 31/07).
Exceções registradas: `plano`/`canal` vêm do retrato de 01/10 (assinaturas.csv
não guarda histórico de plano; risco baixo, documentado). Renovação desligada
fica FORA dos preditores (decisão 43 do grupo: é mecanismo da saída, não fator).

Uso:
    python src/heatmaps_churn_real.py
Pré-requisito: dados/processados/heatmaps_pixel_vars_jul.parquet (heatmaps_extracao
sobre dados/brutos/heatmaps_2026-07-31).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.reconciliacao_pagamentos import carregar_pagamentos, deduplicar_aprovados
from src.base_analitica import to_brt

RNG = np.random.default_rng(2026)
CORTE = pd.Timestamp("2026-07-31")
CORTE_FIM = CORTE + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
FIM_JANELA = CORTE + pd.Timedelta(days=60)          # 2026-09-29
J90_INI = CORTE - pd.Timedelta(days=89)             # 2026-05-03
J12_INI = (CORTE + pd.Timedelta(days=1) - pd.DateOffset(months=12)).normalize()

PIXEL = ["share_tinta", "share_tinta_forte", "n_componentes", "dispersao",
         "elongacao", "share_tinta_no_verde", "share_verde_mapa", "share_agua_mapa"]


def auc_cv(X, y):
    mod = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    p = cross_val_predict(mod, X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p), p


def main() -> None:
    raw = Path("dados/brutos")

    # ---------------- coorte em 31/07 e rótulo real de 60 dias
    ass = pd.read_csv(raw / "assinaturas.csv", parse_dates=["inicio", "data_fim"])
    ass_pag = ass[ass.plano_atual != "cortesia"]
    co = ass_pag[(ass_pag.inicio <= CORTE)
                 & (ass_pag.data_fim.isna() | (ass_pag.data_fim > CORTE))].copy()
    assert co.user_id.is_unique
    co["saiu_60d"] = (co.data_fim.notna() & (co.data_fim <= FIM_JANELA)).astype(int)
    print(f"Ativos em 31/07: {len(co):,}; saíram até 29/09: {co.saiu_60d.sum():,} "
          f"({co.saiu_60d.mean():.2%})")

    # ---------------- preditores com informação só até 31/07
    atv = pd.read_parquet(raw / "atividades.parquet",
                          columns=["user_id", "inicio", "gps_ok", "duracao_min", "treino_com"])
    atv["dt"] = pd.to_datetime(atv.inicio)
    atv = atv[atv.dt <= CORTE_FIM]
    a90 = atv[atv.dt >= J90_INI]
    f90 = a90.groupby("user_id").agg(n_treinos_90d=("dt", "size"),
                                     n_outdoor_90d=("gps_ok", "sum"),
                                     minutos_90d=("duracao_min", "sum"))
    f90["n_treinos_companhia_90d"] = (a90[a90.treino_com.fillna("") != ""]
                                      .groupby("user_id").size())
    dias_ult = (CORTE_FIM - atv.groupby("user_id").dt.max()).dt.days
    print(f"Treinos na janela 03/05–31/07: {len(a90):,}")

    uso = pd.read_csv(raw / "uso_mensal.csv")
    u3 = uso[uso.mes.between("2026-05", "2026-07")]
    agg3 = u3.groupby("user_id").agg(atividades_ult3m=("atividades", "sum"),
                                     ar_livre_ult3m=("atividades_ar_livre", "sum"),
                                     minutos_ult3m=("minutos", "sum"),
                                     dias_ativos_ult3m=("dias_ativos", "sum"),
                                     sessoes_ult3m=("sessoes_app", "sum"))
    piv = u3.pivot_table(index="user_id", columns="mes", values="atividades", aggfunc="sum")
    agg3["tendencia_3m"] = piv.get("2026-07", 0) - piv.get("2026-05", 0)

    pag = carregar_pagamentos(str(raw / "pagamentos.csv"))
    pag = pag[pag.dt_brt <= CORTE_FIM]
    ap_dd, _ = deduplicar_aprovados(pag)
    rec12 = pag[(pag.status == "recusado") & (pag.dt_brt >= J12_INI)].groupby("user_id").size()
    n_aprov = ap_dd.groupby("user_id").size()

    tic = pd.read_csv(raw / "tickets_suporte.csv", parse_dates=["aberto_em"])
    n_tick = tic[tic.aberto_em.between(J12_INI, CORTE_FIM)].groupby("user_id").size()
    ami = pd.read_csv(raw / "amizades.csv", parse_dates=["desde"])
    seguidores = ami[ami.desde <= CORTE].groupby("seguido_id").size()
    posts = pd.read_csv(raw / "feed_posts.csv", parse_dates=["data_hora"])
    n_posts = posts[posts.data_hora.between(J90_INI, CORTE_FIM)].groupby("user_id").size()

    b = co.set_index("user_id")[["plano_atual", "saiu_60d", "inicio"]].copy()
    b["plano_anual"] = (b.plano_atual == "anual").astype(int)
    b["meses_de_casa"] = ((CORTE - b.inicio).dt.days / 30.44).round(1)
    b = (b.join(f90).join(agg3))
    b["dias_desde_ultimo_treino"] = dias_ult
    b["n_recusas_12m"] = rec12
    b["n_cobrancas_aprovadas"] = n_aprov
    b["n_tickets_12m"] = n_tick
    b["seguidores"] = seguidores
    b["n_posts_90d"] = n_posts
    zeros = ["n_treinos_90d", "n_outdoor_90d", "minutos_90d", "n_treinos_companhia_90d",
             "atividades_ult3m", "ar_livre_ult3m", "minutos_ult3m", "dias_ativos_ult3m",
             "sessoes_ult3m", "tendencia_3m", "n_recusas_12m", "n_cobrancas_aprovadas",
             "n_tickets_12m", "seguidores", "n_posts_90d"]
    b[zeros] = b[zeros].fillna(0)
    b["dias_desde_ultimo_treino"] = b.dias_desde_ultimo_treino.fillna(999)
    TAB = zeros + ["plano_anual", "meses_de_casa", "dias_desde_ultimo_treino"]

    # ---------------- imagens de 31/07
    pix = pd.read_parquet("dados/processados/heatmaps_pixel_vars_jul.parquet").set_index("user_id")
    df = b.join(pix, how="inner")
    orfas = len(pix) - len(df)
    print(f"Imagens 31/07: {len(pix):,}; casadas com ativos: {len(df):,}; órfãs: {orfas}")
    df = df[df.px_tinta > 0]
    y = df.saiu_60d
    print(f"Com tinta (entram no teste): {len(df):,}; saíram em 60d: {y.sum():,} ({y.mean():.2%})")

    # ---------------- ablação com churn real
    Xa = df[TAB].astype(float)
    Xc = df[TAB + PIXEL].astype(float).fillna(0)
    Xd = df[PIXEL].astype(float).fillna(0)
    auc_a, pa = auc_cv(Xa, y)
    auc_c, pc = auc_cv(Xc, y)
    auc_d, _ = auc_cv(Xd, y)
    print(f"\nABLAÇÃO (desfecho REAL: saiu em até 60 dias após 31/07)")
    print(f"AUC só tabular      : {auc_a:.4f}")
    print(f"AUC tabular + pixel : {auc_c:.4f}  (Δ = {auc_c - auc_a:+.4f})")
    print(f"AUC só pixel        : {auc_d:.4f}")
    yv, n, deltas = y.values, len(y), []
    for _ in range(2000):
        ix = RNG.integers(0, n, n)
        if yv[ix].min() == yv[ix].max():
            continue
        deltas.append(roc_auc_score(yv[ix], pc[ix]) - roc_auc_score(yv[ix], pa[ix]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    print(f"ΔAUC IC95% bootstrap: [{lo:+.4f}, {hi:+.4f}] → "
          f"{'ganho indistinguível de zero' if lo <= 0 <= hi else 'diferença significativa'}")

    pd.DataFrame({"modelo": ["tabular", "tabular+pixel", "pixel"],
                  "auc": [auc_a, auc_c, auc_d],
                  "desfecho": "saiu_60d_real_31jul"}).to_csv(
        "dados/processados/heatmaps_ablacao_churn_real.csv", index=False)
    print("\nSalvo: dados/processados/heatmaps_ablacao_churn_real.csv")


if __name__ == "__main__":
    main()
