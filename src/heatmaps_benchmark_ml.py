# -*- coding: utf-8 -*-
"""PASSO 3 do prompt do Prof. César — Baseline tabular × Modelo híbrido.

Comparação rigorosa em três classificadores (Regressão Logística, Random
Forest e XGBoost), seed 2026, validação cruzada estratificada de 5 folds,
sobre a coorte de 31/07 com desfecho REAL `churn_60d` (saída até 29/09).

Modelo A (baseline, especificação do professor): tenure_meses,
frequencia_m1, minutos_m1, plano_mensal, recusa_m1 — tudo antecedente a 31/07.
Modelo B (híbrido): A + 9 variáveis visuais + perfil de rota (dummies) +
flag sem_tinta.

Métricas: AUC-ROC, Log-Loss, Precisão e Recall no teto operacional do CRM
(top 15% de maior score ≈ capacidade de contato), e tempo de treino 5 folds.

Nota metodológica: validação out-of-time exigiria um segundo lote de imagens
rotulado, que não existe (30/09 não tem desfecho nos dados). Aproximação
usada: CV estratificada dentro da coorte de 31/07 + registro da limitação.

Uso: python src/heatmaps_benchmark_ml.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 2026
CORTE = pd.Timestamp("2026-07-31")
FIM = CORTE + pd.Timedelta(days=60)
TETO_CRM = 0.15  # fração da base contatável por mês (tetos de canal do case)

VISUAIS = ["share_tinta", "share_tinta_forte", "n_componentes", "dispersao",
           "elongacao", "pct_rota_parque", "pct_rota_avenida",
           "pct_rota_praia", "pct_rota_agua"]


def montar_base() -> pd.DataFrame:
    ass = pd.read_csv("dados/brutos/assinaturas.csv", parse_dates=["inicio", "data_fim"])
    ass_pag = ass[ass.plano_atual != "cortesia"]
    co = ass_pag[(ass_pag.inicio <= CORTE)
                 & (ass_pag.data_fim.isna() | (ass_pag.data_fim > CORTE))].copy()
    co["churn_60d"] = (co.data_fim.notna() & (co.data_fim <= FIM)).astype(int)
    co["tenure_meses"] = ((CORTE - co.inicio).dt.days / 30.44).round(1)
    co["plano_mensal"] = (co.plano_atual == "mensal").astype(int)
    b = co.set_index("user_id")[["churn_60d", "tenure_meses", "plano_mensal"]]

    uso = pd.read_csv("dados/brutos/uso_mensal.csv")
    m1 = uso[uso.mes == "2026-07"].set_index("user_id")
    b = b.join(m1[["atividades", "minutos"]].rename(
        columns={"atividades": "frequencia_m1", "minutos": "minutos_m1"}))

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.reconciliacao_pagamentos import carregar_pagamentos
    pag = carregar_pagamentos("dados/brutos/pagamentos.csv")
    rec_jul = pag[(pag.status == "recusado")
                  & (pag.dt_brt.dt.to_period("M").astype(str) == "2026-07")]
    b["recusa_m1"] = b.index.isin(set(rec_jul.user_id)).astype(int)
    b[["frequencia_m1", "minutos_m1"]] = b[["frequencia_m1", "minutos_m1"]].fillna(0)

    cl = pd.read_parquet("dados/processados/heatmaps_clusters_jul.parquet").set_index("user_id")
    b = b.join(cl[VISUAIS + ["perfil", "px_tinta"]], how="inner")
    b["sem_tinta"] = (b.px_tinta == 0).astype(int)
    b[VISUAIS] = b[VISUAIS].fillna(0)
    return pd.concat([b, pd.get_dummies(b.perfil, prefix="rota").astype(int)], axis=1)


def avaliar(nome: str, modelo, X: pd.DataFrame, y: pd.Series) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    t0 = time.time()
    p = cross_val_predict(modelo, X, y, cv=cv, method="predict_proba")[:, 1]
    dt = time.time() - t0
    corte = np.quantile(p, 1 - TETO_CRM)
    yhat = (p >= corte).astype(int)
    return {"modelo": nome, "auc": roc_auc_score(y, p),
            "log_loss": log_loss(y, p),
            "precisao_top15": precision_score(y, yhat),
            "recall_top15": recall_score(y, yhat),
            "treino_5folds_s": dt, "prob": p}


def main() -> None:
    df = montar_base()
    y = df.churn_60d
    print(f"Coorte: {len(df):,} ativos de 31/07 com imagem; churn 60d: {y.mean():.2%}")

    A = ["tenure_meses", "frequencia_m1", "minutos_m1", "plano_mensal", "recusa_m1"]
    B = A + VISUAIS + ["sem_tinta"] + [c for c in df.columns if c.startswith("rota_")]
    print(f"Modelo A: {len(A)} variáveis · Modelo B: {len(B)} variáveis")

    classifs = {
        "LogReg": lambda: make_pipeline(StandardScaler(),
                                        LogisticRegression(max_iter=2000)),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, random_state=SEED, n_jobs=-1),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            random_state=SEED, n_jobs=-1, eval_metric="logloss"),
    }

    linhas, probs = [], {}
    for nome, fab in classifs.items():
        for rotulo, cols in [("A (tabular)", A), ("B (híbrido)", B)]:
            r = avaliar(f"{nome} · {rotulo}", fab(), df[cols].astype(float), y)
            probs[r["modelo"]] = r.pop("prob")
            linhas.append(r)
    tab = pd.DataFrame(linhas).set_index("modelo").round(4)
    print("\n" + tab.to_string())

    # Δ AUC (B − A) com IC bootstrap, por classificador
    rng = np.random.default_rng(SEED)
    yv = y.values
    print("\nΔ AUC (B − A) com IC95% bootstrap (2.000 reamostras):")
    for nome in classifs:
        pa, pb = probs[f"{nome} · A (tabular)"], probs[f"{nome} · B (híbrido)"]
        deltas = []
        for _ in range(2000):
            ix = rng.integers(0, len(yv), len(yv))
            if yv[ix].min() == yv[ix].max():
                continue
            deltas.append(roc_auc_score(yv[ix], pb[ix]) - roc_auc_score(yv[ix], pa[ix]))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        d = tab.loc[f"{nome} · B (híbrido)", "auc"] - tab.loc[f"{nome} · A (tabular)", "auc"]
        print(f"  {nome:13s}: Δ = {d:+.4f}  IC [{lo:+.4f}, {hi:+.4f}]"
              f"  → {'ganho real' if lo > 0 else 'indistinguível de zero' if hi >= 0 else 'piora'}")

    tab.to_csv("dados/processados/heatmaps_benchmark_ml.csv")
    print("\nSalvo: dados/processados/heatmaps_benchmark_ml.csv")


if __name__ == "__main__":
    main()
