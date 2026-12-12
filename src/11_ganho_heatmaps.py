"""H9: os mapas de calor (src/09, contagem de pixels) acrescentam algo ao modelo de saída em 60 dias?

Não há heatmap em 31/05 (foto de treino de src/03), então o teste é por validação cruzada
estratificada (5 dobras) dentro da foto de 31/07/2026 (saídas até 29/09). Referência = variáveis
do modelo atual de src/03 (com e sem renov_desligada). As predições fora da dobra das duas versões
são comparadas com bootstrap pareado (IC 95%).
Quem não tem imagem (não treinou ao ar livre ou não pagava) fica com 0 nas variáveis de pixel e
tem_heatmap = 0.

Saída: saidas/bloco3_heatmaps_ganho_modelo.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"
TOP = 1500
N_BOOT = 300

B2 = ["treinos_14d", "queda_minutos_4s", "semanas_paradas_8s", "posts_90d", "pct_treinos_companhia_90d"]
NUM = ["tempo_casa_meses", "dias_ate_renovacao", "renov_desligada", "carencia_90d",
       "receita_liq_mes", "ativ_mes", "minutos_mes", "dias_ativos_mes", "sessoes_app_mes",
       "meses_sem_treino_3m", "tendencia_dias", "pct_ar_livre", "pct_relogio",
       "dias_desde_ultimo_treino"] + B2
CAT = ["plano_atual", "canal_cobranca", "canal_aquisicao", "sistema_pad",
       "relogio_conectado", "persona", "momento_renovacao"]
HM = ["tem_heatmap", "hm_px_rota", "hm_px_rota_forte", "hm_intensidade_media", "hm_celulas_rota",
      "hm_pct_rota_parque", "hm_pct_rota_agua", "hm_pct_rota_avenida", "hm_pct_rota_praia",
      "hm_pct_rota_rua_quadra", "hm_mapa_tem_agua", "hm_mapa_tem_praia"]


def log(msg, n):
    print(f"{msg}: " + f"{n:,}".replace(",", "."))


base = pd.read_parquet(PROC / "base_assinantes_fotos.parquet")
base["data_foto"] = pd.to_datetime(base.data_foto)
base = base[base.data_foto == "2026-07-31"].reset_index(drop=True)
log("foto 31/07", len(base))
n0 = len(base)
pers = pd.read_parquet(PROC / "personas_fotos.parquet", columns=["user_id", "data_foto", "persona"])
pers["data_foto"] = pd.to_datetime(pers.data_foto)
base = base.merge(pers, on=["user_id", "data_foto"], how="left")
for arq, cols in [("features_bloco1.parquet", ["momento_renovacao"]), ("features_bloco2.parquet", B2),
                  ("features_bloco3.parquet", HM)]:
    f = pd.read_parquet(PROC / arq, columns=["assinatura_id", "data_foto"] + cols)
    f["data_foto"] = pd.to_datetime(f.data_foto)
    base = base.merge(f, on=["assinatura_id", "data_foto"], how="left")
assert len(base) == n0
log("com heatmap", base.tem_heatmap.sum())
base[HM] = base[HM].fillna(0)
assert base[NUM + CAT].notna().all().all()
for c in ["minutos_mes", "sessoes_app_mes", "ativ_mes", "treinos_14d", "posts_90d", "hm_px_rota",
          "hm_px_rota_forte"]:
    base[c] = np.log1p(base[c])
y = base.churn_60d.to_numpy().astype(int)
log(f"saídas em 60 dias ({y.mean():.1%})", y.sum())


def modelo(nome, num):
    prep = ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    m = (LogisticRegression(max_iter=3000) if nome == "Regressão logística"
         else HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True,
                                             random_state=42))
    return Pipeline([("p", prep), ("m", m)])


def top(yv, p):
    return yv[np.argsort(-p)[:TOP]].sum()


cv = StratifiedKFold(5, shuffle=True, random_state=42)
rng = np.random.default_rng(42)
linhas = []
for variante, num0 in [("com renov_desligada", NUM), ("sem renov_desligada", [c for c in NUM if c != "renov_desligada"])]:
    for nome in ["Regressão logística", "Boosting (referência)"]:
        p = {}
        for conj, num in [("referência", num0), ("referência + heatmaps", num0 + HM)]:
            p[conj] = cross_val_predict(modelo(nome, num), base[num + CAT], y, cv=cv, method="predict_proba")[:, 1]
            linhas.append({"variante": variante, "modelo": nome, "conjunto": conj,
                           "AUC": roc_auc_score(y, p[conj]), "saidas_no_top": int(top(y, p[conj]))})
        p0, p1 = p.values()
        da, dt = [], []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(y), len(y))
            da.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]))
            dt.append(top(y[i], p1[i]) - top(y[i], p0[i]))
        linhas[-1].update({"dif_AUC": linhas[-1]["AUC"] - linhas[-2]["AUC"],
                           "dif_AUC_ic": f"[{np.percentile(da, 2.5):+.4f}, {np.percentile(da, 97.5):+.4f}]",
                           "dif_saidas_top": linhas[-1]["saidas_no_top"] - linhas[-2]["saidas_no_top"],
                           "dif_top_ic": f"[{np.percentile(dt, 2.5):+.0f}, {np.percentile(dt, 97.5):+.0f}]"})
        print(f"  {variante} | {nome}: feito")

res = pd.DataFrame(linhas)
res.to_csv(SAIDAS / "bloco3_heatmaps_ganho_modelo.csv", index=False)
pd.set_option("display.width", 200)
print(res.round(4).to_string(index=False))

# coeficientes padronizados da logística (sem renov) para ler a direção de cada variável de pixel
num = [c for c in NUM if c != "renov_desligada"] + HM
m = modelo("Regressão logística", num).fit(base[num + CAT], y)
coef = pd.Series(m.named_steps["m"].coef_[0][:len(num)], index=num)
print("\nCoeficientes padronizados (logística, sem renov) das variáveis de heatmap:")
print(coef[HM].sort_values().round(3).to_string())
