"""Modelo de saída em 60 dias: regressão logística, rede neural (MLP) e boosting, e análise
por persona.

Treino: foto 31/05/2026 (saídas até 30/07). Teste: foto 31/07/2026 (saídas até 29/09).
Pontuação final: modelo escolhido (ESCOLHIDO), retreinado nas duas fotos, aplicado a 30/09/2026.
Desde 08/12/2026 o escolhido é a regressão logística: com momento_renovacao (Bloco 1) e a seleção
do Bloco 2 ela supera a MLP no teste e é a mais fácil de explicar (src/07, saidas/bloco2_hipoteses.md).
O prefixo "rede_neural_" dos arquivos de saída ficou por compatibilidade.
Idade e sexo ficam fora do modelo (descrevem, não são gatilho de ação).
Desde 08/12/2026 também usa duas variáveis do onboarding (Bloco 3, src/09): situação da meta com
data na foto e categoria do objetivo (+0,006 de AUC na logística, saidas/bloco3_hipoteses.md).
Depende de src/06_features_hipoteses.py, src/08_features_bloco2.py e src/09_features_bloco3.py.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
PROC = RAIZ / "dados" / "processados"
BRUTOS = RAIZ / "dados" / "brutos"
SAIDAS = RAIZ / "saidas"
TOP = 1500  # teto mensal de WhatsApp
ESCOLHIDO = "Regressão logística"  # modelo que pontua a lista de 30/09

# seleção do Bloco 2 (src/08): uso recente e rede social, sem suporte e sem curtidas
B2 = ["treinos_14d", "queda_minutos_4s", "semanas_paradas_8s", "posts_90d",
      "pct_treinos_companhia_90d"]
NUM = ["tempo_casa_meses", "dias_ate_renovacao", "renov_desligada", "carencia_90d",
       "receita_liq_mes", "ativ_mes", "minutos_mes", "dias_ativos_mes", "sessoes_app_mes",
       "meses_sem_treino_3m", "tendencia_dias", "pct_ar_livre", "pct_relogio",
       "dias_desde_ultimo_treino"] + B2
# momento_renovacao (src/06): plano x renovação anual nos próximos 60 dias (1ª ou 2ª+).
# Em src/07 foi a única variável do Bloco 1 com ganho: +0,021 de AUC na logística.
CAT = ["plano_atual", "canal_cobranca", "canal_aquisicao", "sistema_pad",
       "relogio_conectado", "persona", "momento_renovacao"]
# Bloco 3 (src/09): meta com data citada no onboarding x data da foto, e categoria do objetivo
B3 = ["meta_situacao", "objetivo_cat_regra"]
CAT = CAT + B3
FEATS = NUM + CAT

base = pd.read_parquet(PROC / "base_assinantes_fotos.parquet")
pers = pd.read_parquet(PROC / "personas_fotos.parquet")
b1 = pd.read_parquet(PROC / "features_bloco1.parquet",
                     columns=["assinatura_id", "data_foto", "momento_renovacao"])
n0 = len(base)
base = base.merge(pers[["user_id", "data_foto", "persona"]], on=["user_id", "data_foto"], how="left")
base = base.merge(b1, on=["assinatura_id", "data_foto"], how="left")
b2 = pd.read_parquet(PROC / "features_bloco2.parquet", columns=["assinatura_id", "data_foto"] + B2)
base = base.merge(b2, on=["assinatura_id", "data_foto"], how="left")
b3 = pd.read_parquet(PROC / "features_bloco3.parquet", columns=["assinatura_id", "data_foto"] + B3)
base = base.merge(b3, on=["assinatura_id", "data_foto"], how="left")
assert len(base) == n0 and base.persona.notna().all() and base[["momento_renovacao"] + B2 + B3].notna().all().all()
for c in ["minutos_mes", "sessoes_app_mes", "ativ_mes", "treinos_14d", "posts_90d"]:
    base[c] = np.log1p(base[c])

treino = base[base.data_foto == "2026-05-31"]
teste = base[base.data_foto == "2026-07-31"]
atual = base[base.data_foto == "2026-09-30"].copy()
print(f"treino: {len(treino):,} linhas, {treino.churn_60d.mean():.1%} saíram".replace(",", "."))
print(f"teste:  {len(teste):,} linhas, {teste.churn_60d.mean():.1%} saíram".replace(",", "."))
print(f"atual:  {len(atual):,} linhas (sem rótulo)".replace(",", "."))


def prep(num=NUM):
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])


def modelos(num=NUM):
    return {
        "Regressão logística": Pipeline([("p", prep(num)), ("m", LogisticRegression(max_iter=2000, C=1.0))]),
        "Rede neural (MLP)": Pipeline([("p", prep(num)), ("m", MLPClassifier(
            hidden_layer_sizes=(32, 16), activation="relu", alpha=1e-3, learning_rate_init=1e-3,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
            max_iter=500, random_state=42))]),
        "Boosting (referência)": Pipeline([("p", prep(num)), ("m", HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, early_stopping=True, random_state=42))]),
    }


def metricas(y, p):
    ordem = np.argsort(-p)[:TOP]
    return {"AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
            f"precisão top {TOP}": y.iloc[ordem].mean(),
            f"saídas captadas top {TOP}": y.iloc[ordem].sum() / y.sum()}


resultados, preds, ajustados = [], {}, {}
for variante, num in [("completo", NUM),
                      ("sem renovação desligada", [c for c in NUM if c != "renov_desligada"])]:
    for nome, m in modelos(num).items():
        m.fit(treino[num + CAT], treino.churn_60d)
        p = m.predict_proba(teste[num + CAT])[:, 1]
        resultados.append({"variante": variante, "modelo": nome, **metricas(teste.churn_60d, p)})
        if variante == "completo":
            preds[nome], ajustados[nome] = p, m

res = pd.DataFrame(resultados)
print("\n=== Teste (foto 31/07, saídas até 29/09)")
print(res.round(3).to_string(index=False))
res.to_csv(SAIDAS / "rede_neural_comparacao_modelos.csv", index=False)
mlp = ajustados["Rede neural (MLP)"].named_steps["m"]
print(f"MLP: {mlp.n_iter_} épocas, melhor acurácia na validação interna {mlp.best_validation_score_:.3f}")

# ------------------------------------------------------------ por persona
teste = teste.assign(p_risco=preds[ESCOLHIDO], p_mlp=preds["Rede neural (MLP)"],
                     p_log=preds["Regressão logística"], p_hgb=preds["Boosting (referência)"])
print(f"modelo escolhido para pontuar: {ESCOLHIDO}")
# risco fora da amostra na foto de 31/07 (modelo só viu 31/05): usado no uplift e no deck
teste[["user_id", "persona", "p_risco", "p_log", "p_mlp", "p_hgb"]].to_parquet(
    PROC / "risco_31jul_fora_amostra.parquet", index=False)
corte_top = np.sort(teste.p_risco.values)[-TOP]
linhas = []
for p, g in teste.groupby("persona"):
    linhas.append({
        "persona": p, "n_teste": len(g), "saidas_reais": int(g.churn_60d.sum()),
        "churn_real": g.churn_60d.mean(), "risco_medio": g.p_risco.mean(),
        "AUC_logistica": roc_auc_score(g.churn_60d, g.p_log),
        "AUC_mlp": roc_auc_score(g.churn_60d, g.p_mlp),
        "AUC_boosting": roc_auc_score(g.churn_60d, g.p_hgb),
        f"no_top_{TOP}": int((g.p_risco >= corte_top).sum()),
        f"saidas_no_top_{TOP}": int(g.loc[g.p_risco >= corte_top, "churn_60d"].sum()),
    })
porp = pd.DataFrame(linhas).sort_values("churn_real", ascending=False)
print("\n=== Desempenho por persona (teste)")
print(porp.round(3).to_string(index=False))
porp.to_csv(SAIDAS / "rede_neural_por_persona.csv", index=False)

# campanha de 10/08 caiu na janela do teste: o ranking vale nos dois braços?
camp = pd.read_csv(BRUTOS / "campanha_ago26.csv", usecols=["user_id", "grupo"])
tc = teste.merge(camp, on="user_id", how="left")
tc["grupo"] = tc.grupo.fillna("fora da campanha")
cg = tc.groupby("grupo").apply(lambda g: pd.Series({
    "n": len(g), "churn_real": g.churn_60d.mean(), "risco_medio": g.p_risco.mean(),
    "AUC": roc_auc_score(g.churn_60d, g.p_risco) if g.churn_60d.nunique() > 1 else np.nan}),
    include_groups=False)
print("\n=== Teste por grupo da campanha de 10/08")
print(cg.round(3).to_string())
cg.to_csv(SAIDAS / "rede_neural_por_grupo_campanha.csv")

# importância por permutação (modelo escolhido), geral e por persona
m = ajustados[ESCOLHIDO]
imp = {}
for nome, g in [("Geral", teste)] + list(teste.groupby("persona")):
    r = permutation_importance(m, g[FEATS], g.churn_60d, scoring="roc_auc",
                               n_repeats=5, random_state=42, n_jobs=-1)
    imp[nome] = pd.Series(r.importances_mean, index=FEATS)
imp = pd.DataFrame(imp).sort_values("Geral", ascending=False)
print(f"\n=== Importância por permutação (queda de AUC), {ESCOLHIDO}")
print(imp.round(3).to_string())
imp.to_csv(SAIDAS / "rede_neural_importancia_por_persona.csv")

# ------------------------------------------------------------ pontuação 30/09
final = modelos()[ESCOLHIDO]
hist = pd.concat([treino, teste[treino.columns]])
final.fit(hist[FEATS], hist.churn_60d)
atual["risco_60d"] = final.predict_proba(atual[FEATS])[:, 1]
atual["no_top_1500"] = atual.risco_60d.rank(ascending=False) <= TOP
atual["modelo"] = ESCOLHIDO
atual[["user_id", "persona", "plano_atual", "canal_cobranca", "receita_liq_mes",
       "renov_desligada", "risco_60d", "no_top_1500", "modelo"]].sort_values(
    "risco_60d", ascending=False).to_csv(SAIDAS / "risco_60d_30set.csv", index=False)

matriz = atual.groupby("persona").agg(
    n=("user_id", "size"), risco_medio=("risco_60d", "mean"),
    saidas_esperadas=("risco_60d", "sum"), receita_liq_mes=("receita_liq_mes", "sum"),
    no_top_1500=("no_top_1500", "sum"))
matriz["receita_em_risco_mes"] = atual.assign(r=atual.risco_60d * atual.receita_liq_mes
                                             ).groupby("persona").r.sum()
print("\n=== Risco previsto em 30/09 (até 29/11), por persona")
print(matriz.round(3).to_string())
matriz.to_csv(SAIDAS / "rede_neural_matriz_valor_risco.csv")

# gráfico Valor × Risco
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(matriz.risco_medio * 100, matriz.receita_liq_mes / 1000, s=matriz.n / 8,
           color="#3b6ea5", alpha=0.6)
for p, r in matriz.iterrows():
    ax.annotate(f"{p}\n{int(r.n):,} assinantes".replace(",", "."),
                (r.risco_medio * 100, r.receita_liq_mes / 1000),
                ha="center", va="center", fontsize=8)
ax.axvline(atual.risco_60d.mean() * 100, color="gray", ls="--", lw=0.8)
ax.set_xlabel("Risco médio de saída em 60 dias, previsto pelo modelo (%)")
ax.set_ylabel("Receita líquida mensal do grupo (R$ mil)")
ax.set_title("Personas: valor × risco em 30/09/2026")
ax.margins(0.25)
fig.tight_layout()
fig.savefig(SAIDAS / "rede_neural_matriz_valor_risco.png", dpi=150)
print("\ngráfico salvo em saidas/rede_neural_matriz_valor_risco.png")
