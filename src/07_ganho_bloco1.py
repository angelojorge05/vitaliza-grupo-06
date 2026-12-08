"""Quanto um bloco de variáveis novas acrescenta ao modelo de saída em 60 dias (src/03)?

Uso: python src/07_ganho_bloco1.py [bloco1|bloco2|bloco2_selecao|bloco3]   (padrão: bloco1)

Mesmo setup de src/03: treino na foto de 31/05/2026, teste na de 31/07/2026, mesmos três modelos
e mesmas métricas (AUC, PR-AUC, precisão e captação no top 1.500 = teto de WhatsApp).
Compara: referência x referência + bloco, com e sem renov_desligada (quase o próprio desfecho
para quem paga na loja). Diferenças com IC de 95% por bootstrap pareado no teste.
Também testa cada variável (e cada grupo de hipótese) do bloco somada à referência.

Referência do bloco1: modelo de src/03 antes do Bloco 1.
Referência do bloco2: modelo de src/03 com momento_renovacao.
Referência do bloco3: modelo atual de src/03 (momento_renovacao + seleção do Bloco 2).
Os heatmaps (H9) não entram aqui: não há imagem em 31/05 (ver src/11).

Saídas: saidas/<bloco>_ganho_modelo.csv, saidas/<bloco>_ganho_por_variavel.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"
TOP = 1500
N_BOOT = 300

NUM = ["tempo_casa_meses", "dias_ate_renovacao", "renov_desligada", "carencia_90d",
       "receita_liq_mes", "ativ_mes", "minutos_mes", "dias_ativos_mes", "sessoes_app_mes",
       "meses_sem_treino_3m", "tendencia_dias", "pct_ar_livre", "pct_relogio",
       "dias_desde_ultimo_treino"]
CAT = ["plano_atual", "canal_cobranca", "canal_aquisicao", "sistema_pad",
       "relogio_conectado", "persona"]

BLOCOS = {
    "bloco1": {
        "ref_cat": CAT,
        # chargeback_estorno_hist fica fora: quase nenhum assinante ativo tem
        "grupos": {"H1 reajuste": ["mensal_pre_reajuste"],
                   "H2 cupom": ["entrou_com_cupom", "cupom_sem_info", "cupom_renova_60d"],
                   "H3 coorte e ciclo": ["coorte_jan_fev", "n_cobrancas_aprovadas", "momento_renovacao"],
                   "H4 recusas": ["recusas_90d"]},
        "cat": ["momento_renovacao"],
        "log1p": ["n_cobrancas_aprovadas"],
    },
    "bloco2": {
        "ref_cat": CAT + ["momento_renovacao"],
        "grupos": {"H5 uso fino": ["treinos_14d", "semanas_paradas_8s", "queda_minutos_4s",
                                   "poucos_dias_treino_90d", "irregularidade_90d", "pct_gps_falha_90d"],
                   "H6 rede social": ["n_seguidores", "n_seguindo", "seguidores_novos_90d",
                                      "pct_treinos_companhia_90d", "posts_90d", "curtidas_por_post_90d",
                                      "seguidos_que_sairam_90d"],
                   "H7 suporte": ["chamados_90d", "chamado_tecnico_90d", "chamado_cobranca_90d",
                                  "chamado_cancelamento_90d", "chamado_pendente_na_foto"]},
        "cat": [],
        "log1p": ["treinos_14d", "n_seguidores", "n_seguindo", "seguidores_novos_90d", "posts_90d",
                  "seguidos_que_sairam_90d", "chamados_90d"],
    },
}
# seleção do Bloco 2: só o que teve ganho, sem suporte (H7, sem ganho) e sem curtidas
# (retrato da exportação: pode incluir curtidas recebidas depois da foto)
BLOCOS["bloco2_selecao"] = {
    "ref_cat": CAT + ["momento_renovacao"],
    "grupos": {"H5 uso fino": ["treinos_14d", "queda_minutos_4s", "semanas_paradas_8s"],
               "H6 rede social": ["posts_90d", "pct_treinos_companhia_90d"]},
    "cat": [],
    "log1p": ["treinos_14d", "posts_90d"],
}
# Bloco 3 (src/09): onboarding por regras. Referência = modelo atual de src/03.
BLOCOS["bloco3"] = {
    "ref_cat": CAT + ["momento_renovacao"],
    "ref_num_extra": BLOCOS["bloco2_selecao"]["grupos"]["H5 uso fino"]
                     + BLOCOS["bloco2_selecao"]["grupos"]["H6 rede social"],
    "grupos": {"H8 nível e frequência": ["nivel_ord", "nivel_sem_resposta", "dias_pretendidos",
                                         "dias_pretendidos_sem_resposta", "gap_dias_semana"],
               "H8 objetivo": ["objetivo_cat_regra", "objetivo_lixo_ou_vazio"],
               "H8 meta com data": ["meta_situacao", "evento_regra"]},
    "cat": ["objetivo_cat_regra", "meta_situacao", "evento_regra"],
    "log1p": [],
}
BLOCO = sys.argv[1] if len(sys.argv) > 1 else "bloco1"
cfg = BLOCOS[BLOCO]
NOVAS = [v for g in cfg["grupos"].values() for v in g]
B_CAT = [v for v in NOVAS if v in cfg["cat"]]
B_NUM = [v for v in NOVAS if v not in cfg["cat"]]
print(f"Bloco avaliado: {BLOCO} ({len(NOVAS)} variáveis)")


def log(msg, n):
    print(f"{msg}: " + f"{n:,}".replace(",", "."))


base = pd.read_parquet(PROC / "base_assinantes_fotos.parquet")
pers = pd.read_parquet(PROC / "personas_fotos.parquet", columns=["user_id", "data_foto", "persona"])
log("base_assinantes_fotos", len(base))
n0 = len(base)
base = base.merge(pers, on=["user_id", "data_foto"], how="left")
NUM = NUM + cfg.get("ref_num_extra", [])
arqs = ["features_bloco1.parquet"]
if BLOCO.startswith("bloco2") or BLOCO == "bloco3":
    arqs.append("features_bloco2.parquet")
if BLOCO == "bloco3":
    arqs.append("features_bloco3.parquet")
for arq in arqs:
    base = base.merge(pd.read_parquet(PROC / arq).drop(columns="user_id"),
                      on=["assinatura_id", "data_foto"], how="left")
usadas = cfg["ref_cat"] + NOVAS
assert len(base) == n0 and base.persona.notna().all() and base[usadas].notna().all().all()
log("linhas após juntar personas e blocos (sem perda, sem vazio)", len(base))
extra_log = ["treinos_14d", "posts_90d"] if BLOCO == "bloco3" else []
for c in ["minutos_mes", "sessoes_app_mes", "ativ_mes"] + cfg["log1p"] + extra_log:
    base[c] = np.log1p(base[c])

treino = base[base.data_foto == "2026-05-31"].reset_index(drop=True)
teste = base[base.data_foto == "2026-07-31"].reset_index(drop=True)
log(f"treino 31/05 ({treino.churn_60d.mean():.1%} saíram)", len(treino))
log(f"teste 31/07 ({teste.churn_60d.mean():.1%} saíram)", len(teste))


def modelos(num, cat):
    def prep():
        return ColumnTransformer([("num", StandardScaler(), num),
                                  ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    return {
        "Regressão logística": Pipeline([("p", prep()), ("m", LogisticRegression(max_iter=2000, C=1.0))]),
        "Rede neural (MLP)": Pipeline([("p", prep()), ("m", MLPClassifier(
            hidden_layer_sizes=(32, 16), activation="relu", alpha=1e-3, learning_rate_init=1e-3,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
            max_iter=500, random_state=42))]),
        "Boosting (referência)": Pipeline([("p", prep()), ("m", HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, early_stopping=True, random_state=42))]),
    }


def top_captadas(y, p):
    return y[np.argsort(-p)[:TOP]].sum()


def metricas(y, p):
    k = top_captadas(y, p)
    return {"AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
            f"precisao_top{TOP}": k / TOP, f"captadas_top{TOP}": k / y.sum(), "saidas_no_top": int(k)}


def boot_dif(y, p0, p1, rng):
    """IC 95% da diferença (p1 - p0) por bootstrap pareado no teste."""
    n = len(y)
    d_auc, d_top = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        yi = y[i]
        d_auc.append(roc_auc_score(yi, p1[i]) - roc_auc_score(yi, p0[i]))
        d_top.append(top_captadas(yi, p1[i]) - top_captadas(yi, p0[i]))
    return np.percentile(d_auc, [2.5, 97.5]), np.percentile(d_top, [2.5, 97.5])


y = teste.churn_60d.to_numpy().astype(int)
rng = np.random.default_rng(42)
REF_CAT = cfg["ref_cat"]
linhas = []
for variante, num0 in [("com renov_desligada", NUM),
                       ("sem renov_desligada", [c for c in NUM if c != "renov_desligada"])]:
    for nome in modelos(NUM, REF_CAT):
        preds = {}
        for conjunto, num, cat in [("referência", num0, REF_CAT),
                                   (f"referência + {BLOCO}", num0 + B_NUM, REF_CAT + B_CAT)]:
            m = modelos(num, cat)[nome]
            m.fit(treino[num + cat], treino.churn_60d)
            preds[conjunto] = m.predict_proba(teste[num + cat])[:, 1]
            linhas.append({"variante": variante, "modelo": nome, "conjunto": conjunto,
                           **metricas(y, preds[conjunto])})
        p0, p1 = preds.values()
        ic_auc, ic_top = boot_dif(y, p0, p1, rng)
        linhas[-1].update({"dif_AUC": linhas[-1]["AUC"] - linhas[-2]["AUC"],
                           "dif_saidas_top": linhas[-1]["saidas_no_top"] - linhas[-2]["saidas_no_top"],
                           "dif_AUC_ic_inf": ic_auc[0], "dif_AUC_ic_sup": ic_auc[1],
                           "dif_saidas_top_ic_inf": ic_top[0], "dif_saidas_top_ic_sup": ic_top[1]})
        print(f"  {variante} | {nome}: feito")

res = pd.DataFrame(linhas)
res.to_csv(SAIDAS / f"{BLOCO}_ganho_modelo.csv", index=False)
print(f"\n=== Teste (foto 31/07, saídas até 29/09): referência x referência + {BLOCO}")
cols = ["variante", "modelo", "conjunto", "AUC", "PR-AUC", f"precisao_top{TOP}", f"captadas_top{TOP}",
        "saidas_no_top"]
print(res[cols].round(4).to_string(index=False))
print(f"\nDiferença (referência + {BLOCO}) - referência, IC 95% bootstrap pareado:")
for _, r in res[res.dif_AUC.notna()].iterrows():
    print(f"  {r.variante:<20} {r.modelo:<22} AUC {r.dif_AUC:+.4f} [{r.dif_AUC_ic_inf:+.4f}, "
          f"{r.dif_AUC_ic_sup:+.4f}] | saídas no top {TOP}: {r.dif_saidas_top:+.0f} "
          f"[{r.dif_saidas_top_ic_inf:+.0f}, {r.dif_saidas_top_ic_sup:+.0f}]")

# ------------------------------- cada grupo e cada variável somados à referência
print(f"\n=== Cada grupo e cada variável do {BLOCO} somados à referência (sem renov_desligada)")
num0 = [c for c in NUM if c != "renov_desligada"]
itens = [(f"[grupo] {g}", vs) for g, vs in cfg["grupos"].items()] + [(v, [v]) for v in NOVAS]
linhas = []
for nome in ["Regressão logística", "Boosting (referência)"]:
    m = modelos(num0, REF_CAT)[nome].fit(treino[num0 + REF_CAT], treino.churn_60d)
    p0 = m.predict_proba(teste[num0 + REF_CAT])[:, 1]
    auc0 = roc_auc_score(y, p0)
    for rotulo, vs in itens:
        num = num0 + [v for v in vs if v in B_NUM]
        cat = REF_CAT + [v for v in vs if v in B_CAT]
        m = modelos(num, cat)[nome].fit(treino[num + cat], treino.churn_60d)
        p = m.predict_proba(teste[num + cat])[:, 1]
        linhas.append({"modelo": nome, "item": rotulo, "AUC_referencia": auc0,
                       "AUC_com_item": roc_auc_score(y, p), "dif_AUC": roc_auc_score(y, p) - auc0,
                       "dif_saidas_top": top_captadas(y, p) - top_captadas(y, p0)})
pv = pd.DataFrame(linhas)
pv["grupo"] = pv.item.str.startswith("[grupo]")
pv = pv.sort_values(["modelo", "grupo", "dif_AUC"], ascending=[True, False, False]).drop(columns="grupo")
pv.to_csv(SAIDAS / f"{BLOCO}_ganho_por_variavel.csv", index=False)
print(pv.round(4).to_string(index=False))
