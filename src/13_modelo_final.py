"""Modelo final de saída em 60 dias: treina, testa fora do tempo, congela em .joblib e pontua 30/09.

Entrega final da trilha de Tecnologia (frente 4 do plano de finalização; decisão 139).

Desenho
- Base: painel rotulado da segmentação de referência (src/base_assinantes.py; cortes 30/04, 31/05 e 30/06,
  rótulo `saiu_60d`), sem contas de teste ou cortesia. Pontuação: ativos em 30/09/2026 (14.753).
- Teste fora do tempo SEM sobreposição: treino no corte de 30/04 (rótulo até 29/06) e teste no corte de 30/06
  (rótulo de 01/07 a 29/08). O desenho anterior (treino 30/04 + 31/05, teste 30/06) deixava o rótulo do treino
  de 31/05 entrar até 30/07, dentro da janela do teste. Os dois desenhos aparecem no relatório.
- Modelos: regressão logística (padronização + one-hot) e XGBoost, ambos num Pipeline do scikit-learn, no mesmo
  teste. O congelado é o de maior AUC no teste limpo (XGBoost; a logística fica como leitura de direção pelos
  coeficientes). Depois do teste, o congelado é refeito com os três cortes (30/06 + 60 dias = 29/08, antes de 30/09).
- Threshold (D2, opção B, decisão 146): o score do assinante na posição TOP_N_CONTATO (config/parametros.py) em
  30/09 entre os que o plano permite contatar (fora Parado e Esfriando anual). Fica gravado no .joblib e é o que a
  API usa.
- Idade e sexo ficam fora: não são gatilho de ação (passo a passo do Board Deck).

Uso:  python src/13_modelo_final.py
Saídas: modelos/modelo_churn.joblib · saidas/modelo_final.md ·
        dados/processados/score_30set_modelo_final.parquet (fora do git)
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from config.parametros import SEMENTE, TOP_N_CONTATO, contatavel  # noqa: E402

PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"
MODELOS = RAIZ / "modelos"

# variáveis: todas medidas até a data do corte (decisões 33 a 35 e 63)
CONTAGENS = ["treinos_90d", "minutos_90d", "n_modalidades_90d", "sessoes_app_3m", "n_seguidores", "n_posts_90d",
             "n_tickets_90d", "pg_recusas_90d", "pg_estornos"]
CONTINUAS = ["recencia_dias", "tendencia", "pct_relogio_90d", "tenure_dias", "dias_ate_fim_periodo"]
BINARIAS = ["mensal", "renovacao_desligada", "tem_cancelamento_web"]
CATEGORICAS = ["canal_cobranca", "sistema", "relogio_conectado", "canal_aquisicao", "nivel_declarado"]
VARIAVEIS = CONTAGENS + CONTINUAS + BINARIAS + CATEGORICAS


def preparar(d):
    x = d.copy()
    x["mensal"] = (x["plano_atual"] == "mensal").astype(int)
    for c in BINARIAS:
        x[c] = x[c].fillna(0).astype(int)
    for c in CONTAGENS + CONTINUAS:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    for c in CATEGORICAS:
        x[c] = x[c].fillna("nao_informado").astype(str)
    return x


def pipeline_logistica():
    num = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ("esc", StandardScaler())])
    pre = ColumnTransformer([
        ("contagens", num, CONTAGENS),
        ("continuas", StandardScaler(), CONTINUAS),
        ("binarias", "passthrough", BINARIAS),
        ("categoricas", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAS),
    ])
    return Pipeline([("prep", pre), ("modelo", LogisticRegression(max_iter=2000, C=1.0, random_state=SEMENTE))])


def pipeline_xgb():
    pre = ColumnTransformer([
        ("num", "passthrough", CONTAGENS + CONTINUAS + BINARIAS),
        ("categoricas", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAS),
    ])
    return Pipeline([("prep", pre), ("modelo", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                                             subsample=0.8, colsample_bytree=0.8,
                                                             random_state=SEMENTE, n_jobs=4, eval_metric="auc"))])


def metricas(y, p, corte):
    prev = (p >= corte).astype(int)
    vn, fp, fn, vp = confusion_matrix(y, prev, labels=[0, 1]).ravel()
    return {"auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "precisao": precision_score(y, prev, zero_division=0), "recall": recall_score(y, prev),
            "marcados": int(prev.sum()), "vp": int(vp), "fp": int(fp), "fn": int(fn), "vn": int(vn)}


def pct(v, c=1):
    return f"{100 * v:.{c}f}".replace(".", ",") + "%"


def g(v, c=3):
    return f"{v:.{c}f}".replace(".", ",")


def n(v):
    return f"{int(v):,}".replace(",", ".")


def main():
    painel = pd.read_parquet(PROC / "base_assinantes_painel_rotulado.parquet")
    base = pd.read_parquet(PROC / "base_assinantes_2026-09-30.parquet")
    seg = pd.read_parquet(PROC / "segmentos_ampliada_30set.parquet")[["user_id", "persona"]]
    print(f"[linhas] painel {len(painel):,} · 30/09 {len(base):,} · segmentos {len(seg):,}")

    p = preparar(painel)
    p["corte"] = p["corte"].astype(str).str[:10]
    tr_limpo = p[p.corte == "2026-04-30"]
    tr_antigo = p[p.corte.isin(["2026-04-30", "2026-05-31"])]
    te = p[p.corte == "2026-06-30"]
    print(f"[linhas] treino 30/04 {len(tr_limpo):,} · treino 30/04+31/05 {len(tr_antigo):,} · teste 30/06 {len(te):,}")

    # modelo congelado: XGBoost (maior AUC no teste limpo) refeito com os três cortes
    final = pipeline_xgb().fit(p[VARIAVEIS], p["saiu_60d"])
    logit = pipeline_logistica().fit(p[VARIAVEIS], p["saiu_60d"])
    b = preparar(base)
    b["score"] = final.predict_proba(b[VARIAVEIS])[:, 1]
    b = b.merge(seg, on="user_id", how="left", validate="1:1")
    print(f"[linhas] 30/09 pontuado {len(b):,} · sem persona {b.persona.isna().sum()}")
    # D2, opção B (decisão 146): o corte é o score do TOP_N_CONTATO-ésimo assinante entre os que o plano permite contatar
    # (fora Parado e Esfriando anual). Quem não pode ser contatado e passa do corte fica marcado como risco, sem contato.
    b["contatavel"] = [contatavel(pe, pl) for pe, pl in zip(b.persona, b.plano_atual)]
    ordem = b.loc[b.contatavel, "score"].sort_values(ascending=False).reset_index(drop=True)
    threshold = float(ordem.iloc[TOP_N_CONTATO - 1])
    b["dentro_do_corte"] = (b["score"] >= threshold).astype(int)
    print(f"[filtro] contatáveis {int(b.contatavel.sum()):,} de {len(b):,} · threshold {threshold:.4f} · dentro do corte "
          f"{int(b.dentro_do_corte.sum()):,} (contatáveis {int((b.dentro_do_corte.astype(bool) & b.contatavel).sum()):,})")

    # fração de 30/09 que o threshold marca, aplicada ao teste (no teste não há persona para separar quem é contatável)
    frac = b["dentro_do_corte"].mean()
    res = {}
    for nome, tr, fabrica in [("Logística · treino 30/04 (sem sobreposição)", tr_limpo, pipeline_logistica),
                              ("XGBoost · treino 30/04 (sem sobreposição)", tr_limpo, pipeline_xgb),
                              ("Logística · treino 30/04 + 31/05 (desenho anterior)", tr_antigo, pipeline_logistica)]:
        m = fabrica().fit(tr[VARIAVEIS], tr["saiu_60d"])
        sc = m.predict_proba(te[VARIAVEIS])[:, 1]
        corte_frac = np.quantile(sc, 1 - frac)
        res[nome] = metricas(te["saiu_60d"].values, sc, corte_frac)
        print(f"[teste 30/06] {nome}: AUC {res[nome]['auc']:.3f} · precisão {res[nome]['precisao']:.3f} · recall {res[nome]['recall']:.3f}")

    # métricas do modelo de teste no MESMO threshold numérico (referência)
    m_limpo = pipeline_xgb().fit(tr_limpo[VARIAVEIS], tr_limpo["saiu_60d"])
    sc_te = m_limpo.predict_proba(te[VARIAVEIS])[:, 1]
    no_threshold = metricas(te["saiu_60d"].values, sc_te, threshold)

    # explicabilidade: importância (ganho) do XGBoost e sinal pelos coeficientes da logística
    nomes = final.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(final.named_steps["modelo"].get_booster().get_score(importance_type="gain"))
    imp.index = [nomes[int(i[1:])] for i in imp.index]
    imp = (imp / imp.sum()).sort_values(ascending=False)
    coef = pd.Series(logit.named_steps["modelo"].coef_[0], index=logit.named_steps["prep"].get_feature_names_out())
    sinal = {k.split("__", 1)[1]: v for k, v in coef.items()}

    MODELOS.mkdir(exist_ok=True)
    pacote = {"pipeline": final, "variaveis": VARIAVEIS, "categoricas": CATEGORICAS, "binarias": BINARIAS,
              "threshold": threshold, "top_n_contato": TOP_N_CONTATO, "regra_corte": "top N entre contatáveis (decisão 146)", "treino": "cortes 30/04, 31/05 e 30/06/2026",
              "teste": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in res.items()},
              "modelo": "XGBoost", "decisao": 139, "versao": "2026-12-12"}
    joblib.dump(pacote, MODELOS / "modelo_churn.joblib")
    b[["user_id", "persona", "plano_atual", "score", "dentro_do_corte"]].to_parquet(
        PROC / "score_30set_modelo_final.parquet", index=False)

    tab = b.groupby("persona").agg(assinantes=("user_id", "size"), dentro=("dentro_do_corte", "sum"),
                                   mensais_dentro=("dentro_do_corte", lambda s: int((s & (b.loc[s.index, "plano_atual"] == "mensal")).sum())),
                                   score_medio=("score", "mean")).reset_index()

    L = ["# Modelo final de saída em 60 dias (congelado para a API)\n",
         "> Gerado por `src/13_modelo_final.py` (decisão 139). Base: data room de 30/09/2026, que reproduz o case v1. "
         f"Threshold = score do {n(TOP_N_CONTATO)}º assinante em 30/09 **entre os que o plano permite contatar** (fora Parado e "
         "Esfriando anual; teto de WhatsApp do case): D2, opção B, decidida pelo grupo (decisão 146). Para trocar o número, "
         "mude `TOP_N_CONTATO` em `config/parametros.py` e rode de novo.\n",
         "## 1. Teste fora do tempo (corte de 30/06, rótulo de 01/07 a 29/08)\n",
         f"Precisão e recall no topo de {pct(frac)} do teste (a mesma fração da base que o threshold marca em 30/09). "
         f"Taxa de saída no teste: {pct(te['saiu_60d'].mean())} de {n(len(te))}.\n",
         "| modelo | AUC | PR-AUC | precisão | recall | VP | FP | FN | VN |\n|---|---|---|---|---|---|---|---|---|"]
    for k, v in res.items():
        L.append(f"| {k} | {g(v['auc'])} | {g(v['pr_auc'])} | {pct(v['precisao'])} | {pct(v['recall'])} | "
                 f"{n(v['vp'])} | {n(v['fp'])} | {n(v['fn'])} | {n(v['vn'])} |")
    L += ["\nLeitura: o desenho anterior deixava o rótulo do treino de 31/05 (saídas até 30/07) entrar na janela do teste. "
          "A diferença entre as duas linhas da logística mede esse efeito. O **XGBoost é o congelado**: tem a maior AUC e a maior "
          "precisão no teste limpo, como na comparação por persona (decisão 60). A logística fica para ler a direção de cada variável.\n",
          "## 2. Modelo congelado e threshold\n",
          f"- Treino final: cortes de 30/04, 31/05 e 30/06 ({n(len(p))} linhas); o último rótulo termina em 29/08, antes de 30/09.",
          f"- **Threshold: {g(threshold, 4)}** (score do {n(TOP_N_CONTATO)}º assinante contatável em 30/09). Arquivo: `modelos/modelo_churn.joblib`.",
          f"- Com esse mesmo threshold numérico, o modelo do teste marca {n(no_threshold['marcados'])} de {n(len(te))} no corte de "
          f"30/06, com precisão de {pct(no_threshold['precisao'])} e recall de {pct(no_threshold['recall'])}.\n",
          "## 3. Quem fica dentro do corte em 30/09 (segmentação de referência)\n",
          "| persona | assinantes | dentro do corte | mensais dentro | score médio |\n|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        L.append(f"| {r.persona} | {n(r.assinantes)} | {n(r.dentro)} | {n(r.mensais_dentro)} | {g(r.score_medio)} |")
    L += [f"| **Total** | {n(len(b))} | {n(b.dentro_do_corte.sum())} | "
          f"{n(((b.dentro_do_corte == 1) & (b.plano_atual == 'mensal')).sum())} | {g(b.score.mean())} |\n",
          "A ação por persona e plano (quem recebe desafio, cupom ou nada) está em `config/parametros.py` (`acao_do_plano`) e é aplicada pela API. O desafio vai para todos os Engajados, dentro ou fora do corte (decisão 143). "
          "O Parado e o Esfriando anual ficam fora do contato ativo mesmo dentro do corte (decisões 52 e 53).\n",
          "## 4. O que mais pesa no score\n", "Importância = participação no ganho do XGBoost; direção = sinal do coeficiente da logística (variáveis padronizadas).\n",
          "| variável | importância | direção na logística |\n|---|---|---|"]
    for k, v in imp.head(12).items():
        cru = k.split("__", 1)[1]
        d = sinal.get(cru)
        L.append(f"| `{cru}` | {pct(v)} | {'—' if d is None else ('mais risco' if d > 0 else 'menos risco')} |")
    L += ["\n## 5. Limites\n",
          "- A renovação desligada e os dias até o fim do período pesam muito: parte do acerto vem do calendário de cobrança "
          "(quem já decidiu sair). Por isso a ação prioriza mensais e respeita a lista de não contato.",
          "- Treino de um só corte no teste limpo; a AUC do modelo congelado em 30/09 só poderá ser medida depois de 29/11.",
          "- Idade e sexo ficam fora do modelo."]
    (SAIDAS / "modelo_final.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[saída] modelos/modelo_churn.joblib · threshold {threshold:.4f} · saidas/modelo_final.md")


if __name__ == "__main__":
    main()
