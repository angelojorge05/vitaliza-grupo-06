"""Árvore de decisão, precisão × recall e threshold de custo para a persona Esfriando (insumo do Slide 4, 24/11).

Base: data room com corte em 30/09/2026 (14.753 ativos), que reproduz o case v1. Desde 12/12/2026 o valor do
cliente perdido é a margem de 6 meses do case v1 (decisão 138), não mais o LTV de R$ 287 do case v2.

Desenho:
1. Painel `base_assinantes_painel_rotulado.parquet` (30/04, 31/05, 30/06; rótulo `saiu_60d`).
2. Segmento de cada linha = segmentação de referência (decisão 47) recalculada com a mesma semente e aplicada
   a cada corte pelo centro mais próximo, sem reajuste (decisão 44).
3. Árvore de decisão rasa: treino em 30/04 + 31/05, teste fora do tempo em 30/06 (mesmo desenho do logit,
   AUC 0,748). Variáveis da especificação A, sem idade, sexo e marcas de qualidade (não são gatilho de ação).
   A versão B (+ renovação desligada e dias até o fim do período) só entra como comparação (decisão 43).
4. Score = taxa de saída da folha no treino. Precisão, recall e alcance por threshold, na base e no Esfriando.
5. Custos: valor de um cancelamento evitado = reversão × LTV; custo = canal + oferta por contato.
   Threshold de equilíbrio p* = custo ÷ (reversão × LTV).
Só lê dados/processados/ e dados/brutos/usuarios.csv (SHA-256 conferido antes e depois).
Saídas: saidas/threshold_esfriando.md e dados/processados/score_arvore.parquet.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text

import churn_efeitos_fixos as cef
import segmentacao_ampliada as sa
import segmentacao_kmeans as sk
from utils import contas_de_teste, mostrar

RAIZ = Path(__file__).resolve().parent.parent
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"
PAINEL = PROC / "base_assinantes_painel_rotulado.parquet"
BASE_30SET = PROC / "base_assinantes_2026-09-30.parquet"
SEG_REF = PROC / "segmentos_ampliada_30set.parquet"
SCORE = PROC / "score_arvore.parquet"
MD = SAIDAS / "threshold_esfriando.md"
SEMENTE = 42
ESFRIANDO = 3
CORTE_TESTE = "2026-06-30"

# segmentação de referência (decisão 47): 10 numéricas, nenhuma categórica
NUM_SEG = ["minutos_por_treino_90d", "recencia_dias", "tendencia", "n_modalidades_90d", "pct_relogio_90d",
           "sessoes_app_3m", "n_seguidores", "n_posts_90d", "dias_desde_cadastro", "dias_semana"]

# árvore: especificação A sem idade, sexo e marcas de qualidade
NUM_A = cef.CONT_TEMPO + ["tenure_dias", "pg_estornos"]
BIN_A = ["mensal"]
CAT_A = ["canal_cobranca", "sistema", "relogio_conectado", "canal_aquisicao", "nivel_declarado"]
EXTRA_B = ["renovacao_desligada", "dias_ate_fim_periodo"]

# premissas de custo: cada uma com origem
PREMISSAS = {
    # valor de um cliente que sai: margem de 6 meses do mensal no mix de canais do case v1 (decisões 112 e 138):
    # receita líquida (70% loja R$ 33,92 · 20,3% cartão R$ 38,50 · 9,5% Pix R$ 39,50) − R$ 4,20 de custo de servir, × 6
    "ltv": (187.10, "margem de 6 meses do mensal · case v1 (decisões 112 e 138)"),
    "whatsapp": (0.40, "custo por WhatsApp · docs/contexto_case.md"),
    "oferta_mensal": (35.91, "oferta do mensal: 30% por 3 meses · docs/contexto_case.md"),
    "oferta_anual": (25.00, "oferta do anual: 1 mês grátis · docs/contexto_case.md"),
    "teto_whatsapp_mes": (1500, "teto de WhatsApp por mês · docs/contexto_case.md"),
}
REVERSAO = {"pessimista": 0.10, "realista": 0.15, "otimista": 0.25}  # premissa do grupo; a reversão medida na campanha de 10/08 substitui (decisão 53)
# custo por contato: (mensal, anual). Plano personalizado não tem custo direto (contexto_case.md)
INTERVENCOES = {
    "WhatsApp + plano personalizado": (PREMISSAS["whatsapp"][0], PREMISSAS["whatsapp"][0]),
    "WhatsApp + oferta do plano": (PREMISSAS["whatsapp"][0] + PREMISSAS["oferta_mensal"][0],
                                   PREMISSAS["whatsapp"][0] + PREMISSAS["oferta_anual"][0]),
}

n, g, tabela, sha = cef.n, cef.g, cef.tabela, cef.sha


def pct(x, d=1) -> str:
    return g(100 * x, d) + "%"


# ---------------------------------------------------------------- segmento por corte
def segmentar(p: pd.DataFrame, b9: pd.DataFrame) -> tuple[pd.DataFrame, float, dict]:
    """Refaz o K-means de referência (30/09) e classifica cada corte pelo centro mais próximo."""
    m = pd.read_parquet(sk.MASTER)
    cad = pd.to_datetime(pd.read_csv(sa.USUARIOS, dtype=str, usecols=["user_id", "data_cadastro"])
                         .set_index("user_id")["data_cadastro"])
    t = pd.read_parquet(sk.TREINOS_V2, columns=["user_id", "inicio", "tipo"])
    sexo = pd.DataFrame({"sexo_final": pd.Series(dtype=str)})  # sexo não entra na segmentação final
    a9 = sa.montar(m[m["ativo_no_corte"]].copy(), pd.Timestamp("2026-09-30"), t, sexo, cad, None)
    tab_freq, _ = sa.calibrar_frequencia(a9)
    a9["dias_semana"] = a9["dias_semana_declarado"].fillna(sa.aplicar_frequencia(a9["freq_obs_semana"], tab_freq))
    prep, km = sa.ajustar(a9[NUM_SEG], NUM_SEG, [], 4)
    renome = {int(o): i + 1 for i, o in enumerate(np.argsort(-np.bincount(km.labels_)))}
    a9["grupo"] = [renome[int(c)] for c in km.labels_]
    salvo = pd.read_parquet(SEG_REF).set_index("user_id")["grupo"]
    iguais = float((salvo.loc[a9["user_id"]].values == a9["grupo"].values).mean())
    print(f"[segmento] K-means de referência refeito: igual ao salvo em {100 * iguais:.2f}% das {n(len(a9))} contas")

    partes = []
    for c, gp in pd.concat([p, b9]).groupby("corte"):
        b = sa.montar(gp, pd.Timestamp(c), t, sexo, cad, tab_freq)
        assert len(b) == len(gp)
        b["segmento"] = [renome[int(x)] for x in km.predict(prep.transform(b[NUM_SEG]))]
        partes.append(b[["user_id", "corte", "segmento"]])
    seg = pd.concat(partes)
    tam = seg.groupby(["corte", "segmento"]).size().unstack().to_dict("index")
    return seg, iguais, tam


# ---------------------------------------------------------------- árvore
def matriz(d: pd.DataFrame, spec: str, colunas: list[str] | None = None) -> pd.DataFrame:
    num = NUM_A + BIN_A + (EXTRA_B if spec == "B" else [])
    X = pd.concat([d[num].astype(float), pd.get_dummies(d[CAT_A].astype(str), prefix_sep="=").astype(float)], axis=1)
    return X if colunas is None else X.reindex(columns=colunas, fill_value=0.0)


def escolher_profundidade(X: pd.DataFrame, y: pd.Series, grupos: pd.Series, folha: int) -> tuple[int, pd.DataFrame]:
    linhas = []
    for prof in range(2, 7):
        aucs = []
        for tr, va in GroupKFold(5).split(X, y, grupos):
            arv = DecisionTreeClassifier(max_depth=prof, min_samples_leaf=folha, random_state=SEMENTE).fit(X.iloc[tr], y.iloc[tr])
            aucs.append(roc_auc_score(y.iloc[va], arv.predict_proba(X.iloc[va])[:, 1]))
        linhas.append({"profundidade": prof, "auc": float(np.mean(aucs)), "dp": float(np.std(aucs))})
    cv = pd.DataFrame(linhas)
    # a mais rasa a até 0,005 da melhor: regra simples ganha empate
    prof = int(cv.loc[cv["auc"] >= cv["auc"].max() - 0.005, "profundidade"].min())
    return prof, cv


def montar_painel(extra: list[pd.DataFrame]) -> tuple[pd.DataFrame, float, dict]:
    """Painel rotulado + bases extras (sem rótulo), sem contas de teste, com segmento e variáveis da árvore."""
    teste = contas_de_teste()
    p = mostrar("painel rotulado (3 cortes)", pd.read_parquet(PAINEL))
    antes = len(p)
    p = mostrar("painel sem contas de teste", p[~p["user_id"].isin(teste)], antes)
    extra = [e[~e["user_id"].isin(teste)].assign(saiu_60d=False) for e in extra]  # sem rótulo: só recebem score
    b_extra = pd.concat(extra) if extra else p.iloc[:0]
    seg, iguais, tam = segmentar(p, b_extra)
    todos = pd.concat([p, b_extra], ignore_index=True)
    antes = len(todos)
    todos = todos.merge(seg, on=["user_id", "corte"], how="left", validate="1:1")
    mostrar("painel + bases extras com segmento (junção 1:1)", todos, antes)
    assert todos["segmento"].notna().all()
    d, _ = cef.preparar(todos)
    d.loc[~d["corte"].isin(p["corte"].unique()), "y"] = np.nan
    faltas = d[NUM_A + EXTRA_B].isna().sum()
    assert not faltas.any(), faltas[faltas > 0]
    return d, iguais, tam


def ajustar_arvores(tr: pd.DataFrame) -> tuple[dict, int]:
    """Árvores A e B no treino; profundidade por validação cruzada por assinante."""
    folha = int(round(0.01 * len(tr)))
    out = {}
    for spec in ["A", "B"]:
        Xtr = matriz(tr, spec)
        cols = list(Xtr.columns)
        prof, cv = escolher_profundidade(Xtr, tr["y"].astype(int), tr["user_id"], folha)
        arv = DecisionTreeClassifier(max_depth=prof, min_samples_leaf=folha, random_state=SEMENTE).fit(Xtr, tr["y"].astype(int))
        out[spec] = dict(arv=arv, cols=cols, prof=prof, cv=cv)
    return out, folha


def regras(arv: DecisionTreeClassifier, nomes: list[str]) -> dict[int, str]:
    """Caminho de cada folha em texto ("a ≤ x e b > y")."""
    t = arv.tree_
    out: dict[int, str] = {}

    def desce(no: int, conds: list[str]):
        if t.children_left[no] == -1:
            out[no] = " e ".join(conds) if conds else "todos"
            return
        f, lim = nomes[t.feature[no]], t.threshold[no]
        if "=" in f:  # dummy: ≤ 0,5 é "não"
            desce(t.children_left[no], conds + [f"{f.replace('=', ' ≠ ')}"])
            desce(t.children_right[no], conds + [f"{f.replace('=', ' = ')}"])
        else:
            desce(t.children_left[no], conds + [f"{f} ≤ {g(lim, 1)}"])
            desce(t.children_right[no], conds + [f"{f} > {g(lim, 1)}"])

    desce(0, [])
    return out


def curva(y: pd.Series, s: pd.Series, mensal: pd.Series) -> pd.DataFrame:
    """Precisão, recall e alcance em cada threshold possível (cada valor distinto do score)."""
    linhas = []
    total_pos = int(y.sum())
    for th in sorted(s.unique(), reverse=True):
        sel = s >= th
        vp = int((y[sel] == 1).sum())
        linhas.append({"threshold": th, "alcance": int(sel.sum()), "mensais": int(mensal[sel].sum()), "vp": vp,
                       "fp": int(sel.sum()) - vp, "precisao": vp / sel.sum(), "recall": vp / total_pos if total_pos else np.nan})
    return pd.DataFrame(linhas)


def saldo(c: pd.DataFrame, custo: tuple[float, float], rev: float) -> pd.Series:
    """VP × reversão × LTV − custo dos contatos (custo do mensal e do anual separados)."""
    gasto = c["mensais"] * custo[0] + (c["alcance"] - c["mensais"]) * custo[1]
    return c["vp"] * rev * PREMISSAS["ltv"][0] - gasto


# ---------------------------------------------------------------- principal
def main() -> None:
    entradas = [PAINEL, BASE_30SET, SEG_REF, sk.MASTER, sk.TREINOS_V2, sa.USUARIOS]
    h0 = {e: sha(e) for e in entradas}
    b9 = mostrar("ativos em 30/09 (só para o score)", pd.read_parquet(BASE_30SET).assign(corte="2026-09-30"))
    d, iguais, tam = montar_painel([b9])

    tr = d[d["corte"] < CORTE_TESTE].reset_index(drop=True)
    te = d[d["corte"] == CORTE_TESTE].reset_index(drop=True)
    s9 = d[d["corte"] == "2026-09-30"].reset_index(drop=True)
    mostrar("treino (30/04 + 31/05)", tr)
    mostrar("teste fora do tempo (30/06)", te)
    mostrar("teste · só Esfriando", te[te["segmento"] == ESFRIANDO])
    arvs, folha = ajustar_arvores(tr)

    res = {}
    for spec in ["A", "B"]:
        arv, cols, prof, cv = (arvs[spec][k] for k in ["arv", "cols", "prof", "cv"])
        s_te = pd.Series(arv.predict_proba(matriz(te, spec, cols))[:, 1])
        s_9 = pd.Series(arv.predict_proba(matriz(s9, spec, cols))[:, 1])
        esf = te["segmento"] == ESFRIANDO
        res[spec] = dict(arv=arv, cols=cols, prof=prof, cv=cv, s_te=s_te, s_9=s_9,
                         auc=roc_auc_score(te["y"], s_te), auc_esf=roc_auc_score(te.loc[esf, "y"], s_te[esf]),
                         folha_te=pd.Series(arv.apply(matriz(te, spec, cols))),
                         folha_9=pd.Series(arv.apply(matriz(s9, spec, cols))))
        print(f"[árvore {spec}] profundidade {prof} · folha mín. {folha} · AUC 30/06 {res[spec]['auc']:.3f} · "
              f"AUC só Esfriando {res[spec]['auc_esf']:.3f}")

    A = res["A"]
    esf = te["segmento"] == ESFRIANDO
    y_esf, s_esf = te.loc[esf, "y"].astype(int).reset_index(drop=True), A["s_te"][esf].reset_index(drop=True)
    m_esf = te.loc[esf, "mensal"].reset_index(drop=True)
    base_esf = float(y_esf.mean())
    c_esf = curva(y_esf, s_esf, m_esf)
    c_tot = curva(te["y"].astype(int), A["s_te"], te["mensal"])

    # segmento sozinho (referência para a árvore)
    taxa_seg_tr = tr.groupby("segmento")["y"].mean()
    auc_seg = roc_auc_score(te["y"], te["segmento"].map(taxa_seg_tr))

    # janela do contrato: anual só sai no aniversário; quanto do AUC vem disso?
    mens = te["mensal"] == 1
    auc_mensal = {s: roc_auc_score(te.loc[mens, "y"], res[s]["s_te"][mens]) for s in ["A", "B"]}
    anual_te = te.loc[~mens].assign(janela=lambda x: (x["dias_ate_fim_periodo"] <= 60).map({True: "aniversário em até 60 dias", False: "aniversário depois de 60 dias"}))
    jan = (anual_te.assign(esf=anual_te["segmento"] == ESFRIANDO).groupby(["esf", "janela"])["y"].agg(["size", "mean"]).reset_index())
    esf_te = te[esf]
    n_esf_fora = int(((esf_te["mensal"] == 0) & (esf_te["dias_ate_fim_periodo"] > 60)).sum())
    print(f"[janela] AUC só mensais: A {auc_mensal['A']:.3f} · B {auc_mensal['B']:.3f} · Esfriando anuais fora da janela: {n_esf_fora}")

    # threshold de equilíbrio e o melhor threshold por cenário
    ltv = PREMISSAS["ltv"][0]
    equil = pd.DataFrame([{"intervenção": nome, "plano": plano, "custo por contato": "R$ " + g(custo[i]),
                           **{f"p* {k} ({pct(r, 0)})": g(custo[i] / (r * ltv), 3) for k, r in REVERSAO.items()}}
                          for nome, custo in INTERVENCOES.items() for i, plano in enumerate(["mensal", "anual"])])
    melhores = []
    for nome, custo in INTERVENCOES.items():
        for k, r in REVERSAO.items():
            sd = saldo(c_esf, custo, r)
            i = int(sd.idxmax())
            melhores.append({"intervenção": nome, "cenário": f"{k} ({pct(r, 0)})", "threshold": g(c_esf.loc[i, "threshold"], 3),
                             "alcance": n(c_esf.loc[i, "alcance"]), "precisão": pct(c_esf.loc[i, "precisao"]),
                             "recall": pct(c_esf.loc[i, "recall"]), "saldo em 60 dias": "R$ " + g(sd[i], 0),
                             "_th": c_esf.loc[i, "threshold"], "_saldo": sd[i]})
    melhores = pd.DataFrame(melhores)

    # tabela principal: thresholds do Esfriando com saldo realista nas duas intervenções
    r_real = REVERSAO["realista"]
    tab_th = pd.DataFrame({
        "threshold (score ≥)": c_esf["threshold"].map(lambda v: g(v, 3)), "alcance": c_esf["alcance"].map(n),
        "VP": c_esf["vp"].map(n), "FP": c_esf["fp"].map(n), "precisão": c_esf["precisao"].map(pct),
        "recall": c_esf["recall"].map(pct), "lift": (c_esf["precisao"] / base_esf).map(lambda v: g(v, 2)),
        **{f"saldo realista · {nome}": saldo(c_esf, custo, r_real).map(lambda v: "R$ " + g(v, 0))
           for nome, custo in INTERVENCOES.items()}})

    # folhas: regra, taxa no treino e no teste, quantos Esfriando caem em cada uma
    rg = regras(A["arv"], A["cols"])
    folha_tr = pd.Series(A["arv"].apply(matriz(tr, "A", A["cols"])))
    fol = pd.DataFrame({"folha": folha_tr, "y": tr["y"].values}).groupby("folha")["y"].agg(["size", "mean"])
    fol_te = pd.DataFrame({"folha": A["folha_te"], "y": te["y"].values, "esf": esf.values})
    fol = fol.join(fol_te.groupby("folha")["y"].agg(te_n="size", te_taxa="mean"))
    fol = fol.join(fol_te[fol_te["esf"]].groupby("folha")["y"].agg(esf_n="size", esf_taxa="mean"))
    fol["regra"] = fol.index.map(rg)
    fol = fol.sort_values("mean", ascending=False)

    # hipótese: folha de maior risco com pelo menos 100 Esfriando no teste
    cand = fol[fol["esf_n"].fillna(0) >= 100]
    h = cand.iloc[0]
    alvo = 1.5 * base_esf  # refuta-se se, fora do tempo, a taxa da folha no Esfriando ficar abaixo de 1,5 × a média do segmento
    confirma = h["esf_taxa"] >= alvo

    # frase de 24/11: recall ou precisão conforme o custo do erro
    real_a = melhores[(melhores["intervenção"] == list(INTERVENCOES)[0]) & melhores["cenário"].str.startswith("realista")].iloc[0]
    real_b = melhores[(melhores["intervenção"] == list(INTERVENCOES)[1]) & melhores["cenário"].str.startswith("realista")].iloc[0]
    custo_a, custo_b = INTERVENCOES.values()
    p_a, p_b = custo_a[0] / (r_real * ltv), custo_b[0] / (r_real * ltv)

    # score por conta (para escolher os três clientes do Slide 4)
    out = pd.concat([
        te.assign(score_A=A["s_te"].values, score_B=res["B"]["s_te"].values, folha_A=A["folha_te"].values)[
            ["user_id", "corte", "segmento", "y", "plano_atual", "score_A", "score_B", "folha_A"]],
        s9.assign(score_A=A["s_9"].values, score_B=res["B"]["s_9"].values, folha_A=A["folha_9"].values)[
            ["user_id", "corte", "segmento", "y", "plano_atual", "score_A", "score_B", "folha_A"]]])
    out["regra_A"] = out["folha_A"].map(rg)
    out.to_parquet(SCORE, index=False)
    mostrar("score salvo (30/06 + 30/09)", out)
    n9_esf = int((s9["segmento"] == ESFRIANDO).sum())
    s9_esf = A["s_9"][(s9["segmento"] == ESFRIANDO).values]
    n9_acima = int((s9_esf >= real_a["_th"]).sum())

    h1 = {e: sha(e) for e in entradas}
    conf = " · ".join(f"`{e.name}` {'inalterado' if h0[e] == h1[e] else 'ALTERADO'}" for e in entradas)

    # ------------------------------------------------------------ relatório
    L = ["# Threshold e precisão × recall · persona Esfriando (insumo do Slide 4)\n",
         "> **Base:** data room com corte em 30/09/2026 (14.753 ativos), que reproduz o case v1. O valor do cliente perdido é a "
         "margem de 6 meses do case v1 (R$ 187,10, decisões 112 e 138); a versão de 24/11 usava o LTV de R$ 287 do case v2, que não vale.\n",
         "> **Atualizado em 24/11:** a frase e o threshold das seções 6 e 7 supõem que o contato nunca faz mal. A campanha de 10/08 "
         "mostrou sleeping dogs nos anuais parados e indício de piora no Esfriando anual. **A frase e o threshold válidos estão em "
         "`uplift_campanha.md`, seção 10** (só Esfriando mensal; reversão medida).\n",
         "Gerado por `src/arvore_threshold_esfriando.py`. Gráficos interativos em `notebooks/threshold_esfriando.py`.\n",
         "## 1. Conceitos: o que cada erro custa\n",
         "| | o modelo diz **sai** | o modelo diz **fica** |\n|---|---|---|\n"
         "| **saiu de fato** | verdadeiro positivo (VP): contato certo | falso negativo (FN): saiu sem ninguém falar com ele |\n"
         "| **ficou** | falso positivo (FP): contato em quem não ia sair | verdadeiro negativo |\n",
         "- **Precisão** = VP ÷ (VP + FP): dos que contatamos, quantos iam mesmo sair. Pesa quando o contato é caro "
         "(desconto, hora de CS) ou pode acordar quem estava quieto.",
         "- **Recall** = VP ÷ (VP + FN): dos que iam sair, quantos alcançamos. Pesa quando perder o cliente custa muito "
         "mais que o contato.",
         f"- **Threshold** = score mínimo para contatar. Contatar vale a pena quando score × reversão × LTV ≥ custo do contato, "
         f"ou seja, **p\\* = custo ÷ (reversão × LTV)**.\n",
         "## 2. Persona e contagens\n",
         f"Persona escolhida: **Esfriando** (grupo {ESFRIANDO} da segmentação de referência, decisão 47): poucos treinos, "
         "última atividade há cerca de 13 dias, pouco app, metade com a renovação desligada. É o grupo com a maior saída e o que "
         "ainda treina, então é onde o contato pode mudar o desfecho.\n",
         f"K-means de referência refeito com a mesma semente: igual ao salvo em {g(100 * iguais)}% das contas; aplicado a cada corte "
         "pelo centro mais próximo, sem reajuste (decisão 44).\n",
         tabela(pd.DataFrame([{"corte": c, **{sk.PERSONAS[k]: n(v) for k, v in sorted(tam[c].items())},
                               "saída em 60 dias": pct(d.loc[d["corte"] == c, "y"].mean()) if c != "2026-09-30" else "—"}
                              for c in sorted(tam)])) + "\n",
         f"Teste (30/06): {n(len(te))} ativos, {n(int(esf.sum()))} no Esfriando, saída em 60 dias de **{pct(base_esf)}** no "
         f"Esfriando contra {pct(te['y'].mean())} na base.\n",
         "## 3. Árvore de decisão (validação prática)\n",
         f"- Treino em 30/04 + 31/05 ({n(len(tr))} linhas), teste fora do tempo em 30/06 ({n(len(te))}). Mesmo desenho do logit.",
         f"- Variáveis da especificação A: comportamento ({', '.join(cef.CONT_TEMPO)}), tempo de casa, estornos, plano mensal, "
         f"canal de cobrança, sistema, relógio, canal de aquisição e nível. **Fora:** idade e sexo (descrevem, não são gatilho), "
         "marcas de qualidade e os sinais de saída (decisão 43).",
         f"- Folha mínima de {n(folha)} linhas (1% do treino); sem peso de classe, para o score ser a taxa real de saída da folha.",
         f"- Profundidade escolhida por validação cruzada por assinante (5 partes; a mais rasa a até 0,005 da melhor): **{A['prof']}**.\n",
         tabela(pd.DataFrame({"profundidade": A["cv"]["profundidade"], "AUC média (validação)": A["cv"]["auc"].map(lambda v: g(v, 3)),
                              "dp": A["cv"]["dp"].map(lambda v: g(v, 3))})) + "\n",
         "| modelo | AUC fora do tempo (30/06) | AUC só no Esfriando |\n|---|---|---|\n"
         f"| árvore A (profundidade {A['prof']}) | {g(A['auc'], 3)} | {g(A['auc_esf'], 3)} |\n"
         f"| árvore B (A + renovação desligada e dias até o fim; profundidade {res['B']['prof']}) | {g(res['B']['auc'], 3)} | {g(res['B']['auc_esf'], 3)} |\n"
         "| logit A (`churn_efeitos_fixos.md`) | 0,748 | — |\n"
         f"| só o segmento | {g(auc_seg, 3)} | — |\n",
         "### O que a árvore aprendeu: a janela do contrato\n",
         "O anual só pode sair no aniversário. Sem a variável `dias_ate_fim_periodo` (fora da especificação A), a árvore achou o mesmo sinal "
         "pelo `tenure_dias`: anual com 305 a 365 dias de casa = primeiro aniversário nos próximos 60 dias. Por isso a AUC da árvore A "
         f"(0,864) passa a do logit A (0,748, que usa o tempo de casa como reta). **Só entre os mensais**, onde não há janela, a AUC cai para "
         f"**{g(auc_mensal['A'], 3)}** (árvore A) e {g(auc_mensal['B'], 3)} (árvore B): essa é a parte que vem do comportamento.\n",
         "Saída em 60 dias dos anuais no teste, pela janela (`dias_ate_fim_periodo` ≤ 60):\n",
         tabela(pd.DataFrame({"grupo": jan["esf"].map({True: "Esfriando", False: "outros segmentos"}), "janela": jan["janela"],
                              "contas": jan["size"].map(n), "saída em 60 dias": jan["mean"].map(pct)})) + "\n",
         f"**Consequência para o Esfriando:** {n(n_esf_fora)} dos {n(int(esf.sum()))} Esfriando de 30/06 são anuais com o aniversário "
         "depois de 60 dias: não podem sair na janela e recebem score perto de zero. Eles ficam fora do threshold **porque não podem sair "
         "agora, não porque o modelo errou**; o contato deles vai para os 60 dias antes do aniversário.\n",
         "Árvore A em texto:\n", "```\n" + export_text(A["arv"], feature_names=A["cols"], decimals=1) + "```\n",
         "Folhas (score = taxa de saída no treino):\n",
         tabela(pd.DataFrame({"folha": fol.index, "regra": fol["regra"], "treino": fol["size"].map(n), "score": fol["mean"].map(pct),
                              "teste": fol["te_n"].fillna(0).map(n), "saída no teste": fol["te_taxa"].map(lambda v: pct(v) if pd.notna(v) else "—"),
                              "Esfriando no teste": fol["esf_n"].fillna(0).map(n),
                              "saída Esfriando": fol["esf_taxa"].map(lambda v: pct(v) if pd.notna(v) else "—")})) + "\n",
         "## 4. Precisão × recall no Esfriando (teste, 30/06)\n",
         f"Cada linha é um threshold possível (os scores da árvore são as taxas das folhas). Saldo em 60 dias = VP × reversão × LTV − custo dos contatos "
         f"(oferta do mensal para mensais e do anual para anuais), com reversão realista de {pct(r_real, 0)}.\n",
         tabela(tab_th) + "\n",
         "Base toda (referência):\n",
         tabela(pd.DataFrame({"threshold": c_tot["threshold"].map(lambda v: g(v, 3)), "alcance": c_tot["alcance"].map(n),
                              "precisão": c_tot["precisao"].map(pct), "recall": c_tot["recall"].map(pct)})) + "\n",
         "## 5. Cruzamento de custos\n",
         tabela(pd.DataFrame([{"premissa": k, "valor": (n(v) if k.startswith("teto") else "R$ " + g(v)), "origem": o}
                              for k, (v, o) in PREMISSAS.items()] +
                             [{"premissa": f"reversão {k}", "valor": pct(r, 0), "origem": "**premissa do grupo** (nunca 100%)"}
                              for k, r in REVERSAO.items()])) + "\n",
         "Threshold de equilíbrio p\\* (abaixo dele o contato custa mais do que salva):\n",
         tabela(equil) + "\n",
         "Melhor threshold por cenário (maior saldo no teste de 30/06):\n",
         tabela(melhores.drop(columns=["_th", "_saldo"])) + "\n",
         "**Leitura:** com a intervenção barata (WhatsApp + plano personalizado), p\\* fica perto de zero: qualquer Esfriando vale o contato, "
         "e o limite real é o **teto de 1.500 WhatsApp por mês**, não o custo. Aí o erro caro é o falso negativo e o **recall** pesa mais. "
         "Com oferta para todos, p\\* passa do score de quase todas as folhas: a oferta só se paga em quem tem risco muito alto, e a "
         "**precisão** passa a mandar.\n",
         "## 6. Frase de 24/11 (para a aula de 26/11)\n",
         f"> Para o segmento **Esfriando**, acreditamos que o **recall** pesa mais porque deixar um cliente sair custa cerca de R$ {g(ltv, 0)} "
         f"de margem em 6 meses e o contato por WhatsApp com plano personalizado custa R$ {g(custo_a[0])} (p\\* = {g(p_a, 3)}). Com threshold de "
         f"{g(real_a['_th'], 3)} no score da árvore, alcançamos {real_a['alcance']} Esfriando com precisão de {real_a['precisão']} e "
         f"recall de {real_a['recall']}. Queremos verificar se essa precisão se mantém em outro corte e se cabe no teto "
         f"de 1.500 WhatsApp por mês.\n",
         f"> Contraponto: se o contato levar a **oferta do plano** (R$ {g(custo_b[0])} no mensal, R$ {g(custo_b[1])} no anual), p\\* sobe para "
         f"{g(p_b, 3)} no mensal e a "
         f"**precisão** passa a pesar mais: o melhor threshold realista é {g(real_b['_th'], 3)}, com {real_b['alcance']} contatos e saldo de "
         f"{real_b['saldo em 60 dias']}.\n",
         f"Em 30/09 há {n(n9_esf)} ativos no Esfriando; {n(n9_acima)} ficam com score ≥ {g(real_a['_th'], 3)} (alcance do threshold acima).\n",
         "## 7. Hipótese testável\n",
         f"> Entre os assinantes **Esfriando** com **{h['regra']}**, a saída em 60 dias é de pelo menos {pct(alvo)} "
         f"(1,5 × a média de {pct(base_esf)} do segmento). Refuta-se se, fora do tempo, a taxa ficar abaixo disso.\n",
         f"Resultado no teste de 30/06 (não usado no ajuste): {n(h['esf_n'])} Esfriando nessa folha, saída de **{pct(h['esf_taxa'])}** "
         f"→ hipótese **{'confirmada' if confirma else 'refutada'}** neste corte. Score da folha no treino: {pct(h['mean'])}.\n",
         "Leitura: essa folha é, na prática, o **anual que chega ao primeiro aniversário treinando pouco**. A hipótese diz *quando* agir "
         "(antes do primeiro aniversário), não só *em quem*. Como parte dessas contas já desligou a renovação, o contato tem de vir antes "
         "do desligamento; o teste embutido é contatar metade dessa folha 60 a 90 dias antes do aniversário e comparar a renovação com a "
         "outra metade.\n",
         "## 8. Números do relatório PDF que não batem com o repositório (para o Anexo B)\n",
         "| PDF diz | repositório | arquivo |\n|---|---|---|\n"
         "| silhueta 0,461 (K-means base) | 0,247 (k = 4) | `segmentacao_kmeans.md` |\n"
         "| silhueta 0,387 (ampliada) | 0,222 (k = 4) | `segmentacao_ampliada.md` |\n"
         "| classificação por Random Forest | não há Random Forest; contas classificadas pelo centro mais próximo | `segmentacao_ampliada.md` |\n"
         "| `segmentacao_ampliada_importancia_rf.png` | não existe (`segmentacao_ampliada_importancia.png`) | `saidas/` |\n"
         "| Engajado no app: 29 treinos, recência 2,0, 1,0 seguidor | 29 treinos é da segmentação antiga; na ampliada: recência 1,0 e 2,0 seguidores | `segmentacao_ampliada.md` seção 7 |\n",
         "## 9. Limites\n",
         "- Valor do cliente = margem de 6 meses (premissa do grupo, decisão 112); com LTV = margem ÷ churn do segmento, p\\* cai.",
         "- A reversão é premissa: nenhum dado do arquivo mede o efeito do contato (a campanha de agosto pode calibrar isso depois).",
         "- Teste em um só corte (30/06). A árvore usa poucos cortes de score, então o threshold só pode cair nas taxas das folhas.",
         "- O threshold final é o da aula de 26/11, calibrado no score do modelo da Tecnologia.\n",
         "---", f"Conferências: {conf}."]
    MD.write_text("\n".join(L), encoding="utf-8")
    print(f"[saída] {MD.relative_to(RAIZ)}")
    print(f"[frase] recall · threshold {real_a['_th']:.3f} · alcance {real_a['alcance']} · precisão {real_a['precisão']} · recall {real_a['recall']}")
    print(f"[hipótese] {h['regra']} · Esfriando no teste {int(h['esf_n'])} · saída {100 * h['esf_taxa']:.1f}% · alvo {100 * alvo:.1f}% · "
          f"{'confirmada' if confirma else 'refutada'}")
    print(f"[conferência] {conf}")


if __name__ == "__main__":
    main()
