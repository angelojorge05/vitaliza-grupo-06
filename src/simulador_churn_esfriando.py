"""Rede neural (MLP) de churn em 60 dias para a persona Esfriando + dados do simulador.

Plano aprovado pelo usuário (03/12/2026), com a troca da logística por rede neural:
1. painel rotulado (30/04, 31/05, 30/06), sem contas de teste, segmento da referência (decisão 47) por corte; só Esfriando;
   variáveis do modelo A + janela do anual + família do objetivo + marca de evento (passo 3/5);
2. treino 30/04 + 31/05, teste fora do tempo 30/06;
3. MLP (scikit-learn): arquitetura e regularização escolhidas por validação cruzada agrupada por conta, só no treino;
   logística com as mesmas variáveis como régua;
4. threshold = maior F1 nas previsões fora da dobra do treino (nunca no teste);
5. no teste: AUC, precisão, recall, F1, matriz de confusão, 10% de maior risco (precisão, recall, lift);
6. exporta pesos, pré-processamento e scores do teste (sem user_id nem texto) para o simulador.
Só lê arquivos.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arvore_threshold_esfriando as at  # noqa: E402
import churn_efeitos_fixos as cef  # noqa: E402
from utils import mostrar  # noqa: E402

n, g, tabela, sha = cef.n, cef.g, cef.tabela, cef.sha
PROC, SAIDAS, RAIZ = at.PROC, at.SAIDAS, at.RAIZ
FAM = PROC / "objetivo_familia_contas.parquet"
MD = SAIDAS / "simulador_churn_esfriando.md"
JSON = PROC / "simulador_churn_esfriando.json"
HTML = SAIDAS / "simulador_churn_esfriando.html"
SEMENTE = 42

NUM = at.NUM_A  # 12 de comportamento + tempo de casa + estornos
LOG = {"treinos_90d", "recencia_dias", "sessoes_app_3m", "n_seguidores", "n_posts_90d", "n_tickets_90d", "pg_recusas_90d",
       "tenure_dias", "pg_estornos"}
BIN = ["evento"]  # só mensais (opção 1 do usuário): plano e janela do anual ficam fora da rede
CAT = at.CAT_A + ["familia"]
ARQUITETURAS = [(8,), (16,), (32,), (16, 8)]
ALPHAS = [1e-3, 1e-2, 1e-1, 1.0]


class Prep:
    """Numéricas: teto p99 do treino -> log1p nas contagens -> z. Binárias como 0/1. Categóricas: one-hot."""

    def fit(self, d):
        self.teto = d[NUM].astype(float).quantile(0.99)
        B = self._num(d)
        self.media, self.dp = B.mean(), B.std(ddof=0).replace(0, 1)
        self.niveis = {c: sorted(d[c].astype(str).unique()) for c in CAT}
        self.colunas = NUM + BIN + [f"{c}={v}" for c in CAT for v in self.niveis[c]]
        return self

    def _num(self, d):
        B = d[NUM].astype(float).clip(upper=self.teto, axis=1)
        for c in NUM:
            if c in LOG:
                B[c] = np.log1p(B[c].clip(lower=0))
        return B

    def transform(self, d):
        Z = ((self._num(d) - self.media) / self.dp).to_numpy()
        Bn = d[BIN].astype(float).to_numpy()
        D = np.column_stack([(d[c].astype(str) == v).astype(float).to_numpy() for c in CAT for v in self.niveis[c]])
        return np.hstack([Z, Bn, D])


def mlp(arq, alpha, semente=SEMENTE):
    return MLPClassifier(hidden_layer_sizes=arq, alpha=alpha, activation="relu", solver="adam", learning_rate_init=1e-3,
                         max_iter=400, early_stopping=False, random_state=semente)


def fora_da_dobra(modelo_f, tr):
    """Previsões fora da dobra (GroupKFold por conta), com o pré-processamento ajustado em cada dobra."""
    oof = np.zeros(len(tr))
    for a, b in GroupKFold(5).split(tr, tr["y"], tr["user_id"]):
        p = Prep().fit(tr.iloc[a])
        m = modelo_f().fit(p.transform(tr.iloc[a]), tr["y"].iloc[a])
        oof[b] = m.predict_proba(p.transform(tr.iloc[b]))[:, 1]
    return oof


def metricas(y, s, th):
    y = np.asarray(y).astype(int)
    pred = (s >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    corte10 = np.quantile(s, 0.90)
    top = s >= corte10
    return dict(auc=roc_auc_score(y, s), precisao=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred),
                f1=f1_score(y, pred), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), alcance=int(pred.sum()),
                top_n=int(top.sum()), top_prec=float(y[top].mean()), top_recall=float(y[top].sum() / y.sum()),
                top_lift=float(y[top].mean() / y.mean()), base=float(y.mean()), corte10=float(corte10))


def main() -> None:
    entradas = [at.PAINEL, at.SEG_REF, FAM]
    h0 = {e: sha(e) for e in entradas}
    d, iguais, _ = at.montar_painel([])
    assert iguais == 1.0
    antes = len(d)
    d = mostrar("só Esfriando (segmento 3)", d[d["segmento"] == at.ESFRIANDO].copy(), antes)
    n_esf = len(d)
    fam = pd.read_parquet(FAM, columns=["user_id", "familia", "objetivo_com_evento"])
    d = d.merge(fam, on="user_id", how="left", validate="m:1")
    mostrar("+ família do objetivo (junção m:1 por conta)", d, n_esf)
    assert len(d) == n_esf and d["familia"].notna().all()
    d["evento"] = d["objetivo_com_evento"].fillna(False).astype(bool).astype(int)
    d["janela_anual"] = ((d["mensal"] == 0) & (d["dias_ate_fim_periodo"] <= 60)).astype(int)
    assert not d[NUM + BIN].isna().any().any()

    # regra de calendário do anual (fica fora da rede; vai para o simulador), medida no treino e conferida no teste
    d["plano_janela"] = np.where(d["mensal"] == 1, "mensal", np.where(d["janela_anual"] == 1, "anual na janela", "anual fora da janela"))
    cal = d.assign(parte=np.where(d["corte"] < at.CORTE_TESTE, "treino", "teste")).groupby(["plano_janela", "parte"])["y"].agg(["size", "sum", "mean"]).unstack("parte")
    print(cal.round(3).to_string())
    n_tudo = len(d)
    d = mostrar("só mensais (opção 1: a rede só onde o comportamento decide)", d[d["mensal"] == 1].reset_index(drop=True), n_tudo)

    tr = mostrar("treino (30/04 + 31/05)", d[d["corte"] < at.CORTE_TESTE].reset_index(drop=True))
    te = mostrar("teste fora do tempo (30/06)", d[d["corte"] == at.CORTE_TESTE].reset_index(drop=True))
    print(f"[base] saída: treino {tr['y'].mean():.3f} ({tr['y'].sum()}) · teste {te['y'].mean():.3f} ({te['y'].sum()}) · "
          f"contas distintas no treino {tr['user_id'].nunique()}")

    # ---------------- escolha da rede por validação cruzada (só treino)
    grade = []
    for arq in ARQUITETURAS:
        for alpha in ALPHAS:
            oof = fora_da_dobra(lambda: mlp(arq, alpha), tr)
            grade.append(dict(arq=arq, alpha=alpha, auc=roc_auc_score(tr["y"], oof)))
            print(f"[CV] rede {arq} alpha {alpha}: AUC {grade[-1]['auc']:.3f}")
    grade = pd.DataFrame(grade)
    melhor = grade.loc[grade["auc"].idxmax()]
    # regra simples ganha empate: a menor rede a até 0,005 da melhor, e nela o maior alpha
    cand = grade[grade["auc"] >= melhor["auc"] - 0.005].copy()
    cand["tam"] = cand["arq"].map(lambda a: sum(a))
    esc = cand.sort_values(["tam", "alpha"], ascending=[True, False]).iloc[0]
    ARQ, ALPHA = esc["arq"], float(esc["alpha"])
    print(f"[CV] escolhida: {ARQ} alpha {ALPHA} (AUC CV {esc['auc']:.3f}; melhor {melhor['auc']:.3f})")

    # logística (régua): C por CV
    grade_l = []
    for C in [0.01, 0.1, 1.0]:
        oof = fora_da_dobra(lambda: LogisticRegression(C=C, max_iter=2000), tr)
        grade_l.append(dict(C=C, auc=roc_auc_score(tr["y"], oof)))
    grade_l = pd.DataFrame(grade_l)
    C_esc = float(grade_l.loc[grade_l["auc"].idxmax(), "C"])

    # ---------------- threshold no treino (fora da dobra)
    oof = fora_da_dobra(lambda: mlp(ARQ, ALPHA), tr)
    ths = np.unique(np.round(oof, 3))
    f1s = [f1_score(tr["y"], (oof >= t).astype(int)) for t in ths]
    TH = float(ths[int(np.argmax(f1s))])
    print(f"[threshold] maior F1 fora da dobra no treino: {TH:.3f} (F1 {max(f1s):.3f})")

    # ---------------- modelos finais e teste
    prep = Prep().fit(tr)
    Xtr, Xte = prep.transform(tr), prep.transform(te)
    rede = mlp(ARQ, ALPHA).fit(Xtr, tr["y"])
    s_te = rede.predict_proba(Xte)[:, 1]
    M = metricas(te["y"], s_te, TH)
    log_m = LogisticRegression(C=C_esc, max_iter=2000).fit(Xtr, tr["y"])
    s_log = log_m.predict_proba(Xte)[:, 1]
    oof_l = fora_da_dobra(lambda: LogisticRegression(C=C_esc, max_iter=2000), tr)
    ths_l = np.unique(np.round(oof_l, 3))
    TH_L = float(ths_l[int(np.argmax([f1_score(tr["y"], (oof_l >= t).astype(int)) for t in ths_l]))])
    ML = metricas(te["y"], s_log, TH_L)
    sementes = [roc_auc_score(te["y"], mlp(ARQ, ALPHA, s).fit(Xtr, tr["y"]).predict_proba(Xte)[:, 1]) for s in range(5)]
    print(f"[teste] rede: AUC {M['auc']:.3f} · P {M['precisao']:.3f} R {M['recall']:.3f} F1 {M['f1']:.3f} · "
          f"top10 P {M['top_prec']:.3f} R {M['top_recall']:.3f} lift {M['top_lift']:.2f} · AUC 5 sementes {np.min(sementes):.3f}–{np.max(sementes):.3f}")
    print(f"[teste] logística: AUC {ML['auc']:.3f} · F1 {ML['f1']:.3f} · top10 P {ML['top_prec']:.3f}")

    # importância por permutação no teste (queda de AUC), em blocos de variável
    rng = np.random.default_rng(SEMENTE)
    imp = []
    for v in NUM + BIN + CAT:
        quedas = []
        for _ in range(5):
            tp_ = te.copy()
            tp_[v] = rng.permutation(tp_[v].to_numpy())
            quedas.append(M["auc"] - roc_auc_score(te["y"], rede.predict_proba(prep.transform(tp_))[:, 1]))
        imp.append(dict(variavel=v, queda=float(np.mean(quedas))))
    imp = pd.DataFrame(imp).sort_values("queda", ascending=False).reset_index(drop=True)

    # ---------------- exportação para o simulador (sem user_id, sem texto)
    faixas = {c: dict(min=float(tr[c].quantile(0.01)), max=float(prep.teto[c]), mediana=float(tr[c].median()),
                      saiu=float(tr.loc[tr["y"] == 1, c].median()), ficou=float(tr.loc[tr["y"] == 0, c].median())) for c in NUM}
    moda = lambda s: s.astype(str).mode().iat[0]
    s_tr = rede.predict_proba(Xtr)[:, 1]
    exp = dict(
        persona="Esfriando", recorte="mensais", cortes=dict(treino="30/04 + 31/05", teste="30/06"),
        calendario={k: dict(treino=float(cal.loc[k, ("mean", "treino")]), teste=float(cal.loc[k, ("mean", "teste")]),
                            contas_teste=int(cal.loc[k, ("size", "teste")])) for k in cal.index},
        num=NUM, log=sorted(LOG & set(NUM)), bin=BIN, cat=CAT, niveis=prep.niveis,
        teto=prep.teto.to_dict(), media=prep.media.to_dict(), dp=prep.dp.to_dict(),
        pesos=[w.tolist() for w in rede.coefs_], vieses=[b.tolist() for b in rede.intercepts_],
        threshold=TH, faixas=faixas,
        # perfis de exemplo (só treino): mediana/moda de todos, dos 10% de maior e dos 10% de menor score da rede no treino
        perfis={nome: {**{c: float(sub[c].median()) for c in NUM}, **{c: int(sub[c].mean() >= 0.5) for c in BIN},
                       **{c: moda(sub[c]) for c in CAT}}
                for nome, sub in [("típico", tr), ("alto risco", tr[s_tr >= np.quantile(s_tr, 0.9)]),
                                  ("baixo risco", tr[s_tr <= np.quantile(s_tr, 0.1)])]},
        teste=dict(score=[round(float(x), 5) for x in s_te], y=te["y"].astype(int).tolist(), mensal=te["mensal"].astype(int).tolist()),
        metricas={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in M.items()},
        logistica={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in ML.items()},
        arquitetura=list(ARQ), alpha=ALPHA, importancia=imp.to_dict("records"),
        contas=dict(treino=len(tr), teste=len(te), saidas_treino=int(tr["y"].sum()), saidas_teste=int(te["y"].sum())))
    JSON.write_text(json.dumps(exp, ensure_ascii=False), encoding="utf-8")
    modelo_html = Path(__file__).with_name("simulador_churn_esfriando.template.html").read_text(encoding="utf-8")
    HTML.write_text(modelo_html.replace("__DADOS__", json.dumps(exp, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")

    # conferência: a conta do simulador (numpy puro, como no navegador) bate com o scikit-learn
    def manual(X):
        h = X
        for i, (W, b) in enumerate(zip(rede.coefs_, rede.intercepts_)):
            h = h @ W + b
            h = np.maximum(h, 0) if i < len(rede.coefs_) - 1 else 1 / (1 + np.exp(-h))
        return h.ravel()
    dif = float(np.abs(manual(Xte) - s_te).max())
    assert dif < 1e-9, dif

    # ---------------- relatório
    pct = lambda x: g(100 * x) + "%"
    L = ["# Simulador de churn · rede neural na persona Esfriando\n",
         "> **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Gerado por `src/simulador_churn_esfriando.py`. Treino em 30/04 + 31/05, teste fora do tempo em 30/06.\n",
         "## 1. Contas\n",
         tabela(pd.DataFrame([
             ["painel rotulado, sem contas de teste", n(antes)],
             ["só Esfriando (3 cortes)", n(n_esf)],
             ["+ família do objetivo (m:1)", n(n_tudo)],
             ["só mensais (opção 1)", n(len(d))],
             ["treino (30/04 + 31/05)", f"{n(len(tr))} linhas · {n(int(tr['y'].sum()))} saídas ({pct(tr['y'].mean())}) · {n(tr['user_id'].nunique())} contas"],
             ["teste (30/06)", f"{n(len(te))} linhas · {n(int(te['y'].sum()))} saídas ({pct(te['y'].mean())})"],
         ], columns=["passo", "linhas"])) + "\n",
         "## 2. Por que só os mensais\n",
         "Na primeira rodada, com todo o Esfriando (mensal + anual), a rede deu AUC 0,952 no teste; quase tudo vinha do calendário do anual "
         "(permutação: `janela_anual` −0,343 de AUC, `mensal` −0,188; recência −0,007). AUC por plano: anual 0,987, mensal 0,641. "
         "O anual só sai quando o período vence:\n",
         tabela(pd.DataFrame({"grupo": cal.index,
                              "treino: contas": cal[("size", "treino")].map(n).values, "treino: saída": cal[("mean", "treino")].map(pct).values,
                              "teste: contas": cal[("size", "teste")].map(n).values, "teste: saída": cal[("mean", "teste")].map(pct).values})) + "\n",
         "Decisão do usuário (opção 1): a rede só nos mensais, onde o comportamento decide; o anual entra no simulador como regra de calendário "
         "(taxa do treino).\n",
         "## 3. Variáveis\n",
         f"- Comportamento e conta (modelo A): {', '.join(f'`{c}`' for c in NUM)}.",
         "- Binária: `evento` (objetivo cita prazo/evento). Plano e janela do anual ficam fora: a rede só vê mensais.",
         f"- Categóricas (one-hot): {', '.join(f'`{c}`' for c in CAT)}.",
         "- Pré-processamento ajustado só no treino: teto no p99, log nas contagens, padronização (z).\n",
         "## 4. Rede escolhida (validação cruzada em 5 dobras agrupadas por conta, só no treino)\n",
         tabela(pd.DataFrame({"camadas ocultas": grade["arq"].astype(str), "alpha (L2)": grade["alpha"].map(g),
                              "AUC na CV": grade["auc"].map(lambda x: g(x, 3))})) + "\n",
         f"Regra: a menor rede a até 0,005 da melhor AUC, com o maior alpha. Escolhida: **{ARQ}**, alpha {g(ALPHA, 3)}, ReLU, Adam, 400 épocas. "
         f"Threshold = maior F1 fora da dobra no treino: **{g(TH, 3)}**.\n",
         "## 5. Métricas no teste (30/06)\n",
         tabela(pd.DataFrame([
             ["AUC", g(M["auc"], 3), g(ML["auc"], 3)],
             [f"threshold (escolhido no treino)", g(TH, 3), g(TH_L, 3)],
             ["precisão", pct(M["precisao"]), pct(ML["precisao"])],
             ["recall", pct(M["recall"]), pct(ML["recall"])],
             ["F1", g(M["f1"], 3), g(ML["f1"], 3)],
             ["10% de maior risco: contas", n(M["top_n"]), n(ML["top_n"])],
             ["10% de maior risco: precisão", pct(M["top_prec"]), pct(ML["top_prec"])],
             ["10% de maior risco: recall", pct(M["top_recall"]), pct(ML["top_recall"])],
             ["10% de maior risco: lift sobre a média", g(M["top_lift"], 2) + "×", g(ML["top_lift"], 2) + "×"],
         ], columns=["métrica", "rede neural", "logística (régua)"])) + "\n",
         f"Taxa média de saída no teste: {pct(M['base'])}. AUC da rede com 5 sementes diferentes: {g(min(sementes), 3)} a {g(max(sementes), 3)}.\n",
         "**Matriz de confusão da rede (teste):**\n",
         tabela(pd.DataFrame([["saiu de fato", n(M["tp"]), n(M["fn"])], ["ficou de fato", n(M["fp"]), n(M["tn"])]],
                             columns=["", "previsto: sai", "previsto: fica"])) + "\n",
         "## 6. O que mais pesa na rede (permutação no teste, queda de AUC)\n",
         tabela(pd.DataFrame({"variável": imp["variavel"].map(lambda x: f"`{x}`"), "queda de AUC": imp["queda"].map(lambda x: g(x, 3))})) + "\n",
         "## 7. O que o modelo traz para o negócio\n",
         f"- Dentro do Esfriando, todo mundo já está esfriando; mesmo assim o modelo ordena: nos 10% de maior risco, **{pct(M['top_prec'])}** saem, "
         f"{g(M['top_lift'], 1)}× a média do grupo ({pct(M['base'])}), e esses 10% pegam {pct(M['top_recall'])} de todas as saídas.",
         f"- No threshold do treino ({g(TH, 3)}) o modelo marca {n(M['alcance'])} contas: acerta {n(M['tp'])} das {n(M['tp'] + M['fn'])} saídas "
         f"e erra {n(M['fp'])} que ficariam. O threshold certo depende do custo do contato e do teto de WhatsApp (o simulador mostra a troca).",
         "- Leitura com cuidado: a campanha de 10/08 não mostrou efeito maior em quem tem mais risco; o modelo diz **quem** tende a sair, não **quem** responde ao contato.\n",
         "## 8. Limites\n",
         "- Base: data room de 30/09/2026, que reproduz o case v1. Uma conta aparece em mais de um corte do treino (CV agrupada por conta).",
         "- A família do objetivo vem da régua do grupo (decisão 55), sem a validação à mão do passo 4.",
         f"- Conferência: a conta da rede refeita à mão (como no simulador) bate com o scikit-learn (maior diferença {dif:.1e}).\n",
         "---\nConferências: " + "; ".join(f"`{p.name}` {'inalterado' if sha(p) == h else 'ALTERADO'}" for p, h in h0.items()) + "."]
    MD.write_text("\n".join(L), encoding="utf-8")
    print(f"escrito: {MD.relative_to(RAIZ)} e {JSON.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
