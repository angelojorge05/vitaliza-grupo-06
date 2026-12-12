"""Comparação de 5 modelos de churn em 60 dias (mensais) por persona: árvore, logística, random forest, XGBoost e rede neural.

Pedido do usuário (03/12/2026): testar os 5 modelos no Engajado no app (mensais) e no Esfriando (mensais).
Desenho igual ao simulador do Esfriando (decisão 59), para os modelos serem comparáveis:
- painel rotulado (30/04, 31/05, 30/06), sem contas de teste, segmento da referência (decisão 47) por corte, só mensais;
  variáveis do modelo A + família do objetivo + marca de evento; treino 30/04 + 31/05, teste fora do tempo 30/06;
- hiperparâmetros por validação cruzada em 5 dobras agrupadas por conta, só no treino; regra: o mais simples a até 0,005
  da melhor AUC;
- threshold de cada modelo = maior F1 nas previsões fora da dobra do treino;
- no teste: AUC (IC 95% por bootstrap), precisão, recall, F1, matriz de confusão, 10% de maior risco; diferença de AUC
  contra a logística por bootstrap pareado.
Só lê arquivos.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arvore_threshold_esfriando as at  # noqa: E402
import simulador_churn_esfriando as se  # noqa: E402
from utils import mostrar  # noqa: E402

n, g, tabela, sha = se.n, se.g, se.tabela, se.sha
MD = se.SAIDAS / "comparacao_modelos_churn.md"
JSON_SIM = se.PROC / "simulador_churn_personas.json"
HTML_SIM = se.SAIDAS / "simulador_churn_personas.html"
SEMENTE = 42
SEGMENTOS = {1: "Engajado no app", 3: "Esfriando"}
TOL = 0.005


def grades(n_tr: int) -> dict:
    """Modelo -> lista de (rótulo, fábrica, complexidade). Menor complexidade = mais simples."""
    folha = max(1, int(round(0.01 * n_tr)))
    G = {"Árvore de decisão": [(f"profundidade {p}, folha mín. {folha}",
                                (lambda p=p: DecisionTreeClassifier(max_depth=p, min_samples_leaf=folha, random_state=SEMENTE)), p)
                               for p in range(2, 8)],
         "Regressão logística": [(f"C {g(C, 2)}", (lambda C=C: LogisticRegression(C=C, max_iter=3000)), C) for C in [0.01, 0.1, 1.0]],
         "Random forest": [(f"300 árvores, profundidade {p or 'livre'}, folha mín. {f}",
                            (lambda p=p, f=f: RandomForestClassifier(n_estimators=300, max_depth=p, min_samples_leaf=f, max_features="sqrt",
                                                                     n_jobs=-1, random_state=SEMENTE)), (p or 99) - f / 100)
                           for p in [4, 6, 8, None] for f in [5, 20]],
         "XGBoost": [(f"{ne} árvores, profundidade {p}, taxa 0,05",
                      (lambda ne=ne, p=p: XGBClassifier(n_estimators=ne, max_depth=p, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                                        min_child_weight=5, reg_lambda=1.0, n_jobs=-1, random_state=SEMENTE,
                                                        eval_metric="logloss")), ne * p)
                     for ne in [200, 400] for p in [2, 3, 4]],
         "Rede neural (MLP)": [(f"camadas {a}, alpha {g(al, 3)}", (lambda a=a, al=al: se.mlp(a, al)), sum(a) - al / 10)
                               for a in se.ARQUITETURAS for al in se.ALPHAS]}
    return G


def bootstrap_auc(y, s, s_ref, B=1000):
    rng = np.random.default_rng(SEMENTE)
    y = np.asarray(y)
    auc, dif = [], []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        a = roc_auc_score(y[i], s[i])
        auc.append(a)
        dif.append(a - roc_auc_score(y[i], s_ref[i]))
    return np.percentile(auc, [2.5, 97.5]), np.percentile(dif, [2.5, 97.5])


def rodar(d_all: pd.DataFrame, seg: int) -> dict:
    nome = SEGMENTOS[seg]
    d = mostrar(f"{nome} (segmento {seg})", d_all[d_all["segmento"] == seg], len(d_all))
    n_seg = len(d)
    d = mostrar(f"{nome} · só mensais", d[d["mensal"] == 1].reset_index(drop=True), n_seg)
    tr = mostrar(f"{nome} · treino (30/04 + 31/05)", d[d["corte"] < at.CORTE_TESTE].reset_index(drop=True))
    te = mostrar(f"{nome} · teste (30/06)", d[d["corte"] == at.CORTE_TESTE].reset_index(drop=True))
    prep = se.Prep().fit(tr)
    Xtr, Xte = prep.transform(tr), prep.transform(te)
    res, cvs = {}, {}
    for modelo, grade in grades(len(tr)).items():
        linhas = []
        for rot, fab, cx in grade:
            oof = se.fora_da_dobra(fab, tr)
            linhas.append(dict(config=rot, auc=roc_auc_score(tr["y"], oof), cx=cx, fab=fab, oof=oof))
        cv = pd.DataFrame(linhas)
        cand = cv[cv["auc"] >= cv["auc"].max() - TOL]
        esc = cand.loc[cand["cx"].idxmin()]
        oof = esc["oof"]
        ths = np.unique(np.round(oof, 3))
        f1s = [f1_score(tr["y"], (oof >= t).astype(int)) for t in ths]
        th = float(ths[int(np.argmax(f1s))])
        m = esc["fab"]().fit(Xtr, tr["y"])
        s = m.predict_proba(Xte)[:, 1]
        res[modelo] = dict(config=esc["config"], auc_cv=float(esc["auc"]), th=th, s=s, mod=m, **se.metricas(te["y"], s, th))
        cvs[modelo] = cv[["config", "auc"]]
        print(f"[{nome}] {modelo}: {esc['config']} · AUC CV {esc['auc']:.3f} · teste AUC {res[modelo]['auc']:.3f} · "
              f"F1 {res[modelo]['f1']:.3f} · top10 {res[modelo]['top_prec']:.3f}")
    ref = res["Regressão logística"]["s"]
    for modelo, r in res.items():
        r["ic"], r["dif"] = bootstrap_auc(te["y"], r["s"], ref)
    # importância por permutação (queda de AUC no teste) do modelo de maior AUC na CV
    melhor = max(res, key=lambda k: res[k]["auc_cv"])
    rng = np.random.default_rng(SEMENTE)
    imp = []
    for v in se.NUM + se.BIN + se.CAT:
        q = []
        for _ in range(5):
            tp_ = te.copy()
            tp_[v] = rng.permutation(tp_[v].to_numpy())
            q.append(res[melhor]["auc"] - roc_auc_score(te["y"], res[melhor]["mod"].predict_proba(prep.transform(tp_))[:, 1]))
        imp.append((v, float(np.mean(q))))
    imp = sorted(imp, key=lambda x: -x[1])
    # regra de calendário do anual nesta persona (taxas do treino e do teste), para o simulador
    tudo = d_all[d_all["segmento"] == seg]
    pj = np.where(tudo["mensal"] == 1, "mensal", np.where(tudo["dias_ate_fim_periodo"] <= 60, "anual na janela", "anual fora da janela"))
    parte = np.where(tudo["corte"] < at.CORTE_TESTE, "treino", "teste")
    cal = tudo.assign(pj=pj, parte=parte).groupby(["pj", "parte"])["y"].agg(["size", "mean"])
    calendario = {k: dict(treino=float(cal.loc[(k, "treino"), "mean"]), teste=float(cal.loc[(k, "teste"), "mean"]),
                          contas_teste=int(cal.loc[(k, "teste"), "size"])) for k in ["mensal", "anual na janela", "anual fora da janela"]}
    s_tr = res[melhor]["mod"].predict_proba(Xtr)[:, 1]
    moda = lambda s: s.astype(str).mode().iat[0]
    perfis = {rot: {**{c: float(sub[c].median()) for c in se.NUM}, **{c: int(sub[c].mean() >= 0.5) for c in se.BIN},
                    **{c: moda(sub[c]) for c in se.CAT}}
              for rot, sub in [("típico", tr), ("alto risco", tr[s_tr >= np.quantile(s_tr, 0.9)]), ("baixo risco", tr[s_tr <= np.quantile(s_tr, 0.1)])]}
    return dict(nome=nome, n_seg=n_seg, n_mensal=len(d), tr=len(tr), te=len(te), tr_pos=int(tr["y"].sum()), te_pos=int(te["y"].sum()),
                contas_tr=tr["user_id"].nunique(), res=res, cvs=cvs, melhor=melhor, imp=imp, prep=prep, Xte=Xte,
                y_te=te["y"].astype(int).tolist(), calendario=calendario, perfis=perfis)


# ---------------------------------------------------------------- exportação dos modelos para o simulador (JavaScript)
def _arvore_sk(t) -> dict:
    v = t.value[:, 0, :]
    prob = v[:, 1] / v.sum(axis=1)
    # folha: o scikit-learn marca feature = -2; o percurso (aqui e no simulador) para em -1, então a folha vira -1
    f = [-1 if esq == -1 else int(fi) for fi, esq in zip(t.feature, t.children_left)]
    return dict(f=f, t=[float(x) for x in t.threshold], l=t.children_left.tolist(),
                r=t.children_right.tolist(), v=[round(float(p), 6) for p in prob])


def _arvores_xgb(m) -> dict:
    import json as _j
    bst = m.get_booster()
    base = float(_j.loads(bst.save_config())["learner"]["learner_model_param"]["base_score"].strip("[]"))
    arvs = []
    for txt in bst.get_dump(dump_format="json"):
        nos = {}

        def desce(no):
            nos[no["nodeid"]] = no
            for c in no.get("children", []):
                desce(c)
        desce(_j.loads(txt))
        k = max(nos) + 1
        f, t, l, r, v = [-1] * k, [0.0] * k, [-1] * k, [-1] * k, [0.0] * k
        for i, no in nos.items():
            if "leaf" in no:
                v[i] = float(no["leaf"])
            else:
                f[i], t[i], l[i], r[i] = int(no["split"][1:]), float(np.float32(no["split_condition"])), no["yes"], no["no"]
        arvs.append(dict(f=f, t=t, l=l, r=r, v=v))
    return dict(base_margem=float(np.log(base / (1 - base))), arvores=arvs)


def exportar(modelo: str, m) -> dict:
    if modelo == "Regressão logística":
        return dict(tipo="logistica", coef=m.coef_[0].tolist(), b=float(m.intercept_[0]))
    if modelo == "Rede neural (MLP)":
        return dict(tipo="mlp", pesos=[w.tolist() for w in m.coefs_], vieses=[b.tolist() for b in m.intercepts_])
    if modelo == "Árvore de decisão":
        return dict(tipo="arvore", arvore=_arvore_sk(m.tree_))
    if modelo == "Random forest":
        return dict(tipo="rf", arvores=[_arvore_sk(e.tree_) for e in m.estimators_])
    return dict(tipo="xgb", **_arvores_xgb(m))


def prever_exportado(e: dict, X: np.ndarray) -> np.ndarray:
    """A mesma conta que o simulador faz no navegador (comparações em float32, como o scikit-learn e o XGBoost)."""
    X32 = X.astype(np.float32).astype(np.float64)

    def anda(a, x, menor_igual):
        i = 0
        while a["f"][i] != -1:
            xi = x[a["f"][i]]
            i = a["l"][i] if ((xi <= a["t"][i]) if menor_igual else (xi < a["t"][i])) else a["r"][i]
        return a["v"][i]
    if e["tipo"] == "logistica":
        return 1 / (1 + np.exp(-(X @ np.array(e["coef"]) + e["b"])))
    if e["tipo"] == "mlp":
        h = X
        for i, (W, b) in enumerate(zip(e["pesos"], e["vieses"])):
            h = h @ np.array(W) + np.array(b)
            h = np.maximum(h, 0) if i < len(e["pesos"]) - 1 else 1 / (1 + np.exp(-h))
        return h.ravel()
    if e["tipo"] == "arvore":
        return np.array([anda(e["arvore"], x, True) for x in X32])
    if e["tipo"] == "rf":
        return np.array([np.mean([anda(a, x, True) for a in e["arvores"]]) for x in X32])
    return np.array([1 / (1 + np.exp(-(e["base_margem"] + sum(anda(a, x, False) for a in e["arvores"])))) for x in X32])


def main() -> None:
    h0 = {e: sha(e) for e in [at.PAINEL, at.SEG_REF, se.FAM]}
    d, iguais, _ = at.montar_painel([])
    assert iguais == 1.0
    antes = len(d)
    fam = pd.read_parquet(se.FAM, columns=["user_id", "familia", "objetivo_com_evento"])
    d = d.merge(fam, on="user_id", how="left", validate="m:1")
    mostrar("+ família do objetivo (junção m:1 por conta)", d, antes)
    assert len(d) == antes and d["familia"].notna().all()
    d["evento"] = d["objetivo_com_evento"].fillna(False).astype(bool).astype(int)
    out = [rodar(d, s) for s in SEGMENTOS]

    # ---------------- simulador: as duas personas, os 5 modelos (sem user_id e sem texto)
    personas = {}
    for o in out:
        p, mods = o["prep"], {}
        for modelo, r in o["res"].items():
            e = exportar(modelo, r["mod"])
            dif = float(np.abs(prever_exportado(e, o["Xte"]) - r["s"]).max())
            print(f"[export] {o['nome']} · {modelo}: maior diferença exportado × original {dif:.2e}")
            assert dif < 1e-4, (o["nome"], modelo, dif)
            mods[modelo] = dict(modelo=e, config=r["config"], threshold=r["th"], auc_cv=r["auc_cv"],
                                score=[round(float(x), 5) for x in r["s"]],
                                metricas={k: float(r[k]) for k in ["auc", "precisao", "recall", "f1", "top_prec", "top_recall", "top_lift", "base", "corte10"]}
                                | {k: int(r[k]) for k in ["tp", "fp", "fn", "tn", "alcance", "top_n"]},
                                ic=[float(x) for x in r["ic"]])
        personas[o["nome"]] = dict(teto=p.teto.to_dict(), media=p.media.to_dict(), dp=p.dp.to_dict(), niveis=p.niveis,
                                   calendario=o["calendario"], perfis=o["perfis"], y=o["y_te"], modelos=mods, recomendado=o["melhor"],
                                   importancia=[dict(variavel=v, queda=q) for v, q in o["imp"]],
                                   contas=dict(treino=o["tr"], teste=o["te"], saidas_treino=o["tr_pos"], saidas_teste=o["te_pos"]))
    exp = dict(num=se.NUM, log=sorted(se.LOG & set(se.NUM)), bin=se.BIN, cat=se.CAT, cortes=dict(treino="30/04 + 31/05", teste="30/06"),
               personas=personas)
    texto = json.dumps(exp, ensure_ascii=False, separators=(",", ":"))
    JSON_SIM.write_text(texto, encoding="utf-8")
    modelo_html = Path(__file__).with_name("simulador_churn_personas.template.html").read_text(encoding="utf-8")
    HTML_SIM.write_text(modelo_html.replace("__DADOS__", texto.replace("</", "<\\/")), encoding="utf-8")
    print(f"[export] {JSON_SIM.name}: {len(texto) / 1e6:.2f} MB")

    pct = lambda x: g(100 * x) + "%"
    L = ["# Cinco modelos de churn por persona (mensais)\n",
         "> **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Gerado por `src/comparar_modelos_churn.py`. Treino em 30/04 + 31/05, teste fora do tempo em 30/06; "
         "mesmo desenho do simulador do Esfriando (decisão 59).\n",
         "## Resumo\n"]
    for o in out:
        r = o["res"]
        top_auc = max(r, key=lambda k: r[k]["auc"])
        empate = [k for k in r if r[k]["dif"][0] <= 0 <= r[k]["dif"][1] and k != "Regressão logística"]
        L.append(f"- **{o['nome']}:** maior AUC no teste = {top_auc} ({g(r[top_auc]['auc'], 3)}); maior AUC na validação do treino = {o['melhor']} "
                 f"({g(r[o['melhor']]['auc_cv'], 3)}). Diferença de AUC contra a logística sem distinguir de zero em: "
                 f"{', '.join(empate) if empate else 'nenhum'}.")
    L.append("")
    L.append("## 1. Contas\n")
    L.append(tabela(pd.DataFrame([[o["nome"], n(antes), n(o["n_seg"]), n(o["n_mensal"]),
                                   f"{n(o['tr'])} ({n(o['tr_pos'])} saídas, {pct(o['tr_pos'] / o['tr'])}; {n(o['contas_tr'])} contas)",
                                   f"{n(o['te'])} ({n(o['te_pos'])} saídas, {pct(o['te_pos'] / o['te'])})"] for o in out],
                                 columns=["persona", "painel", "na persona (3 cortes)", "só mensais", "treino", "teste"])) + "\n")
    L.append("Por que só mensais: o anual fora da janela de vencimento quase não sai (0,0% a 0,2% no teste, em todas as personas) e o da janela "
             "sai por calendário; com ele junto, a AUC mede o calendário (decisão 59).\n")
    for i, o in enumerate(out, start=2):
        r = o["res"]
        L.append(f"## {i}. {o['nome']} (mensais)\n")
        L.append(tabela(pd.DataFrame([[k, v["config"], g(v["auc_cv"], 3), f"**{g(v['auc'], 3)}** ({g(v['ic'][0], 3)}–{g(v['ic'][1], 3)})",
                                       "—" if k == "Regressão logística" else f"{g(v['auc'] - r['Regressão logística']['auc'], 3)} ({g(v['dif'][0], 3)} a {g(v['dif'][1], 3)})",
                                       g(v["th"], 3), pct(v["precisao"]), pct(v["recall"]), g(v["f1"], 3),
                                       pct(v["top_prec"]), pct(v["top_recall"]), g(v["top_lift"], 2) + "×"] for k, v in r.items()],
                                     columns=["modelo", "configuração escolhida", "AUC CV (treino)", "AUC teste (IC 95%)", "Δ AUC vs logística (IC 95%)",
                                              "threshold", "precisão", "recall", "F1", "top 10%: precisão", "top 10%: recall", "top 10%: lift"])) + "\n")
        L.append(f"Taxa média de saída no teste: {pct(o['te_pos'] / o['te'])}; top 10% = {n(r['Regressão logística']['top_n'])} contas.\n")
        L.append("**Matrizes de confusão no teste** (VP = saiu e foi marcado; FN = saiu sem aviso; FP = marcado e ficou; VN = ficou e não foi marcado):\n")
        L.append(tabela(pd.DataFrame([[k, n(v["tp"]), n(v["fn"]), n(v["fp"]), n(v["tn"]), n(v["alcance"])] for k, v in r.items()],
                                     columns=["modelo", "VP", "FN", "FP", "VN", "marcados"])) + "\n")
        L.append(f"**O que mais pesa em {o['melhor']}** (maior AUC na CV; queda de AUC ao embaralhar a variável no teste):\n")
        L.append(tabela(pd.DataFrame([[f"`{v}`", g(q, 3)] for v, q in o["imp"][:10]], columns=["variável", "queda de AUC"])) + "\n")
        L.append("<details><summary>Validação cruzada de todas as configurações</summary>\n")
        for k, cv in o["cvs"].items():
            L.append(f"**{k}**\n")
            L.append(tabela(cv.assign(auc=cv["auc"].map(lambda x: g(x, 3))).rename(columns={"config": "configuração", "auc": "AUC CV"})) + "\n")
        L.append("</details>\n")
    L += ["## Limites\n",
          "- Base: data room de 30/09/2026, que reproduz o case v1. A mesma conta aparece nos dois cortes do treino (CV agrupada por conta).",
          "- Hiperparâmetros numa grade pequena; a regra de simplicidade (a até 0,005 da melhor AUC na CV) foi fixada antes de rodar.",
          "- AUC do teste com IC por bootstrap das linhas; diferenças pequenas entre modelos não se distinguem de zero.\n",
          "---\nConferências: " + "; ".join(f"`{p.name}` {'inalterado' if sha(p) == h else 'ALTERADO'}" for p, h in h0.items()) + "."]
    MD.write_text("\n".join(L), encoding="utf-8")
    print(f"escrito: {MD.relative_to(se.RAIZ)}")


if __name__ == "__main__":
    main()
