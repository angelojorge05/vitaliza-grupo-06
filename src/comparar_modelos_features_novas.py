"""As variáveis novas do feature engineering do colega melhoram os 5 modelos de churn por persona?

Pedido do usuário (12/12/2026). Mesmo desenho de src/comparar_modelos_churn.py (mensais de Engajado no app e de Esfriando;
treino 30/04 + 31/05, teste fora do tempo 30/06; hiperparâmetros por CV em 5 dobras agrupadas por conta, só no treino, com a
regra do mais simples a até 0,005 da melhor AUC; threshold = maior F1 fora da dobra). Roda os 5 modelos duas vezes:
- base: as variáveis atuais (modelo A + família do objetivo + marca de evento);
- base + novas: mais as 5 variáveis de src/features_novas_cortes.py.
No teste: diferença de AUC e de precisão nos 10% de maior risco entre as duas versões do mesmo modelo, com IC 95% por
bootstrap pareado. Depois, variável por variável (base + 1), na logística e no XGBoost, com a configuração escolhida na base.
Só lê arquivos; grava saidas/comparacao_features_novas.md.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arvore_threshold_esfriando as at  # noqa: E402
import comparar_modelos_churn as cm  # noqa: E402
import features_novas_cortes as fn  # noqa: E402
import simulador_churn_esfriando as se  # noqa: E402
from utils import mostrar  # noqa: E402

n, g, tabela, sha = se.n, se.g, se.tabela, se.sha
MD = se.SAIDAS / "comparacao_features_novas.md"
BASE = dict(NUM=list(se.NUM), CAT=list(se.CAT), LOG=set(se.LOG))
LOG_NOVAS = {"treinos_14d"}
POR_VARIAVEL = ["Regressão logística", "XGBoost"]
pct = lambda v: f"{100 * v:.1f}%".replace(".", ",")


def conjunto(novas_num: list[str], novas_cat: list[str]) -> None:
    """Troca as listas de variáveis que Prep, rodar e a importância leem no módulo do simulador."""
    se.NUM = BASE["NUM"] + novas_num
    se.CAT = BASE["CAT"] + novas_cat
    se.LOG = BASE["LOG"] | (LOG_NOVAS & set(novas_num))


def top10(y, s) -> float:
    return float(np.asarray(y)[s >= np.quantile(s, 0.90)].mean())


def boot_par(y, s0, s1, B=1000) -> dict:
    """IC 95% da diferença (s1 − s0) na AUC e na precisão dos 10% de maior risco, reamostrando as mesmas linhas."""
    rng = np.random.default_rng(cm.SEMENTE)
    y = np.asarray(y).astype(int)
    da, dt = [], []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        da.append(roc_auc_score(y[i], s1[i]) - roc_auc_score(y[i], s0[i]))
        dt.append(top10(y[i], s1[i]) - top10(y[i], s0[i]))
    return dict(auc=np.percentile(da, [2.5, 97.5]), top=np.percentile(dt, [2.5, 97.5]))


def por_variavel(d_all: pd.DataFrame, seg: int, o_base: dict) -> list[dict]:
    """Base + 1 variável nova, refit no treino com a configuração escolhida na base; AUC e top 10% no teste."""
    d = d_all[(d_all["segmento"] == seg) & (d_all["mensal"] == 1)].reset_index(drop=True)
    tr, te = d[d["corte"] < at.CORTE_TESTE].reset_index(drop=True), d[d["corte"] == at.CORTE_TESTE].reset_index(drop=True)
    grade = {m: {rot: fab for rot, fab, _ in lst} for m, lst in cm.grades(len(tr)).items()}
    out = []
    for modelo in POR_VARIAVEL:
        r0 = o_base["res"][modelo]
        for v in fn.NOVAS_NUM + fn.NOVAS_CAT:
            conjunto([v] if v in fn.NOVAS_NUM else [], [v] if v in fn.NOVAS_CAT else [])
            p = se.Prep().fit(tr)
            s = grade[modelo][r0["config"]]().fit(p.transform(tr), tr["y"]).predict_proba(p.transform(te))[:, 1]
            out.append(dict(modelo=modelo, variavel=v, d_auc=roc_auc_score(te["y"], s) - r0["auc"],
                            d_top=top10(te["y"], s) - r0["top_prec"]))
    conjunto([], [])
    return out


def main() -> None:
    h0 = {e: sha(e) for e in [at.PAINEL, at.SEG_REF, se.FAM, fn.DESTINO]}
    d, iguais, _ = at.montar_painel([])
    assert iguais == 1.0
    antes = len(d)
    fam = pd.read_parquet(se.FAM, columns=["user_id", "familia", "objetivo_com_evento"])
    d = d.merge(fam, on="user_id", how="left", validate="m:1")
    mostrar("+ família do objetivo (junção m:1 por conta)", d, antes)
    d["evento"] = d["objetivo_com_evento"].fillna(False).astype(bool).astype(int)
    novas = pd.read_parquet(fn.DESTINO)
    novas["corte"] = pd.to_datetime(novas["corte"]).dt.strftime("%Y-%m-%d")  # o painel guarda o corte como texto
    d = d.merge(novas, on=["user_id", "corte"], how="left", validate="1:1")
    mostrar("+ variáveis novas (junção 1:1 por conta × corte)", d, antes)
    assert len(d) == antes and not d[fn.NOVAS_NUM + fn.NOVAS_CAT].isna().any().any()

    res = {}
    for seg in cm.SEGMENTOS:
        conjunto([], [])
        print(f"\n===== {cm.SEGMENTOS[seg]} · base =====")
        o0 = cm.rodar(d, seg)
        conjunto(fn.NOVAS_NUM, fn.NOVAS_CAT)
        print(f"\n===== {cm.SEGMENTOS[seg]} · base + novas =====")
        o1 = cm.rodar(d, seg)
        conjunto([], [])
        dif = {m: boot_par(o0["y_te"], o0["res"][m]["s"], o1["res"][m]["s"]) for m in o0["res"]}
        pv = por_variavel(d, seg, o0)
        res[seg] = dict(o0=o0, o1=o1, dif=dif, pv=pv)
        for m in o0["res"]:
            a, b = o0["res"][m], o1["res"][m]
            print(f"[{cm.SEGMENTOS[seg]}] {m}: AUC {a['auc']:.3f} → {b['auc']:.3f} (IC {dif[m]['auc'][0]:+.3f}; {dif[m]['auc'][1]:+.3f}) · "
                  f"top10 {a['top_prec']:.3f} → {b['top_prec']:.3f} · precisão {a['precisao']:.3f} → {b['precisao']:.3f}")

    L = ["# As variáveis novas do feature engineering melhoram os modelos de churn por persona?\n",
         "Pedido de 12/12/2026. Variáveis novas recalculadas nos nossos cortes por `src/features_novas_cortes.py` (lógica do branch "
         "`feature-engineering-hipoteses`): " + ", ".join(f"`{v}`" for v in fn.NOVAS_NUM + fn.NOVAS_CAT) + ". "
         "Fora: `momento_renovacao` (constante nos mensais), `recusas_90d` e `posts_90d` (já temos `pg_recusas_90d` e `n_posts_90d`), "
         "`objetivo_cat_regra` (já temos a família do objetivo e a marca de evento).\n",
         "Desenho igual a `saidas/comparacao_modelos_churn.md`: só mensais; treino 30/04 + 31/05, teste fora do tempo 30/06; "
         "hiperparâmetros e threshold escolhidos de novo em cada versão, só no treino. Δ = (base + novas) − base no mesmo modelo, "
         "IC 95% por bootstrap pareado das linhas do teste (1.000 reamostragens).\n"]
    for seg, r in res.items():
        o0, o1 = r["o0"], r["o1"]
        L.append(f"## {o0['nome']} (mensais)\n")
        L.append(f"Treino {n(o0['tr'])} linhas ({n(o0['tr_pos'])} saídas); teste {n(o0['te'])} linhas ({n(o0['te_pos'])} saídas, "
                 f"{pct(o0['te_pos'] / o0['te'])}).\n")
        linhas = []
        for m in o0["res"]:
            a, b, dd = o0["res"][m], o1["res"][m], r["dif"][m]
            linhas.append([m, g(a["auc"], 3), g(b["auc"], 3), f"{g(b['auc'] - a['auc'], 3)} [{g(dd['auc'][0], 3)}; {g(dd['auc'][1], 3)}]",
                           pct(a["top_prec"]), pct(b["top_prec"]),
                           f"{g(100 * (b['top_prec'] - a['top_prec']), 1)} p.p. [{g(100 * dd['top'][0], 1)}; {g(100 * dd['top'][1], 1)}]",
                           f"{pct(a['precisao'])} → {pct(b['precisao'])}", f"{pct(a['recall'])} → {pct(b['recall'])}",
                           f"{g(a['f1'], 3)} → {g(b['f1'], 3)}"])
        L.append(tabela(pd.DataFrame(linhas, columns=["modelo", "AUC base", "AUC + novas", "Δ AUC (IC 95%)", "top 10% base",
                                                      "top 10% + novas", "Δ top 10% (IC 95%)", "precisão no threshold",
                                                      "recall no threshold", "F1"])) + "\n")
        L.append("**Variável por variável** (base + 1, configuração da base, refit no treino; Δ no teste, sem IC):\n")
        L.append(tabela(pd.DataFrame([[x["modelo"], f"`{x['variavel']}`", g(x["d_auc"], 4), f"{g(100 * x['d_top'], 1)} p.p."] for x in r["pv"]],
                                     columns=["modelo", "variável", "Δ AUC", "Δ top 10%"])) + "\n")
        L.append(f"**O que mais pesa em {o1['melhor']} com as novas** (queda de AUC ao embaralhar no teste):\n")
        L.append(tabela(pd.DataFrame([[f"`{v}`" + (" (nova)" if v in fn.NOVAS_NUM + fn.NOVAS_CAT else ""), g(q, 3)]
                                      for v, q in o1["imp"][:10]], columns=["variável", "queda de AUC"])) + "\n")
    L += ["## Limites\n",
          "- Um único teste fora do tempo (30/06); diferenças pequenas não se distinguem de zero.",
          "- A precisão no threshold depende do threshold escolhido no treino; a precisão nos 10% de maior risco compara listas do mesmo tamanho.",
          "- `meta_situacao` usa as regras de texto do colega, sem revisão manual (o relatório dele pede revisão das categorias).\n",
          "---\nConferências: " + "; ".join(f"`{p.name}` {'inalterado' if sha(p) == h else 'ALTERADO'}" for p, h in h0.items()) + "."]
    MD.write_text("\n".join(L), encoding="utf-8")
    print(f"escrito: {MD.relative_to(se.RAIZ)}")


if __name__ == "__main__":
    main()
