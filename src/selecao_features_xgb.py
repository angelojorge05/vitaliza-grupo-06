"""Busca de variáveis para o XGBoost de churn em 60 dias, por persona (pedido do usuário, 12/12/2026).

Personas com mensais suficientes: Engajado no app (1), Engajado com relógio (2), Esfriando (3). Parado (4) tem 15 mensais: fora.
Base = variáveis da decisão 61 (modelo A + família do objetivo + marca de evento + meta_situacao + treinos_14d).
Candidatas = famílias A (painel), B (branch do colega), C (embeddings do objetivo), D (combinações), de
src/features_candidatas_cortes.py. Fora (vazam o desfecho): renovacao_desligada, tem_cancelamento_web (só sensibilidade).

Regra fixada antes de rodar, tudo só no treino (30/04 + 31/05), CV estratificada e agrupada por conta, 5 dobras × 3 repetições:
1. família inteira somada à base; famílias com Δ AUC médio > 0 passam para a etapa 2;
2. cada variável somada à base (triagem; vale para todas as candidatas, para comparar personas);
3. seleção para a frente entre as variáveis das famílias da etapa 1 com triagem > 0: entra a de maior Δ, se Δ ≥ 0,002 e
   positiva em pelo menos 9 das 15 dobras; para quando nenhuma passa.
O teste (30/06) é usado uma vez, no fim: base × final, cada um com hiperparâmetros e threshold escolhidos no treino;
IC 95% da diferença por bootstrap pareado. Só lê arquivos; grava saidas/selecao_features_xgb.md.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arvore_threshold_esfriando as at  # noqa: E402
import comparar_modelos_churn as cm  # noqa: E402
import comparar_modelos_features_novas as cfn  # noqa: E402
import features_candidatas_cortes as fc  # noqa: E402
import features_novas_cortes as fn  # noqa: E402
import simulador_churn_esfriando as se  # noqa: E402
from utils import mostrar  # noqa: E402

n, g, tabela, sha = se.n, se.g, se.tabela, se.sha
MD = se.SAIDAS / "selecao_features_xgb.md"
PERSONAS = {1: "Engajado no app", 2: "Engajado com relógio", 3: "Esfriando"}
BASE_NUM = list(se.NUM) + ["treinos_14d"]
BASE_CAT = list(se.CAT) + ["meta_situacao"]
BASE_LOG = set(se.LOG) | {"treinos_14d"}
FAMILIAS = {
    "A · painel": dict(num=["idade", "dias_semana_declarado", "dias_por_semana_nao_informado", "treinos_30d", "treinos_60d", "minutos_30d",
                            "km_90d", "dias_ativos_mes", "sessoes_app_mes", "minutos_mes", "pg_valor_medio", "pg_pct_recusa", "n_seguindo",
                            "n_tickets", "dias_ate_fim_periodo", "flag_email_repetido"] + fc.FAMILIA_A_CORRIGIDA,
                       cat=["sexo", "uf", "pg_metodo_principal", "ticket_categoria_principal"]),
    "B · branch do colega": dict(num=fc.FAMILIA_B, cat=[]),
    "C · embeddings do objetivo": dict(num=fc.FAMILIA_C, cat=[]),
    "D · combinações": dict(num=fc.FAMILIA_D, cat=[]),
}
LOG_NOVAS = {"treinos_30d", "treinos_60d", "minutos_30d", "km_90d", "minutos_mes", "n_tickets", "n_renovacoes_ate_corte",
             "seguidores_novos_90d", "seguidos_que_sairam_90d"}
SENSIB = ["renovacao_desligada", "tem_cancelamento_web"]
TOL_ENTRA, MIN_DOBRAS = 0.002, 9
REPETICOES = [0, 1, 2]
pct = lambda v: f"{100 * v:.1f}%".replace(".", ",")


def eh_cat(v: str) -> bool:
    return any(v in f["cat"] for f in FAMILIAS.values())


def usar(extra: list[str]) -> None:
    """Conjunto = base + extra (o Prep, o XGBoost e a importância leem as listas do módulo do simulador)."""
    se.NUM = BASE_NUM + [v for v in extra if not eh_cat(v)]
    se.CAT = BASE_CAT + [v for v in extra if eh_cat(v)]
    se.LOG = BASE_LOG | (LOG_NOVAS & set(extra))


def dobras(tr: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for r in REPETICOES:
        sgk = StratifiedGroupKFold(5, shuffle=True, random_state=r)
        out += list(sgk.split(tr, tr["y"], tr["user_id"]))
    return out


def auc_dobras(fab, tr: pd.DataFrame, dbs, extra: list[str]) -> np.ndarray:
    usar(extra)
    a = []
    for i, j in dbs:
        p = se.Prep().fit(tr.iloc[i])
        m = fab().fit(p.transform(tr.iloc[i]), tr["y"].iloc[i])
        a.append(roc_auc_score(tr["y"].iloc[j], m.predict_proba(p.transform(tr.iloc[j]))[:, 1]))
    return np.array(a)


def ajustar_final(tr: pd.DataFrame, te: pd.DataFrame, extra: list[str]) -> dict:
    """Grade do XGBoost (a mesma de comparar_modelos_churn) por CV agrupada no treino, regra do mais simples; threshold = maior F1."""
    usar(extra)
    grade = cm.grades(len(tr))["XGBoost"]
    linhas = []
    for rot, fab, cx in grade:
        oof = se.fora_da_dobra(fab, tr)
        linhas.append(dict(config=rot, auc=roc_auc_score(tr["y"], oof), cx=cx, fab=fab, oof=oof))
    cv = pd.DataFrame(linhas)
    esc = cv[cv["auc"] >= cv["auc"].max() - cm.TOL].sort_values("cx").iloc[0]
    ths = np.unique(np.round(esc["oof"], 3))
    th = float(ths[int(np.argmax([f1_score(tr["y"], (esc["oof"] >= t).astype(int)) for t in ths]))])
    p = se.Prep().fit(tr)
    m = esc["fab"]().fit(p.transform(tr), tr["y"])
    s = m.predict_proba(p.transform(te))[:, 1]
    rng = np.random.default_rng(cm.SEMENTE)
    imp = []
    for v in se.NUM + se.BIN + se.CAT:
        q = []
        for _ in range(5):
            tp_ = te.copy()
            tp_[v] = rng.permutation(tp_[v].to_numpy())
            q.append(roc_auc_score(te["y"], s) - roc_auc_score(te["y"], m.predict_proba(p.transform(tp_))[:, 1]))
        imp.append((v, float(np.mean(q))))
    usar([])
    return dict(config=esc["config"], auc_cv=float(esc["auc"]), th=th, s=s, imp=sorted(imp, key=lambda x: -x[1]),
                fab=esc["fab"], **se.metricas(te["y"], s, th))


def rodar(d_all: pd.DataFrame, seg: int) -> dict:
    nome = PERSONAS[seg]
    t0 = time.time()
    d = mostrar(f"{nome} (segmento {seg})", d_all[d_all["segmento"] == seg], len(d_all))
    n_seg = len(d)
    d = mostrar(f"{nome} · só mensais", d[d["mensal"] == 1].reset_index(drop=True), n_seg)
    tr = mostrar(f"{nome} · treino (30/04 + 31/05)", d[d["corte"] < at.CORTE_TESTE].reset_index(drop=True))
    te = mostrar(f"{nome} · teste (30/06)", d[d["corte"] == at.CORTE_TESTE].reset_index(drop=True))
    dbs = dobras(tr)

    # configuração do XGBoost para a busca: a escolhida na base (CV agrupada, regra do mais simples)
    base_fit = ajustar_final(tr, te, [])
    fab = next(f for r, f, _ in cm.grades(len(tr))["XGBoost"] if r == base_fit["config"])
    a0 = auc_dobras(fab, tr, dbs, [])
    print(f"[{nome}] base: {base_fit['config']} · AUC CV (15 dobras) {a0.mean():.4f}", flush=True)

    # 1. famílias
    fams = {}
    for k, f in FAMILIAS.items():
        a = auc_dobras(fab, tr, dbs, f["num"] + f["cat"])
        fams[k] = dict(delta=float((a - a0).mean()), pos=int((a > a0).sum()))
        print(f"[{nome}] família {k}: Δ {fams[k]['delta']:+.4f} ({fams[k]['pos']}/15 dobras)", flush=True)

    # 2. triagem: cada variável sozinha
    tri = {}
    for k, f in FAMILIAS.items():
        for v in f["num"] + f["cat"]:
            if d[v].astype(str).nunique() < 2:
                tri[v] = dict(familia=k, delta=np.nan, pos=0)
                continue
            a = auc_dobras(fab, tr, dbs, [v])
            tri[v] = dict(familia=k, delta=float((a - a0).mean()), pos=int((a > a0).sum()))
    print(f"[{nome}] triagem: {sum(1 for x in tri.values() if x['delta'] > 0)} de {len(tri)} variáveis com Δ > 0", flush=True)

    # 3. seleção para a frente
    cand = [v for v, x in tri.items() if fams[x["familia"]]["delta"] > 0 and x["delta"] > 0]
    sel, passos, atual = [], [], a0
    while cand:
        prov = {v: auc_dobras(fab, tr, dbs, sel + [v]) for v in cand}
        v, a = max(prov.items(), key=lambda kv: kv[1].mean())
        dlt, pos = float((a - atual).mean()), int((a > atual).sum())
        ok = dlt >= TOL_ENTRA and pos >= MIN_DOBRAS
        passos.append(dict(variavel=v, delta=dlt, pos=pos, auc=float(a.mean()), entrou=ok))
        print(f"[{nome}] passo {len(passos)}: {v} Δ {dlt:+.4f} ({pos}/15) → {'entra' if ok else 'para'}", flush=True)
        if not ok:
            break
        sel.append(v)
        atual = a
        cand = [c for c in cand if c != v]

    # teste (uma vez): base × final; sensibilidade com os sinais de saída
    fin = ajustar_final(tr, te, sel) if sel else base_fit
    dif = cfn.boot_par(te["y"], base_fit["s"], fin["s"])
    sens = ajustar_final(tr, te, sel + SENSIB)
    print(f"[{nome}] teste: AUC {base_fit['auc']:.3f} → {fin['auc']:.3f} (IC {dif['auc'][0]:+.3f}; {dif['auc'][1]:+.3f}) · "
          f"top10 {base_fit['top_prec']:.3f} → {fin['top_prec']:.3f} · com sinais de saída {sens['auc']:.3f} · {time.time() - t0:.0f} s", flush=True)
    return dict(nome=nome, n_seg=n_seg, n_mensal=len(d), tr=len(tr), te=len(te), tr_pos=int(tr["y"].sum()), te_pos=int(te["y"].sum()),
                a0=float(a0.mean()), fams=fams, tri=tri, passos=passos, sel=sel, base=base_fit, fin=fin, dif=dif, sens=sens)


def main() -> None:
    h0 = {e: sha(e) for e in [at.PAINEL, at.SEG_REF, se.FAM, fn.DESTINO, fc.DESTINO]}
    d, iguais, _ = at.montar_painel([])
    assert iguais == 1.0
    antes = len(d)
    fam = pd.read_parquet(se.FAM, columns=["user_id", "familia", "objetivo_com_evento"])
    d = d.merge(fam, on="user_id", how="left", validate="m:1")
    mostrar("+ família do objetivo (junção m:1 por conta)", d, antes)
    d["evento"] = d["objetivo_com_evento"].fillna(False).astype(bool).astype(int)
    for arq in [fn.DESTINO, fc.DESTINO]:
        x = pd.read_parquet(arq)
        x["corte"] = pd.to_datetime(x["corte"]).dt.strftime("%Y-%m-%d")
        d = d.merge(x, on=["user_id", "corte"], how="left", validate="1:1")
        mostrar(f"+ {arq.name} (junção 1:1 por conta × corte)", d, antes)
    assert len(d) == antes
    d["dias_semana_declarado"] = d["dias_semana_declarado"].fillna(0.0)  # sem resposta: 0 + dias_por_semana_nao_informado
    for c in ["flag_email_repetido", "dias_por_semana_nao_informado"] + SENSIB:
        d[c] = d[c].astype(int)
    todas = [v for f in FAMILIAS.values() for v in f["num"] + f["cat"]]
    assert not d[todas + SENSIB].isna().any().any(), d[todas].isna().sum()[lambda s: s > 0]

    out = [rodar(d, s) for s in PERSONAS]

    L = ["# Busca de variáveis para o XGBoost de churn por persona (mensais)\n",
         "Pedido de 12/12/2026. Base = decisão 61 (modelo A + família do objetivo + marca de evento + `meta_situacao` + `treinos_14d`). "
         "Treino 30/04 + 31/05; teste fora do tempo 30/06, usado uma vez no fim. Seleção só no treino: CV estratificada e agrupada por conta, "
         f"5 dobras × 3 repetições; entra a variável de maior Δ AUC se Δ ≥ {g(TOL_ENTRA, 3)} e positiva em ≥ {MIN_DOBRAS} de 15 dobras "
         "(regra fixada antes de rodar). Parado (anual dormente) fica fora: 15 mensais.\n",
         "Fora da busca por vazarem o desfecho: `renovacao_desligada` e `tem_cancelamento_web` (98% de saída); aparecem só na linha de sensibilidade. "
         "Também fora: `n_renovacoes` e `n_carencia` do painel, que só são contadas para quem já desligou ou religou a renovação automática "
         "(substituto de `renovacao_desligada`); no lugar, `n_renovacoes_ate_corte` e `n_carencia_ate_corte`, contadas para todos. "
         "Os componentes dos embeddings incluem os textos de quem saiu antes de 30/09 (o arquivo da decisão 54 só tinha os ativos em 30/09).\n",
         "## Resumo\n"]
    linhas = []
    for o in out:
        b, f, dd = o["base"], o["fin"], o["dif"]
        linhas.append([o["nome"], ", ".join(f"`{v}`" for v in o["sel"]) or "nenhuma", f"{g(b['auc'], 3)} → **{g(f['auc'], 3)}**",
                       f"{g(f['auc'] - b['auc'], 3)} [{g(dd['auc'][0], 3)}; {g(dd['auc'][1], 3)}]",
                       f"{pct(b['top_prec'])} → **{pct(f['top_prec'])}**", f"{g(100 * dd['top'][0], 1)} a {g(100 * dd['top'][1], 1)} p.p.",
                       f"{pct(b['precisao'])} → {pct(f['precisao'])}", f"{pct(b['recall'])} → {pct(f['recall'])}", g(o["sens"]["auc"], 3)])
    L.append(tabela(pd.DataFrame(linhas, columns=["persona", "variáveis que entraram", "AUC teste base → final", "Δ AUC (IC 95%)",
                                                  "top 10% base → final", "IC Δ top 10%", "precisão no threshold", "recall no threshold",
                                                  "AUC com sinais de saída (sensibilidade)"])) + "\n")
    L.append("## Famílias (Δ AUC na CV do treino, contra a base)\n")
    L.append(tabela(pd.DataFrame([[k] + [f"{g(o['fams'][k]['delta'], 4)} ({o['fams'][k]['pos']}/15)" for o in out] for k in FAMILIAS],
                                 columns=["família"] + [o["nome"] for o in out])) + "\n")
    L.append("## Cada variável nas três personas (triagem: base + 1, Δ AUC na CV do treino; dobras positivas de 15)\n")
    tri = []
    for k, f in FAMILIAS.items():
        for v in f["num"] + f["cat"]:
            cel = []
            for o in out:
                x = o["tri"][v]
                cel.append("constante" if np.isnan(x["delta"]) else f"{g(x['delta'], 4)} ({x['pos']})" + (" ✔" if v in o["sel"] else ""))
            tri.append([k.split(" · ")[0], f"`{v}`"] + cel)
    tri.sort(key=lambda r: -max(float(c.split(" ")[0].replace(",", ".")) if c[0] in "-0123456789" else -9 for c in r[2:]))
    L.append(tabela(pd.DataFrame(tri, columns=["fam.", "variável"] + [o["nome"] for o in out])) + "\n")
    L.append("✔ = entrou no modelo final da persona.\n")
    for o in out:
        L.append(f"## {o['nome']}\n")
        L.append(f"Mensais: {n(o['n_mensal'])} de {n(o['n_seg'])} linhas da persona; treino {n(o['tr'])} ({n(o['tr_pos'])} saídas); "
                 f"teste {n(o['te'])} ({n(o['te_pos'])} saídas, {pct(o['te_pos'] / o['te'])}). XGBoost da base: {o['base']['config']}; "
                 f"do final: {o['fin']['config']}.\n")
        L.append("**Seleção para a frente** (Δ contra o conjunto do passo anterior):\n")
        L.append(tabela(pd.DataFrame([[i + 1, f"`{p['variavel']}`", g(p["delta"], 4), f"{p['pos']}/15", g(p["auc"], 4), "entra" if p["entrou"] else "para"]
                                      for i, p in enumerate(o["passos"])], columns=["passo", "variável", "Δ AUC CV", "dobras +", "AUC CV", "decisão"]))
                 + "\n" if o["passos"] else "Nenhuma variável candidata passou para a seleção.\n")
        L.append("**O que mais pesa no modelo final** (queda de AUC ao embaralhar no teste):\n")
        L.append(tabela(pd.DataFrame([[f"`{v}`" + (" (nova)" if v in o["sel"] else ""), g(q, 3)] for v, q in o["fin"]["imp"][:12]],
                                     columns=["variável", "queda de AUC"])) + "\n")
    L += ["## Limites\n",
          "- Um único teste fora do tempo (30/06); no Esfriando, 619 linhas: diferenças pequenas não se distinguem de zero.",
          "- A busca usa a configuração do XGBoost escolhida na base; o modelo final escolhe a sua de novo, na mesma grade.",
          "- Os componentes dos embeddings resumem 27% da variação do texto; `meta_situacao` usa as regras do colega, sem revisão manual.",
          "- A linha de sensibilidade mostra o teto com sinais quase iguais ao desfecho; não serve para agir antes da saída.\n",
          "---\nConferências: " + "; ".join(f"`{p.name}` {'inalterado' if sha(p) == h else 'ALTERADO'}" for p, h in h0.items()) + "."]
    MD.write_text("\n".join(L), encoding="utf-8")
    print(f"escrito: {MD.relative_to(se.RAIZ)}")


if __name__ == "__main__":
    main()
