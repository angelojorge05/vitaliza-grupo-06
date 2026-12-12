"""Passo 5 dos embeddings: o objetivo do onboarding muda a leitura da saída e da campanha?

Base: data room de 30/09/2026, case v1 (decisão 138). Perguntas:
  1. A família do objetivo e a marca de evento com prazo têm saída em 60 dias diferente?
  2. Isso se mantém controlando por persona, plano, janela do anual e tempo de casa?
  3. Acrescentam poder de previsão à árvore A (teste fora do tempo, 30/06), sobretudo entre os mensais?
  4. Na campanha de 10/08, o efeito do contato muda com a família ou com o evento?

Cuidado com sobrevivência: as famílias do passo 3 cobrem só os ativos em 30/09. Aqui a família é
recalculada, com a mesma régua e o mesmo modelo, para TODAS as contas do painel e da campanha
(inclusive quem saiu antes de 30/09). Conferência: nos ativos de 30/09 a família tem de ser igual
à do passo 3 em 100% das contas.

Saídas:
  dados/processados/objetivo_familia_contas.parquet  (uma linha por conta classificada)
  saidas/objetivo_saida_campanha.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from huggingface_hub import snapshot_download
from scipy.stats import chi2_contingency
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import arvore_threshold_esfriando as at
import uplift_campanha as uc
from preparar_objetivo_onboarding import SEM_CONTEUDO
from temas_objetivo_onboarding import (EVENTO, EVENTO_FAM, MODELO, ORDEM_FAM, PRAZO, PREFIXO, REGUA,
                                       so_evento)
from utils import mostrar

PROC, SAIDAS = at.PROC, at.SAIDAS
SEM_TEXTO = "Sem texto"
REF_FAM = "Saúde física"
ORDEM = ORDEM_FAM + [SEM_TEXTO]
n, g = at.n, at.g


def pct(x: float, d: int = 1) -> str:
    return g(100 * x, d) + "%"


def ic_prop(k: int, m: int) -> tuple[float, float]:
    p = k / m
    se = np.sqrt(p * (1 - p) / m)
    return p - 1.96 * se, p + 1.96 * se


# ---------------------------------------------------------------- família por conta
def familia_contas(user_ids: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Mesma regra dos passos 1 a 3, para qualquer conjunto de contas."""
    base = pd.read_csv(PROC / "base_conta_onboarding.csv", low_memory=False,
                       usecols=["user_id", "objetivo_texto", "objetivo_sem_resposta", "flag_conta_teste"])
    ids = pd.DataFrame({"user_id": pd.Series(user_ids).drop_duplicates().to_numpy()})
    df = ids.merge(base, on="user_id", how="left", validate="1:1")
    assert len(df) == len(ids)

    texto = df.objetivo_texto.astype("string").str.strip()
    norm = texto.str.replace(r"\s+", " ", regex=True)
    sem_resp = df.objetivo_sem_resposta.fillna(False).astype(bool) | texto.isna() | (texto == "") | (texto == "-")
    sem_cont = ~sem_resp & norm.str.lower().isin(SEM_CONTEUDO)
    com = (~sem_resp & ~sem_cont).to_numpy()
    df["objetivo_norm"] = norm.where(com)

    emb = pd.read_parquet(PROC / "objetivo_embeddings.parquet")
    cols = [c for c in emb.columns if c.startswith("e_")]
    vet = dict(zip(emb.objetivo_norm, emb[cols].to_numpy(np.float32)))
    unicos = pd.Series(df.objetivo_norm.dropna().unique())
    novos = [t for t in unicos if t not in vet]
    modelo = SentenceTransformer(snapshot_download(MODELO), device="cpu")
    if novos:
        V = modelo.encode([PREFIXO + t for t in novos], batch_size=64, normalize_embeddings=True,
                          convert_to_numpy=True).astype(np.float32)
        vet.update(zip(novos, V))
    ancoras = [(a, f) for f, lista in REGUA.items() for a in lista]
    A = modelo.encode([PREFIXO + a for a, _ in ancoras], normalize_embeddings=True,
                      convert_to_numpy=True).astype(np.float32)

    X = np.stack([vet[t] for t in unicos])
    fam = np.array([ancoras[i][1] for i in (X @ A.T).argmax(axis=1)], dtype=object)
    ev_only = np.array([so_evento(t) for t in unicos])
    fam[ev_only] = EVENTO_FAM
    baixo = unicos.str.lower()
    ev = (baixo.str.contains(PRAZO, regex=True) | baixo.str.contains(EVENTO, regex=True)).to_numpy() | ev_only
    tab = pd.DataFrame({"objetivo_norm": unicos, "familia": fam, "objetivo_com_evento": ev})

    df = df.merge(tab, on="objetivo_norm", how="left", validate="m:1")
    df["familia"] = df.familia.fillna(SEM_TEXTO)
    df["objetivo_com_evento"] = df.objetivo_com_evento.astype("boolean")
    info = dict(contas=len(df), com_texto=int(com.sum()), textos=len(unicos), novos=len(novos),
                sem_questionario=int(df.objetivo_texto.isna().sum()),
                teste=int(df.flag_conta_teste.fillna(False).astype(bool).sum()))
    return df[["user_id", "objetivo_norm", "familia", "objetivo_com_evento"]], info


# ---------------------------------------------------------------- relatório: helpers
def tabela_taxa(d: pd.DataFrame, por: str, ordem: list) -> list[str]:
    L = ["| " + por + " | contas | saíram | saída em 60 dias | IC 95% |", "|---|---|---|---|---|"]
    for k in ordem:
        s = d[d[por] == k]["y"]
        if len(s) == 0:
            continue
        lo, hi = ic_prop(int(s.sum()), len(s))
        L.append(f"| {k} | {n(len(s))} | {n(int(s.sum()))} | {pct(s.mean())} | {pct(lo)} a {pct(hi)} |")
    s = d["y"]
    L.append(f"| **todas** | {n(len(s))} | {n(int(s.sum()))} | {pct(s.mean())} | |")
    return L


def tabela_or(res, termos: list[tuple[str, str]]) -> list[str]:
    L = ["| variável | razão de chances | IC 95% | p |", "|---|---|---|---|"]
    ci = res.conf_int()
    for termo, rotulo in termos:
        if termo not in res.params:
            continue
        o, lo, hi, p = np.exp(res.params[termo]), np.exp(ci.loc[termo, 0]), np.exp(ci.loc[termo, 1]), res.pvalues[termo]
        L.append(f"| {rotulo} | {g(o, 2)} | {g(lo, 2)} a {g(hi, 2)} | {'< 0,001' if p < 0.001 else g(p, 3)} |")
    return L


def main() -> None:
    L: list[str] = []
    cont: list[tuple[str, int]] = []

    # ---------- dados ----------
    d, iguais_seg, _ = at.montar_painel([])
    d = d[d["y"].notna()].copy()
    cont.append(("painel rotulado sem contas de teste (3 cortes)", len(d)))
    seg_ref = pd.read_parquet(at.SEG_REF)
    nome_seg = seg_ref.drop_duplicates("grupo").set_index("grupo")["persona"].to_dict()
    d["persona"] = d["segmento"].map(nome_seg)

    up = pd.read_parquet(uc.BASE_OUT)
    cont.append(("sorteados da campanha com variáveis de 31/07", len(up)))

    ids = pd.concat([d.user_id, up.user_id, seg_ref.user_id])
    fam, info = familia_contas(ids)
    fam.to_parquet(PROC / "objetivo_familia_contas.parquet", index=False)
    cont.append(("contas classificadas (painel ∪ campanha ∪ ativos 30/09)", info["contas"]))

    # conferência com o passo 3 (ativos em 30/09)
    p3 = pd.read_parquet(PROC / "objetivo_tema_ativos.parquet")
    conf = p3.merge(fam, on="user_id", suffixes=("_p3", ""), validate="1:1")
    iguais_fam = float((conf.familia_p3 == conf.familia).mean())
    iguais_ev = float((conf.objetivo_com_evento_p3.fillna(False) == conf.objetivo_com_evento.fillna(False)).mean())
    assert iguais_fam == 1.0 and iguais_ev == 1.0, (iguais_fam, iguais_ev)

    antes = len(d)
    d = d.merge(fam, on="user_id", how="left", validate="m:1")
    mostrar("painel + família (junção m:1)", d, antes)
    assert len(d) == antes and d.familia.notna().all()
    d["evento"] = d.objetivo_com_evento.fillna(False).astype(bool)
    d["janela_anual"] = (d.mensal == 0) & (d.dias_ate_fim_periodo <= 60)
    d["log_tenure"] = np.log1p(d.tenure_dias)
    d["y"] = d["y"].astype(int)

    antes = len(up)
    up = up.merge(fam, on="user_id", how="left", validate="1:1")
    mostrar("campanha + família (junção 1:1)", up, antes)
    up["evento"] = up.objetivo_com_evento.fillna(False).astype(bool)

    # ---------- 1. saída descritiva (30/06: uma linha por conta) ----------
    te = d[d.corte == at.CORTE_TESTE].copy()
    com_txt = te[te.familia != SEM_TEXTO].assign(
        evento_txt=lambda x: np.where(x.evento, "com evento/prazo", "sem evento/prazo"))

    # tempo de casa por evento (confusão possível: cadastro antigo → prazo já passou)
    ten_ev = com_txt.groupby("evento_txt").tenure_dias.median()

    # ---------- 2. logit controlado (3 cortes, erro-padrão por conta) ----------
    base_f = "y ~ C(familia, Treatment(reference='{ref}')) + evento + C(persona) + mensal + janela_anual + log_tenure + C(corte)"
    dm = d.copy()
    res = smf.logit(base_f.format(ref=REF_FAM), data=dm).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(dm.user_id)[0]})
    termos = [(f"C(familia, Treatment(reference='{REF_FAM}'))[T.{f}]", f) for f in ORDEM if f != REF_FAM]
    termos += [("evento[T.True]", "objetivo com evento/prazo")]
    # só mensais (onde não há janela do contrato)
    mm = d[d.mensal == 1].copy()
    f_m = ("y ~ C(familia, Treatment(reference='{ref}')) + evento + C(persona) + log_tenure"
           " + treinos_90d + recencia_dias + C(corte)")
    res_m = smf.logit(f_m.format(ref=REF_FAM), data=mm).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(mm.user_id)[0]})
    # teste conjunto: família e evento juntos acrescentam algo?
    nomes_obj = [t for t, _ in termos if t in res.params]
    wald = res.wald_test(" , ".join(f"{t} = 0" for t in nomes_obj), scalar=True)
    nomes_obj_m = [t for t, _ in termos if t in res_m.params]
    wald_m = res_m.wald_test(" , ".join(f"{t} = 0" for t in nomes_obj_m), scalar=True)

    # ---------- 3. ganho de previsão na árvore A ----------
    tr = d[d.corte != at.CORTE_TESTE]
    folha = int(round(0.01 * len(tr)))
    XA_tr = at.matriz(tr, "A")
    XA_te = at.matriz(te, "A", list(XA_tr.columns))
    dum = lambda x: pd.get_dummies(x.familia, prefix="fam").astype(float).assign(evento=x.evento.astype(float).to_numpy())
    D_tr = dum(tr)
    D_te = dum(te).reindex(columns=D_tr.columns, fill_value=0.0)
    XO_tr = pd.concat([XA_tr.reset_index(drop=True), D_tr.reset_index(drop=True)], axis=1)
    XO_te = pd.concat([XA_te.reset_index(drop=True), D_te.reset_index(drop=True)], axis=1)
    auc = {}
    imp_obj = 0.0
    for nome_m, (Xtr, Xte) in {"árvore A": (XA_tr, XA_te), "árvore A + objetivo": (XO_tr, XO_te)}.items():
        arv = DecisionTreeClassifier(max_depth=5, min_samples_leaf=folha, random_state=at.SEMENTE).fit(Xtr, tr.y)
        s = arv.predict_proba(Xte)[:, 1]
        mens = te.mensal.to_numpy() == 1
        esf_m = mens & (te.segmento.to_numpy() == at.ESFRIANDO)
        auc[nome_m] = (roc_auc_score(te.y, s), roc_auc_score(te.y[mens], s[mens]), roc_auc_score(te.y[esf_m], s[esf_m]))
        if nome_m.endswith("objetivo"):
            imp = pd.Series(arv.feature_importances_, index=Xtr.columns)
            imp_obj = float(imp[[c for c in Xtr.columns if c.startswith("fam_") or c == "evento"]].sum())
    # mesma comparação numa logística (a árvore rasa pode ignorar variáveis de efeito moderado)
    jan = lambda x: x.janela_anual.astype(float).to_numpy()
    LA_tr = XA_tr.assign(janela_anual=jan(tr))
    LA_te = XA_te.assign(janela_anual=jan(te))
    LO_tr = pd.concat([LA_tr.reset_index(drop=True), D_tr.reset_index(drop=True)], axis=1)
    LO_te = pd.concat([LA_te.reset_index(drop=True), D_te.reset_index(drop=True)], axis=1)
    for nome_m, (Xtr, Xte) in {"logística A": (LA_tr, LA_te), "logística A + objetivo": (LO_tr, LO_te)}.items():
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(max_iter=3000).fit(sc.transform(Xtr), tr.y)
        s = lr.predict_proba(sc.transform(Xte))[:, 1]
        auc[nome_m] = (roc_auc_score(te.y, s), roc_auc_score(te.y[mens], s[mens]), roc_auc_score(te.y[esf_m], s[esf_m]))
    # objetivo sozinho entre os mensais (taxa da célula no treino como score)
    tr_m, te_m = tr[tr.mensal == 1], te[te.mensal == 1]
    taxa = tr_m.groupby(["familia", "evento"]).y.mean()
    s_obj = te_m.set_index(["familia", "evento"]).index.map(taxa).to_numpy(float)
    s_obj = np.where(np.isnan(s_obj), tr_m.y.mean(), s_obj)
    auc_obj_m = roc_auc_score(te_m.y, s_obj)

    # ---------- 4. campanha ----------
    up_c = uc.juntar_bracos(up)
    ps = up_c[up_c.pode_sair]
    e_fam = uc.efeito(ps, "saiu", ["familia"], ["contato"])
    e_ev = uc.efeito(ps, "saiu", ["evento"], ["contato"])
    lig = up_c[up_c.ja_desligada == 0]
    e_ev_des = uc.efeito(lig, "desligou", ["evento", "janela"], ["contato"])
    esf_m = ps[(ps.persona == "Esfriando") & (ps.plano == "mensal")]
    e_esf_ev = uc.efeito(esf_m, "saiu", ["evento"], ["contato"])
    # interação contato × evento, entre quem pode sair
    ps2 = ps.assign(contato=(ps.grupo == "contato").astype(int), ev=ps.evento.astype(int), y=ps.saiu.astype(int))
    r_int = smf.logit("y ~ contato * ev + C(persona) + C(plano)", data=ps2).fit(disp=0, cov_type="HC1")

    # ---------- 30/09: família × persona é diferente do acaso? ----------
    ct = pd.crosstab(p3.familia, p3.persona)
    chi2, p_chi, gl, _ = chi2_contingency(ct)
    v_cramer = np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1)))
    ct_ev = pd.crosstab(p3[p3.familia != SEM_TEXTO].persona, p3[p3.familia != SEM_TEXTO].objetivo_com_evento)
    chi2e, p_ev, _, _ = chi2_contingency(ct_ev)

    # ======================================================== relatório
    L.append("# O objetivo do onboarding muda a leitura da saída e da campanha? (passo 5)\n")
    L.append("> **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Gerado por `src/objetivo_saida_campanha.py`. Família e marca de "
             "evento dos passos 3 (régua do grupo + embeddings; decisões 55 e 56).\n")

    L.append("## 1. Contagens e conferências\n")
    L.append("| passo | linhas |\n|---|---|")
    for k, v in cont:
        L.append(f"| {k} | {n(v)} |")
    L.append(f"| ↳ com texto de conteúdo | {n(info['com_texto'])} |")
    L.append(f"| ↳ sem questionário (sem linha no onboarding) | {n(info['sem_questionario'])} |")
    L.append(f"| textos diferentes / novos (fora dos ativos de 30/09, embedding calculado agora) | "
             f"{n(info['textos'])} / {n(info['novos'])} |\n")
    L.append("- **Por que recalcular:** as famílias do passo 3 cobrem só os ativos em 30/09. Quem saiu antes "
             "não estaria lá, e a saída ficaria subestimada (viés de sobrevivência). Aqui toda conta do painel "
             "e da campanha recebe a família, com a mesma régua e o mesmo modelo.")
    L.append(f"- Nos ativos de 30/09, a família recalculada é igual à do passo 3 em **{pct(iguais_fam)}** das "
             f"contas, e a marca de evento em {pct(iguais_ev)}.")
    L.append(f"- Segmento de cada corte: K-means de referência refeito, igual ao salvo em {pct(iguais_seg, 2)} das contas.\n")

    L.append("## 2. Saída em 60 dias por família e por evento (30/06, uma linha por conta)\n")
    L += tabela_taxa(te, "familia", ORDEM)
    L.append("")
    L += tabela_taxa(com_txt, "evento_txt", ["com evento/prazo", "sem evento/prazo"])
    L.append("")
    L.append("Tempo de casa mediano (dias): " + "; ".join(f"{k} {n(int(v))}" for k, v in ten_ev.items()) +
             ". Quem cita evento não é mais antigo de casa (o que levantaria a suspeita de prazo já vencido); "
             "mesmo assim, o tempo de casa entra no controle da seção 3.\n")

    L.append("## 3. Controlando por persona, plano, janela do anual e tempo de casa\n")
    L.append("Regressão logística nos 3 cortes (30/04, 31/05, 30/06; "
             f"{n(len(dm))} linhas), erro-padrão agrupado por conta. Referência: {REF_FAM}. "
             "Razão de chances > 1 = sai mais que a referência, com o resto igual.\n")
    L.append("**Base toda**\n")
    L += tabela_or(res, termos)
    L.append(f"\nTeste conjunto (família + evento = 0): p = {'< 0,001' if wald.pvalue < 0.001 else g(float(wald.pvalue), 3)}.\n")
    L.append("**Só mensais** (sem janela do contrato; com treinos em 90 dias e recência também no controle)\n")
    L += tabela_or(res_m, termos)
    L.append(f"\nTeste conjunto: p = {'< 0,001' if wald_m.pvalue < 0.001 else g(float(wald_m.pvalue), 3)}.\n")

    L.append("## 4. Acrescenta previsão? (árvore A, teste fora do tempo em 30/06)\n")
    L.append("Mesma árvore A (profundidade 5, folha mínima 1% do treino), com e sem as colunas da família e do evento. "
             "A logística usa as mesmas variáveis da árvore A + a janela do anual, padronizadas; foi acrescentada "
             "depois de ver que a árvore rasa quase não usava o objetivo (importância abaixo de 1%).\n")
    L.append("| modelo | AUC base toda | AUC mensais | AUC Esfriando mensal |\n|---|---|---|---|")
    for k, (a1, a2, a3) in auc.items():
        L.append(f"| {k} | {g(a1, 3)} | {g(a2, 3)} | {g(a3, 3)} |")
    L.append(f"| só família + evento (taxa da célula no treino), mensais | — | {g(auc_obj_m, 3)} | — |\n")
    L.append(f"Importância das colunas do objetivo na árvore A + objetivo: {pct(imp_obj)} do total.\n")

    L.append("## 5. Campanha de 10/08: o efeito do contato muda com o objetivo?\n")
    L.append("Qualquer contato (3 braços somados) × controle; intenção de tratar; mesmas regras de "
             "`uplift_campanha.md` (células com menos de 150 por lado ficam marcadas).\n")
    L.append("**Saída, por família** (quem pode sair até 30/09)\n")
    L.append(uc.tabela(uc.fmt(e_fam, ["familia"])))
    L.append("\n**Saída, por evento** (quem pode sair até 30/09)\n")
    L.append(uc.tabela(uc.fmt(e_ev, ["evento"])))
    co = "contato:ev"
    L.append(f"\nInteração contato × evento (logit com persona e plano): razão de chances {g(float(np.exp(r_int.params[co])), 2)}, "
             f"p = {g(float(r_int.pvalues[co]), 3)}. p alto = o efeito do contato não muda com o evento.\n")
    L.append("**Desligamento da renovação, por evento e janela** (quem estava com ela ligada)\n")
    L.append(uc.tabela(uc.fmt(e_ev_des, ["evento", "janela"])))
    L.append("\n**Esfriando mensal (o grupo da ação), saída por evento**\n")
    L.append(uc.tabela(uc.fmt(e_esf_ev, ["evento"])))
    L.append("")

    L.append("## 6. Família × persona em 30/09: a diferença é maior que o acaso?\n")
    L.append(f"- Família × persona (inclui \"Sem texto\"): qui-quadrado p = {'< 0,001' if p_chi < 0.001 else g(p_chi, 3)}, "
             f"V de Cramér = {g(v_cramer, 3)} (0 = nenhuma associação; abaixo de 0,1 = fraca).")
    L.append(f"- Evento × persona (só quem tem texto): p = {'< 0,001' if p_ev < 0.001 else g(p_ev, 3)}.\n")

    L.append("## 7. Limites\n")
    L.append("- O objetivo é escrito no cadastro; o prazo pode já ter passado e não sabemos a data do evento.")
    L.append("- Campanha por push + e-mail, janela de 52 dias, células pequenas: ler só o que for coerente.")
    L.append("- A família vem de uma régua do grupo (decisão 55); o acerto do encaixe foi medido só no gabarito automático.")
    L.append("- Base: data room de 30/09/2026, que reproduz o case v1 (decisão 138).\n")
    L.append("---")
    L.append("Conferências: lê só `dados/processados/` (e `usuarios.csv`/treinos via `montar_painel`, sem alterar).")
    (SAIDAS / "objetivo_saida_campanha.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------- console ----------
    pd.set_option("display.width", 220)
    print(info, "iguais", iguais_fam, iguais_ev)
    print(te.groupby("familia").y.agg(["size", "mean"]).reindex(ORDEM).round(3))
    print(com_txt.groupby("evento_txt").agg(n=("y", "size"), saida=("y", "mean"), tenure=("tenure_dias", "median")).round(3))
    print(np.exp(res.params.filter(like="familia")).round(2).to_dict(), "evento", round(float(np.exp(res.params["evento[T.True]"])), 2),
          "p", round(float(res.pvalues["evento[T.True]"]), 4), "wald", float(wald.pvalue))
    print("mensais", np.exp(res_m.params.filter(like="familia")).round(2).to_dict(), "evento",
          round(float(np.exp(res_m.params["evento[T.True]"])), 2), "p", round(float(res_m.pvalues["evento[T.True]"]), 4),
          "wald", float(wald_m.pvalue))
    print("auc", {k: tuple(round(x, 3) for x in v) for k, v in auc.items()}, "obj só mensais", round(auc_obj_m, 3), "imp", round(imp_obj, 3))
    print(e_fam[["familia", "n controle", "n braço", "taxa controle", "taxa braço", "efeito", "lo", "hi"]].round(3).to_string())
    print(e_ev[["evento", "n controle", "n braço", "taxa controle", "taxa braço", "efeito", "lo", "hi"]].round(3).to_string())
    print("interacao", round(float(np.exp(r_int.params[co])), 2), round(float(r_int.pvalues[co]), 3))
    print(e_ev_des[["evento", "janela", "n controle", "n braço", "taxa controle", "taxa braço", "efeito", "lo", "hi"]].round(3).to_string())
    print(e_esf_ev[["evento", "n controle", "n braço", "taxa controle", "taxa braço", "efeito", "lo", "hi"]].round(3).to_string())
    print("chi2 fam x persona p", p_chi, "V", round(v_cramer, 3), "evento x persona p", p_ev)


if __name__ == "__main__":
    main()
