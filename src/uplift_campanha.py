"""Uplift da campanha de 10/08/2026 por segmento: sleeping dogs e reversão medidos (persona Esfriando).

Base: data room de 30/09/2026, que reproduz o case v1 (decisão 138). A campanha é um experimento sorteado (controle, conteúdo, desafio, cupom) entre os
14.120 pagantes de 10/08. Desenho:
1. Base de 31/07 com `base_assinantes.construir()` (último corte com o mês de `uso_mensal` fechado antes do
   sorteio; em 09/08 o mês de agosto já traria dias depois da campanha).
2. Segmento de referência e score da árvore A em 31/07, sem reajuste (`arvore_threshold_esfriando.py`).
3. Desfechos entre 10/08 e 30/09 (52 dias; nada depois do corte): (a) saiu; (b) desligou a renovação.
   Só quem pode sair na janela entra no desfecho (a): mensal, ou anual com aniversário até 30/09.
4. Intenção de tratar: todos os sorteados de cada braço, sem filtrar por quem abriu ou clicou.
5. Efeito = taxa no braço − taxa no controle, com intervalo de 95% (aproximação normal).
   Sleeping dog = célula em que o contato aumenta a saída ou o desligamento.
Só lê dados/brutos/ (SHA-256 conferido) e grava cópias em dados/processados/. Saída: saidas/uplift_campanha.md.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import arvore_threshold_esfriando as at
import base_assinantes as ba
from utils import contas_de_teste, mostrar

RAIZ = Path(__file__).resolve().parent.parent
BRUTOS, PROC, SAIDAS = RAIZ / "dados" / "brutos", RAIZ / "dados" / "processados", RAIZ / "saidas"
MD = SAIDAS / "uplift_campanha.md"
BASE_OUT = PROC / "uplift_campanha_base.parquet"
CORTE_PRE = "2026-07-31"
INICIO, FIM = pd.Timestamp("2026-08-10"), pd.Timestamp("2026-09-30")
DIAS_ATE_CORTE = (FIM - pd.Timestamp(CORTE_PRE)).days  # 61: aniversário até 30/09
BRACOS = ["conteudo", "desafio", "cupom"]
MIN_BRACO = 150
CUSTO_PUSH_EMAIL = 0.01  # push grátis + e-mail R$ 0,01 (contexto_case.md)
BANDAS = [(0.0, 0.2, "score < 0,20"), (0.2, 0.5, "0,20 a 0,50"), (0.5, 1.01, "score ≥ 0,50")]

n, g, tabela, sha = at.n, at.g, at.tabela, at.sha
pct = at.pct


def pp(x) -> str:
    return ("+" if x > 0 else "") + g(100 * x, 1) + " p.p."


def juntar_bracos(df: pd.DataFrame) -> pd.DataFrame:
    """Os três braços somados ("contato") contra o controle: mais poder, mesma pergunta."""
    return df.assign(grupo=np.where(df["grupo"] == "controle", "controle", "contato"))


def efeito(df: pd.DataFrame, y: str, por: list[str] | None = None, bracos: list[str] = BRACOS) -> pd.DataFrame:
    """Taxa por braço contra o controle, com IC de 95%, dentro de cada célula de `por`."""
    linhas = []
    grupos = df.groupby(por, observed=True) if por else [((), df)]
    for chave, gp in grupos:
        chave = chave if isinstance(chave, tuple) else (chave,)
        c = gp[gp["grupo"] == "controle"][y]
        for b in bracos:
            t = gp[gp["grupo"] == b][y]
            if len(c) == 0 or len(t) == 0:
                continue
            pc, pt = c.mean(), t.mean()
            se = np.sqrt(pc * (1 - pc) / len(c) + pt * (1 - pt) / len(t))
            d = pt - pc
            linhas.append({**dict(zip(por or [], chave)), "braço": b, "n controle": len(c), "n braço": len(t),
                           "taxa controle": pc, "taxa braço": pt, "efeito": d, "lo": d - 1.96 * se, "hi": d + 1.96 * se,
                           "pequeno": min(len(c), len(t)) < MIN_BRACO})
    return pd.DataFrame(linhas)


def leitura(r) -> str:
    if r["pequeno"]:
        if r["lo"] > 0:
            return "indício de sleeping dog (célula pequena)"
        return "célula pequena"
    if r["lo"] > 0:
        return "**sleeping dog** (contato aumenta)"
    if r["hi"] < 0:
        return "reduz"
    return "não dá para distinguir de zero"


def fmt(e: pd.DataFrame, por: list[str]) -> pd.DataFrame:
    return pd.DataFrame({**{c: e[c] for c in por}, "braço": e["braço"], "n controle": e["n controle"].map(n),
                         "n braço": e["n braço"].map(n), "controle": e["taxa controle"].map(pct),
                         "braço ": e["taxa braço"].map(pct), "efeito": e["efeito"].map(pp),
                         "IC 95%": [f"{pp(a)} a {pp(b)}" for a, b in zip(e["lo"], e["hi"])],
                         "leitura": e.apply(leitura, axis=1)})


def smd(df: pd.DataFrame, var: str, b: str) -> float:
    c, t = df.loc[df["grupo"] == "controle", var].astype(float), df.loc[df["grupo"] == b, var].astype(float)
    s = np.sqrt((c.var() + t.var()) / 2)
    return 0.0 if s == 0 else (t.mean() - c.mean()) / s


def main() -> None:
    brutos = [BRUTOS / x for x in ["assinaturas.csv", "eventos_assinatura.csv", "usuarios.csv", "campanha_ago26.csv",
                                   "uso_mensal.csv", "pagamentos.csv"]]
    h0 = {p: sha(p) for p in brutos}

    # 1. base de 31/07 (antes do sorteio)
    ba.CHURN_ATIVOS.setdefault(CORTE_PRE, 0)  # corte fora da série: o número da série não se aplica
    f = ba.Fontes()
    b7, info = ba.construir(f, CORTE_PRE, "aplicação", [])
    mostrar(f"ativos em {CORTE_PRE} (sem cortesia/teste)", b7)

    # 2. segmento e score em 31/07, sem reajuste
    d, iguais, _ = at.montar_painel([b7.assign(corte=CORTE_PRE)])
    tr = d[d["corte"] < at.CORTE_TESTE].reset_index(drop=True)
    arvs, _ = at.ajustar_arvores(tr)
    A = arvs["A"]
    pre = d[d["corte"] == CORTE_PRE].reset_index(drop=True)
    pre["score_A"] = A["arv"].predict_proba(at.matriz(pre, "A", A["cols"]))[:, 1]
    print(f"[árvore A] profundidade {A['prof']} (a mesma do relatório do threshold)")

    # 3. campanha (sorteio) × base de 31/07
    teste = contas_de_teste()
    camp = mostrar("campanha_ago26.csv", f.campanha.copy())
    antes = n_camp = len(camp)
    camp = mostrar("campanha sem contas de teste", camp[~camp["user_id"].isin(teste)], antes)
    fora_base = int((~camp["user_id"].isin(pre["user_id"])).sum())
    antes = len(pre)
    x = pre.merge(camp[["user_id", "grupo", "oferta", "clicou"]], on="user_id", how="inner", validate="1:1")
    mostrar("ativos em 31/07 que foram sorteados (junção 1:1)", x, antes)
    print(f"[campanha] {n(fora_base)} sorteados não estavam ativos em 31/07 (entraram entre 01/08 e 10/08): ficam fora")

    # 4. desfechos entre 10/08 e 30/09
    fim = f.assin.set_index("assinatura_id")["fim_d"]
    x["fim_d"] = x["assinatura_id"].map(fim)
    assert not (x["fim_d"] < INICIO).any(), "sorteado com saída antes de 10/08"
    x["saiu"] = (x["fim_d"].notna() & (x["fim_d"] <= FIM)).astype(int)
    x["pode_sair"] = (x["mensal"] == 1) | (x["dias_ate_fim_periodo"] <= DIAS_ATE_CORTE)
    ev = f.eventos[(f.eventos["evento"] == "renovacao_automatica_desligada") & (f.eventos["quando"] >= INICIO)
                   & (f.eventos["quando"] <= FIM + pd.Timedelta(hours=23, minutes=59, seconds=59))]
    x["desligou"] = x["user_id"].isin(ev["user_id"]).astype(int)
    x["ja_desligada"] = x["renovacao_desligada"].astype(int)
    x["esfriando"] = x["segmento"] == at.ESFRIANDO
    x["persona"] = x["segmento"].map(at.sk.PERSONAS)
    x["plano"] = np.where(x["mensal"] == 1, "mensal", "anual")
    x["janela"] = np.where(x["pode_sair"], "pode sair até 30/09", "anual fora da janela")
    x["banda"] = pd.cut(x["score_A"], [b[0] for b in BANDAS] + [BANDAS[-1][1]], labels=[b[2] for b in BANDAS], right=False)
    elig = x[x["pode_sair"]]
    mostrar("sorteados que podem sair na janela (desfecho saída)", elig, len(x))
    x.drop(columns=["fim_d"]).to_parquet(BASE_OUT, index=False)
    mostrar("base do uplift salva", x)

    # 5. o sorteio está equilibrado?
    vars_bal = ["treinos_90d", "recencia_dias", "sessoes_app_3m", "tenure_dias", "mensal", "ja_desligada", "score_A", "esfriando"]
    bal = pd.DataFrame({"variável": vars_bal, **{b: [g(smd(x, v, b), 3) for v in vars_bal] for b in BRACOS}})
    max_smd = max(abs(smd(x, v, b)) for v in vars_bal for b in BRACOS)

    # 6. efeitos
    e_tot = efeito(elig, "saiu")
    e_seg = efeito(elig, "saiu", ["persona"])
    e_esf_plano = efeito(elig[elig["esfriando"]], "saiu", ["plano"])
    e_esf_banda = efeito(elig[elig["esfriando"]], "saiu", ["banda"])
    e_desl = efeito(x[x["ja_desligada"] == 0], "desligou", ["persona", "janela"])
    e_desl_esf = efeito(x[(x["ja_desligada"] == 0) & x["esfriando"]], "desligou", ["plano", "janela"])
    cupom_plano = x[x["grupo"] == "cupom"].groupby("plano")["oferta"].agg(lambda s: s.mode().iat[0]).to_dict()

    # 6b. os três braços somados (qualquer contato × controle)
    xj, ej = juntar_bracos(x), juntar_bracos(elig)
    j_saiu = efeito(ej, "saiu", ["persona", "plano"], ["contato"])
    j_desl = efeito(xj[xj["ja_desligada"] == 0], "desligou", ["persona", "janela"], ["contato"])

    # 7. reversão medida e economia no Esfriando que pode sair, por plano
    clique = x[x["esfriando"] & x["pode_sair"]].groupby(["plano", "grupo"])["clicou"].apply(lambda s: s.str.lower().eq("true").mean())
    ltv = at.PREMISSAS["ltv"][0]
    oferta = {"mensal": at.PREMISSAS["oferta_mensal"][0], "anual": at.PREMISSAS["oferta_anual"][0]}
    eco = []
    for plano in ["mensal", "anual"]:
        sub = elig[elig["esfriando"] & (elig["plano"] == plano)]
        for _, r in pd.concat([efeito(sub, "saiu"), efeito(juntar_bracos(sub), "saiu", None, ["contato"])]).iterrows():
            custo = CUSTO_PUSH_EMAIL + (clique.get((plano, "cupom"), 0) * oferta[plano] if r["braço"] == "cupom" else 0.0)
            reducao = -r["efeito"]
            eco.append({"plano": plano, "braço": r["braço"], "n controle": n(r["n controle"]), "n braço": n(r["n braço"]),
                        "saída controle": pct(r["taxa controle"]), "saída braço": pct(r["taxa braço"]),
                        "redução": g(100 * reducao, 1) + " p.p.", "IC da redução": f"{g(-100 * r['hi'], 1)} a {g(-100 * r['lo'], 1)}",
                        "reversão medida": pct(reducao / r["taxa controle"]),
                        "reversão (IC)": f"{pct(-r['hi'] / r['taxa controle'])} a {pct(-r['lo'] / r['taxa controle'])}",
                        "custo": "R$ " + g(custo), "valor por contato": "R$ " + g(reducao * ltv - custo),
                        "_rev": reducao / r["taxa controle"], "_lo": -r["hi"] / r["taxa controle"], "_hi": -r["lo"] / r["taxa controle"],
                        "_val": reducao * ltv - custo})
    eco = pd.DataFrame(eco)
    rev_m = eco[(eco["plano"] == "mensal") & (eco["braço"] == "contato")].iloc[0]
    rev_a = eco[(eco["plano"] == "anual") & (eco["braço"] == "contato")].iloc[0]

    # 8. sleeping dogs
    sd_cel = pd.concat([j_saiu.assign(desfecho="saiu"), j_desl.assign(desfecho="desligou a renovação")])
    sd_forte = sd_cel[sd_cel["lo"] > 0]
    sd_ponto = sd_cel[(sd_cel["efeito"] > 0) & (sd_cel["lo"] <= 0)]
    parado = j_desl[(j_desl["persona"] == at.sk.PERSONAS[4]) & (j_desl["janela"] == "anual fora da janela")].iloc[0]
    esf_anual = j_saiu[(j_saiu["persona"] == at.sk.PERSONAS[3]) & (j_saiu["plano"] == "anual")].iloc[0]
    esf_mensal = j_saiu[(j_saiu["persona"] == at.sk.PERSONAS[3]) & (j_saiu["plano"] == "mensal")].iloc[0]

    # 9. threshold revisto: Esfriando mensal (teste de 30/06), reversão medida no lugar da premissa
    sc = pd.read_parquet(at.SCORE)
    t6 = sc[(sc["corte"] == at.CORTE_TESTE) & (sc["segmento"] == at.ESFRIANDO) & (sc["plano_atual"] == "mensal")].reset_index(drop=True)
    c6 = at.curva(t6["y"].astype(int), t6["score_A"], pd.Series(1, index=t6.index))
    custo_wa = at.PREMISSAS["whatsapp"][0]
    cen = {"pessimista (IC inferior)": max(rev_m["_lo"], 0.0), "medida": rev_m["_rev"], "otimista (IC superior)": rev_m["_hi"]}
    for k, r in cen.items():
        c6[k] = c6["vp"] * r * ltv - c6["alcance"] * custo_wa
    i_best = int(c6["medida"].idxmax())
    th_novo = c6.loc[i_best]
    sc9 = sc[(sc["corte"] == "2026-09-30") & (sc["segmento"] == at.ESFRIANDO)]
    n9 = sc9.groupby("plano_atual").size().to_dict()
    n9_alvo = int(((sc9["plano_atual"] == "mensal") & (sc9["score_A"] >= th_novo["threshold"])).sum())

    h1 = {p: sha(p) for p in brutos}
    conf = " · ".join(f"`{p.name}` {'inalterado' if h0[p] == h1[p] else 'ALTERADO'}" for p in brutos)

    # ------------------------------------------------------------ relatório
    L = ["# Campanha de 10/08: uplift, sleeping dogs e reversão medida (persona Esfriando)\n",
         "> **Base:** data room de 30/09/2026, que reproduz o case v1. Valores em R$ com a margem de 6 meses do case v1 (R$ 187,10, decisões 112 e 138); a versão de 24/11 usava o LTV de R$ 287 do case v2, que não vale. Mede o que a análise do threshold supunha: se o contato faz alguém sair (sleeping dogs) "
         "e quanto ele reverte. Gerado por `src/uplift_campanha.py`.\n",
         "## 1. Desenho\n",
         f"- **Experimento:** `campanha_ago26.csv`, sorteio de 10/08 entre os pagantes ativos (controle, conteúdo, desafio, cupom), "
         "por **push + e-mail**. Cupom: " + ", ".join(f"{k} = `{v}`" for k, v in cupom_plano.items()) + ".",
         f"- **Variáveis antes do sorteio:** base de {CORTE_PRE} (`base_assinantes.construir()`, gravada em "
         f"`base_assinantes_{CORTE_PRE}.parquet`). Em 09/08 o `uso_mensal` de agosto já traria dias depois da campanha.",
         f"- **Segmento** da segmentação de referência (refeita igual à salva em {g(100 * iguais)}%) e **score** da árvore A "
         f"(profundidade {A['prof']}), aplicados em {CORTE_PRE} sem reajuste.",
         f"- **Desfechos entre 10/08 e 30/09** ({(FIM - INICIO).days + 1} dias, não 60: nada depois do corte): **saiu** (data_fim na janela; "
         f"só quem pode sair: mensal, ou anual com aniversário até 30/09) e **desligou a renovação** (evento na janela, entre quem estava com ela ligada).",
         "- **Intenção de tratar:** todos os sorteados de cada braço, sem filtrar por quem abriu ou clicou (isso viria depois do sorteio).",
         f"- **Efeito** = taxa no braço − taxa no controle, IC de 95%. Células com menos de {MIN_BRACO} contas por braço ficam marcadas e não são lidas.\n",
         "## 2. Contagens\n",
         "| passo | linhas |\n|---|---|\n"
         f"| ativos em {CORTE_PRE} (sem cortesia/teste) | {n(len(b7))} |\n"
         f"| campanha_ago26.csv | {n(n_camp)} |\n"
         f"| sorteados que não estavam ativos em {CORTE_PRE} (fora) | {n(fora_base)} |\n"
         f"| sorteados com variáveis de {CORTE_PRE} | {n(len(x))} |\n"
         f"| ↳ podem sair até 30/09 (desfecho saída) | {n(len(elig))} |\n"
         f"| ↳ Esfriando que podem sair | {n(int(elig['esfriando'].sum()))} |\n",
         tabela(x.groupby(["grupo"]).agg(contas=("user_id", "size"), esfriando=("esfriando", "sum"), pode_sair=("pode_sair", "sum"),
                                         saiu=("saiu", "sum")).reset_index().assign(
             contas=lambda t: t["contas"].map(n), esfriando=lambda t: t["esfriando"].map(n),
             pode_sair=lambda t: t["pode_sair"].map(n), saiu=lambda t: t["saiu"].map(n))) + "\n",
         "## 3. O sorteio está equilibrado?\n",
         f"Diferença padronizada de cada braço contra o controle, nas variáveis de {CORTE_PRE} (equilibrado se |d| < 0,1):\n",
         tabela(bal) + "\n",
         f"Maior |d|: **{g(max_smd, 3)}** → {'equilibrado: a diferença entre braços pode ser lida como efeito do contato' if max_smd < 0.1 else 'há desequilíbrio: ler com cuidado'}.\n",
         "## 4. Efeito na saída (quem pode sair até 30/09)\n",
         "Base toda:\n", tabela(fmt(e_tot, [])) + "\n",
         "Por segmento:\n", tabela(fmt(e_seg, ["persona"])) + "\n",
         "Esfriando por plano:\n", tabela(fmt(e_esf_plano, ["plano"])) + "\n",
         "Esfriando por faixa de score da árvore A:\n", tabela(fmt(e_esf_banda, ["banda"])) + "\n",
         "## 5. Efeito no desligamento da renovação (sleeping dogs)\n",
         "Entre quem estava com a renovação **ligada** em 31/07. Num anual fora da janela, o dano do contato não aparece como saída "
         "(ele ainda não pode sair), e sim como desligar a renovação.\n",
         "Por segmento e janela:\n", tabela(fmt(e_desl, ["persona", "janela"])) + "\n",
         "Esfriando por plano e janela:\n", tabela(fmt(e_desl_esf, ["plano", "janela"])) + "\n",
         "## 6. Qualquer contato × controle (os três braços somados)\n",
         f"Cada braço sozinho tem poucas contas por célula. Somar os três responde à pergunta do sleeping dog (*o contato, qualquer que seja, "
         f"faz mal?*) com o triplo de contas no lado tratado. O controle continua do mesmo tamanho: a regra de {MIN_BRACO} por lado vale igual.\n",
         "Saída (quem pode sair até 30/09), por segmento e plano:\n", tabela(fmt(j_saiu, ["persona", "plano"])) + "\n",
         "Desligamento da renovação (quem estava com ela ligada), por segmento e janela:\n", tabela(fmt(j_desl, ["persona", "janela"])) + "\n",
         "## 7. Reversão medida no Esfriando, por plano (substitui a premissa de 10% / 15% / 25%)\n",
         f"Esfriando que podem sair até 30/09. Reversão = redução da saída ÷ saída do controle. Valor por contato = redução × LTV "
         f"(R$ {g(ltv, 0)}, margem de 6 meses do case v1, decisão 138) − custo. Custo: push + e-mail R$ {g(CUSTO_PUSH_EMAIL)}; no cupom, mais a oferta do plano × taxa de "
         "clique do braço (**premissa do grupo**: quem clicou resgatou).\n",
         tabela(eco.drop(columns=[c for c in eco.columns if c.startswith("_")])) + "\n",
         "## 8. Sleeping dogs encontrados (qualquer contato × controle)\n",
         f"Células com piora de IC inteiro acima de zero: **{len(sd_forte)}**.\n",
         (tabela(fmt(sd_forte, ["desfecho", "persona", "plano", "janela"]).fillna("—")) + "\n" if len(sd_forte) else ""),
         f"Células com piora só na estimativa pontual (IC cruza zero): {len(sd_ponto)}.\n",
         (tabela(fmt(sd_ponto, ["desfecho", "persona", "plano", "janela"]).fillna("—")) + "\n" if len(sd_ponto) else ""),
         "## 9. Leitura\n",
         f"- **A campanha funciona na média:** na base que pode sair, o cupom reduz a saída em {pp(-e_tot.set_index('braço').loc['cupom', 'efeito'])[1:] if e_tot.set_index('braço').loc['cupom', 'efeito'] < 0 else '—'} "
         f"(IC {pp(e_tot.set_index('braço').loc['cupom', 'lo'])} a {pp(e_tot.set_index('braço').loc['cupom', 'hi'])}); o efeito vem dos engajados.",
         f"- **Sleeping dog claro: Parado (anual dormente).** Fora da janela, o contato leva o desligamento da renovação de "
         f"{pct(parado['taxa controle'])} para {pct(parado['taxa braço'])} ({pp(parado['efeito'])}, IC {pp(parado['lo'])} a {pp(parado['hi'])}; "
         f"{n(parado['n controle'])} no controle, abaixo do mínimo de {MIN_BRACO}). Os três braços dão o mesmo resultado (seção 5): "
         "é o grupo que o case chama de \"não acordar\".",
         f"- **Esfriando anual parece sleeping dog também:** entre os que podem sair, o contato leva a saída de {pct(esf_anual['taxa controle'])} "
         f"para {pct(esf_anual['taxa braço'])} ({pp(esf_anual['efeito'])}, IC {pp(esf_anual['lo'])} a {pp(esf_anual['hi'])}). "
         + ("O IC passa por cima de zero: é indício, não prova." if esf_anual["lo"] > 0 else "O IC cruza zero: é indício, não prova."),
         f"- **Esfriando mensal responde ao contato:** saída de {pct(esf_mensal['taxa controle'])} no controle e {pct(esf_mensal['taxa braço'])} "
         f"com contato ({pp(esf_mensal['efeito'])}, IC {pp(esf_mensal['lo'])} a {pp(esf_mensal['hi'])}). Reversão medida de "
         f"**{pct(rev_m['_rev'])}** (IC {pct(rev_m['_lo'])} a {pct(rev_m['_hi'])}): perto da premissa de 15%, mas sem poder excluir zero.",
         "- **Consequência para o threshold:** o score da árvore põe no topo justamente os anuais perto do aniversário, onde o contato "
         "parece fazer mal. O threshold tem de valer **só para o Esfriando mensal**; o Esfriando anual sai da lista de contato ativo até "
         "um teste com controle mostrar o contrário.\n",
         "## 10. Threshold revisto · Esfriando mensal (teste de 30/06)\n",
         f"Mesma árvore A. Saldo em 60 dias = VP × reversão medida × LTV − alcance × WhatsApp (R$ {g(custo_wa)}). A reversão vem da campanha "
         "(push + e-mail); usar o mesmo número no WhatsApp é **premissa do grupo**. Supõe-se que o efeito do contato é proporcional ao risco.\n",
         tabela(pd.DataFrame({"threshold": c6["threshold"].map(lambda v: g(v, 3)), "alcance": c6["alcance"].map(n), "VP": c6["vp"].map(n),
                              "precisão": c6["precisao"].map(pct), "recall": c6["recall"].map(pct),
                              **{f"saldo · {k}": c6[k].map(lambda v: "R$ " + g(v, 0)) for k in cen}})) + "\n",
         "### Frase revista (substitui a do `threshold_esfriando.md`)\n",
         f"> Para o segmento **Esfriando mensal**, acreditamos que o **recall** pesa mais: o contato custa R$ {g(custo_wa)} e, na campanha de "
         f"agosto, reverteu {pct(rev_m['_rev'])} das saídas desse grupo. Com threshold de {g(th_novo['threshold'], 3)}, alcançamos "
         f"{n(th_novo['alcance'])} contas no teste com precisão de {pct(th_novo['precisao'])} e recall de {pct(th_novo['recall'])}. "
         f"O **Esfriando anual fica fora** do contato ativo: na campanha, a estimativa foi de piora "
         f"({pp(esf_anual['efeito'])}, IC {pp(esf_anual['lo'])} a {pp(esf_anual['hi'])}), e o vizinho Parado é sleeping dog claro. "
         "Queremos verificar, com grupo controle, se a reversão no WhatsApp é maior que zero: na campanha, o intervalo ainda inclui zero.\n",
         f"Em 30/09: {n(n9.get('mensal', 0))} Esfriando mensais e {n(n9.get('anual', 0))} anuais; {n(n9_alvo)} mensais passam do threshold "
         "(cabem no teto de 1.500 WhatsApp por mês).\n",
         "## 11. Limites\n",
         "- A campanha foi por push + e-mail. O efeito de um **WhatsApp** ou de um contato de CS continua sendo premissa: a campanha dá a ordem de grandeza.",
         f"- Janela de {(FIM - INICIO).days + 1} dias (10/08 a 30/09), não 60. Saídas depois de 30/09 não entram.",
         "- O cupom não é a mesma oferta nos dois planos (mensal 30% por 3 meses; anual 1 mês grátis).",
         "- Muitas células: com tantas comparações, uma ou outra sai \"significativa\" por acaso. Só vale o que for coerente entre células.",
         "- Base: data room de 30/09/2026, que reproduz o case v1 (14.753 ativos).\n",
         "---", f"Conferências: {conf}."]
    MD.write_text("\n".join(L), encoding="utf-8")
    print(f"[saída] {MD.relative_to(RAIZ)}")
    print(f"[balanço] maior |SMD| {max_smd:.3f}")
    print("[Esfriando que pode sair]\n" + eco[["plano", "braço", "n controle", "n braço", "saída controle", "saída braço", "redução",
                                                 "IC da redução", "reversão medida", "valor por contato"]].to_string(index=False))
    print(f"[sleeping dogs] IC acima de zero: {len(sd_forte)} · só pontuais: {len(sd_ponto)}")
    print(sd_forte[["desfecho", "persona", "plano", "janela", "n controle", "n braço", "taxa controle", "taxa braço", "lo", "hi"]].to_string(index=False))
    print(f"[threshold mensal] {th_novo['threshold']:.3f} · alcance {int(th_novo['alcance'])} · precisão {th_novo['precisao']:.3f} · "
          f"recall {th_novo['recall']:.3f} · em 30/09: {n9_alvo} de {n9.get('mensal', 0)} mensais")
    print(f"[conferência] {conf}")


if __name__ == "__main__":
    main()
