"""Bloco 1 de hipóteses sobre a subida do churn em 2026 (objetivo 2 do case).

H1  Reajuste do mensal (R$ 34,90 -> R$ 39,90 em 01/03/2026) empurrou a saída.
H2  Quem entrou com cupom de influenciador (R$ 239,90) sai na 1ª renovação anual a preço cheio.
H3  Coorte e ciclo: a subida vem de renovações anuais da base que cresceu em 2025 e de coortes
    de início de ano.
H4  Parte da saída é involuntária (cobrança recusada), e essa parte cresceu.
H10 O churn subiu porque a base mudou de composição (mix), não porque cada grupo piorou (taxa).

Duas partes:
  A) Série mensal jan/2025 a set/2026 reconstruída de eventos_assinatura (mesma regra do
     enunciado: perdas no mês / ativos no início do mês). Testa H1-H4 e H10.
  B) Variáveis por assinante em cada foto (31/05, 31/07, 30/09), para o modelo, com o
     cruzamento contra churn_60d nas fotos com rótulo.

Entradas: dados/brutos/{assinaturas,eventos_assinatura,pagamentos,usuarios}.csv
          dados/processados/base_assinantes_fotos.parquet (gerado por src/01)
Saídas:   dados/processados/features_bloco1.parquet
          saidas/bloco1_*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
BRUTOS = RAIZ / "dados" / "brutos"
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"
CORTE = pd.Timestamp("2026-09-30 23:59:59")
REAJUSTE = pd.Timestamp("2026-03-01")
MESES = pd.period_range("2025-01", "2026-09", freq="M")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def log(msg, n=None):
    print(f"{msg}: " + f"{n:,}".replace(",", ".") if n is not None else msg)


def para_brasilia(s: pd.Series) -> pd.Series:
    """Lojas gravam em UTC ('Z'); o site grava em horário de Brasília."""
    utc = s.str.endswith("Z")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[utc] = (pd.to_datetime(s[utc], utc=True)
                .dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None))
    out[~utc] = pd.to_datetime(s[~utc])
    return out


def valor_num(s: str) -> float:
    """'34.90' (lojas) ou 'R$ 34,90' (site) -> 34.9"""
    s = s.strip().replace("R$", "").strip()
    if "," in s:
        s = s.replace(".", "").replace(",", ".")
    return float(s)


def wilson(k, n, z=1.96):
    """Intervalo de confiança de 95% de Wilson para uma proporção."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    den = 1 + z**2 / n
    centro = (p + z**2 / (2 * n)) / den
    meia = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centro - meia, centro + meia


def taxa(df, por, alvo, n_min=30):
    g = df.groupby(por, observed=True)[alvo].agg(n="size", saidas="sum").reset_index()
    g["taxa"] = g.saidas / g.n
    g["ic_inf"], g["ic_sup"] = wilson(g.saidas, g.n)
    g.loc[g.n < n_min, ["ic_inf", "ic_sup"]] = np.nan
    return g


# =================================================================== leitura
ass = pd.read_csv(BRUTOS / "assinaturas.csv")
ev = pd.read_csv(BRUTOS / "eventos_assinatura.csv")
pag = pd.read_csv(BRUTOS / "pagamentos.csv", dtype={"valor": str})
usu = pd.read_csv(BRUTOS / "usuarios.csv", usecols=["user_id", "canal_aquisicao"])
log("assinaturas.csv", len(ass))
log("eventos_assinatura.csv", len(ev))
log("pagamentos.csv", len(pag))

ev["dt"] = para_brasilia(ev.data_hora)
n0 = len(ev)
ev = ev[ev.dt <= CORTE]
log("eventos depois do corte removidos", n0 - len(ev))

pag["dt"] = para_brasilia(pag.data_hora)
pag["v"] = pag.valor.map(valor_num)
log("pagamentos com valor no formato 'R$ 99,99' convertidos", int(pag.valor.str.contains("R\\$").sum()))
n0 = len(pag)
pag = pag[pag.dt <= CORTE]
log("pagamentos depois do corte removidos", n0 - len(pag))

n0 = len(ass)
ass = ass[ass.plano_atual != "cortesia"].copy()
log("assinaturas cortesia/interno removidas", n0 - len(ass))
assert not ass.user_id.duplicated().any(), "esperado: uma assinatura por conta"

ini = ev[ev.evento == "assinatura_iniciada"].groupby("user_id").dt.min()
fim = ev[ev.evento == "assinatura_expirada"].groupby("user_id").dt.min()
ass["ini"] = ass.user_id.map(ini).fillna(pd.to_datetime(ass.inicio))
ass["fim"] = ass.user_id.map(fim)
ass["canal_grupo"] = np.where(ass.canal_cobranca.isin(["app_store", "google_play"]), "loja", "site")
ass = ass.merge(usu, on="user_id", how="left")
log("assinaturas pagantes após junção com usuarios (sem perda)", len(ass))

# tipo de perda: motivo_fim é o motivo registrado no fim (não muda depois que a assinatura acaba)
TIPO_PERDA = {"renovacao_desligada": "voluntaria", "falha_pagamento": "involuntaria",
              "chargeback": "chargeback_reembolso", "reembolso": "chargeback_reembolso"}
ass["tipo_perda"] = ass.motivo_fim.map(TIPO_PERDA)
assert ass.loc[ass.fim.notna(), "tipo_perda"].notna().all()

# ------------------------------------------------ atributos vindos de pagamentos
aprov = pag[pag.status == "aprovado"].sort_values("dt")
primeira = aprov.groupby("user_id").v.first()
ass["entrou_com_cupom"] = (ass.user_id.map(primeira) == 239.90).astype(int)
# O log de pagamentos começa em 02/07/2024: para quem começou antes, a 1ª cobrança não está no
# arquivo e não dá para saber se entrou com cupom.
PAG_INICIO = pag.dt.min().normalize()
ass["cupom_sem_info"] = (ass.ini < PAG_INICIO).astype(int)
ass.loc[ass.cupom_sem_info == 1, "entrou_com_cupom"] = 0
log(f"assinaturas iniciadas antes do log de pagamentos ({PAG_INICIO:%d/%m/%Y}): cupom sem informação",
    int(ass.cupom_sem_info.sum()))
log("assinaturas cuja 1ª cobrança aprovada foi R$ 239,90 (cupom)", int(ass.entrou_com_cupom.sum()))
print(pd.crosstab(ass.canal_aquisicao, ass.entrou_com_cupom, margins=True))

pagou_349 = aprov[aprov.v == 34.90].groupby("user_id").dt.max()
pagou_399 = aprov[aprov.v == 39.90].groupby("user_id").dt.min()
ass["data_1o_399"] = ass.user_id.map(pagou_399)
ass["sofreu_reajuste"] = (ass.user_id.map(pagou_349).notna() & ass.data_1o_399.notna()).astype(int)
log("mensais que pagaram 34,90 e depois 39,90 (sofreram o reajuste)", int(ass.sofreu_reajuste.sum()))
log("  dos quais com 1ª cobrança de 39,90 antes de 01/03/2026 (esperado 0)",
    int((ass.sofreu_reajuste.eq(1) & (ass.data_1o_399 < REAJUSTE)).sum()))


# ======================================================= A) painel mensal
def painel_mes(m: pd.Period) -> pd.DataFrame:
    s, e = m.start_time, m.end_time
    b = ass[(ass.ini < s) & (ass.fim.isna() | (ass.fim >= s))].copy()
    b["mes"] = str(m)
    b["perdeu"] = (b.fim.notna() & (b.fim <= e)).astype(int)
    meses_casa = (m.year - b.ini.dt.year) * 12 + (m.month - b.ini.dt.month)  # 1 = mês seguinte ao início
    b["meses_casa"] = meses_casa
    anual = b.plano_atual == "anual"
    renova = anual & (meses_casa % 12 == 0) & (meses_casa > 0)
    b["fase"] = np.select(
        [~anual & (meses_casa <= 3), ~anual & (meses_casa <= 12), ~anual,
         renova & (meses_casa == 12), renova, anual],
        ["mensal_ate3m", "mensal_4a12m", "mensal_13m+",
         "anual_1a_renovacao", "anual_2a+_renovacao", "anual_fora_renovacao"], default="?")
    return b[["assinatura_id", "user_id", "mes", "plano_atual", "canal_grupo", "canal_aquisicao",
              "entrou_com_cupom", "sofreu_reajuste", "data_1o_399", "ini", "meses_casa", "fase",
              "perdeu", "tipo_perda"]]


painel = pd.concat([painel_mes(m) for m in MESES], ignore_index=True)
painel["ano"] = painel.mes.str[:4]
painel["mes_num"] = painel.mes.str[5:].astype(int)
log("\nlinhas assinante-mês no painel jan/25-set/26", len(painel))

serie = painel.groupby("mes").agg(ativos_inicio=("perdeu", "size"), perdas=("perdeu", "sum"))
serie["churn"] = serie.perdas / serie.ativos_inicio
print("\nSérie mensal (confere com o enunciado: jan/25 8.540 ativos; abr/26 1.154/14.237 = 8,1%)")
print(serie.assign(churn=serie.churn.map("{:.2%}".format)).to_string())
assert serie.loc["2025-01", "ativos_inicio"] == 8540
assert serie.loc["2026-04", "perdas"] == 1154 and serie.loc["2026-04", "ativos_inicio"] == 14237
print(f"média 2025: {serie.churn[:12].mean():.2%} | média jan-set/2026: {serie.churn[12:].mean():.2%}")

SAIDAS.mkdir(exist_ok=True)
seg_mes = painel.groupby(["mes", "plano_atual", "canal_grupo", "fase"]).agg(
    ativos_inicio=("perdeu", "size"), perdas=("perdeu", "sum")).reset_index()
seg_mes["churn"] = seg_mes.perdas / seg_mes.ativos_inicio
seg_mes.to_csv(SAIDAS / "bloco1_churn_mensal_segmentos.csv", index=False)


def churn_por(df, col):
    t = df.groupby(["mes", col]).perdeu.agg(["size", "sum"])
    return (t["sum"] / t["size"]).unstack(col)


# ------------------------------------------------------------- H1 reajuste
print("\n" + "=" * 70 + "\nH1 reajuste do mensal")
print("Churn mensal por plano:")
print(churn_por(painel, "plano_atual").map("{:.2%}".format).to_string())

men = painel[painel.plano_atual == "mensal"].copy()
men["periodo"] = np.where(men.mes_num <= 2, "jan-fev", "mar-set")
dd = men[men.mes_num <= 9].groupby(["ano", "periodo"]).perdeu.agg(["size", "sum"])
dd["churn"] = dd["sum"] / dd["size"]
print("\nMensal, jan-fev x mar-set, 2025 x 2026 (diferença-em-diferenças sazonal):")
print(dd.to_string())
did = ((dd.loc[("2026", "mar-set"), "churn"] - dd.loc[("2026", "jan-fev"), "churn"])
       - (dd.loc[("2025", "mar-set"), "churn"] - dd.loc[("2025", "jan-fev"), "churn"]))
print(f"DiD (pós - pré em 2026) - (pós - pré em 2025): {did:+.2%} p.p.")

an = painel[painel.plano_atual == "anual"].copy()
an["periodo"] = np.where(an.mes_num <= 2, "jan-fev", "mar-set")
dda = an[an.mes_num <= 9].groupby(["ano", "periodo"]).perdeu.agg(["size", "sum"])
dda["churn"] = dda["sum"] / dda["size"]
print("\nAnual (não teve reajuste), mesmo recorte, como comparação:")
print(dda.to_string())

# Mensais ativos em 01/03/2026 que entraram antes do reajuste: churn por mês, comparado a quem
# entrou já a R$ 39,90, na mesma faixa de tempo de casa.
m26 = men[(men.ano == "2026") & (men.meses_casa > 3)].copy()
m26["entrada"] = np.where(m26.ini < REAJUSTE, "entrou_a_34,90", "entrou_a_39,90")
h1_coorte = m26.groupby(["mes", "entrada"]).perdeu.agg(["size", "sum"])
h1_coorte["churn"] = h1_coorte["sum"] / h1_coorte["size"]
print("\nMensais com 4+ meses de casa em 2026, por preço de entrada:")
print(h1_coorte.unstack("entrada").to_string())

# perda no mês da 1ª cobrança de 39,90 (o momento em que o reajuste chega ao bolso)
exp = men[(men.ano == "2026") & (men.ini < REAJUSTE) & (men.mes_num.between(3, 5))].copy()
log("\nmensais pré-reajuste ativos no início de mar, abr ou mai/26 (assinante-mês)", len(exp))
h1_tab = exp.groupby("mes").perdeu.agg(["size", "sum"])
h1_tab["churn"] = h1_tab["sum"] / h1_tab["size"]
print(h1_tab.to_string())
ref = men[(men.ano == "2025") & (men.mes_num.between(3, 5))].groupby("mes").perdeu.agg(["size", "sum"])
ref["churn"] = ref["sum"] / ref["size"]
print("mesmo recorte em 2025 (sem reajuste):")
print(ref.to_string())
h1_out = pd.concat([dd.assign(plano="mensal"), dda.assign(plano="anual")]).reset_index()
h1_out.to_csv(SAIDAS / "bloco1_h1_reajuste.csv", index=False)

# --------------------------------------------- H2 cupom na 1ª renovação anual
print("\n" + "=" * 70 + "\nH2 cupom de influenciador na 1ª renovação anual")
a = ass[ass.plano_atual == "anual"].copy()
a["aniv1"] = a.ini + pd.DateOffset(years=1)
n0 = len(a)
# janela: aniversário entre 01/01/2025 e 31/08/2026 (30 dias de folga até o corte para a expiração
# aparecer); excluídas as reembolsadas/chargeback antes do aniversário
a = a[(a.aniv1 >= "2025-01-01") & (a.aniv1 <= CORTE - pd.Timedelta(days=30))]
log("anuais com 1º aniversário entre 01/01/2025 e 31/08/2026", len(a))
n1 = len(a)
a = a[a.fim.isna() | (a.fim >= a.aniv1 - pd.Timedelta(days=3))]
log("  removidas: terminaram antes do aniversário (reembolso/chargeback)", n1 - len(a))
n1 = len(a)
a = a[a.cupom_sem_info == 0]
log("  removidas: iniciadas antes do log de pagamentos (cupom sem informação)", n1 - len(a))
log("  anuais na análise da 1ª renovação", len(a))
a["saiu_1a_renov"] = (a.fim.notna() & (a.fim <= a.aniv1 + pd.Timedelta(days=30))).astype(int)
a["ano_aniv"] = a.aniv1.dt.year.astype(str)
a["grupo"] = np.select([a.entrou_com_cupom == 1, a.canal_aquisicao == "influenciador"],
                       ["cupom", "influenciador_sem_cupom"], "outros_canais")
h2 = taxa(a, ["grupo"], "saiu_1a_renov")
print(h2.to_string())
h2b = taxa(a, ["ano_aniv", "grupo"], "saiu_1a_renov")
print(h2b.to_string())
# 2ª renovação, para comparação
a2 = ass[ass.plano_atual == "anual"].copy()
a2["aniv2"] = a2.ini + pd.DateOffset(years=2)
a2 = a2[(a2.aniv2 >= "2024-08-01") & (a2.aniv2 <= CORTE - pd.Timedelta(days=30))]
a2 = a2[a2.fim.isna() | (a2.fim >= a2.aniv2 - pd.Timedelta(days=3))]
a2["saiu_2a_renov"] = (a2.fim.notna() & (a2.fim <= a2.aniv2 + pd.Timedelta(days=30))).astype(int)
print(f"saída na 2ª renovação anual (todos): {a2.saiu_2a_renov.mean():.1%} (n={len(a2)})")
pd.concat([h2.assign(recorte="todos"), h2b]).to_csv(SAIDAS / "bloco1_h2_cupom.csv", index=False)

# -------------------------------------------------------- H3 coorte e ciclo
print("\n" + "=" * 70 + "\nH3 coorte e ciclo")
exp_fase = painel.pivot_table(index="mes", columns="fase", values="perdeu", aggfunc="size").fillna(0)
perd_fase = painel.pivot_table(index="mes", columns="fase", values="perdeu", aggfunc="sum").fillna(0)
print("Perdas por fase (o que compõe cada mês):")
print(perd_fase.astype(int).assign(total=perd_fase.sum(axis=1).astype(int)).to_string())
print("\nAtivos no início do mês por fase:")
print(exp_fase.astype(int).to_string())
print("\nChurn por fase:")
print((perd_fase / exp_fase).map(lambda x: f"{x:.1%}" if pd.notna(x) else "").to_string())

# coorte de início de ano: mensais que começaram em jan-fev x resto, churn pelo mês de casa
men = painel[painel.plano_atual == "mensal"].copy()
men["coorte_jan_fev"] = np.where(men.ini.dt.month <= 2, "inicio_jan_fev", "inicio_outros_meses")
men["ano_inicio"] = men.ini.dt.year
h3c = men[men.meses_casa.between(1, 6) & men.ano_inicio.isin([2025, 2026])]
h3c = h3c.groupby(["ano_inicio", "coorte_jan_fev", "meses_casa"]).perdeu.agg(["size", "sum"])
h3c["churn"] = h3c["sum"] / h3c["size"]
print("\nMensais novos: churn por mês de casa, coorte jan-fev x outras:")
print(h3c["churn"].unstack("meses_casa").map("{:.1%}".format).to_string())
perd_fase.add_suffix("_perdas").join(exp_fase.add_suffix("_ativos")).to_csv(SAIDAS / "bloco1_h3_fases.csv")
h3c.reset_index().to_csv(SAIDAS / "bloco1_h3_coorte_jan_fev.csv", index=False)

# --------------------------------------------------- H4 perda involuntária
print("\n" + "=" * 70 + "\nH4 perda involuntária")
painel["tipo"] = painel.tipo_perda.where(painel.perdeu == 1, "ficou")
h4 = painel.groupby(["mes", "tipo"]).size().unstack("tipo").fillna(0)
ativos = h4.sum(axis=1)
h4_taxa = h4.drop(columns="ficou").div(ativos, axis=0)
print(h4_taxa.map("{:.2%}".format).to_string())
for ano, sl in [("2025", slice(0, 12)), ("jan-set/2026", slice(12, 21))]:
    print(f"média {ano}: " + ", ".join(f"{c} {h4_taxa[c].iloc[sl].mean():.2%}" for c in h4_taxa))
inv = painel[painel.perdeu == 1].groupby(["ano", "canal_grupo"]).tipo_perda.value_counts(normalize=True)
print("\nComposição das perdas por ano e canal:")
print(inv.unstack().map("{:.1%}".format).to_string())
h4_taxa.to_csv(SAIDAS / "bloco1_h4_tipo_perda.csv")

# --------------------------------------------------- H10 mix x taxa
print("\n" + "=" * 70 + "\nH10 mix x taxa")
SEG = ["plano_atual", "canal_grupo", "fase"]


def decompor(p0, p1, rotulo0, rotulo1):
    g0 = p0.groupby(SEG).perdeu.agg(n0="size", k0="sum")
    g1 = p1.groupby(SEG).perdeu.agg(n1="size", k1="sum")
    g = g0.join(g1, how="outer").fillna(0)
    g["w0"], g["w1"] = g.n0 / g.n0.sum(), g.n1 / g.n1.sum()
    g["r0"] = np.where(g.n0 > 0, g.k0 / g.n0.where(g.n0 > 0, 1), 0)
    g["r1"] = np.where(g.n1 > 0, g.k1 / g.n1.where(g.n1 > 0, 1), 0)
    # sem rótulo em um dos períodos: usa a taxa do outro (não acontece com estes segmentos)
    g["efeito_mix"] = (g.w1 - g.w0) * g.r0
    g["efeito_taxa"] = g.w0 * (g.r1 - g.r0)
    g["interacao"] = (g.w1 - g.w0) * (g.r1 - g.r0)
    c0, c1 = (g.w0 * g.r0).sum(), (g.w1 * g.r1).sum()
    print(f"\n{rotulo0} -> {rotulo1}: churn {c0:.2%} -> {c1:.2%} (Δ {c1 - c0:+.2%})")
    print(f"  efeito mix {g.efeito_mix.sum():+.2%} | efeito taxa {g.efeito_taxa.sum():+.2%} | "
          f"interação {g.interacao.sum():+.2%}")
    cols = ["n0", "w0", "r0", "n1", "w1", "r1", "efeito_mix", "efeito_taxa", "interacao"]
    out = g[cols].sort_values("efeito_taxa", key=abs, ascending=False)
    print(out.assign(**{c: out[c].map("{:.2%}".format) for c in cols if c not in ("n0", "n1")})
          .astype({"n0": int, "n1": int}).to_string())
    return g.assign(comparacao=f"{rotulo0} x {rotulo1}")


p25 = painel[(painel.ano == "2025") & (painel.mes_num <= 9)]
p26 = painel[painel.ano == "2026"]
dec = pd.concat([decompor(p25, p26, "jan-set/2025", "jan-set/2026"),
                 decompor(painel[painel.ano == "2025"], p26, "2025", "jan-set/2026")])
dec.reset_index().to_csv(SAIDAS / "bloco1_h10_mix_taxa.csv", index=False)


# ============================================== B) variáveis por foto (modelo)
print("\n" + "=" * 70 + "\nB) variáveis do Bloco 1 por foto")
base = pd.read_parquet(PROC / "base_assinantes_fotos.parquet",
                       columns=["assinatura_id", "user_id", "data_foto", "plano_atual",
                                "tempo_casa_meses", "dias_ate_renovacao", "churn_60d"])
log("linhas em base_assinantes_fotos.parquet", len(base))


def feats_foto(b: pd.DataFrame) -> pd.DataFrame:
    D = b.data_foto.iloc[0] + pd.Timedelta(hours=23, minutes=59, seconds=59)
    b = b.merge(ass[["user_id", "ini", "entrou_com_cupom", "cupom_sem_info"]], on="user_id", how="left")
    p = pag[pag.dt <= D]
    pa = p[p.status == "aprovado"]
    b["n_cobrancas_aprovadas"] = b.user_id.map(pa.groupby("user_id").size()).fillna(0).astype(int)
    p90 = p[p.dt > D - pd.Timedelta(days=90)]
    b["recusas_90d"] = b.user_id.map(p90[p90.status == "recusado"].groupby("user_id").size()
                                     ).fillna(0).astype(int)
    b["chargeback_estorno_hist"] = b.user_id.isin(
        p[p.status.isin(["chargeback", "estornado"])].user_id).astype(int)
    mensal = b.plano_atual == "mensal"
    b["mensal_pre_reajuste"] = (mensal & (b.ini < REAJUSTE)).astype(int)
    b["coorte_jan_fev"] = (b.ini.dt.month <= 2).astype(int)
    anos = (b.tempo_casa_meses // 12).astype(int)
    renova60 = ~mensal & (b.dias_ate_renovacao <= 60)
    b["momento_renovacao"] = np.select(
        [mensal, renova60 & (anos == 0), renova60], ["mensal", "anual_1a_renov_60d", "anual_2a+_renov_60d"],
        "anual_sem_renov_60d")
    b["cupom_renova_60d"] = (b.entrou_com_cupom.eq(1) & (b.momento_renovacao == "anual_1a_renov_60d")
                             ).astype(int)
    return b


fb = pd.concat([feats_foto(g) for _, g in base.groupby("data_foto")], ignore_index=True)
assert len(fb) == len(base)
log("linhas após criar variáveis (sem perda)", len(fb))
NOVAS = ["entrou_com_cupom", "cupom_sem_info", "mensal_pre_reajuste", "coorte_jan_fev", "momento_renovacao",
         "cupom_renova_60d", "n_cobrancas_aprovadas", "recusas_90d", "chargeback_estorno_hist"]
fb[["assinatura_id", "user_id", "data_foto"] + NOVAS].to_parquet(PROC / "features_bloco1.parquet",
                                                                 index=False)
log("linhas gravadas em features_bloco1.parquet", len(fb))

rot = fb[fb.churn_60d.notna()].copy()
rot["recusas_90d"] = rot.recusas_90d.clip(upper=2).astype(str).replace({"2": "2+"})
rot["n_cobrancas_aprovadas"] = pd.cut(rot.n_cobrancas_aprovadas, [-1, 1, 3, 6, 12, 999],
                                      labels=["0-1", "2-3", "4-6", "7-12", "13+"])
cruz = []
for v in NOVAS:
    t = taxa(rot, ["data_foto", v], "churn_60d").rename(columns={v: "valor"})
    t.insert(0, "variavel", v)
    t["valor"] = t.valor.astype(str)
    cruz.append(t)
# mensal_pre_reajuste só faz sentido entre mensais
t = taxa(rot[rot.plano_atual == "mensal"], ["data_foto", "mensal_pre_reajuste"], "churn_60d")
t = t.rename(columns={"mensal_pre_reajuste": "valor"}).assign(variavel="mensal_pre_reajuste (só mensais)")
cruz.append(t.assign(valor=t.valor.astype(str)))
cruz = pd.concat(cruz, ignore_index=True)
cruz["data_foto"] = cruz.data_foto.dt.strftime("%Y-%m-%d")
cruz.to_csv(SAIDAS / "bloco1_cruzamentos_fotos.csv", index=False)
print(cruz.assign(taxa=cruz.taxa.map("{:.1%}".format),
                  ic=cruz.apply(lambda r: f"[{r.ic_inf:.1%}, {r.ic_sup:.1%}]", axis=1))
      .drop(columns=["ic_inf", "ic_sup"]).to_string())
