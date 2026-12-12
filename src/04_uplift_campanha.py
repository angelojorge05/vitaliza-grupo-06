"""Uplift da campanha de 10/08/2026 por mensagem e persona.

Desfecho principal: assinatura expirada entre o envio (10/08 10:00) e o corte (30/09 23:59:59),
51 dias. Desfecho antecipado: renovação automática desligada no mesmo período.
Persona e risco vêm da foto de 31/07 (antes do envio); o risco é do modelo escolhido em src/03, treinado só em 31/05.
Uplift = saída do controle − saída do grupo contatado (positivo = a mensagem segurou gente).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
BRUTOS = RAIZ / "dados" / "brutos"
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"
ENVIO = pd.Timestamp("2026-08-10 10:00:00")
CORTE = pd.Timestamp("2026-09-30 23:59:59")
MSGS = ["desafio", "cupom", "conteudo"]

# premissas de valor (seção 03 do enunciado + horizonte declarado aqui)
CUSTO_SERVIR = 4.20
HORIZONTE_MESES = 6  # meses de margem contados para cada assinante retido
CUSTO_CUPOM = {"mensal": 35.91, "anual": 25.00}
CUSTO_ENVIO = 0.01  # e-mail; push tem custo desprezível


def log(msg, n):
    print(f"{msg}: {n:,}".replace(",", "."))


def para_brasilia(s):
    utc = s.str.endswith("Z")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[utc] = pd.to_datetime(s[utc], utc=True).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)
    out[~utc] = pd.to_datetime(s[~utc])
    return out


# ------------------------------------------------------------ montagem
camp = pd.read_csv(BRUTOS / "campanha_ago26.csv")
log("campanha_ago26.csv", len(camp))
ev = pd.read_csv(BRUTOS / "eventos_assinatura.csv")
ev["dt"] = para_brasilia(ev.data_hora)
ass = pd.read_csv(BRUTOS / "assinaturas.csv", usecols=["user_id", "plano_atual", "canal_cobranca"])

fim = ev[ev.evento == "assinatura_expirada"].groupby("user_id").dt.min()
jan = ev[(ev.dt > ENVIO) & (ev.dt <= CORTE)]
desl = set(jan.loc[jan.evento == "renovacao_automatica_desligada", "user_id"])

d = camp[["user_id", "grupo", "clicou"]].merge(ass, on="user_id", how="left")
assert len(d) == len(camp)
d["fim_dt"] = d.user_id.map(fim)
ja_saiu = d.fim_dt.notna() & (d.fim_dt <= ENVIO)
log("sorteados que já tinham expirado antes do envio (mantidos, saída = 0)", int(ja_saiu.sum()))
d["saiu"] = (d.fim_dt > ENVIO) & (d.fim_dt <= CORTE)
d["saiu"] = d.saiu.astype(int)
d["desligou"] = d.user_id.isin(desl).astype(int)
log("saíram entre 10/08 e 30/09", int(d.saiu.sum()))
log("desligaram a renovação entre 10/08 e 30/09", int(d.desligou.sum()))

base = pd.read_parquet(PROC / "base_assinantes_fotos.parquet")
b31 = base[base.data_foto == "2026-07-31"][["user_id", "tempo_casa_meses", "renov_desligada",
                                              "receita_liq_mes", "dias_ate_renovacao"]]
risco = pd.read_parquet(PROC / "risco_31jul_fora_amostra.parquet")
n0 = len(d)
d = d.merge(b31, on="user_id", how="left").merge(risco[["user_id", "persona", "p_risco"]], on="user_id", how="left")
assert len(d) == n0
sem_foto = d.persona.isna()
log("sorteados sem foto em 31/07 (assinaram entre 01/08 e 10/08)", int(sem_foto.sum()))
d["persona"] = d.persona.fillna("Assinou em ago (sem foto)")
TAXA = {"app_store": 0.15, "google_play": 0.15, "web_cartao": 0.035, "web_pix": 0.0099}
PRECO = {"mensal": 39.90, "anual": 299.90 / 12}
falta = d.receita_liq_mes.isna()
d.loc[falta, "receita_liq_mes"] = [PRECO[p] * (1 - TAXA[c]) for p, c in
                                   zip(d.loc[falta, "plano_atual"], d.loc[falta, "canal_cobranca"])]
d["faixa_risco"] = pd.cut(d.p_risco, [0, 0.05, 0.15, 0.40, 1.0],
                          labels=["baixo (<5%)", "médio (5–15%)", "alto (15–40%)", "muito alto (>40%)"])

# ------------------------------------------------------------ 1. o sorteio
bal = d.groupby("grupo").agg(
    n=("user_id", "size"), pct_anual=("plano_atual", lambda s: (s == "anual").mean()),
    pct_loja=("canal_cobranca", lambda s: s.isin(["app_store", "google_play"]).mean()),
    casa_media=("tempo_casa_meses", "mean"), renov_off_31jul=("renov_desligada", "mean"),
    risco_previsto=("p_risco", "mean"))
for p in sorted(d.persona.unique()):
    bal["pct_" + p] = d.groupby("grupo").persona.apply(lambda s: (s == p).mean())
print("\n=== Conferência do sorteio (variáveis de antes do envio)")
print(bal.round(3).T.to_string())
bal.to_csv(SAIDAS / "uplift_conferencia_sorteio.csv")


# ------------------------------------------------------------ 2. uplift
def uplift(g, desfecho="saiu"):
    ctl = g[g.grupo == "controle"][desfecho]
    linhas = []
    for m in MSGS:
        t = g[g.grupo == m][desfecho]
        if len(t) < 30 or len(ctl) < 30:
            continue
        dif = ctl.mean() - t.mean()
        ep = np.sqrt(ctl.mean() * (1 - ctl.mean()) / len(ctl) + t.mean() * (1 - t.mean()) / len(t))
        linhas.append({"mensagem": m, "n_controle": len(ctl), "n_mensagem": len(t),
                       "saida_controle": ctl.mean(), "saida_mensagem": t.mean(),
                       "uplift_pp": dif * 100, "ic95_inf_pp": (dif - 1.96 * ep) * 100,
                       "ic95_sup_pp": (dif + 1.96 * ep) * 100,
                       "significativo": abs(dif) > 1.96 * ep})
    return pd.DataFrame(linhas)


tabelas = []
for corte, col in [("Geral", None), ("Persona", "persona"), ("Plano", "plano_atual"),
                   ("Faixa de risco (score)", "faixa_risco")]:
    grupos = [("Todos", d)] if col is None else list(d.groupby(col, observed=True))
    for nome, g in grupos:
        for desf in ["saiu", "desligou"]:
            u = uplift(g, desf)
            u.insert(0, "desfecho", desf)
            u.insert(0, "segmento", nome)
            u.insert(0, "corte", corte)
            tabelas.append(u)
up = pd.concat(tabelas, ignore_index=True)
up.to_csv(SAIDAS / "uplift_por_segmento.csv", index=False)
pd.set_option("display.width", 220)
print("\n=== Uplift na saída até 30/09 (pp; positivo = mensagem reduziu a saída)")
print(up[up.desfecho == "saiu"].drop(columns="desfecho").round(2).to_string(index=False))
print("\n=== Uplift no desligamento da renovação")
print(up[(up.desfecho == "desligou") & up.corte.isin(["Geral", "Persona"])]
      .drop(columns="desfecho").round(2).to_string(index=False))

# ------------------------------------------------------------ 3. em reais
# valor por assinante retido = margem mensal (receita líquida − custo de servir) × horizonte
d["margem_horizonte"] = (d.receita_liq_mes - CUSTO_SERVIR) * HORIZONTE_MESES
d["custo_cupom"] = d.plano_atual.map(CUSTO_CUPOM)
linhas = []
for p, g in d.groupby("persona"):
    ctl = g[g.grupo == "controle"]
    for m in MSGS:
        t = g[g.grupo == m]
        u = ctl.saiu.mean() - t.saiu.mean()
        retidos_por_mil = u * 1000
        valor = retidos_por_mil * g.margem_horizonte.mean()
        custo = CUSTO_ENVIO * 1000
        custo_teto = custo_piso = custo
        if m == "cupom":
            ficam = 1 - t.saiu.mean()
            custo_teto += 1000 * ficam * t.custo_cupom.mean()              # todos que ficam usam
            custo_piso += 1000 * t.clicou.mean() * ficam * t.custo_cupom.mean()  # só quem clicou
        r = up[(up.corte == "Persona") & (up.segmento == p) & (up.desfecho == "saiu") & (up.mensagem == m)]
        linhas.append({"persona": p, "mensagem": m, "uplift_pp": u * 100,
                       "significativo": bool(r.significativo.iloc[0]) if len(r) else False,
                       "retidos_por_mil": retidos_por_mil,
                       "valor_retido_por_mil": valor,
                       "custo_por_mil_piso": custo_piso, "custo_por_mil_teto": custo_teto,
                       "resultado_por_mil_piso_custo": valor - custo_piso,
                       "resultado_por_mil_teto_custo": valor - custo_teto})
roi = pd.DataFrame(linhas)
roi.to_csv(SAIDAS / "uplift_resultado_reais.csv", index=False)
print(f"\n=== Resultado por 1.000 contatados (R$; margem de {HORIZONTE_MESES} meses por retido)")
print(roi.round(1).to_string(index=False))


# resgate do cupom em que o resultado zera: valor retido = envio + resgate × ficam × custo
roi["resgate_cupom_empate"] = np.nan
c = roi.mensagem == "cupom"
ficam_custo = (roi.custo_por_mil_teto - CUSTO_ENVIO * 1000)
roi.loc[c, "resgate_cupom_empate"] = ((roi.valor_retido_por_mil - CUSTO_ENVIO * 1000) / ficam_custo)[c].clip(lower=0)
roi.to_csv(SAIDAS / "uplift_resultado_reais.csv", index=False)


def regra(persona):
    u = up[(up.corte == "Persona") & (up.segmento == persona)].set_index(["desfecho", "mensagem"])
    r = roi[roi.persona == persona].set_index("mensagem")
    piora = [m for m in MSGS if u.loc[("desligou", m), "significativo"] and u.loc[("desligou", m), "uplift_pp"] < 0]
    if piora:
        return pd.Series({"recomendacao": "Não perturbar: as mensagens aumentaram o desligamento da renovação",
                          "evidencia": ", ".join(piora)})
    ajuda = {m: [d_ for d_ in ["saiu", "desligou"] if u.loc[(d_, m), "significativo"]
                 and u.loc[(d_, m), "uplift_pp"] > 0] for m in MSGS}
    gratis = [m for m in ["desafio", "conteudo"] if ajuda[m]]
    partes = []
    if gratis:
        m = max(gratis, key=lambda x: r.loc[x, "valor_retido_por_mil"])
        partes.append(f"Contatar com '{m}' (custo quase zero; reduz {' e '.join(ajuda[m])})")
    if ajuda["cupom"]:
        partes.append(f"{'cupom também' if partes else 'Contatar com cupom só se o resgate for baixo: o cupom'} reduz {' e '.join(ajuda['cupom'])}, mas só paga se até "
                      f"{r.loc['cupom', 'resgate_cupom_empate']:.0%} dos que ficam usarem o desconto")
    if not partes:
        partes.append("Sem efeito claro em nenhum desfecho: não gastar oferta; testar de novo")
    return pd.Series({"recomendacao": "; ".join(partes),
                      "evidencia": "; ".join(f"{m}: {', '.join(v)}" for m, v in ajuda.items() if v)})


rec = pd.DataFrame({p: regra(p) for p in roi.persona.unique()}).T
print("\n=== Recomendação por persona")
print(rec.round(1).to_string())
rec.to_csv(SAIDAS / "uplift_recomendacao_persona.csv")

# ------------------------------------------------------------ gráfico
pp = up[(up.corte == "Persona") & (up.desfecho == "saiu")]
ordem = [p for p in ["Anual adormecido", "Novato em aquecimento", "Treina com relógio",
                     "Treina pelo app", "Assinou em ago (sem foto)"] if p in pp.segmento.unique()]
cores = {"desafio": "#3b6ea5", "cupom": "#d08c2e", "conteudo": "#5a9e6f"}
fig, ax = plt.subplots(figsize=(8, 5))
for i, m in enumerate(MSGS):
    s = pp[pp.mensagem == m].set_index("segmento").reindex(ordem)
    y = np.arange(len(ordem)) + (i - 1) * 0.25
    ax.errorbar(s.uplift_pp, y, xerr=[s.uplift_pp - s.ic95_inf_pp, s.ic95_sup_pp - s.uplift_pp],
                fmt="o", color=cores[m], label=m, capsize=3)
ax.axvline(0, color="gray", lw=0.8)
ax.set_yticks(np.arange(len(ordem)), ordem)
ax.invert_yaxis()
ax.set_xlabel("Uplift: queda na saída até 30/09 vs. controle (pp, IC 95%)")
ax.set_title("Campanha de 10/08: efeito de cada mensagem por persona")
ax.legend(title="mensagem", loc="upper right")
fig.tight_layout()
fig.savefig(SAIDAS / "uplift_por_persona.png", dpi=150)
print("\ngráfico salvo em saidas/uplift_por_persona.png")
