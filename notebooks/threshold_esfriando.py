# %% [markdown]
# # Threshold e precisão × recall · persona Esfriando
# PROVISÓRIO · base antiga (14.753). Lê `dados/processados/score_arvore.parquet`, gerado por
# `src/arvore_threshold_esfriando.py` (rode o script antes). Não grava nada: os gráficos abrem aqui.
# Rode célula a célula com Shift+Enter (kernel: `.venv`).

# %%
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

RAIZ = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(RAIZ / "src"))
import arvore_threshold_esfriando as at  # noqa: E402  (premissas, curva e saldo do script)

s = pd.read_parquet(RAIZ / "dados" / "processados" / "score_arvore.parquet")
s["mensal"] = (s["plano_atual"] == "mensal").astype(int)
te = s[s["corte"] == at.CORTE_TESTE].reset_index(drop=True)
esf = te[te["segmento"] == at.ESFRIANDO].reset_index(drop=True)
print(f"teste 30/06: {len(te):,} linhas · Esfriando: {len(esf):,} · saída Esfriando {esf['y'].mean():.1%}".replace(",", "."))

c_esf = at.curva(esf["y"].astype(int), esf["score_A"], esf["mensal"])
c_tot = at.curva(te["y"].astype(int), te["score_A"], te["mensal"])
TH = 0.006  # threshold da frase de 24/11 (saidas/threshold_esfriando.md, seção 6)

# %% [markdown]
# ## 1. Precisão e recall por threshold (Esfriando, teste de 30/06)
# Pergunta: quanto de precisão perdemos para alcançar mais gente que vai sair?

# %%
fig = go.Figure()
fig.add_scatter(x=c_esf["threshold"], y=c_esf["precisao"], mode="lines+markers", name="precisão")
fig.add_scatter(x=c_esf["threshold"], y=c_esf["recall"], mode="lines+markers", name="recall")
fig.add_bar(x=c_esf["threshold"], y=c_esf["alcance"] / len(esf), name="alcance (% do Esfriando)", opacity=0.25)
fig.add_vline(x=TH, line_dash="dash", annotation_text=f"threshold {TH}")
fig.update_layout(xaxis_title="threshold (score ≥)", yaxis_tickformat=".0%", hovermode="x unified",
                  title="Esfriando · precisão, recall e alcance por threshold")
fig.show()

# %% [markdown]
# ## 2. Curva precisão × recall: Esfriando contra a base toda
# Pergunta: o score separa melhor dentro do Esfriando do que na base?

# %%
fig = go.Figure()
for nome, c in [("Esfriando", c_esf), ("base toda", c_tot)]:
    fig.add_scatter(x=c["recall"], y=c["precisao"], mode="lines+markers", name=nome,
                    customdata=c[["threshold", "alcance"]], hovertemplate="recall %{x:.0%}<br>precisão %{y:.0%}"
                    "<br>threshold %{customdata[0]:.3f}<br>alcance %{customdata[1]}")
fig.update_layout(xaxis_title="recall", yaxis_title="precisão", xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                  title="Curva precisão × recall (árvore A, teste fora do tempo)")
fig.show()

# %% [markdown]
# ## 3. Saldo em 60 dias por threshold, intervenção e cenário de reversão
# Pergunta: qual threshold paga mais, com contato barato e com oferta?

# %%
linhas = []
for nome, custo in at.INTERVENCOES.items():
    for cen, r in at.REVERSAO.items():
        linhas.append(c_esf.assign(saldo=at.saldo(c_esf, custo, r), intervencao=nome, cenario=f"{cen} ({r:.0%})"))
sd = pd.concat(linhas)
fig = px.line(sd, x="threshold", y="saldo", color="cenario", facet_col="intervencao", markers=True,
              hover_data=["alcance", "precisao", "recall"], title="Saldo = VP × reversão × LTV − custo dos contatos")
fig.add_hline(y=0, line_dash="dot")
fig.update_yaxes(tickprefix="R$ ", matches=None)
fig.show()

# %% [markdown]
# ## 4. A janela do contrato: anual só sai no aniversário
# Pergunta: por que metade do Esfriando recebe score perto de zero?

# %%
painel = pd.read_parquet(RAIZ / "dados" / "processados" / "base_assinantes_painel_rotulado.parquet",
                         columns=["user_id", "corte", "dias_ate_fim_periodo"])
j = te.merge(painel, on=["user_id", "corte"], how="left", validate="1:1")
assert len(j) == len(te)
j = j[j["mensal"] == 0].assign(
    grupo=lambda x: x["segmento"].eq(at.ESFRIANDO).map({True: "Esfriando", False: "outros"}),
    janela=lambda x: (x["dias_ate_fim_periodo"] <= 60).map({True: "aniversário ≤ 60 dias", False: "aniversário > 60 dias"}))
t = j.groupby(["grupo", "janela"])["y"].agg(contas="size", saida="mean").reset_index()
fig = px.bar(t, x="janela", y="saida", color="grupo", barmode="group", text="contas",
             title="Anuais em 30/06: saída em 60 dias pela janela do aniversário (texto = contas)")
fig.update_yaxes(tickformat=".0%")
fig.show()

# %% [markdown]
# ## 5. Esfriando em 30/09: quantos passam do threshold
# Pergunta: quantos contatos o threshold gera hoje e em quais planos?

# %%
e9 = s[(s["corte"] == "2026-09-30") & (s["segmento"] == at.ESFRIANDO)].copy()
e9["acima"] = (e9["score_A"] >= TH).map({True: f"score ≥ {TH}", False: f"score < {TH}"})
print(e9.groupby(["acima", "plano_atual"]).size().unstack(fill_value=0))
fig = px.histogram(e9, x="score_A", color="plano_atual", nbins=40, title="Esfriando em 30/09: distribuição do score (árvore A)")
fig.add_vline(x=TH, line_dash="dash")
fig.show()

# %% [markdown]
# ## 6. Candidatos aos três clientes do Slide 4
# Um acima do threshold com score alto, um perto do corte e um abaixo (anual fora da janela).

# %%
cols = ["user_id", "plano_atual", "score_A", "regra_A"]
# atenção: anual Esfriando fica fora do contato ativo (saidas/uplift_campanha.md, seção 9)
alto = e9.sort_values("score_A", ascending=False).head(3)
perto = e9[e9["score_A"] >= TH].sort_values("score_A").head(3)
baixo = e9[e9["score_A"] < TH].head(3)
pd.concat([alto.assign(tipo="alto"), perto.assign(tipo="perto do corte"), baixo.assign(tipo="abaixo")])[["tipo"] + cols]

# %% [markdown]
# ## 7. Campanha de 10/08: o contato ajuda ou atrapalha? (sleeping dogs)
# Lê `dados/processados/uplift_campanha_base.parquet`, gerado por `src/uplift_campanha.py`.
# Pergunta: em quais grupos qualquer contato (os 3 braços somados) muda a saída ou o desligamento da renovação?

# %%
import uplift_campanha as uc  # noqa: E402

u = pd.read_parquet(RAIZ / "dados" / "processados" / "uplift_campanha_base.parquet")
uj = uc.juntar_bracos(u)
e1 = uc.efeito(uj[uj["pode_sair"]], "saiu", ["persona", "plano"], ["contato"]).assign(desfecho="saiu")
e2 = uc.efeito(uj[uj["ja_desligada"] == 0], "desligou", ["persona", "janela"], ["contato"]).assign(desfecho="desligou a renovação")
e = pd.concat([e1, e2])
e["célula"] = e["persona"] + " · " + e["plano"].fillna(e["janela"])
e = e[e["n controle"] >= 20]
fig = px.scatter(e, x="efeito", y="célula", color="desfecho", facet_col="desfecho", error_x=e["hi"] - e["efeito"],
                 error_x_minus=e["efeito"] - e["lo"], hover_data=["n controle", "n braço", "taxa controle", "taxa braço"],
                 title="Qualquer contato × controle: efeito e IC de 95% (à direita de zero = contato piora)")
fig.add_vline(x=0, line_dash="dot")
fig.update_xaxes(tickformat="+.0%")
fig.update_layout(height=520, showlegend=False)
fig.show()

# %% [markdown]
# ## 8. Esfriando por plano e braço
# Pergunta: o efeito no Esfriando muda de sinal entre mensal e anual?

# %%
esf_u = u[u["esfriando"] & u["pode_sair"]]
t = esf_u.groupby(["plano", "grupo"])["saiu"].agg(contas="size", saida="mean").reset_index()
fig = px.bar(t, x="grupo", y="saida", color="grupo", facet_col="plano", text="contas",
             category_orders={"grupo": ["controle", "conteudo", "desafio", "cupom"]},
             title="Esfriando que pode sair até 30/09: saída por braço (texto = contas)")
fig.update_yaxes(tickformat=".0%")
fig.show()
