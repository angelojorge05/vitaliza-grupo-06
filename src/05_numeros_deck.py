"""Números do Board Deck com o case v1 (o único que vale no Artefato 2).

O data room já é a base do case v1: 14.753 pagantes em 30/09/2026, churn de 5,6% (2025) e
6,6% (jan.–set./2026), conferidos em saidas/churn_mensal.md. Por isso nada é escalado: o
tamanho de cada persona no data room é o tamanho na Vitaliza.

Premissas do case v1 (docs/contexto_case.md e passo a passo do Board Deck): CAC R$ 118, custo
de servir R$ 4,20 por assinante por mês, receita líquida da mensalidade R$ 33,92 (loja),
R$ 38,50 (cartão) e R$ 39,50 (Pix), mix 70% loja, 20,3% cartão e 9,5% Pix, cupom do mensal
R$ 35,91, e-mail R$ 0,01, WhatsApp R$ 0,40 (teto 1.500/mês), CRM R$ 40.000/mês.
Premissa do grupo (decisão 112): o valor de um assinante retido é a margem de 6 meses,
(receita líquida por assinante da persona − R$ 4,20) × 6. Não usa LTV nem números do case v2.

Uso:
  python src/05_numeros_deck.py          refaz tudo (precisa de dados/processados do pipeline)
  python src/05_numeros_deck.py --so-v1  refaz só o bloco "v1" a partir do JSON já gravado
                                         (os números do data room não mudam com a troca)
Saída: saidas/board_deck_numeros.json
"""
import io
import json
import sys
import runpy
import contextlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parents[1]
SAIDAS = RAIZ / "saidas"
PROC = RAIZ / "dados" / "processados"

V1 = {"base": 14753, "churn_mes_2026": 0.066, "churn_mes_2025": 0.056, "churn_abr_2026": 0.081,
      "cac": 118.0, "custo_servir": 4.20, "preco_mensal": 39.90,
      "liq_loja": 33.92, "liq_cartao": 38.50, "liq_pix": 39.50,
      "mix_loja": 0.70, "mix_cartao": 0.203, "mix_pix": 0.095,
      "cupom_mensal": 35.91, "custo_email": 0.01, "custo_whatsapp": 0.40,
      "teto_whatsapp": 1500, "teto_cs": 300, "orcamento_crm": 40000.0, "meses_valor": 6}


def bloco_v1(out):
    """Números de negócio do deck, só com case v1 + data room (sem escala)."""
    v = dict(V1)
    pesos = v["mix_loja"] + v["mix_cartao"] + v["mix_pix"]
    v["liq_mensal_mix"] = (v["mix_loja"] * v["liq_loja"] + v["mix_cartao"] * v["liq_cartao"]
                           + v["mix_pix"] * v["liq_pix"]) / pesos
    v["margem_mensal_mix"] = v["liq_mensal_mix"] - v["custo_servir"]
    v["saidas_mes"] = v["base"] * v["churn_mes_2026"]
    v["saidas_mes_ritmo_2025"] = v["base"] * v["churn_mes_2025"]
    v["saidas_extra_mes_vs_2025"] = v["saidas_mes"] - v["saidas_mes_ritmo_2025"]
    v["custo_repor_mes"] = v["saidas_mes"] * v["cac"]
    v["cac_em_meses_margem_loja"] = v["cac"] / (v["liq_loja"] - v["custo_servir"])
    v["top10_base_30set"] = round(v["base"] * 0.10)

    pers = {}
    for p in out["personas"]:
        n = round(p["pct_base"] * v["base"])
        liq = p["receita_liq_mes_total"] / n
        pers[p["persona"]] = {"n": n, "pct_base": p["pct_base"], "churn60_hist": p["churn60_hist"],
                              "cobertura_saidas": p["cobertura_saidas"],
                              "receita_liq_mes_por_assinante": liq,
                              "valor_retido_6m": (liq - v["custo_servir"]) * v["meses_valor"]}
    v["personas"] = pers

    ativos = ["Novato em aquecimento", "Treina com relógio", "Treina pelo app"]
    n_at = sum(pers[k]["n"] for k in ativos)
    rec_at = sum(pers[k]["n"] * pers[k]["receita_liq_mes_por_assinante"] for k in ativos) / n_at
    val_at = (rec_at - v["custo_servir"]) * v["meses_valor"]
    u = out["uplift"]["desafio_ativos_saida"]
    des = {"n_ativos": n_at, "valor_retido_6m": val_at,
           "retidos": n_at * u["uplift_pp"] / 100,
           "retidos_inf": n_at * max(u["ic_inf_pp"], 0) / 100,
           "retidos_sup": n_at * u["ic_sup_pp"] / 100,
           "custo_envio": n_at * v["custo_email"]}
    for k in ["", "_inf", "_sup"]:
        des["margem_preservada" + k] = des["retidos" + k] * val_at
    v["desafio_ativos"] = des

    a = pers["Anual adormecido"]
    sd = out["uplift"]["adormecido_desligou"]
    v["nao_acordar"] = {"n": a["n"], "desligamentos_extra": a["n"] * (-sd["uplift_pp"]) / 100,
                        "desligamentos_extra_inf": a["n"] * (-sd["ic_sup_pp"]) / 100,
                        "desligamentos_extra_sup": a["n"] * (-sd["ic_inf_pp"]) / 100,
                        "valor_retido_6m": a["valor_retido_6m"]}
    v["nao_acordar"]["margem_em_risco"] = v["nao_acordar"]["desligamentos_extra"] * a["valor_retido_6m"]

    c = out["uplift"]["cupom_app_mensal_saida"]
    fica = 1 - c["tratado"]
    val_mensal = v["margem_mensal_mix"] * v["meses_valor"]
    cup = {"uplift_pp": c["uplift_pp"], "fica_entre_contatados": fica,
           "valor_retido_6m_mensal": val_mensal,
           "custo_teto_todos_resgatam": v["teto_whatsapp"] * (v["custo_whatsapp"] + fica * v["cupom_mensal"]),
           "resgate_empate": c["uplift_pp"] / 100 * val_mensal / (fica * v["cupom_mensal"])}
    cup["resgate_max_no_orcamento"] = ((v["orcamento_crm"] / v["teto_whatsapp"] - v["custo_whatsapp"])
                                       / (fica * v["cupom_mensal"]))
    v["cupom_mensal_whatsapp"] = cup
    return v


if "--so-v1" in sys.argv:
    out = json.loads((SAIDAS / "board_deck_numeros.json").read_text(encoding="utf-8"))
    out.pop("v2", None)
    out.pop("escala_v2", None)
    for p in out["personas"]:
        p.pop("n_v2", None)
    out["v1"] = bloco_v1(out)
    (SAIDAS / "board_deck_numeros.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
    print(json.dumps(out["v1"], ensure_ascii=False, indent=1))
    sys.exit(0)

out = {}

# ---------------------------------------------------------------- personas
cart = pd.read_csv(SAIDAS / "personas_cartoes.csv")
media = (cart.churn60_hist * cart.n_30set).sum() / cart.n_30set.sum()
cart["indice_risco"] = cart.churn60_hist / media
out["personas"] = cart[["persona", "pct_base", "churn60_hist", "indice_risco",
                        "cobertura_saidas", "pct_anual", "dias_ativos_mes", "sessoes_app_mes",
                        "pct_renov_desligada", "tempo_casa_mediana_meses",
                        "receita_liq_mes_total"]].to_dict("records")
out["churn60_medio_data_room"] = media

# ---------------------------------------------------------------- modelo
r = pd.read_parquet(PROC / "risco_31jul_fora_amostra.parquet")
b = pd.read_parquet(PROC / "base_assinantes_fotos.parquet")
t = r.merge(b[b.data_foto == "2026-07-31"][["user_id", "churn_60d"]], on="user_id")
mod = {}
for frac in [0.05, 0.10, 0.20]:
    k = int(len(t) * frac)
    top = t.nlargest(k, "p_risco")
    mod[f"top{int(frac*100)}"] = {"captura": top.churn_60d.sum() / t.churn_60d.sum(),
                                  "precisao": top.churn_60d.mean()}
mod["modelo_escolhido"] = "Regressão logística"
mod["auc_escolhido"] = roc_auc_score(t.churn_60d, t.p_risco)
mod["auc_mlp"] = roc_auc_score(t.churn_60d, t.p_mlp)
mod["auc_boosting"] = roc_auc_score(t.churn_60d, t.p_hgb)
comp = pd.read_csv(SAIDAS / "rede_neural_comparacao_modelos.csv")
mod["comparacao"] = comp[comp.variante == "completo"].to_dict("records")
mod["taxa_base_teste"] = t.churn_60d.mean()
out["modelo"] = mod

# ---------------------------------------------------------------- uplift
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(RAIZ / "src" / "04_uplift_campanha.py"))
d = g["d"]


def dif(a, c, col):
    pa, pc = a[col].mean(), c[col].mean()
    ep = np.sqrt(pa * (1 - pa) / len(a) + pc * (1 - pc) / len(c))
    return {"controle": pc, "tratado": pa, "uplift_pp": (pc - pa) * 100,
            "ic_inf_pp": (pc - pa - 1.96 * ep) * 100, "ic_sup_pp": (pc - pa + 1.96 * ep) * 100,
            "n_trat": len(a), "n_ctl": len(c)}


ativos = ["Novato em aquecimento", "Treina com relógio", "Treina pelo app"]
x = d[d.persona.isin(ativos)]
up = {
    "desafio_ativos_saida": dif(x[x.grupo == "desafio"], x[x.grupo == "controle"], "saiu"),
    "desafio_ativos_desligou": dif(x[x.grupo == "desafio"], x[x.grupo == "controle"], "desligou"),
}
m = d[(d.persona == "Treina pelo app") & (d.plano_atual == "mensal")]
up["cupom_app_mensal_saida"] = dif(m[m.grupo == "cupom"], m[m.grupo == "controle"], "saiu")
a = d[d.persona == "Anual adormecido"]
up["adormecido_desligou"] = dif(a[a.grupo != "controle"], a[a.grupo == "controle"], "desligou")
mens = d[d.plano_atual == "mensal"]
up["cupom_mensal_saida"] = dif(mens[mens.grupo == "cupom"], mens[mens.grupo == "controle"], "saiu")
up["desafio_mensal_saida"] = dif(mens[mens.grupo == "desafio"], mens[mens.grupo == "controle"], "saiu")
up["geral"] = {k: dif(d[d.grupo == k], d[d.grupo == "controle"], "saiu") for k in ["desafio", "cupom", "conteudo"]}
up["cupom_resgate_empate_app"] = float(pd.read_csv(SAIDAS / "uplift_resultado_reais.csv")
                                       .query("persona == 'Treina pelo app' and mensagem == 'cupom'")
                                       .resgate_cupom_empate.iloc[0])
out["uplift"] = up


out["v1"] = bloco_v1(out)

# canal: quem cancela fora da tela da Vitaliza (enunciado, jun–set/26)
out["canal"] = {"saidas_jun_set": 3389, "pela_loja": 2271, "pelo_site": 1118,
                "responderam_pesquisa": 353}


def conv(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    raise TypeError(type(o))


(SAIDAS / "board_deck_numeros.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=conv),
                                                 encoding="utf-8")
print(json.dumps({k: out[k] for k in ["v1", "modelo"]}, ensure_ascii=False, indent=1, default=conv))
print(json.dumps(out["uplift"], ensure_ascii=False, indent=1, default=conv))
print(pd.DataFrame(out["personas"])[["persona", "pct_base", "indice_risco", "cobertura_saidas"]].round(2))
