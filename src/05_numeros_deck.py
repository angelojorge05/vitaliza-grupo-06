"""Números do Board Deck: proporções e efeitos do data room aplicados ao case v2.

Case v2 (Aula 8): 27.901 assinantes, churn 10,2%/mês (meta 6,0%), LTV R$ 287, CAC R$ 142.
Do data room vêm só proporções (persona, cobertura de saídas), efeitos (uplift em pp) e o
desempenho do modelo. Saída: saidas/board_deck_numeros.json
"""
import io
import json
import runpy
import contextlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parents[1]
SAIDAS = RAIZ / "saidas"
PROC = RAIZ / "dados" / "processados"

V2 = {"base": 27901, "churn_mes": 0.102, "meta_churn": 0.060, "ltv": 287, "cac": 142,
      "ticket": 39.90, "ltv_cac_serie_b": 3.0}
V2["ltv_cac"] = V2["ltv"] / V2["cac"]
V2["saidas_mes"] = V2["base"] * V2["churn_mes"]
V2["ltv_em_risco_mes"] = V2["saidas_mes"] * V2["ltv"]
V2["saidas_mes_na_meta"] = V2["base"] * V2["meta_churn"]
V2["gap_saidas_mes"] = V2["saidas_mes"] - V2["saidas_mes_na_meta"]
V2["gap_ltv_mes"] = V2["gap_saidas_mes"] * V2["ltv"]

out = {"v2": V2}

# ---------------------------------------------------------------- personas
cart = pd.read_csv(SAIDAS / "personas_cartoes.csv")
media = (cart.churn60_hist * cart.n_30set).sum() / cart.n_30set.sum()
cart["indice_risco"] = cart.churn60_hist / media
cart["n_v2"] = (cart.pct_base * V2["base"]).round()
out["personas"] = cart[["persona", "pct_base", "n_v2", "churn60_hist", "indice_risco",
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

# ---------------------------------------------------------------- escala v2
p = {r_["persona"]: r_ for r_ in out["personas"]}
n_ativos_v2 = sum(p[k]["n_v2"] for k in ativos)
n_adorm_v2 = p["Anual adormecido"]["n_v2"]
u = up["desafio_ativos_saida"]
esc = {
    "n_ativos_v2": n_ativos_v2,
    "n_adormecido_v2": n_adorm_v2,
    # por disparo do desafio para as 3 personas ativas (efeito medido em 51 dias)
    "desafio_retidos": n_ativos_v2 * u["uplift_pp"] / 100,
    "desafio_retidos_inf": n_ativos_v2 * max(u["ic_inf_pp"], 0) / 100,
    "desafio_retidos_sup": n_ativos_v2 * u["ic_sup_pp"] / 100,
    "desafio_custo": n_ativos_v2 * 0.01,
    # sleeping dogs: contatar todos os adormecidos
    "adormecido_desligamentos_extra": n_adorm_v2 * (-up["adormecido_desligou"]["uplift_pp"]) / 100,
}
esc["desafio_ltv_preservado"] = esc["desafio_retidos"] * V2["ltv"]
esc["desafio_ltv_inf"] = esc["desafio_retidos_inf"] * V2["ltv"]
esc["desafio_ltv_sup"] = esc["desafio_retidos_sup"] * V2["ltv"]
esc["adormecido_ltv_em_risco"] = esc["adormecido_desligamentos_extra"] * V2["ltv"]
out["escala_v2"] = esc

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
print(json.dumps({k: out[k] for k in ["v2", "modelo", "escala_v2"]}, ensure_ascii=False, indent=1, default=conv))
print(json.dumps(out["uplift"], ensure_ascii=False, indent=1, default=conv))
print(pd.DataFrame(out["personas"])[["persona", "pct_base", "n_v2", "indice_risco", "cobertura_saidas"]].round(2))
