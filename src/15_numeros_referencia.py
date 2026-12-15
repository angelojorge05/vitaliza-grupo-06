"""Números do deck e do ROI na segmentação de referência (decisões 47 e 140), com o modelo final (decisão 139).

Lê:
- saidas/matriz_persona_plano.md (tamanhos, receita e saída oficiais por persona; src/matriz_persona_plano.py)
- dados/processados/uplift_campanha_base.parquet (campanha de 10/08 com a persona de referência em 31/07; src/uplift_campanha.py)
- dados/processados/base_assinantes_painel_rotulado.parquet (teste fora do tempo do modelo final)
- dados/processados/score_30set_modelo_final.parquet (score de 30/09; src/13_modelo_final.py)
Grava:
- saidas/score_30set_referencia.csv (user_id, persona, plano, score e se está no corte; insumo de src/12)
- bloco "referencia" em saidas/board_deck_numeros.json (o bloco antigo fica como histórico)
Valor do retido = margem de 6 meses (decisão 112): (receita líquida por conta da persona − R$ 4,20) × 6.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from config.parametros import ACAO_POR_PERSONA, TOP_N_CONTATO  # noqa: E402

PROC, SAIDAS = RAIZ / "dados" / "processados", RAIZ / "saidas"
CUSTO_SERVIR, MESES = 4.20, 6
PERSONAS = ["Engajado no app", "Engajado com relógio", "Esfriando", "Parado (anual dormente)"]
ENGAJADOS = PERSONAS[:2]

# ---------------------------------------------------------------- 1. personas oficiais (matriz)
def num(s):
    f = float(s.replace("R$", "").replace("mil", "").replace("/mês", "").replace(".", "").replace(",", ".").replace("%", "").strip())
    return f * 1000 if "mil" in s else f



linhas = [l for l in (SAIDAS / "matriz_persona_plano.md").read_text(encoding="utf-8").splitlines()
          if re.match(r"^\| (Engajado|Esfriando|Parado|Total) [^|]*\| (mensal|anual|total) \|", l) and l.count("|") == 14]
mat = {}
for l in linhas:
    c = [x.strip() for x in l.strip("|").split("|")]
    mat[(c[0], c[1])] = {"contas": int(num(c[2])), "pct_base": num(c[3]) / 100, "receita_liq_mes": num(c[5]),
                         "ticket_liq": num(c[6]), "linhas_painel": int(num(c[7])), "saidas": int(num(c[8])),
                         "saida_60d": num(c[9]) / 100}
assert len(mat) == 15, len(mat)
tot = mat[("Total", "total")]
pers = {}
for p in PERSONAS:
    m = mat[(p, "total")]
    pers[p] = {"contas": m["contas"], "pct_base": m["pct_base"], "saida_60d": m["saida_60d"],
               "indice_risco": m["saida_60d"] / tot["saida_60d"], "pct_saidas": m["saidas"] / tot["saidas"],
               "pct_receita": m["receita_liq_mes"] / tot["receita_liq_mes"], "ticket_liq": m["ticket_liq"],
               "mensais": mat[(p, "mensal")]["contas"], "anuais": mat[(p, "anual")]["contas"],
               "valor_retido_6m": (m["ticket_liq"] - CUSTO_SERVIR) * MESES}
print("[matriz] contas:", {p: pers[p]["contas"] for p in PERSONAS}, "· total", tot["contas"])

# ---------------------------------------------------------------- 2. efeitos da campanha (referência)
u = pd.read_parquet(PROC / "uplift_campanha_base.parquet")
print(f"[campanha] {len(u):,} sorteados com variáveis de 31/07")


def dif(d, y, tratados):
    a, c = d[d.grupo.isin(tratados)], d[d.grupo == "controle"]
    pa, pc = a[y].mean(), c[y].mean()
    ep = np.sqrt(pa * (1 - pa) / len(a) + pc * (1 - pc) / len(c))
    return {"controle": pc, "tratado": pa, "uplift_pp": (pc - pa) * 100, "ic_inf_pp": (pc - pa - 1.96 * ep) * 100,
            "ic_sup_pp": (pc - pa + 1.96 * ep) * 100, "n_trat": len(a), "n_ctl": len(c)}


sai = u[u.pode_sair == 1]
lig = u[u.ja_desligada == 0]
contat_mensal = sai[(sai.plano == "mensal") & sai.persona.isin(ENGAJADOS + ["Esfriando"])]
ef = {
    "desafio_engajados_saida": dif(sai[sai.persona.isin(ENGAJADOS)], "saiu", ["desafio"]),
    "desafio_engajados_desligou": dif(lig[lig.persona.isin(ENGAJADOS)], "desligou", ["desafio"]),
    "cupom_mensais_contataveis_saida": dif(contat_mensal, "saiu", ["cupom"]),
    "cupom_app_mensal_saida": dif(sai[(sai.plano == "mensal") & (sai.persona == "Engajado no app")], "saiu", ["cupom"]),
    "contato_esfriando_mensal_saida": dif(sai[(sai.plano == "mensal") & (sai.persona == "Esfriando")], "saiu",
                                          ["conteudo", "desafio", "cupom"]),
    "contato_esfriando_anual_saida": dif(sai[(sai.plano == "anual") & (sai.persona == "Esfriando")], "saiu",
                                         ["conteudo", "desafio", "cupom"]),
    "contato_parado_desligou": dif(lig[lig.persona == "Parado (anual dormente)"], "desligou",
                                   ["conteudo", "desafio", "cupom"]),
}
for k, v in ef.items():
    print(f"[efeito] {k}: controle {v['controle']:.3f} · tratado {v['tratado']:.3f} · "
          f"redução {v['uplift_pp']:+.1f} pp (IC {v['ic_inf_pp']:+.1f} a {v['ic_sup_pp']:+.1f}) · n {v['n_trat']}/{v['n_ctl']}")

# ---------------------------------------------------------------- 3. modelo final: captura no teste limpo
spec = importlib.util.spec_from_file_location("mf", RAIZ / "src" / "13_modelo_final.py")
mf = importlib.util.module_from_spec(spec); spec.loader.exec_module(mf)
painel = mf.preparar(pd.read_parquet(PROC / "base_assinantes_painel_rotulado.parquet"))
painel["corte"] = painel["corte"].astype(str).str[:10]
tr, te = painel[painel.corte == "2026-04-30"], painel[painel.corte == "2026-06-30"].copy()
print(f"[modelo] treino 30/04 {len(tr):,} · teste 30/06 {len(te):,}")
te["sc"] = mf.pipeline_xgb().fit(tr[mf.VARIAVEIS], tr["saiu_60d"]).predict_proba(te[mf.VARIAVEIS])[:, 1]
mod = {"modelo": "XGBoost (decisão 139)", "auc": roc_auc_score(te.saiu_60d, te.sc),
       "auc_so_mensais": roc_auc_score(te[te.mensal == 1].saiu_60d, te[te.mensal == 1].sc),
       "taxa_base_teste": te.saiu_60d.mean(), "n_teste": len(te)}
for frac in [0.05, 0.10, 0.20]:
    top = te.nlargest(int(len(te) * frac), "sc")
    mod[f"top{int(frac * 100)}"] = {"captura": top.saiu_60d.sum() / te.saiu_60d.sum(), "precisao": top.saiu_60d.mean()}
print(f"[modelo] AUC {mod['auc']:.3f} (só mensais {mod['auc_so_mensais']:.3f}) · top 10% captura {mod['top10']['captura']:.3f}")

# ---------------------------------------------------------------- 4. plano em 30/09 (corte = top 1.500)
s = pd.read_parquet(PROC / "score_30set_modelo_final.parquet")
s["acao"] = [ACAO_POR_PERSONA[(p, pl)] if d else "fora do corte" for p, pl, d in zip(s.persona, s.plano_atual, s.dentro_do_corte)]
s.sort_values("score", ascending=False).to_csv(SAIDAS / "score_30set_referencia.csv", index=False, float_format="%.6f")
print(f"[saída] saidas/score_30set_referencia.csv · {len(s):,} linhas · dentro do corte {int(s.dentro_do_corte.sum()):,}")
dentro = s[s.dentro_do_corte == 1]
nao_contatar = dentro.acao.str.startswith("não contatar")
plano = {"top_n": TOP_N_CONTATO, "dentro": len(dentro), "nao_contatar_no_corte": int(nao_contatar.sum()),
         "whatsapp_mensais": int(((dentro.plano_atual == "mensal") & ~nao_contatar).sum()),
         "desafio_anuais_engajados_no_corte": int(((dentro.plano_atual == "anual") & dentro.persona.isin(ENGAJADOS)).sum()),
         "por_persona_plano": dentro.groupby(["persona", "plano_atual"]).size().rename("n").reset_index().to_dict("records")}
print("[plano]", {k: v for k, v in plano.items() if k != "por_persona_plano"})

# ---------------------------------------------------------------- 5. contas do deck
n_eng = sum(pers[p]["contas"] for p in ENGAJADOS)
val_eng = sum(pers[p]["contas"] * pers[p]["valor_retido_6m"] for p in ENGAJADOS) / n_eng
d = ef["desafio_engajados_saida"]
# o efeito na saída foi medido em quem podia sair na janela (mensal ou anual no aniversário): aplica-se à mesma fração
frac_pode_sair = sai.persona.isin(ENGAJADOS).sum() / u.persona.isin(ENGAJADOS).sum()
desafio = {"n": n_eng, "frac_pode_sair": frac_pode_sair, "valor_retido_6m": val_eng, "custo_envio": n_eng * 0.01}
for k, kk in [("", "uplift_pp"), ("_inf", "ic_inf_pp"), ("_sup", "ic_sup_pp")]:
    desafio["retidos" + k] = n_eng * max(d[kk], 0) / 100 * frac_pode_sair
    desafio["margem" + k] = desafio["retidos" + k] * val_eng
pa = pers["Parado (anual dormente)"]
sd = ef["contato_parado_desligou"]
# o efeito foi medido em quem estava com a renovação ligada: aplica-se só a esses em 30/09
b30 = pd.read_parquet(PROC / "base_assinantes_2026-09-30.parquet", columns=["user_id", "renovacao_desligada"])
par = s[s.persona == "Parado (anual dormente)"].merge(b30, on="user_id", how="left")
n_lig = int((~par.renovacao_desligada.astype(bool)).sum())
print(f"[parado] {len(par):,} em 30/09 (junção 1:1 por user_id) · renovação ligada {n_lig:,}")
nao_acordar = {"n": pa["contas"], "n_renovacao_ligada": n_lig, "valor_retido_6m": pa["valor_retido_6m"],
               "desligamentos_extra": n_lig * (-sd["uplift_pp"]) / 100,
               "desligamentos_extra_inf": n_lig * (-sd["ic_sup_pp"]) / 100,
               "desligamentos_extra_sup": n_lig * (-sd["ic_inf_pp"]) / 100}
nao_acordar["margem_em_risco"] = nao_acordar["desligamentos_extra"] * pa["valor_retido_6m"]

out = json.loads((SAIDAS / "board_deck_numeros.json").read_text(encoding="utf-8"))
out["referencia"] = {"fonte": "src/15_numeros_referencia.py (decisões 47, 139 e 140)", "personas": pers,
                     "efeitos": ef, "modelo_final": mod, "plano_30set": plano, "desafio_engajados": desafio,
                     "nao_acordar_parado": nao_acordar}
(SAIDAS / "board_deck_numeros.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: out["referencia"][k] for k in ["desafio_engajados", "nao_acordar_parado"]}, ensure_ascii=False, indent=1))
print("[saída] saidas/board_deck_numeros.json → bloco referencia")
