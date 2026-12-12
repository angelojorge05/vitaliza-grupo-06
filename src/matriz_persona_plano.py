"""Matriz persona × plano com receita e saída, para o deck final (pedido do usuário, 12/12/2026).

Personas: segmentação de referência (decisão 47) dos ativos em 30/09/2026.
- Contas e receita: ativos em 30/09. Receita = última cobrança aprovada da conta até 30/09 (pagamentos sem duplicatas,
  decisão 16), em base mensal (anual ÷ 12). Líquida = bruta − taxa do método (config/parametros.py, TAXAS).
- Saída em 60 dias: painel rotulado (30/04, 31/05, 30/06), sem contas de teste, persona de cada corte pelos centros de 30/09
  (mesmo método da EDA e dos modelos). IC 95% normal; a mesma conta pode aparecer em mais de um corte.
- Receita em risco em 60 dias = receita líquida mensal da célula × taxa de saída da célula.
Só lê arquivos; grava saidas/matriz_persona_plano.md e saidas/matriz_persona_plano.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arvore_threshold_esfriando as at  # noqa: E402
import base_assinantes as bs  # noqa: E402
import simulador_churn_esfriando as se  # noqa: E402
from config.parametros import TAXAS  # noqa: E402
from utils import mostrar  # noqa: E402

n, g, tabela, sha = se.n, se.g, se.tabela, se.sha
BASE_30SET = at.BASE_30SET
MD = se.SAIDAS / "matriz_persona_plano.md"
CSV = se.SAIDAS / "matriz_persona_plano.csv"
FIM = pd.Timestamp("2026-09-30 23:59:59")
ORDEM = ["Engajado no app", "Engajado com relógio", "Esfriando", "Parado (anual dormente)"]
PLANOS = ["mensal", "anual"]


def reais(v: float) -> str:
    return "R$ " + (g(v / 1000, 1) + " mil" if v >= 1000 else g(v, 0))


def pct(v: float) -> str:
    return g(100 * v, 1) + "%"


def main() -> None:
    entradas = [BASE_30SET, at.SEG_REF, at.PAINEL, bs.BRUTOS / "pagamentos.csv"]
    h0 = {p: sha(p) for p in entradas}

    # ---------------- 30/09: contas e receita
    b = mostrar("ativos em 30/09", pd.read_parquet(BASE_30SET, columns=["user_id", "plano_atual", "canal_cobranca", "tenure_dias"]))
    ref = pd.read_parquet(at.SEG_REF, columns=["user_id", "persona"])
    antes = len(b)
    b = b.merge(ref, on="user_id", how="left", validate="1:1")
    mostrar("+ persona de referência (junção 1:1)", b, antes)
    assert b["persona"].notna().all() and set(b["plano_atual"]) <= set(PLANOS)

    f = bs.Fontes()
    pag = f.pag[(f.pag["status"] == "aprovado") & (f.pag["dt_brt"] <= FIM) & f.pag["user_id"].isin(b["user_id"])]
    ult = pag.sort_values("dt_brt").groupby("user_id").tail(1)[["user_id", "valor", "metodo"]]
    print(f"[linhas] cobranças aprovadas dos ativos até 30/09: {n(len(pag))} → última por conta: {n(len(ult))}")
    b = b.merge(ult, on="user_id", how="left", validate="1:1")
    mostrar("+ última cobrança aprovada (junção 1:1)", b, antes)
    sem = int(b["valor"].isna().sum())
    print(f"[linhas] ativos sem cobrança aprovada no log (assinatura anterior a 07/2024 e sem renovação registrada): {n(sem)}")
    # sem cobrança no log: preço de tabela do plano (anual R$ 299,90; mensal R$ 39,90 depois do reajuste) e taxa do canal
    tabela_preco = {"mensal": 39.90, "anual": 299.90}
    metodo_canal = {"app_store": "app_store", "google_play": "google_play", "web_cartao": "cartao", "web_pix": "pix_automatico"}
    b["preco_imputado"] = b["valor"].isna()
    b["valor"] = b["valor"].fillna(b["plano_atual"].map(tabela_preco))
    b["metodo"] = b["metodo"].fillna(b["canal_cobranca"].map(metodo_canal))
    assert b["metodo"].isin(TAXAS).all(), set(b["metodo"]) - set(TAXAS)
    b["bruta_mes"] = np.where(b["plano_atual"] == "anual", b["valor"] / 12, b["valor"])
    b["liquida_mes"] = b["bruta_mes"] * (1 - b["metodo"].map(TAXAS))

    # ---------------- saída em 60 dias nos cortes rotulados
    d, iguais, _ = at.montar_painel([])
    assert iguais == 1.0
    pers = ref.drop_duplicates("persona")  # grupo → persona pela referência
    mapa = pd.read_parquet(at.SEG_REF).drop_duplicates("grupo").set_index("grupo")["persona"]
    d["persona"] = d["segmento"].map(mapa)
    d["plano"] = np.where(d["mensal"] == 1, "mensal", "anual")
    assert d["persona"].notna().all() and len(pers) == 4

    # ---------------- matriz
    linhas = []
    for p in ORDEM + ["Total"]:
        for pl in PLANOS + ["total"]:
            bb = b[((b["persona"] == p) | (p == "Total")) & ((b["plano_atual"] == pl) | (pl == "total"))]
            dd = d[((d["persona"] == p) | (p == "Total")) & ((d["plano"] == pl) | (pl == "total"))]
            taxa = float(dd["y"].mean()) if len(dd) else np.nan
            ic = 1.96 * np.sqrt(taxa * (1 - taxa) / len(dd)) if len(dd) else np.nan
            linhas.append(dict(persona=p, plano=pl, contas_30set=len(bb), pct_base=len(bb) / len(b),
                               receita_bruta_mes=float(bb["bruta_mes"].sum()), receita_liquida_mes=float(bb["liquida_mes"].sum()),
                               ticket_liquido=float(bb["liquida_mes"].mean()) if len(bb) else np.nan,
                               linhas_painel=len(dd), saidas_painel=int(dd["y"].sum()), saida_60d=taxa, ic95=ic,
                               receita_risco_60d=float(bb["liquida_mes"].sum()) * taxa if len(dd) else np.nan,
                               novatos=int((bb["tenure_dias"] <= 90).sum())))
    m = pd.DataFrame(linhas)
    # risco dos totais = soma das células persona × plano (o painel tem outra mistura de planos que 30/09)
    cel8 = m[(m.persona != "Total") & (m.plano != "total")]
    for i, r in m.iterrows():
        if r.persona == "Total" or r.plano == "total":
            parte = cel8[((cel8.persona == r.persona) | (r.persona == "Total")) & ((cel8.plano == r.plano) | (r.plano == "total"))]
            m.at[i, "receita_risco_60d"] = parte["receita_risco_60d"].sum()
    assert m.loc[(m.persona == "Total") & (m.plano == "total"), "contas_30set"].item() == len(b) == 14753
    m.to_csv(CSV, index=False)

    # saída do anual: dentro × fora da janela de renovação (60 dias), por persona
    an = d[d["plano"] == "anual"].assign(janela=lambda x: np.where(x["dias_ate_fim_periodo"] <= 60, "na janela", "fora da janela"))
    jan = an.groupby(["persona", "janela"])["y"].agg(["size", "mean"]).unstack("janela")
    # novatos (até 90 dias de casa) × demais, nos cortes
    d["novato"] = np.where(d["tenure_dias"] <= 90, "até 90 dias", "mais de 90 dias")
    nov = d.groupby(["persona", "plano", "novato"])["y"].agg(["size", "mean"]).unstack("novato")

    # ---------------- relatório
    L = ["# Matriz persona × plano: tamanho, receita e saída\n",
         "> **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Gerado por `src/matriz_persona_plano.py`. Personas da segmentação de referência (decisão 47).\n",
         "## Como ler\n",
         "- **Contas e receita:** ativos em 30/09/2026. Receita mensal = última cobrança aprovada até 30/09 (anual ÷ 12); "
         "líquida = sem a taxa do método de cobrança (App Store e Google Play 15%, cartão 3,5%, Pix 0,99%; `config/parametros.py`). "
         f"{n(sem)} ativos sem cobrança no log recebem o preço de tabela do plano.",
         "- **Saída em 60 dias:** média dos cortes de 30/04, 31/05 e 30/06 (painel rotulado; a mesma conta pode estar em mais de um corte).",
         "- **Receita em risco em 60 dias:** receita líquida mensal da célula × saída da célula; nos totais, a soma das células. "
         "É uma ordem de grandeza, não uma previsão.\n",
         "## Matriz\n"]
    def cel(p, pl):
        r = m[(m.persona == p) & (m.plano == pl)].iloc[0]
        if r.contas_30set == 0:
            return "—"
        s = pct(r.saida_60d) + f" ± {g(100 * r.ic95, 1)}" if r.linhas_painel >= 30 else f"{pct(r.saida_60d)} (n = {r.linhas_painel})"
        return (f"**{n(r.contas_30set)}** contas ({pct(r.pct_base)}) · {reais(r.receita_liquida_mes)}/mês · "
                f"saída **{s}** · risco {reais(r.receita_risco_60d)}")
    L.append(tabela(pd.DataFrame([[p if p != "Total" else "**Total**"] + [cel(p, pl) for pl in PLANOS + ["total"]] for p in ORDEM + ["Total"]],
                                 columns=["persona", "mensal", "anual", "total"])) + "\n")
    L.append("## Números da matriz\n")
    L.append(tabela(pd.DataFrame([[r.persona, r.plano, n(r.contas_30set), pct(r.pct_base), reais(r.receita_bruta_mes), reais(r.receita_liquida_mes),
                                   g(r.ticket_liquido, 2), n(r.linhas_painel), n(r.saidas_painel), pct(r.saida_60d), g(100 * r.ic95, 1),
                                   reais(r.receita_risco_60d), n(r.novatos)] for r in m.itertuples()],
                                 columns=["persona", "plano", "contas 30/09", "% da base", "receita bruta/mês", "receita líquida/mês",
                                          "ticket líquido (R$)", "linhas no painel", "saídas", "saída 60d", "± IC 95% (p.p.)",
                                          "receita em risco 60d", "novatos (≤ 90 dias)"])) + "\n")
    L.append("## Anual: a saída vem do calendário\n")
    L.append("Saída em 60 dias do plano anual, dentro e fora da janela de renovação (vence em até 60 dias):\n")
    L.append(tabela(pd.DataFrame([[p] + [f"{pct(jan.loc[p, ('mean', j)])} (n = {n(int(jan.loc[p, ('size', j)]))})" if (p in jan.index and not pd.isna(jan.loc[p, ('size', j)])) else "—"
                                         for j in ["na janela", "fora da janela"]] for p in ORDEM],
                                 columns=["persona", "anual na janela", "anual fora da janela"])) + "\n")
    L.append("## Novatos: até 90 dias de casa\n")
    L.append("Saída em 60 dias por tempo de casa no corte:\n")
    rows = []
    for p in ORDEM:
        for pl in PLANOS:
            if (p, pl) in nov.index:
                r = nov.loc[(p, pl)]
                rows.append([p, pl] + [f"{pct(r[('mean', k)])} (n = {n(int(r[('size', k)]))})" if not pd.isna(r[("size", k)]) else "—"
                                       for k in ["até 90 dias", "mais de 90 dias"]])
    L.append(tabela(pd.DataFrame(rows, columns=["persona", "plano", "até 90 dias", "mais de 90 dias"])) + "\n")
    L += ["## Limites\n",
          "- Base do case v1 (14.753 ativos em 30/09/2026). Receita do data room, líquida das taxas de `config/parametros.py`.",
          "- A receita usa a última cobrança: quem pagou com cupom ou antes do reajuste aparece pelo valor que pagou.",
          "- A saída é histórica (abr–jun) e a receita é de 30/09: a receita em risco supõe que a taxa se repete.\n",
          "---\nConferências: " + "; ".join(f"`{p.name}` {'inalterado' if sha(p) == h else 'ALTERADO'}" for p, h in h0.items()) + "."]
    MD.write_text("\n".join(L), encoding="utf-8")
    print(m[["persona", "plano", "contas_30set", "receita_liquida_mes", "saida_60d", "receita_risco_60d"]].round(3).to_string())
    print(f"escrito: {MD.relative_to(se.RAIZ)} e {CSV.relative_to(se.RAIZ)}")


if __name__ == "__main__":
    main()
