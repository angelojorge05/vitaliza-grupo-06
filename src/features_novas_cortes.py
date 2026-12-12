"""Variáveis novas do feature engineering do colega (branch feature-engineering-hipoteses) nos nossos cortes.

Pedido do usuário (12/12/2026): as variáveis novas melhoram os 5 modelos de churn por persona (src/comparar_modelos_churn.py)?
O colega calculou as variáveis em 31/05, 31/07 e 30/09; aqui elas são recalculadas em 30/04, 31/05 e 30/06 (o nosso painel
rotulado), com a nossa tabela de treinos limpa (atividades_limpa_v2, decisões 10, 11, 23-25) e a mesma janela por dias de
src/base_assinantes.py (dias = data do corte − data do treino; "90 dias" = dias < 90).

Entram só as variáveis que tiveram ganho no teste dele e que ainda não estão no nosso modelo:
- Bloco 2 (src/08 dele): treinos_14d, semanas_paradas_8s, queda_minutos_4s, pct_treinos_companhia_90d.
- Bloco 3 (src/09 dele): meta_situacao (data da meta lida do objetivo do onboarding por regras, contra a data do corte).
Ficam fora: momento_renovacao (vale "mensal" para todo mensal: constante nos nossos modelos), recusas_90d e posts_90d (já
temos pg_recusas_90d e n_posts_90d), objetivo_cat_regra (já temos a família do objetivo e a marca de evento, decisões 55-56).

Só lê arquivos; grava dados/processados/features_novas_cortes.parquet (uma linha por user_id × corte do painel).
"""

import difflib
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arvore_threshold_esfriando as at  # noqa: E402
import simulador_churn_esfriando as se  # noqa: E402
from utils import mostrar  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
BRUTOS = RAIZ / "dados" / "brutos"
PROC = RAIZ / "dados" / "processados"
TREINOS = PROC / "atividades_limpa_v2.parquet"
ONBOARDING = BRUTOS / "onboarding.csv"
DESTINO = PROC / "features_novas_cortes.parquet"
NOVAS_NUM = ["treinos_14d", "semanas_paradas_8s", "queda_minutos_4s", "pct_treinos_companhia_90d"]
NOVAS_CAT = ["meta_situacao"]

# ------------------------------------------------- regras da data da meta (copiadas de src/09_features_bloco3.py do colega)
LIXO = {"nada", "x", "sla", "asdf", "nao sei", "ok", "-", ".", "kkkk", "?", "..."}
MESES = ["janeiro", "fevereiro", "marco", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]
NAO_MES = {"mais", "meio", "maior", "marca", "julgo", "amigo", "abri", "junto", "outro"}
DIA_FASE = {"comeco": 5, "inicio": 5, "meados": 15, "fim": 25, "final": 25}


def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s).lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def mes_de(palavra):
    if palavra in NAO_MES or len(palavra) < 4:
        return None
    if palavra in MESES:
        return MESES.index(palavra) + 1
    m = difflib.get_close_matches(palavra, MESES, n=1, cutoff=0.8)
    return MESES.index(m[0]) + 1 if m else None


def proxima(resp, mes, dia):
    dia = min(dia, 28 if mes == 2 else 30)
    d = pd.Timestamp(resp.year, mes, dia)
    return d if d > resp else pd.Timestamp(resp.year + 1, mes, dia)


def data_meta(texto, resp):
    """Data da meta a partir do texto do objetivo e da data da resposta; None se não houver (regras do colega)."""
    if pd.isna(texto) or not str(texto).strip():
        return None
    t = norm(texto).strip()
    if t in LIXO or not re.search(r"[a-z]{2}", t) or re.fullmatch(r"(k|h|a|s|d|f)+", t):
        return None
    m = re.search(r"daqui (?:uns |umas )?(\d+) (dia|semana|mes|meses)", t)
    if m:
        n_, u = int(m.group(1)), m.group(2)
        return resp + pd.Timedelta(days=n_ * {"dia": 1, "semana": 7}.get(u, 30.4))
    m = re.search(r"\b(\d{1,2})/(\d{1,2})\b", t)
    if m and 1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(1)) <= 31:
        return proxima(resp, int(m.group(2)), int(m.group(1)))
    m = re.search(r"\b(\d{1,2}) de ([a-z]+)", t)
    if m and mes_de(m.group(2)):
        return proxima(resp, mes_de(m.group(2)), int(m.group(1)))
    m = re.search(r"(comeco|inicio|meados|fim|final) de ([a-z]+)", t)
    if m and mes_de(m.group(2)):
        return proxima(resp, mes_de(m.group(2)), DIA_FASE[m.group(1)])
    if re.search(r"mes que vem|proximo mes", t):
        return resp + pd.Timedelta(days=30)
    for w in re.findall(r"\b(?:em|de|ate|e|no|ao|pra|pro) (?=([a-z]+))", t):
        if mes_de(w):
            return proxima(resp, mes_de(w), 15)
    if re.search(r"verao|fim do ano|fim de ano", t):
        return proxima(resp, 12, 21)
    if "reveillon" in t:
        return proxima(resp, 12, 31)
    return None


def situacao(dias_meta: pd.Series) -> np.ndarray:
    return np.select([dias_meta.isna(), dias_meta > 60, dias_meta > 0, dias_meta >= -90],
                     ["sem_meta", "futura_60d+", "proximos_60d", "passou_ate_90d"], default="passou_90d+")


def main() -> None:
    entradas = [at.PAINEL, TREINOS, ONBOARDING]
    h0 = {p: se.sha(p) for p in entradas}

    p = mostrar("painel rotulado (3 cortes)", pd.read_parquet(at.PAINEL, columns=["user_id", "corte", "treinos_90d", "n_posts_90d"]))
    p["corte"] = pd.to_datetime(p["corte"])
    assert not p.duplicated(["user_id", "corte"]).any()

    t = pd.read_parquet(TREINOS, columns=["user_id", "inicio", "duracao_min", "treino_com"])
    t["inicio"] = pd.to_datetime(t["inicio"])
    t = mostrar("treinos limpos de contas do painel", t[t["user_id"].isin(p["user_id"])], len(t))
    t["companhia"] = t["treino_com"].fillna("").str.strip().ne("")

    partes = []
    for c, b in p.groupby("corte"):
        fim_dia = c + pd.Timedelta(hours=23, minutes=59, seconds=59)
        x = t[(t["inicio"] <= fim_dia) & t["user_id"].isin(b["user_id"])].copy()
        x["dias"] = (fim_dia.normalize() - x["inicio"].dt.normalize()).dt.days
        x = x[x["dias"] < 90]
        g = x.groupby("user_id")
        m4 = x[x["dias"] < 28].groupby("user_id")["duracao_min"].sum()
        m4a = x[(x["dias"] >= 28) & (x["dias"] < 56)].groupby("user_id")["duracao_min"].sum()
        sem = x[x["dias"] < 56].assign(s=lambda d: d["dias"] // 7).groupby("user_id")["s"].nunique()
        ids = b["user_id"]
        f = pd.DataFrame({
            "user_id": ids.values, "corte": c,
            "treinos_90d_conf": ids.map(g.size()).fillna(0).astype(int).values,
            "treinos_14d": ids.map(x[x["dias"] < 14].groupby("user_id").size()).fillna(0).astype(int).values,
            "semanas_paradas_8s": (8 - ids.map(sem).fillna(0)).astype(int).values,
            "queda_minutos_4s": (np.log1p(ids.map(m4).fillna(0)) - np.log1p(ids.map(m4a).fillna(0))).values,
            "pct_treinos_companhia_90d": ids.map(g["companhia"].mean()).fillna(0.0).values,
        })
        partes.append(f)
        print(f"[linhas] corte {c:%d/%m/%Y}: {se.n(len(b))} contas · {se.n(len(x))} treinos nos 90 dias")
    f = pd.concat(partes, ignore_index=True)

    # conferência: a contagem de 90 dias tem de bater com a do painel (mesma janela, mesma tabela)
    chk = p.merge(f[["user_id", "corte", "treinos_90d_conf"]], on=["user_id", "corte"], how="left", validate="1:1")
    dif = int((chk["treinos_90d"] != chk["treinos_90d_conf"]).sum())
    print(f"[conferência] treinos_90d recalculado × painel: {dif} linhas diferentes de {se.n(len(chk))}")
    assert dif == 0

    # meta do onboarding: só respostas até a data do corte contam
    ob = pd.read_csv(ONBOARDING, dtype=str, usecols=["user_id", "respondido_em", "objetivo_texto"])
    ob["respondido_em"] = pd.to_datetime(ob["respondido_em"])
    assert ob["user_id"].is_unique
    ob["data_meta"] = pd.to_datetime([data_meta(tx, r) for tx, r in zip(ob["objetivo_texto"], ob["respondido_em"])])
    print(f"[linhas] onboarding.csv: {se.n(len(ob))} contas · {se.n(int(ob['data_meta'].notna().sum()))} com data de meta")
    antes = len(f)
    f = f.merge(ob[["user_id", "respondido_em", "data_meta"]], on="user_id", how="left", validate="m:1")
    mostrar("+ data da meta (junção m:1 por conta)", f, antes)
    assert len(f) == antes
    depois = f["respondido_em"] > f["corte"]
    print(f"[linhas] respostas depois do corte (contam como sem meta): {int(depois.sum())}")
    dias_meta = (f["data_meta"] - f["corte"]).dt.days.where(~depois)
    f["meta_situacao"] = situacao(dias_meta)
    print(pd.crosstab(f["meta_situacao"], f["corte"].dt.strftime("%d/%m")).to_string())

    f = f[["user_id", "corte"] + NOVAS_NUM + NOVAS_CAT]
    assert not f[NOVAS_NUM].isna().any().any()
    print(f[NOVAS_NUM].describe().T[["mean", "50%", "max"]].round(3).to_string())
    f.to_parquet(DESTINO, index=False)
    print(f"[linhas] salvo: {se.n(len(f))} linhas em {DESTINO.relative_to(RAIZ)}")

    alterados = [q.name for q, h in h0.items() if se.sha(q) != h]
    assert not alterados, f"arquivos alterados: {alterados}"
    print("entradas inalteradas (SHA-256)")


if __name__ == "__main__":
    main()
