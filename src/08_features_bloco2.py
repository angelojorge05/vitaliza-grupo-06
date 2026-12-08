"""Bloco 2 de hipóteses: uso fino, rede social e suporte.

H5  Queda de uso fina: a média mensal esconde semanas paradas e quedas recentes.
H6  Isolamento social: quem tem pouca rede (seguidores, companhia, posts) sai mais, e a saída
    dos amigos puxa a própria (contágio).
H7  Problema técnico, de cobrança ou pedido de cancelamento no suporte antecede a saída.

Duas partes:
  A) Mudou em 2026? Uso (sessões no app), posts e chamados por assinante ativo, mês a mês.
     uso_mensal cobre jan/2025-set/2026; posts e chamados só começam em 07/2025.
  B) Variáveis por assinante em cada foto (31/05, 31/07, 30/09), com janelas que terminam no
     fim do dia da foto, e cruzamento com churn_60d nas fotos com rótulo.

Fora do modelo, por serem retratos de 01/10/2026 (vazariam o futuro nas fotos passadas):
usuarios.versao_app e tickets.status. O status na foto sai de resolvido_em.

Entradas: dados/brutos/{assinaturas,eventos_assinatura,atividades.parquet,amizades,
          feed_posts,tickets_suporte,uso_mensal}; dados/processados/base_assinantes_fotos.parquet
Saídas:   dados/processados/features_bloco2.parquet; saidas/bloco2_*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
BRUTOS = RAIZ / "dados" / "brutos"
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"
CORTE = pd.Timestamp("2026-09-30 23:59:59")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def log(msg, n=None):
    print(f"{msg}: " + f"{n:,}".replace(",", ".") if n is not None else msg)


def para_brasilia(s: pd.Series) -> pd.Series:
    utc = s.str.endswith("Z")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[utc] = (pd.to_datetime(s[utc], utc=True)
                .dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None))
    out[~utc] = pd.to_datetime(s[~utc])
    return out


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    den = 1 + z**2 / n
    centro = (p + z**2 / (2 * n)) / den
    meia = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centro - meia, centro + meia


# =================================================================== leitura
ass = pd.read_csv(BRUTOS / "assinaturas.csv", usecols=["user_id", "plano_atual", "inicio"])
ev = pd.read_csv(BRUTOS / "eventos_assinatura.csv", usecols=["user_id", "data_hora", "evento"])
ev["dt"] = para_brasilia(ev.data_hora)
ev = ev[ev.dt <= CORTE]
ass = ass[ass.plano_atual != "cortesia"].copy()
ass["ini"] = ass.user_id.map(ev[ev.evento == "assinatura_iniciada"].groupby("user_id").dt.min()
                             ).fillna(pd.to_datetime(ass.inicio))
ass["fim"] = ass.user_id.map(ev[ev.evento == "assinatura_expirada"].groupby("user_id").dt.min())
log("assinaturas pagantes", len(ass))

# treinos: mesmas regras de src/01 (duplicatas, Garmin em UTC, corte)
atv = pd.read_parquet(BRUTOS / "atividades.parquet",
                      columns=["user_id", "inicio", "tipo", "duracao_min", "origem", "gps_ok",
                               "treino_com"])
log("\natividades.parquet", len(atv))
n0 = len(atv)
atv = atv.drop_duplicates(subset=["user_id", "inicio", "tipo", "duracao_min", "origem"])
log("duplicatas removidas", n0 - len(atv))
atv["dt"] = pd.to_datetime(atv.inicio)
g = atv.origem == "garmin"
atv.loc[g, "dt"] -= pd.Timedelta(hours=3)
n0 = len(atv)
atv = atv[atv.dt <= CORTE]
log("treinos depois do corte removidos", n0 - len(atv))
atv["dia"] = atv.dt.dt.normalize()
atv["com_companhia"] = (atv.treino_com.fillna("").str.strip() != "").astype(int)
log("treinos com companhia marcada (treino_com não vazio)", int(atv.com_companhia.sum()))

amz = pd.read_csv(BRUTOS / "amizades.csv")
amz["desde"] = pd.to_datetime(amz.desde)
log("\namizades.csv", len(amz))
n0 = len(amz)
amz = amz[amz.desde <= CORTE]
log("relações de seguir criadas depois do corte removidas", n0 - len(amz))

posts = pd.read_csv(BRUTOS / "feed_posts.csv", usecols=["user_id", "data_hora", "curtidas"])
posts["dt"] = pd.to_datetime(posts.data_hora)  # sem "Z": horário de Brasília (posts só de 6h a 22h)
log("\nfeed_posts.csv", len(posts))
n0 = len(posts)
posts = posts[posts.dt <= CORTE]
log("posts depois do corte removidos", n0 - len(posts))

tk = pd.read_csv(BRUTOS / "tickets_suporte.csv",
                 usecols=["user_id", "aberto_em", "categoria_atendente", "resolvido_em"])
tk["aberto"] = pd.to_datetime(tk.aberto_em)
tk["resolvido"] = pd.to_datetime(tk.resolvido_em) + pd.Timedelta(hours=23, minutes=59)  # só a data
log("\ntickets_suporte.csv", len(tk))
n0 = len(tk)
tk = tk[tk.aberto <= CORTE]
log("chamados depois do corte removidos", n0 - len(tk))

uso = pd.read_csv(BRUTOS / "uso_mensal.csv", usecols=["user_id", "mes", "sessoes_app"])
uso["sessoes_app"] = pd.to_numeric(uso.sessoes_app)

SAIDAS.mkdir(exist_ok=True)

# ====================================================== A) mudou em 2026?
print("\n" + "=" * 70 + "\nA) Uso, posts e chamados por assinante ativo, mês a mês")
linhas = []
for m in pd.period_range("2025-01", "2026-09", freq="M"):
    s, e = m.start_time, m.end_time
    at = ass[(ass.ini <= e) & (ass.fim.isna() | (ass.fim >= s))].user_id  # ativo em algum dia do mês
    u = uso[(uso.mes == str(m)) & uso.user_id.isin(at)].set_index("user_id").sessoes_app
    u = u.reindex(at).fillna(0)  # sem linha no mês = 0 sessões (decisoes.md)
    p = posts[(posts.dt >= s) & (posts.dt <= e) & posts.user_id.isin(at)]
    t = tk[(tk.aberto >= s) & (tk.aberto <= e) & tk.user_id.isin(at)]
    linha = {"mes": str(m), "assinantes": len(at), "sessoes_media": u.mean(),
             "pct_sem_sessao": (u == 0).mean(),
             "posts_por_100": len(p) / len(at) * 100 if s >= pd.Timestamp("2025-07-01") else np.nan,
             "chamados_por_1000": len(t) / len(at) * 1000 if s >= pd.Timestamp("2025-07-01") else np.nan}
    for c in ["cancelamento", "tecnico", "cobranca"]:
        linha[f"cham_{c}_por_1000"] = ((t.categoria_atendente == c).sum() / len(at) * 1000
                                       if s >= pd.Timestamp("2025-07-01") else np.nan)
    linhas.append(linha)
mensal = pd.DataFrame(linhas)
print(mensal.round(2).to_string(index=False))
mensal.to_csv(SAIDAS / "bloco2_mensal_uso_posts_chamados.csv", index=False)
m25 = mensal[mensal.mes.between("2025-07", "2025-09")]
m26 = mensal[mensal.mes.between("2026-07", "2026-09")]
print("\njul-set/2025 x jul-set/2026 (mesmos meses, únicos com as três fontes nos dois anos):")
for c in mensal.columns[2:]:
    print(f"  {c:<28} {m25[c].mean():8.2f} -> {m26[c].mean():8.2f}")
a25 = mensal[mensal.mes.between("2025-01", "2025-09")]
a26 = mensal[mensal.mes.between("2026-01", "2026-09")]
print(f"sessões/assinante jan-set: 2025 {a25.sessoes_media.mean():.2f} -> 2026 {a26.sessoes_media.mean():.2f}; "
      f"% sem sessão {a25.pct_sem_sessao.mean():.1%} -> {a26.pct_sem_sessao.mean():.1%}")


# ============================================== B) variáveis por foto (modelo)
print("\n" + "=" * 70 + "\nB) Variáveis do Bloco 2 por foto")
base = pd.read_parquet(PROC / "base_assinantes_fotos.parquet",
                       columns=["assinatura_id", "user_id", "data_foto", "churn_60d"])
log("linhas em base_assinantes_fotos.parquet", len(base))


def contar(df, ids, col="user_id"):
    return ids.map(df.groupby(col).size()).fillna(0).astype(int)


def feats_foto(b: pd.DataFrame) -> pd.DataFrame:
    D = b.data_foto.iloc[0] + pd.Timedelta(hours=23, minutes=59, seconds=59)
    dia_D = b.data_foto.iloc[0]
    ids = b.user_id
    print(f"\n--- foto {dia_D:%d/%m/%Y}: {len(b):,} assinantes".replace(",", "."))
    out = pd.DataFrame({"assinatura_id": b.assinatura_id.values, "user_id": ids.values,
                        "data_foto": b.data_foto.values})
    ids = out.user_id

    # ---------------- H5 uso fino (treinos de 2026; 90 dias cabem nas três fotos)
    t = atv[(atv.dt <= D) & (atv.dt > D - pd.Timedelta(days=90)) & atv.user_id.isin(ids)]
    log("treinos nos 90 dias até a foto", len(t))
    out["treinos_14d"] = contar(t[t.dt > D - pd.Timedelta(days=14)], ids)
    t56 = t[t.dt > D - pd.Timedelta(days=56)]
    semana = ((D - t56.dt).dt.days // 7).clip(upper=7)  # 0 = semana mais recente
    ativas = t56.assign(semana=semana).groupby("user_id").semana.nunique()
    out["semanas_paradas_8s"] = 8 - ids.map(ativas).fillna(0).astype(int)
    m4 = t[t.dt > D - pd.Timedelta(days=28)].groupby("user_id").duracao_min.sum()
    m4a = t[(t.dt <= D - pd.Timedelta(days=28)) & (t.dt > D - pd.Timedelta(days=56))
            ].groupby("user_id").duracao_min.sum()
    out["queda_minutos_4s"] = (np.log1p(ids.map(m4).fillna(0)) - np.log1p(ids.map(m4a).fillna(0)))
    dias = t[["user_id", "dia"]].drop_duplicates().sort_values(["user_id", "dia"])
    dias["gap"] = dias.groupby("user_id").dia.diff().dt.days
    gst = dias.groupby("user_id").gap.agg(["mean", "std", "count"])
    cv = (gst["std"] / gst["mean"]).where(gst["count"] >= 3)  # 3+ intervalos = 4+ dias de treino
    out["poucos_dias_treino_90d"] = ids.map(cv).isna().astype(int)
    out["irregularidade_90d"] = ids.map(cv).fillna(0)
    log("assinantes com menos de 4 dias de treino em 90 dias (irregularidade = 0, marcados)",
        int(out.poucos_dias_treino_90d.sum()))
    gps = t.groupby("user_id").gps_ok.agg(lambda s: (~s).mean())
    out["pct_gps_falha_90d"] = ids.map(gps).fillna(0)

    # ---------------- H6 rede social
    a = amz[amz.desde <= D]
    out["n_seguidores"] = contar(a, ids, "seguido_id")
    out["n_seguindo"] = contar(a, ids, "seguidor_id")
    out["seguidores_novos_90d"] = contar(a[a.desde > D - pd.Timedelta(days=90)], ids, "seguido_id")
    out["pct_treinos_companhia_90d"] = ids.map(t.groupby("user_id").com_companhia.mean()).fillna(0)
    p = posts[(posts.dt <= D) & (posts.dt > D - pd.Timedelta(days=90))]
    out["posts_90d"] = contar(p, ids)
    # curtidas: retrato da exportação, pode incluir curtidas recebidas depois da foto
    out["curtidas_por_post_90d"] = ids.map(p.groupby("user_id").curtidas.mean()).fillna(0)
    saiu90 = ass[(ass.fim <= D) & (ass.fim > D - pd.Timedelta(days=90))].user_id
    seg = a[a.seguidor_id.isin(ids)]
    out["seguidos_que_sairam_90d"] = contar(seg[seg.seguido_id.isin(saiu90)], ids, "seguidor_id")
    log("relações de seguir até a foto", len(a))

    # ---------------- H7 suporte
    k = tk[(tk.aberto <= D) & (tk.aberto > D - pd.Timedelta(days=90))]
    out["chamados_90d"] = contar(k, ids)
    for c in ["tecnico", "cobranca", "cancelamento"]:
        out[f"chamado_{c}_90d"] = contar(k[k.categoria_atendente == c], ids).clip(upper=1)
    pend = tk[(tk.aberto <= D) & (tk.resolvido.isna() | (tk.resolvido > D))]
    out["chamado_pendente_na_foto"] = ids.isin(pend.user_id).astype(int)
    log("chamados nos 90 dias até a foto", len(k))
    return out


fb = pd.concat([feats_foto(g) for _, g in base.groupby("data_foto")], ignore_index=True)
assert len(fb) == len(base) and not fb.isna().any().any()
log("\nlinhas após criar variáveis (sem perda, sem vazio)", len(fb))
fb.to_parquet(PROC / "features_bloco2.parquet", index=False)
log("linhas gravadas em features_bloco2.parquet", len(fb))
NOVAS = [c for c in fb.columns if c not in ("assinatura_id", "user_id", "data_foto")]

# cruzamento com churn_60d nas fotos com rótulo
rot = fb.merge(base[["assinatura_id", "data_foto", "churn_60d"]], on=["assinatura_id", "data_foto"])
rot = rot[rot.churn_60d.notna()]
cruz = []
for v in NOVAS:
    x = rot[v]
    if x.nunique() <= 4:
        faixa = x.astype(str)
    elif (x == 0).mean() > 0.5:  # maioria zero: 0 x positivos em 2 faixas
        pos = x[x > 0]
        corte = pos.median()
        faixa = np.select([x == 0, x <= corte], ["0", f"(0, {corte:.3g}]"], f"> {corte:.3g}")
    else:
        faixa = pd.qcut(x, 4, duplicates="drop").astype(str)
    t = (rot.assign(faixa=faixa).groupby(["data_foto", "faixa"], observed=True).churn_60d
         .agg(n="size", saidas="sum").reset_index())
    t["taxa"] = t.saidas / t.n
    t["ic_inf"], t["ic_sup"] = wilson(t.saidas, t.n)
    t.insert(0, "variavel", v)
    cruz.append(t)
cruz = pd.concat(cruz, ignore_index=True)
cruz["data_foto"] = pd.to_datetime(cruz.data_foto).dt.strftime("%Y-%m-%d")
cruz.to_csv(SAIDAS / "bloco2_cruzamentos_fotos.csv", index=False)
print(cruz.assign(taxa=cruz.taxa.map("{:.1%}".format),
                  ic=cruz.apply(lambda r: f"[{r.ic_inf:.1%}, {r.ic_sup:.1%}]", axis=1))
      .drop(columns=["ic_inf", "ic_sup"]).to_string())

print("\nResumo das variáveis por foto (média):")
print(fb.groupby("data_foto")[NOVAS].mean().T.round(3).to_string())
