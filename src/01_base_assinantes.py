"""Base de assinantes pagantes ativos em cada data de foto, com variáveis e rótulo.

Fotos: 31/05/2026 (treino), 31/07/2026 (teste) e 30/09/2026 (corte, sem rótulo).
Variáveis usam só informação até o fim do dia da foto (horário de Brasília).
Rótulo churn_60d: assinatura_expirada nos 60 dias seguintes à foto.
Saída: dados/processados/base_assinantes_fotos.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
BRUTOS = RAIZ / "dados" / "brutos"
PROC = RAIZ / "dados" / "processados"
CORTE = pd.Timestamp("2026-09-30 23:59:59")
FOTOS = ["2026-05-31", "2026-07-31", "2026-09-30"]

# Receita líquida mensal por plano e canal (premissas da seção 03 do enunciado).
TAXA = {"app_store": 0.15, "google_play": 0.15, "web_cartao": 0.035, "web_pix": 0.0099}
PRECO_MENSAL = {"mensal": 39.90, "anual": 299.90 / 12}


def log(msg, n=None):
    print(f"{msg}: {n:,}".replace(",", ".") if n is not None else msg)


def para_brasilia(s: pd.Series) -> pd.Series:
    """Lojas gravam em UTC ('Z'); o site grava em horário de Brasília."""
    utc = s.str.endswith("Z")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[utc] = (pd.to_datetime(s[utc], utc=True)
                .dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None))
    out[~utc] = pd.to_datetime(s[~utc])
    return out


# ---------------------------------------------------------------- leitura
ass = pd.read_csv(BRUTOS / "assinaturas.csv")
ev = pd.read_csv(BRUTOS / "eventos_assinatura.csv")
usu = pd.read_csv(BRUTOS / "usuarios.csv")
uso = pd.read_csv(BRUTOS / "uso_mensal.csv")
log("assinaturas.csv", len(ass))
log("eventos_assinatura.csv", len(ev))
log("usuarios.csv", len(usu))
log("uso_mensal.csv", len(uso))

ev["dt"] = para_brasilia(ev["data_hora"])
n0 = len(ev)
ev = ev[ev["dt"] <= CORTE]
log("eventos até o corte (removidos depois do corte)", n0 - len(ev))

# ------------------------------------------------- início e fim por assinatura
ini_ev = ev[ev.evento == "assinatura_iniciada"].groupby("user_id").dt.min()
fim_ev = ev[ev.evento == "assinatura_expirada"].groupby("user_id").dt.min()

n0 = len(ass)
ass = ass[ass.plano_atual != "cortesia"].copy()
log("assinaturas sem cortesia/interno (removidas)", n0 - len(ass))

ass["inicio_dt"] = ass.user_id.map(ini_ev)
sem_evento = ass.inicio_dt.isna()
ass.loc[sem_evento, "inicio_dt"] = pd.to_datetime(ass.loc[sem_evento, "inicio"])
log("início vindo de assinaturas.csv (anterior a 07/2024)", int(sem_evento.sum()))
ass["fim_dt"] = ass.user_id.map(fim_ev)

# ------------------------------------------------------------- usuários
usu["sexo_pad"] = usu.sexo.str.lower().str[0].map({"f": "F", "m": "M"})
usu["nasc"] = pd.to_datetime(usu.data_nascimento, errors="coerce")
usu["sistema_pad"] = usu.sistema.str.lower()
usu = usu[["user_id", "sexo_pad", "nasc", "sistema_pad", "relogio_conectado", "canal_aquisicao"]]

for c in ["atividades", "atividades_ar_livre", "atividades_video", "minutos", "dias_ativos", "sessoes_app"]:
    uso[c] = pd.to_numeric(uso[c])

# Treinos: uso_mensal só conta treinos de origem "app" (deixa de fora Garmin e
# Apple Health), então contagem, minutos e dias vêm de atividades.parquet.
atv = pd.read_parquet(BRUTOS / "atividades.parquet",
                      columns=["user_id", "inicio", "tipo", "duracao_min", "origem"])
log("\natividades.parquet", len(atv))
n0 = len(atv)
atv = atv.drop_duplicates()
log("linhas duplicadas removidas", n0 - len(atv))
atv["dt"] = pd.to_datetime(atv.inicio)
garmin = atv.origem == "garmin"
atv.loc[garmin, "dt"] = atv.loc[garmin, "dt"] - pd.Timedelta(hours=3)  # Garmin em UTC
log("treinos Garmin convertidos de UTC para Brasília", int(garmin.sum()))
n0 = len(atv)
atv = atv[atv.dt <= CORTE]
log("treinos depois do corte removidos", n0 - len(atv))
TIPO = {"run": "corrida", "walk": "caminhada", "ride": "pedal", "strength": "forca"}
atv["tipo"] = atv.tipo.replace(TIPO)
atv["ar_livre"] = atv.tipo.isin(["corrida", "caminhada", "pedal"]).astype(int)
atv["dia"] = atv.dt.dt.normalize()


def foto(data: str) -> pd.DataFrame:
    D = pd.Timestamp(data) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    print(f"\n=== Foto {data}")
    b = ass[(ass.inicio_dt <= D) & (ass.fim_dt.isna() | (ass.fim_dt > D))].copy()
    log("assinantes pagantes ativos", len(b))
    b["data_foto"] = pd.Timestamp(data)

    # rótulo
    fim60 = D + pd.Timedelta(days=60)
    if fim60 <= CORTE:
        b["churn_60d"] = (b.fim_dt.notna() & (b.fim_dt <= fim60)).astype(int)
        log("saíram em 60 dias", int(b.churn_60d.sum()))
        print(f"taxa de saída em 60 dias: {b.churn_60d.mean():.1%}")
    else:
        b["churn_60d"] = np.nan
        print("rótulo indisponível (janela passa do corte)")

    # tempo de casa e próxima renovação
    b["tempo_casa_meses"] = (D - b.inicio_dt).dt.days / 30.44
    def proxima_renovacao(inicio, plano):
        ciclo = 12 if plano == "anual" else 1
        meses = (D.year - inicio.year) * 12 + (D.month - inicio.month)
        n = max(meses // ciclo, 0)
        cand = inicio + pd.DateOffset(months=n * ciclo)
        while cand <= D:
            n += 1
            cand = inicio + pd.DateOffset(months=n * ciclo)
        return cand

    prox = [proxima_renovacao(i, p) for i, p in zip(b.inicio_dt, b.plano_atual)]
    b["dias_ate_renovacao"] = (pd.to_datetime(prox) - D).days

    # situação da renovação automática na foto (último evento liga/desliga)
    e = ev[(ev.dt <= D) & ev.evento.isin(["renovacao_automatica_desligada", "renovacao_automatica_religada"])]
    ult = e.sort_values("dt").groupby("user_id").evento.last()
    b["renov_desligada"] = (b.user_id.map(ult) == "renovacao_automatica_desligada").astype(int)
    e = ev[(ev.dt <= D) & (ev.dt > D - pd.Timedelta(days=90)) & (ev.evento == "periodo_carencia")]
    b["carencia_90d"] = b.user_id.isin(e.user_id).astype(int)

    # valor
    b["receita_liq_mes"] = [PRECO_MENSAL[p] * (1 - TAXA[c]) for p, c in zip(b.plano_atual, b.canal_cobranca)]
    b["receita_liq_acumulada"] = b.receita_liq_mes * b.tempo_casa_meses

    # uso: 3 meses fechados até a foto (mês da foto e os 2 anteriores)
    meses = pd.period_range(end=pd.Period(data, "M"), periods=3, freq="M").astype(str).tolist()
    u = uso[uso.mes.isin(meses)]
    grade = pd.MultiIndex.from_product([b.user_id, meses], names=["user_id", "mes"]).to_frame(index=False)
    u = grade.merge(u, on=["user_id", "mes"], how="left")
    sem_linha = u.atividades.isna().sum()
    u = u.fillna(0)
    log(f"usuário-mês sem linha em uso_mensal ({meses[0]} a {meses[-1]}), tratados como 0", int(sem_linha))
    feats = pd.DataFrame({"sessoes_app_mes": u.groupby("user_id").sessoes_app.mean()})

    ini_janela = pd.Period(meses[0], "M").start_time
    t = atv[(atv.dt >= ini_janela) & (atv.dt <= D) & atv.user_id.isin(b.user_id)].copy()
    t["mes"] = t.dt.dt.to_period("M").astype(str)
    log("treinos na janela de 3 meses", len(t))
    pm = t.groupby(["user_id", "mes"]).agg(ativ=("dt", "size"), minutos=("duracao_min", "sum"),
                                           dias=("dia", "nunique"))
    pm = grade.set_index(["user_id", "mes"]).join(pm).fillna(0).reset_index()
    g = pm.groupby("user_id")
    feats["ativ_mes"] = g.ativ.mean()
    feats["minutos_mes"] = g.minutos.mean()
    feats["dias_ativos_mes"] = g.dias.mean()
    feats["meses_sem_treino_3m"] = g.ativ.apply(lambda s: int((s == 0).sum()))
    ultimo = pm[pm.mes == meses[-1]].set_index("user_id").dias
    anteriores = pm[pm.mes != meses[-1]].groupby("user_id").dias.mean()
    feats["tendencia_dias"] = ultimo - anteriores  # queda < 0
    feats["pct_ar_livre"] = (t.groupby("user_id").ar_livre.mean()).reindex(feats.index).fillna(0)
    feats["pct_relogio"] = (t.groupby("user_id").origem.apply(lambda s: (s != "app").mean())
                            ).reindex(feats.index).fillna(0)
    ult = atv[(atv.dt <= D) & atv.user_id.isin(b.user_id)].groupby("user_id").dt.max()
    feats["dias_desde_ultimo_treino"] = ((D - ult).dt.days).reindex(feats.index)
    # sem treino em 2026 até a foto: limite no início do arquivo de treinos
    sem = feats.dias_desde_ultimo_treino.isna()
    feats.loc[sem, "dias_desde_ultimo_treino"] = (D - pd.Timestamp("2026-01-01")).days
    log("assinantes sem nenhum treino em 2026 até a foto", int(sem.sum()))
    b = b.merge(feats, left_on="user_id", right_index=True, how="left")

    n0 = len(b)
    b = b.merge(usu, on="user_id", how="left")
    assert len(b) == n0
    b["idade"] = ((D - b.nasc).dt.days / 365.25).round()
    b.loc[(b.idade < 14) | (b.idade > 90), "idade"] = np.nan
    b["tem_relogio"] = (b.relogio_conectado != "nenhum").astype(int)
    log("linhas após junção com usuarios (sem perda)", len(b))
    return b.drop(columns=["nasc", "inicio", "data_fim", "motivo_fim", "status_atual", "renovacao_automatica"])


base = pd.concat([foto(d) for d in FOTOS], ignore_index=True)
PROC.mkdir(parents=True, exist_ok=True)
base.to_parquet(PROC / "base_assinantes_fotos.parquet", index=False)
log("\nlinhas gravadas em base_assinantes_fotos.parquet", len(base))
