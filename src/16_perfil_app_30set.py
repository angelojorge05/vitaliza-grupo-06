"""Perfil de cada assinante em 30/09/2026 para o app de retenção (app/app_retencao.py; decisão 142).

Junta, numa linha por assinante ativo em 30/09:
- as 23 variáveis do modelo congelado (base_assinantes_2026-09-30) e o score (src/13_modelo_final.py);
- a persona da segmentação de referência (decisão 47);
- os campos do prompt da GenAI (saidas/briefing_genai.md, seção 4) que ainda não existiam para 30/09:
  treinos_14d, semanas_paradas_8s, pct_ar_livre_90d (corrida, caminhada e pedal, como em src/01), situação da
  meta do onboarding (regras de src/features_novas_cortes.py) e a variante da mensagem que sai dela;
- o grupo de controle de 10%: sorteio fixo por user_id (hash), que nunca recebe mensagem.

Janela por dias, como em src/base_assinantes.py: dias = 30/09 − data do treino; "14 dias" = dias < 14.
Só lê arquivos; grava dados/processados/perfil_app_30set.parquet (fora do git).
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import features_novas_cortes as fn  # noqa: E402

PROC = RAIZ / "dados" / "processados"
CORTE = pd.Timestamp("2026-09-30")
FIM_DIA = CORTE + pd.Timedelta(hours=23, minutes=59, seconds=59)
AR_LIVRE = ["corrida", "caminhada", "pedal"]
FRACAO_CONTROLE = 0.10
SAL_CONTROLE = "vitaliza-controle-2026"  # muda o sorteio só se o grupo decidir sortear de novo
VARIANTE = {"proximos_60d": "reta_final", "passou_ate_90d": "proxima_meta"}  # o resto: voltar_ao_ritmo
DESTINO = PROC / "perfil_app_30set.parquet"


def mostrar(rotulo, d, antes=None):
    extra = "" if antes is None else f" (antes {antes:,})"
    print(f"[linhas] {rotulo}: {len(d):,}{extra}")
    return d


def no_controle(user_id: str) -> bool:
    h = int(hashlib.sha256(f"{SAL_CONTROLE}:{user_id}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < FRACAO_CONTROLE


def main():
    base = mostrar("base 30/09", pd.read_parquet(PROC / "base_assinantes_2026-09-30.parquet"))
    score = mostrar("score do modelo final", pd.read_parquet(PROC / "score_30set_modelo_final.parquet"))
    assert base.user_id.is_unique and score.user_id.is_unique
    d = base.merge(score[["user_id", "persona", "score", "dentro_do_corte"]], on="user_id", how="left", validate="1:1")
    mostrar("base × score (1:1)", d, len(base))
    assert d.score.notna().all() and d.persona.notna().all()

    # treinos até 30/09, janela de 90 dias
    t = pd.read_parquet(PROC / "atividades_limpa_v2.parquet", columns=["user_id", "inicio", "tipo"])
    t["inicio"] = pd.to_datetime(t["inicio"])
    t = t[(t.inicio <= FIM_DIA) & t.user_id.isin(d.user_id)].copy()
    t["dias"] = (FIM_DIA.normalize() - t.inicio.dt.normalize()).dt.days
    t = mostrar("treinos dos ativos nos 90 dias até 30/09", t[t.dias < 90])
    t["ar_livre"] = t.tipo.isin(AR_LIVRE)
    por = pd.DataFrame({
        "treinos_14d": t[t.dias < 14].groupby("user_id").size(),
        "semanas_com_treino_8s": t[t.dias < 56].assign(s=lambda x: x.dias // 7).groupby("user_id").s.nunique(),
        "pct_ar_livre_90d": t.groupby("user_id").ar_livre.mean() * 100,
        "treinos_90d_conf": t.groupby("user_id").size(),
    }).rename_axis("user_id").reset_index()
    antes = len(d)
    d = d.merge(por, on="user_id", how="left", validate="1:1")
    mostrar("+ treinos por conta (1:1)", d, antes)
    d["treinos_14d"] = d.treinos_14d.fillna(0).astype(int)
    d["semanas_paradas_8s"] = (8 - d.semanas_com_treino_8s.fillna(0)).astype(int)
    d["pct_ar_livre_90d"] = d.pct_ar_livre_90d.round(0)  # vazio = sem treino nos 90 dias
    dif = int((d.treinos_90d_conf.fillna(0) != d.treinos_90d).sum())
    print(f"[conferência] treinos_90d recalculado × base: {dif} contas diferentes")
    assert dif == 0
    d = d.drop(columns=["semanas_com_treino_8s", "treinos_90d_conf"])

    # objetivo do onboarding: família (decisão 55), marca de evento e situação da meta em 30/09
    fam = pd.read_parquet(PROC / "objetivo_familia_contas.parquet", columns=["user_id", "familia", "objetivo_com_evento"])
    antes = len(d)
    d = d.merge(fam, on="user_id", how="left", validate="1:1")
    mostrar("+ família do objetivo (1:1)", d, antes)
    ob = pd.read_csv(RAIZ / "dados" / "brutos" / "onboarding.csv", dtype=str, usecols=["user_id", "respondido_em", "objetivo_texto"])
    ob = ob[ob.user_id.isin(d.user_id)].copy()
    assert ob.user_id.is_unique
    ob["respondido_em"] = pd.to_datetime(ob.respondido_em)
    ob["data_meta"] = pd.to_datetime([fn.data_meta(x, r) for x, r in zip(ob.objetivo_texto, ob.respondido_em)])
    antes = len(d)
    d = d.merge(ob[["user_id", "respondido_em", "data_meta"]], on="user_id", how="left", validate="1:1")
    mostrar("+ data da meta (1:1)", d, antes)
    dias_meta = (d.data_meta - CORTE).dt.days.where(~(d.respondido_em > CORTE))
    d["meta_situacao"] = fn.situacao(dias_meta)
    d["variante"] = d.meta_situacao.map(VARIANTE).fillna("voltar_ao_ritmo")
    d = d.drop(columns=["respondido_em", "data_meta"])

    d["grupo_controle"] = d.user_id.map(no_controle)
    print(f"[controle] {int(d.grupo_controle.sum()):,} de {len(d):,} ({100 * d.grupo_controle.mean():.1f}%) no grupo de controle")

    seg = d[(d.dentro_do_corte == 1) & (d.plano_atual == "mensal") & (d.persona != "Parado (anual dormente)")]
    print(f"[segmento] mensais contatáveis no corte: {len(seg):,} · fora do controle: {int((~seg.grupo_controle).sum()):,}")
    print("[segmento] situação da meta:", seg.meta_situacao.value_counts().to_dict())
    print("[segmento] variante:", seg.variante.value_counts().to_dict())

    d.to_parquet(DESTINO, index=False)
    print(f"[saída] {DESTINO.relative_to(RAIZ)}: {len(d):,} linhas, {d.shape[1]} colunas")


if __name__ == "__main__":
    main()
