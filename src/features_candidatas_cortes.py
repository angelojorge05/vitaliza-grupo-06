"""Variáveis candidatas para o XGBoost de churn por persona (pedido do usuário, 12/12/2026), nos cortes do painel rotulado.

Uma linha por user_id × corte (30/04, 31/05, 30/06), só com informação até o fim do dia do corte. Famílias:
- A (já no painel, fora do modelo): lidas direto em src/selecao_features_xgb.py; aqui só as derivadas que precisam de cuidado.
- B (lógica do branch feature-engineering-hipoteses, ainda não testadas): irregularidade_90d, poucos_dias_treino_90d,
  pct_gps_falha_90d, seguidores_novos_90d, seguidos_que_sairam_90d, chamado_{tecnico,cobranca,cancelamento}_90d,
  chamado_pendente, sofreu_reajuste.
- C (nosso projeto): 5 componentes principais dos embeddings do objetivo do onboarding (decisão 54) + sem_embedding.
- D (combinações): razao_sessoes_mes_3m, razao_treinos_30d_90d, razao_min_treino_30d_90d, gap_dias_semana.
Carregadores de src/base_assinantes.py (decisão 16: pagamentos sem duplicatas; UTC → Brasília; sem cortesia/teste).
Só lê arquivos; grava dados/processados/features_candidatas_cortes.parquet.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arvore_threshold_esfriando as at  # noqa: E402
import base_assinantes as bs  # noqa: E402
import simulador_churn_esfriando as se  # noqa: E402
from utils import mostrar, para_brasilia  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
BRUTOS, PROC = RAIZ / "dados" / "brutos", RAIZ / "dados" / "processados"
TREINOS = PROC / "atividades_limpa_v2.parquet"
EMB = PROC / "objetivo_embeddings.parquet"
FAM = PROC / "objetivo_familia_contas.parquet"
DESTINO = PROC / "features_candidatas_cortes.parquet"
N_PCA = 5
FAMILIA_B = ["irregularidade_90d", "poucos_dias_treino_90d", "pct_gps_falha_90d", "seguidores_novos_90d", "seguidos_que_sairam_90d",
             "chamado_tecnico_90d", "chamado_cobranca_90d", "chamado_cancelamento_90d", "chamado_pendente", "sofreu_reajuste"]
FAMILIA_C = [f"obj_pc{i + 1}" for i in range(N_PCA)] + ["sem_embedding"]
FAMILIA_D = ["razao_sessoes_mes_3m", "razao_treinos_30d_90d", "razao_min_treino_30d_90d", "gap_dias_semana"]
# n_renovacoes e n_carencia do painel só são contadas para quem já desligou/religou a renovação automática (o índice de
# `sit` em src/base_assinantes.py vem desses eventos): viram um substituto de renovacao_desligada. Aqui, a contagem certa.
# Corrigido na origem na decisão 63: desde então as colunas do painel são iguais a estas em 100% das linhas.
FAMILIA_A_CORRIGIDA = ["n_renovacoes_ate_corte", "n_carencia_ate_corte"]


def contar(df: pd.DataFrame, ids: pd.Series, col: str = "user_id") -> np.ndarray:
    return ids.map(df.groupby(col).size()).fillna(0).astype(int).to_numpy()


def main() -> None:
    entradas = [at.PAINEL, TREINOS, EMB, FAM] + [BRUTOS / x for x in ["pagamentos.csv", "amizades.csv", "tickets_suporte.csv", "assinaturas.csv"]]
    h0 = {p: se.sha(p) for p in entradas}

    p = mostrar("painel rotulado (3 cortes)", pd.read_parquet(at.PAINEL, columns=[
        "user_id", "corte", "sessoes_app_mes", "sessoes_app_3m", "treinos_30d", "treinos_90d", "minutos_30d", "minutos_90d",
        "dias_ativos_mes", "dias_semana_declarado"]))
    assert not p.duplicated(["user_id", "corte"]).any()

    f = bs.Fontes()
    t = pd.read_parquet(TREINOS, columns=["user_id", "inicio", "gps_ok"])
    t["inicio"] = pd.to_datetime(t["inicio"])
    t = mostrar("treinos limpos de contas do painel", t[t["user_id"].isin(p["user_id"])], len(t))
    tk = pd.read_csv(BRUTOS / "tickets_suporte.csv", dtype=str, usecols=["user_id", "aberto_em", "categoria_atendente", "resolvido_em"])
    tk["dt"] = para_brasilia(tk["aberto_em"])
    tk["resolvido"] = pd.to_datetime(tk["resolvido_em"], errors="coerce") + pd.Timedelta(hours=23, minutes=59, seconds=59)  # só a data
    tk = mostrar("chamados com data de abertura válida", tk.dropna(subset=["dt"]), len(tk))
    fim_assin = f.assin.dropna(subset=["fim_d"])[["user_id", "fim_d"]]
    aprov = f.pag[f.pag["status"] == "aprovado"]

    partes = []
    for c, b in p.groupby("corte"):
        D = pd.Timestamp(c) + pd.Timedelta(hours=23, minutes=59, seconds=59)
        ids = b["user_id"].reset_index(drop=True)
        o = pd.DataFrame({"user_id": ids, "corte": c})

        # treinos: irregularidade (CV dos intervalos entre dias de treino, 4+ dias) e falha de GPS, em 90 dias (dias < 90)
        x = t[(t["inicio"] <= D) & t["user_id"].isin(ids)].copy()
        x["dias"] = (D.normalize() - x["inicio"].dt.normalize()).dt.days
        x = x[x["dias"] < 90]
        dias = x[["user_id", "dias"]].drop_duplicates().sort_values(["user_id", "dias"])
        dias["gap"] = dias.groupby("user_id")["dias"].diff()
        gst = dias.groupby("user_id")["gap"].agg(["mean", "std", "count"])
        cv = (gst["std"] / gst["mean"]).where(gst["count"] >= 3)
        o["poucos_dias_treino_90d"] = ids.map(cv).isna().astype(int)
        o["irregularidade_90d"] = ids.map(cv).fillna(0.0)
        o["pct_gps_falha_90d"] = ids.map(x.groupby("user_id")["gps_ok"].agg(lambda s: (~s.astype(bool)).mean())).fillna(0.0)

        # social: seguidores novos e seguidos cuja assinatura acabou nos 90 dias até o corte (contágio)
        am = f.amizades[f.amizades["desde"] <= D]
        o["seguidores_novos_90d"] = contar(am[am["desde"] > D - pd.Timedelta(days=90)], ids, "seguido_id")
        sairam = fim_assin[(fim_assin["fim_d"] <= D) & (fim_assin["fim_d"] > D - pd.Timedelta(days=90))]["user_id"]
        seg = am[am["seguidor_id"].isin(ids) & am["seguido_id"].isin(sairam)]
        o["seguidos_que_sairam_90d"] = contar(seg, ids, "seguidor_id")

        # suporte: categoria nos 90 dias e chamado aberto no corte
        k = tk[(tk["dt"] <= D) & (tk["dt"] > D - pd.Timedelta(days=90))]
        for cat in ["tecnico", "cobranca", "cancelamento"]:
            o[f"chamado_{cat}_90d"] = np.minimum(contar(k[k["categoria_atendente"] == cat], ids), 1)
        pend = tk[(tk["dt"] <= D) & (tk["resolvido"].isna() | (tk["resolvido"] > D))]
        o["chamado_pendente"] = ids.isin(pend["user_id"]).astype(int)

        # reajuste do mensal: pagou 34,90 e depois 39,90, até o corte
        a = aprov[aprov["dt_brt"] <= D]
        ult349 = a[np.isclose(a["valor"], 34.90)].groupby("user_id")["dt_brt"].max()
        pri399 = a[np.isclose(a["valor"], 39.90)].groupby("user_id")["dt_brt"].min()
        o["sofreu_reajuste"] = (ids.map(ult349).notna() & ids.map(pri399).notna() & (ids.map(pri399) > ids.map(ult349))).astype(int)

        # renovações e períodos de carência até o corte, para todos (eventos em horário de Brasília)
        ev = f.eventos[(f.eventos["quando"] <= D) & f.eventos["user_id"].isin(ids)]
        o["n_renovacoes_ate_corte"] = contar(ev[ev["evento"] == "renovacao"], ids)
        o["n_carencia_ate_corte"] = contar(ev[ev["evento"] == "periodo_carencia"], ids)

        partes.append(o)
        print(f"[linhas] corte {c}: {se.n(len(o))} contas · {se.n(len(x))} treinos em 90 dias · {se.n(len(k))} chamados em 90 dias · "
              f"{se.n(len(sairam))} saídas nos 90 dias")
    o = pd.concat(partes, ignore_index=True)
    antes = len(o)

    # C: embeddings do objetivo → 5 componentes principais (ajustados nos textos distintos; não usa a saída).
    # objetivo_embeddings.parquet só tem textos de quem estava ativo em 30/09 (decisão 54): quem saiu antes e tinha texto
    # único ficaria sem vetor, e "sem embedding" passaria a significar "saiu" (vazamento por sobrevivência). Os textos do
    # painel que faltam são transformados aqui, com o mesmo modelo e prefixo, localmente, sem gravar por cima do original.
    emb = pd.read_parquet(EMB)
    cols_e = [c for c in emb.columns if c.startswith("e_")]
    fam_p = pd.read_parquet(FAM, columns=["user_id", "objetivo_norm", "familia"])
    fam_p = fam_p[fam_p["user_id"].isin(p["user_id"]) & fam_p["familia"].ne("Sem texto") & fam_p["objetivo_norm"].notna()]
    faltam = sorted(set(fam_p["objetivo_norm"]) - set(emb["objetivo_norm"]))
    print(f"[linhas] textos do painel sem vetor no arquivo da decisão 54 (contas que saíram antes de 30/09): {se.n(len(faltam))} "
          f"({se.n(int(fam_p['objetivo_norm'].isin(faltam).sum()))} contas)")
    if faltam:
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer
        import embeddings_objetivo_onboarding as eo
        modelo = SentenceTransformer(snapshot_download(eo.MODELO, local_files_only=True), device="cpu")
        v = modelo.encode([eo.PREFIXO + t for t in faltam], batch_size=64, normalize_embeddings=True,
                          show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        emb = pd.concat([emb[["objetivo_norm"] + cols_e], pd.DataFrame(v, columns=cols_e).assign(objetivo_norm=faltam)],
                        ignore_index=True)
        assert emb["objetivo_norm"].is_unique
    pca = PCA(n_components=N_PCA, random_state=42).fit(emb[cols_e].to_numpy())
    print(f"[pca] variância explicada pelos {N_PCA} componentes: {pca.explained_variance_ratio_.sum():.1%} "
          f"({', '.join(f'{v:.1%}' for v in pca.explained_variance_ratio_)})")
    comp = pd.DataFrame(pca.transform(emb[cols_e].to_numpy()), columns=FAMILIA_C[:N_PCA])
    comp["objetivo_norm"] = emb["objetivo_norm"].to_numpy()
    fam = pd.read_parquet(FAM, columns=["user_id", "objetivo_norm"])
    conta = fam.merge(comp, on="objetivo_norm", how="left", validate="m:1").drop(columns="objetivo_norm")
    o = o.merge(conta, on="user_id", how="left", validate="m:1")
    mostrar("+ componentes do objetivo (junção m:1 por conta)", o, antes)
    o["sem_embedding"] = o["obj_pc1"].isna().astype(int)
    o[FAMILIA_C[:N_PCA]] = o[FAMILIA_C[:N_PCA]].fillna(0.0)
    print(f"[linhas] contas × corte sem embedding (sem texto ou texto inválido): {se.n(int(o['sem_embedding'].sum()))}")
    # conferência do vazamento: sem embedding tem de ser exatamente quem não tem texto (família "Sem texto")
    sem_txt = o["user_id"].map(pd.read_parquet(FAM, columns=["user_id", "familia"]).set_index("user_id")["familia"]).eq("Sem texto")
    assert (o["sem_embedding"].astype(bool) == sem_txt).all(), "sem_embedding não coincide com 'Sem texto'"

    # D: combinações a partir do painel
    o = o.merge(p, on=["user_id", "corte"], how="left", validate="1:1")
    mostrar("+ colunas do painel para as combinações (junção 1:1)", o, antes)
    o["razao_sessoes_mes_3m"] = o["sessoes_app_mes"] / (o["sessoes_app_3m"] + 1)
    o["razao_treinos_30d_90d"] = o["treinos_30d"] / (o["treinos_90d"] / 3 + 1)
    mpt30 = o["minutos_30d"] / o["treinos_30d"].where(o["treinos_30d"] > 0)
    mpt90 = o["minutos_90d"] / o["treinos_90d"].where(o["treinos_90d"] > 0)
    o["razao_min_treino_30d_90d"] = (mpt30 / mpt90).fillna(0.0)
    o["gap_dias_semana"] = (o["dias_semana_declarado"] - o["dias_ativos_mes"] / (30 / 7)).fillna(0.0)

    o = o[["user_id", "corte"] + FAMILIA_A_CORRIGIDA + FAMILIA_B + FAMILIA_C + FAMILIA_D]
    assert len(o) == len(p) and not o.isna().any().any()
    print(o.drop(columns=["user_id", "corte"]).describe().T[["mean", "50%", "max"]].round(3).to_string())
    o.to_parquet(DESTINO, index=False)
    print(f"[linhas] salvo: {se.n(len(o))} linhas em {DESTINO.relative_to(RAIZ)}")

    alterados = [q.name for q, h in h0.items() if se.sha(q) != h]
    assert not alterados, f"arquivos alterados: {alterados}"
    print("entradas inalteradas (SHA-256)")


if __name__ == "__main__":
    main()
