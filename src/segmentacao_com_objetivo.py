"""Passo 6 do objetivo do onboarding: a intenção (família + marca de evento) muda a segmentação de referência?

Plano aprovado pelo usuário (03/12/2026):
1. mesmos 14.753 ativos de 30/09 e as 10 variáveis da referência (decisão 46/47); + família do objetivo (7 categorias, com
   "Sem texto") e marca de evento, como categóricas no mesmo tratamento da segmentação (dummies z com peso 1/√m);
2. escolha de k (2 a 10): silhueta, Calinski-Harabasz, Davies-Bouldin, ARI bootstrap;
3. estabilidade (K-fold, bootstrap, sementes) com a regra ARI ≥ 0,90;
4. comparação com a referência: ARI, cruzamento, % que muda de grupo, importância (permutação e retirada);
5. leitura pré-declarada: ARI com a referência ≥ 0,90 -> não muda; < 0,90 e estável -> muda (descrever + saída em 60 dias);
   instável -> ruído.
Sensibilidade (não decide): as dummies do objetivo sem o peso 1/√m (cada família pesa como uma numérica).
Só lê arquivos; a segmentação de referência não muda.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import segmentacao_ampliada as sa  # noqa: E402
import segmentacao_kmeans as sk  # noqa: E402

n, g, tabela, sha = sk.n, sk.g, sk.tabela, sk.sha
PROC, SAIDAS, RAIZ = sk.PROC, sk.SAIDAS, sk.RAIZ
MD = SAIDAS / "segmentacao_com_objetivo.md"
REF = PROC / "segmentos_ampliada_30set.parquet"
TEMA = PROC / "objetivo_tema_ativos.parquet"
FAM_CONTAS = PROC / "objetivo_familia_contas.parquet"
BASE6 = PROC / "base_assinantes_2026-06-30.parquet"
NUM_F = ["minutos_por_treino_90d", "recencia_dias", "tendencia", "n_modalidades_90d", "pct_relogio_90d", "sessoes_app_3m",
         "n_seguidores", "n_posts_90d", "dias_desde_cadastro", "dias_semana"]  # decisão 46
CAT_OBJ = ["familia", "evento"]
K = 4
REGRA = 0.90


def evento_txt(s: pd.Series) -> pd.Series:
    return np.where(s.fillna(False).astype(bool), "sim", "nao")


def ajustar(X, num, cat, k, peso=True, semente=sa.SEMENTE, n_init=20):
    prep = sa.Preparo(num, cat, peso=peso).fit(X)
    return prep, KMeans(n_clusters=k, n_init=n_init, random_state=semente).fit(prep.transform(X))


def casar(ref, novo) -> tuple[dict, float]:
    """Casa os rótulos novos com os da referência (maior sobreposição) e devolve a % de contas em grupo diferente."""
    ct = pd.crosstab(ref, novo)
    r, c = linear_sum_assignment(-ct.to_numpy())
    mapa = {int(ct.columns[j]): int(ct.index[i]) for i, j in zip(r, c)}
    casado = np.array([mapa.get(int(x), -1) for x in novo])
    return mapa, float(np.mean(casado != np.asarray(ref)))


def main() -> None:
    entradas = [sk.MASTER, REF, sa.USUARIOS, sk.TREINOS_V2, TEMA, FAM_CONTAS, BASE6]
    hashes = {p: sha(p) for p in entradas}
    log: list[list[str]] = []

    # ---------------- reprodução da referência
    m = pd.read_parquet(sk.MASTER)
    sexo, _ = sa.imputar_sexo(m, [])
    cad = pd.to_datetime(pd.read_csv(sa.USUARIOS, dtype=str, usecols=["user_id", "data_cadastro"]).set_index("user_id")["data_cadastro"])
    t = pd.read_parquet(sk.TREINOS_V2, columns=["user_id", "inicio", "tipo"])
    a = m[m["ativo_no_corte"]].copy()
    a = sa.montar(a, pd.Timestamp("2026-09-30"), t, sexo, cad, None)
    tab_freq, _ = sa.calibrar_frequencia(a)
    a["dias_semana"] = a["dias_semana_declarado"].fillna(sa.aplicar_frequencia(a["freq_obs_semana"], tab_freq))
    log.append(["ativos em 30/09 (base master)", n(len(m)), n(len(a)), "`ativo_no_corte`"])
    prep_r, km_r = ajustar(a[NUM_F], NUM_F, [], K)
    ordem = np.argsort(-np.bincount(km_r.labels_))
    ren_r = {int(o): i + 1 for i, o in enumerate(ordem)}
    a["grupo_ref"] = [ren_r[int(c)] for c in km_r.labels_]
    ref = pd.read_parquet(REF)
    chk = a[["user_id", "grupo_ref"]].merge(ref, on="user_id", how="inner", validate="1:1")
    assert (chk["grupo_ref"] == chk["grupo"]).all() and len(chk) == len(ref) == len(a), "referência não reproduzida"
    pers = ref.drop_duplicates("grupo").set_index("grupo")["persona"].to_dict()
    a["persona"] = a["grupo_ref"].map(pers)
    print(f"[0] referência reproduzida: {len(chk)} contas, grupo idêntico em todas")

    # ---------------- passo 1: junção do objetivo
    tema = pd.read_parquet(TEMA, columns=["user_id", "familia", "objetivo_com_evento"])
    n0 = len(a)
    a = a.merge(tema, on="user_id", how="left", validate="1:1")
    assert len(a) == n0 and a["familia"].notna().all()
    a["evento"] = evento_txt(a["objetivo_com_evento"])
    log.append(["+ família e marca de evento (objetivo_tema_ativos, passo 3)", n(n0), n(len(a)), "junção 1:1 por `user_id`; nenhuma conta sem família"])
    X = a[NUM_F + CAT_OBJ].copy()
    print(f"[1] {len(X)} contas · famílias {a['familia'].value_counts().to_dict()} · evento sim {int((a['evento'] == 'sim').sum())}")

    # ---------------- passo 2: escolha de k
    tk = sa.escolha_k(X, NUM_F, CAT_OBJ)
    tk_ref = pd.read_csv(PROC / "segmentacao_ampliada_escolha_k.csv")

    # ---------------- passo 3 e 4: k = 4 com o objetivo
    prep, km = ajustar(X, NUM_F, CAT_OBJ, K)
    novo = km.labels_
    mapa, pct_muda = casar(a["grupo_ref"].to_numpy(), novo)
    a["grupo_obj"] = [mapa[int(c)] for c in novo]
    ari_ref = adjusted_rand_score(a["grupo_ref"], a["grupo_obj"])
    est = sa.estabilidade(X, NUM_F, CAT_OBJ, K, novo)
    cruz = pd.crosstab(a["persona"], a["grupo_obj"].map(pers))
    print(f"[4] k=4 com objetivo: ARI com a referência {ari_ref:.3f} · mudam de grupo {100 * pct_muda:.1f}% · "
          f"ARI K-fold {np.mean(est['ari_fold']):.3f} · bootstrap {np.mean(est['ari_boot']):.3f}")
    imp = sa.importancia(X, NUM_F, CAT_OBJ, K)

    # k sugerido no conjunto com objetivo: estável (ARI bootstrap ≥ 0,90) e maior silhueta
    est_k = tk[tk["ari_bootstrap"] >= REGRA]
    k_sug = int(est_k.loc[est_k["silhueta"].idxmax(), "k"]) if len(est_k) else None
    outro = None
    if k_sug is not None and k_sug != K:
        _, km_s = ajustar(X, NUM_F, CAT_OBJ, k_sug)
        outro = dict(k=k_sug, ari=adjusted_rand_score(a["grupo_ref"], km_s.labels_),
                     cruz=pd.crosstab(a["persona"], km_s.labels_ + 1))
        print(f"[2] k sugerido {k_sug}: ARI com a referência {outro['ari']:.3f}")

    # ---------------- sensibilidade: sem o peso 1/√m nas dummies do objetivo
    prep_s, km_s4 = ajustar(X, NUM_F, CAT_OBJ, K, peso=False)
    _, pct_muda_s = casar(a["grupo_ref"].to_numpy(), km_s4.labels_)
    ari_s = adjusted_rand_score(a["grupo_ref"], km_s4.labels_)
    rng = np.random.default_rng(sa.SEMENTE)
    boot_s = []
    for b in range(20):
        idx = rng.choice(len(X), size=len(X), replace=True)
        p_b, k_b = ajustar(X.iloc[idx], NUM_F, CAT_OBJ, K, peso=False, semente=sa.SEMENTE + 300 + b, n_init=10)
        boot_s.append(adjusted_rand_score(km_s4.labels_, k_b.predict(p_b.transform(X))))
    sens_fam = pd.crosstab(km_s4.labels_ + 1, a["familia"], normalize="index")
    sens_pers = pd.crosstab(a["persona"], km_s4.labels_ + 1)
    print(f"[sens] sem peso: ARI com a referência {ari_s:.3f} · mudam {100 * pct_muda_s:.1f}% · bootstrap {np.mean(boot_s):.3f}")

    # ---------------- composição do objetivo nos grupos
    fam_ref = pd.crosstab(a["persona"], a["familia"], normalize="index")
    fam_obj = pd.crosstab(a["grupo_obj"].map(pers), a["familia"], normalize="index")

    # ---------------- saída em 60 dias (30/06), grupos da referência × com objetivo
    b6 = pd.read_parquet(BASE6)
    n6 = len(b6)
    b6 = sa.montar(b6, pd.Timestamp("2026-06-30"), t, sexo, cad, tab_freq)
    fam6 = pd.read_parquet(FAM_CONTAS, columns=["user_id", "familia", "objetivo_com_evento"])
    b6 = b6.merge(fam6, on="user_id", how="left", validate="1:1")
    assert len(b6) == n6 and b6["familia"].notna().all()
    b6["evento"] = evento_txt(b6["objetivo_com_evento"])
    log.append(["ativos em 30/06 (base_assinantes) + família (objetivo_familia_contas)", n(n6), n(len(b6)), "junções 1:1; todas com família"])
    b6["g_ref"] = [ren_r[int(c)] for c in km_r.predict(prep_r.transform(b6[NUM_F]))]
    b6["g_obj"] = [mapa[int(c)] for c in km.predict(prep.transform(b6[NUM_F + CAT_OBJ]))]
    saida = pd.DataFrame({
        "ref_contas": b6.groupby("g_ref").size(), "ref_saida": b6.groupby("g_ref")["saiu_60d"].mean(),
        "obj_contas": b6.groupby("g_obj").size(), "obj_saida": b6.groupby("g_obj")["saiu_60d"].mean()})
    print("[30/06] saída em 60 dias:\n" + saida.round(3).to_string())

    # ---------------- leitura pela regra pré-declarada
    estavel = np.mean(est["ari_boot"]) >= REGRA and np.mean(est["ari_fold"]) >= REGRA
    if ari_ref >= REGRA:
        veredito = "**não muda a clusterização**"
    elif estavel:
        veredito = "**muda a clusterização** (grupos diferentes e estáveis)"
    else:
        veredito = "**só traz ruído** (grupos diferentes, mas instáveis)"

    # ---------------- relatório
    def pct(x):
        return g(100 * x)

    L = ["# A intenção do onboarding muda a segmentação? (passo 6, ativos em 30/09/2026)\n",
         "> **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Gerado por `src/segmentacao_com_objetivo.py`. Só leitura; a segmentação de referência "
         "(`segmentos_ampliada_30set.parquet`, decisões 45 a 47) não foi alterada.\n",
         "## Resposta\n",
         f"Pela regra fixada antes de rodar (ARI com a referência ≥ {g(REGRA, 2)} = não muda), a família do objetivo + a marca de evento "
         f"{veredito}: ARI **{g(ari_ref, 3)}** com a referência, **{pct(pct_muda)}%** das contas mudam de grupo; "
         f"estabilidade do modelo com objetivo: ARI K-fold {g(np.mean(est['ari_fold']), 3)}, bootstrap {g(np.mean(est['ari_boot']), 3)}.\n",
         "## 1. Contas\n",
         tabela(pd.DataFrame(log, columns=["passo", "antes", "depois", "observação"])) + "\n",
         "A referência foi reproduzida antes (mesmas 10 variáveis, k = 4): grupo idêntico nas 14.753 contas.\n",
         "## 2. O que entrou\n",
         f"- As 10 numéricas da referência: {', '.join(f'`{c}`' for c in NUM_F)}.",
         "- `familia` (7 categorias: as 5 da régua, Evento com prazo e Sem texto) e `evento` (sim/não, marca do passo 3; sem texto = não).",
         "- Mesmo tratamento das categóricas da segmentação: dummy padronizada × 1/√m, ou seja, cada variável do objetivo pesa o mesmo que uma numérica "
         "(2 de 12 variáveis).\n",
         tabela(a["familia"].value_counts().rename_axis("família").reset_index(name="contas").assign(contas=lambda d: d["contas"].map(n))) + "\n",
         "## 3. Escolha de k\n",
         "Com o objetivo:\n",
         tabela(pd.DataFrame({"k": tk["k"], "silhueta": tk["silhueta"].map(lambda x: g(x, 3)), "Calinski-Harabasz": tk["calinski"].map(lambda x: g(x, 0)),
                              "Davies-Bouldin": tk["davies"].map(lambda x: g(x, 3)), "ARI bootstrap": tk["ari_bootstrap"].map(lambda x: g(x, 3)),
                              "menor grupo %": tk["menor_grupo_pct"].map(g)})) + "\n",
         "Referência (sem o objetivo, `segmentacao_ampliada_escolha_k.csv`):\n",
         tabela(pd.DataFrame({"k": tk_ref["k"], "silhueta": tk_ref["silhueta"].map(lambda x: g(x, 3)),
                              "Calinski-Harabasz": tk_ref["calinski"].map(lambda x: g(x, 0)), "Davies-Bouldin": tk_ref["davies"].map(lambda x: g(x, 3)),
                              "ARI bootstrap": tk_ref["ari_bootstrap"].map(lambda x: g(x, 3))})) + "\n"]
    if k_sug is None:
        L.append(f"Nenhum k tem ARI bootstrap ≥ {g(REGRA, 2)} com o objetivo.\n")
    elif outro is None:
        L.append(f"Entre os k estáveis (ARI bootstrap ≥ {g(REGRA, 2)}), a maior silhueta continua em **k = {K}**.\n")
    else:
        L.append(f"Entre os k estáveis, a maior silhueta fica em **k = {outro['k']}**, como já acontecia na referência sem o objetivo "
                 f"(silhueta {g(tk_ref.loc[tk_ref['k'] == outro['k'], 'silhueta'].iat[0], 3)}). Na decisão 41 esse k foi descartado porque só separa "
                 f"ativo de parado; o cruzamento abaixo mostra o mesmo, sem nada do objetivo (ARI com a referência {g(outro['ari'], 3)}). "
                 f"Pelo mesmo critério da referência, fica k = {K}. Em todos os k, silhueta e Calinski-Harabasz pioram com o objetivo.\n")
        L.append(tabela(outro["cruz"].reset_index().astype(str)) + "\n")
    L += [f"## 4. k = {K} com o objetivo × referência\n",
          tabela(pd.DataFrame([
              ["ARI com a referência", g(ari_ref, 3)],
              ["contas que mudam de grupo (rótulos casados pela maior sobreposição)", f"{n(int(round(pct_muda * len(a))))} ({pct(pct_muda)}%)"],
              ["ARI K-fold (5 partes)", g(np.mean(est["ari_fold"]), 3)],
              ["ARI bootstrap (50)", f"{g(np.mean(est['ari_boot']), 3)} (p5 {g(np.percentile(est['ari_boot'], 5), 3)})"],
              ["ARI sementes (20)", f"{g(np.mean(est['ari_sem']), 3)} (mín {g(np.min(est['ari_sem']), 3)})"],
          ], columns=["medida", "valor"])) + "\n",
          "Cruzamento (linhas = persona da referência; colunas = grupo com objetivo, nomeado pela persona com que mais se sobrepõe):\n",
          tabela(cruz.reset_index().astype(str)) + "\n",
          "## 5. Quanto cada variável pesa nos grupos com objetivo\n",
          f"Permutação: a variável é embaralhada e as contas reclassificadas; retirada: o K-means é refeito sem ela (ruído de base, "
          f"refazendo sem retirar nada: 1 − ARI máx {g(imp.attrs['ruido_max'], 3)}).\n",
          tabela(pd.DataFrame({"variável": imp["variavel"].map(lambda x: f"`{x}`"), "% mudam (permutação)": imp["pct_mudam"].map(g).values,
                               "1 − ARI (retirada)": imp["queda_ari"].map(lambda x: g(x, 3)).values,
                               "efeito": [f"{g(e, 3)} ({md})" for e, md in zip(imp["efeito"], imp["medida"])]})) + "\n",
          "## 6. Família do objetivo dentro de cada grupo (% das contas do grupo)\n",
          "Referência:\n", tabela((100 * fam_ref).map(g).reset_index()) + "\n",
          "Com objetivo:\n", tabela((100 * fam_obj).map(g).reset_index()) + "\n",
          "## 7. Saída em 60 dias (ativos de 30/06 classificados pelo centro mais próximo)\n",
          tabela(pd.DataFrame({"grupo": [pers[i] for i in saida.index],
                               "referência: contas": saida["ref_contas"].map(n).values, "referência: saída": saida["ref_saida"].map(lambda x: pct(x) + "%").values,
                               "com objetivo: contas": saida["obj_contas"].map(n).values, "com objetivo: saída": saida["obj_saida"].map(lambda x: pct(x) + "%").values})) + "\n",
          "## 8. Sensibilidade: objetivo sem o peso 1/√m (não decide)\n",
          f"Cada dummy do objetivo pesa como uma numérica (a família passa a pesar 7, o evento 2, contra 10 numéricas). "
          f"ARI com a referência **{g(ari_s, 3)}**, {pct(pct_muda_s)}% mudam de grupo, ARI bootstrap {g(np.mean(boot_s), 3)} (20 reamostragens).\n",
          "Cruzamento (linhas = persona da referência; colunas = grupo da sensibilidade):\n",
          tabela(sens_pers.reset_index().astype(str)) + "\n",
          "Família dentro de cada grupo da sensibilidade (%):\n",
          tabela((100 * sens_fam).map(g).rename_axis("grupo").reset_index()) + "\n",
          "## 9. Limites\n",
          "- A família vem da régua do grupo (decisão 55); o passo 4 (validação à mão) não foi feito.",
          "- Base: data room de 30/09/2026, que reproduz o case v1 (decisão 138).",
          "- A sensibilidade sem peso dá ao objetivo um peso escolhido por nós; serve só para ver se, forçando, a intenção cria grupos próprios.",
          f"- ARI por sementes ({g(np.mean(est['ari_sem']), 3)}, mín {g(np.min(est['ari_sem']), 3)}) usa um só início (n_init = 1): alguns inícios "
          "caem num mínimo ruim. O modelo usa 20 inícios, e K-fold e bootstrap (que também reajustam) ficam acima de 0,97.\n",
          "---\nConferências: " + "; ".join(f"`{p.name}` {'inalterado' if sha(p) == h else 'ALTERADO'}" for p, h in hashes.items()) + "."]
    MD.write_text("\n".join(L), encoding="utf-8")
    print(f"escrito: {MD.relative_to(RAIZ)} · " + " · ".join(f"{p.name} {'ok' if sha(p) == h else 'ALTERADO'}" for p, h in hashes.items()))


if __name__ == "__main__":
    main()
