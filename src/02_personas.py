"""Personas por k-means, sem usar quem saiu.

Ajuste na foto de 30/09/2026 (base atual); as fotos de 31/05 e 31/07 recebem a
persona do centróide mais próximo, com a mesma escala, para medir churn histórico.
Saídas: dados/processados/personas_fotos.parquet, saidas/personas_escolha_k.csv,
saidas/personas_cartoes.md
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"

VARS = ["tempo_casa_log", "anual", "loja", "tem_relogio", "dias_ativos_mes",
        "ativ_mes", "minutos_log", "sessoes_app_log", "pct_ar_livre", "tendencia_dias"]

base = pd.read_parquet(PROC / "base_assinantes_fotos.parquet")
print(f"linhas lidas: {len(base):,}".replace(",", "."))

# limites p99 calculados na foto de ajuste e aplicados a todas
ref = base[base.data_foto == "2026-09-30"]
lim = {c: ref[c].quantile(0.99) for c in ["minutos_mes", "sessoes_app_mes", "ativ_mes", "tempo_casa_meses"]}
for c, v in lim.items():
    n = int((base[c] > v).sum())
    print(f"{c}: limitado em p99={v:.1f} ({n} linhas nas 3 fotos)")
    base[c + "_w"] = base[c].clip(upper=v)
lo, hi = ref.tendencia_dias.quantile([0.01, 0.99])
base["tendencia_w"] = base.tendencia_dias.clip(lo, hi)

base["tempo_casa_log"] = np.log1p(base.tempo_casa_meses_w)
base["anual"] = (base.plano_atual == "anual").astype(int)
base["loja"] = base.canal_cobranca.isin(["app_store", "google_play"]).astype(int)
base["minutos_log"] = np.log1p(base.minutos_mes_w)
base["sessoes_app_log"] = np.log1p(base.sessoes_app_mes_w)
base["ativ_mes"] = base.ativ_mes_w
base["tendencia_dias"] = base.tendencia_w

ref = base[base.data_foto == "2026-09-30"]
esc = StandardScaler().fit(ref[VARS])
X = esc.transform(ref[VARS])

rng = np.random.RandomState(42)
amostra = rng.choice(len(X), 5000, replace=False)
linhas = []
for k in range(3, 8):
    km = KMeans(k, n_init=20, random_state=42).fit(X)
    s = silhouette_score(X[amostra], km.labels_[amostra])
    linhas.append({"k": k, "inercia": round(km.inertia_), "silhouette": round(s, 3),
                   "menor_grupo_pct": round(np.bincount(km.labels_).min() / len(X) * 100, 1)})
escolha = pd.DataFrame(linhas)
print(escolha.to_string(index=False))
escolha.to_csv(SAIDAS / "personas_escolha_k.csv", index=False)

# ------------------------------------------------------------ k escolhido
K = 4  # maior silhouette entre 4 e 7; grupos legíveis para o negócio
km = KMeans(K, n_init=20, random_state=42).fit(X)
base["cluster"] = km.predict(esc.transform(base[VARS]))

# nome pelo perfil do centróide (não pelo número do cluster, que é arbitrário)
cent = pd.DataFrame(esc.inverse_transform(km.cluster_centers_), columns=VARS)
nomes = {}
nomes[cent.tempo_casa_log.idxmin()] = "Novato em aquecimento"
resto = cent.drop(index=list(nomes))
nomes[resto.dias_ativos_mes.idxmin()] = "Anual adormecido"
resto = cent.drop(index=list(nomes))
nomes[resto.tem_relogio.idxmax()] = "Treina com relógio"
resto = cent.drop(index=list(nomes))
nomes[resto.index[0]] = "Treina pelo app"
base["persona"] = base.cluster.map(nomes)
print("\ncentróides (escala original):")
print(cent.assign(persona=cent.index.map(nomes)).round(2).to_string())

out = base[["user_id", "data_foto", "persona", "cluster"]]
out.to_parquet(PROC / "personas_fotos.parquet", index=False)
print(f"\npersonas gravadas: {len(out):,} linhas".replace(",", "."))

# ------------------------------------------------------------ cartões
atual = base[base.data_foto == "2026-09-30"]
hist = base[base.data_foto < "2026-09-30"]
tot_saidas = hist.churn_60d.sum()
linhas = []
for p, g in atual.groupby("persona"):
    h = hist[hist.persona == p]
    r = hist[hist.persona != p]
    linhas.append({
        "persona": p,
        "n_30set": len(g),
        "pct_base": len(g) / len(atual),
        "tempo_casa_mediana_meses": g.tempo_casa_meses.median(),
        "pct_anual": g.anual.mean(),
        "pct_loja": g.loja.mean(),
        "pct_relogio": g.tem_relogio.mean(),
        "dias_ativos_mes": g.dias_ativos_mes.mean(),
        "treinos_mes": g.ativ_mes.mean(),
        "sessoes_app_mes": g.sessoes_app_mes.mean(),
        "pct_ar_livre": g.pct_ar_livre.mean(),
        "dias_desde_ultimo_treino_mediana": g.dias_desde_ultimo_treino.median(),
        "pct_renov_desligada": g.renov_desligada.mean(),
        "receita_liq_mes_total": g.receita_liq_mes.sum(),
        "receita_liq_mes_media": g.receita_liq_mes.mean(),
        "idade_media": g.idade.mean(),
        "pct_feminino": (g.sexo_pad == "F").mean(),
        "churn60_mai": h[h.data_foto == "2026-05-31"].churn_60d.mean(),
        "churn60_jul": h[h.data_foto == "2026-07-31"].churn_60d.mean(),
        "churn60_hist": h.churn_60d.mean(),
        "churn60_resto": r.churn_60d.mean(),
        "cobertura_saidas": h.churn_60d.sum() / tot_saidas,
    })
cart = pd.DataFrame(linhas).sort_values("churn60_hist", ascending=False)
cart["dif_pp"] = (cart.churn60_hist - cart.churn60_resto) * 100
cart.to_csv(SAIDAS / "personas_cartoes.csv", index=False)
print(cart.round(3).T.to_string())
