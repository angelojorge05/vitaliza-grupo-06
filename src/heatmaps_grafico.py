# -*- coding: utf-8 -*-
"""Figura-resumo do teste de valor dos heatmaps (Objetivo 5) — grupo 06.

Painel A: AUC dos três modelos nas duas ablações — sinal de risco no corte
(renovação desligada, lote 30/09) e CHURN REAL em 60 dias (lote 31/07).
Painel B: a redundância no dado cru — cobertura de tinta × treinos ao ar
livre no trimestre (a imagem repete o que a tabela já mede).

Uso: python src/heatmaps_grafico.py  →  saidas/heatmaps_valor.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AZUL, LARANJA = "#257de0", "#f47230"
TINTA_TEXTO, TEXTO_2 = "#191919", "#666666"

auc_px = pd.read_csv("dados/processados/heatmaps_ablacao_auc.csv").set_index("modelo").auc
auc_re = pd.read_csv("dados/processados/heatmaps_ablacao_churn_real.csv").set_index("modelo").auc
pix = pd.read_parquet("dados/processados/heatmaps_pixel_vars.parquet")
base = pd.read_csv("saidas/base_analitica_corte.csv")
df = base.merge(pix, on="user_id", how="inner")
df = df[df.px_tinta > 0]

fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150)
fig.patch.set_facecolor("white")

# ---- Painel A: as duas ablações ----------------------------------------
ordem = ["tabular", "tabular+pixel", "pixel"]
rot = {"tabular": "Só\ntabular", "tabular+pixel": "Tabular\n+ pixel", "pixel": "Só\npixel"}
grupos = [("Sinal de risco no corte\n(renov. desligada · 30/09)", auc_px, AZUL, 0.0),
          ("Churn real em 60 dias\n(lote 31/07)", auc_re, LARANJA, 3.6)]
for nome, serie, cor, desloc in grupos:
    for i, m in enumerate(ordem):
        x, v = desloc + i, float(serie[m])
        a.plot([x, x], [0.5, v], color=cor, lw=1.5, alpha=0.5, zorder=1)
        a.scatter([x], [v], s=95, color=cor, zorder=3)
        a.text(x, v + 0.022, f"{v:.3f}", ha="center", fontsize=9,
               color=TINTA_TEXTO, fontweight="bold")
    a.text(desloc + 1.0, 0.405, nome, ha="center", fontsize=8.5, color=cor)
a.set_xticks([d + i for _, _, _, d in grupos for i in range(3)],
             [rot[m] for _ in grupos for m in ordem], fontsize=8.5, color=TINTA_TEXTO)
a.set_xlim(-0.7, 6.3)
a.set_ylim(0.38, 1.0)
a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
a.axhline(0.5, color=TEXTO_2, lw=0.8, ls=":")
a.text(-0.62, 0.512, "aleatório (0,5)", fontsize=8, color=TEXTO_2, ha="left")
a.set_title("A · AUC por modelo — Δ(+pixel) indistinguível de zero nos dois testes",
            fontsize=10, color=TINTA_TEXTO, loc="left")
a.set_ylabel("AUC (validação cruzada 5-fold)", fontsize=9, color=TEXTO_2)
a.spines[["top", "right"]].set_visible(False)
a.tick_params(colors=TEXTO_2, labelsize=9)

# ---- Painel B: redundância ---------------------------------------------
x = df.ar_livre_ult3m.clip(upper=df.ar_livre_ult3m.quantile(0.99))
y = df.share_tinta
r = np.corrcoef(x, y)[0, 1]
amostra = df.sample(min(3000, len(df)), random_state=2026)
xs_ = amostra.ar_livre_ult3m.clip(upper=x.max())
b.scatter(xs_, amostra.share_tinta, s=7, alpha=0.25, color=AZUL, edgecolors="none")
coef = np.polyfit(x, y, 1)
xs = np.linspace(x.min(), x.max(), 50)
b.plot(xs, np.polyval(coef, xs), color=LARANJA, lw=2)
b.set_title(f"B · A tinta repete a tabela — r = {r:.2f} "
            f"(n = {len(df):,}; 3.000 pontos exibidos)".replace(",", "."),
            fontsize=10, color=TINTA_TEXTO, loc="left")
b.set_xlabel("Treinos ao ar livre em jul–set/26 (uso_mensal)", fontsize=9, color=TEXTO_2)
b.set_ylabel("Cobertura de tinta no heatmap", fontsize=9, color=TEXTO_2)
b.spines[["top", "right"]].set_visible(False)
b.tick_params(colors=TEXTO_2, labelsize=9)

fig.suptitle("Heatmaps não acrescentam poder preditivo — nem contra sinal de risco, nem contra churn real "
             "(lotes completos: 13.051 + 12.445 imagens)",
             fontsize=11, color=TINTA_TEXTO, x=0.01, ha="left", fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.92])
out = Path("saidas/heatmaps_valor.png")
fig.savefig(out, bbox_inches="tight", facecolor="white")
print(f"Salvo em {out}")
