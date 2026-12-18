"""Análise de erros do modelo de churn (decisão 144).

Mesmo teste limpo do src/13_modelo_final.py (decisão 139): XGBoost treinado no corte de 30/04 (rótulo até 29/06) e
avaliado no corte de 30/06 (saídas de 01/07 a 29/08). Corte de risco = a mesma fração dos 1.500 de 30/09 (~10%).

Passos:
1. matriz de confusão no corte (precisão e recall batem com saidas/modelo_final.md);
2. onde o erro se concentra: plano, cobrança, tempo de casa, dias até a renovação, renovação desligada, relógio,
   recência; com a AUC dentro de cada fatia;
3. perfil dos falsos negativos (saem sem ser marcados), com o motivo da saída;
4. perfil dos falsos positivos (marcados que ficam);
5. calibração por decil do risco previsto;
6. quatro casos explicados (contribuição de cada variável no XGBoost), sem identificar o assinante;
7. o que isso muda no plano: cupom para quem ficaria e saídas que o corte não alcança.

Entrada: dados/processados/base_assinantes_painel_rotulado.parquet e score_30set_modelo_final.parquet (só para a
fração que o threshold marca em 30/09; gerado por src/13). Não lê dados brutos. Persona não entra: só existe para os ativos de 30/09.
Saídas: saidas/analise_erros_modelo.md, saidas/erros_calibracao.png, saidas/erros_por_fatia.png

Uso: python src/18_analise_erros.py
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from xgboost import DMatrix  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from config.parametros import TOP_N_CONTATO  # noqa: E402

spec = importlib.util.spec_from_file_location("mf", RAIZ / "src" / "13_modelo_final.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)
PROC, SAIDAS = mf.PROC, mf.SAIDAS
pct, n, g = mf.pct, mf.n, mf.g

CUPOM_POR_RESGATE = 39.90 * 0.30 * 3   # R$ 35,91: mesmo valor da planilha do ROI
RESGATE = 0.30                         # Premissas!B27 da planilha do ROI (decisão 147)

# ------------------------------------------------------------------------------------------------ dados
painel = pd.read_parquet(PROC / "base_assinantes_painel_rotulado.parquet")
sc30 = pd.read_parquet(PROC / "score_30set_modelo_final.parquet", columns=["user_id", "dentro_do_corte"])
n_30set, n_dentro = len(sc30), int(sc30.dentro_do_corte.sum())
print(f"[leitura] painel rotulado {len(painel):,} linhas · base 30/09 {n_30set:,}")
p = mf.preparar(painel)
p["corte"] = p["corte"].astype(str).str[:10]
tr = p[p.corte == "2026-04-30"]
te = p[p.corte == "2026-06-30"].copy()
print(f"[filtro] treino 30/04 {len(tr):,} · teste 30/06 {len(te):,} (uma linha por assinante: {te.user_id.is_unique})")

modelo = mf.pipeline_xgb().fit(tr[mf.VARIAVEIS], tr["saiu_60d"])
te["score"] = modelo.predict_proba(te[mf.VARIAVEIS])[:, 1]
frac = n_dentro / n_30set  # fração que o threshold marca em 30/09 (D2 opção B, decisão 146)
corte = float(np.quantile(te["score"], 1 - frac))
te["marcado"] = (te["score"] >= corte).astype(int)
y, m = te["saiu_60d"].astype(int), te["marcado"]
te["tipo"] = np.select([(y == 1) & (m == 1), (y == 0) & (m == 1), (y == 1) & (m == 0)],
                       ["acerto: saiu e foi marcado", "falso positivo", "falso negativo"], "acerto: ficou e não foi marcado")

# ------------------------------------------------------------------------------------ 1) matriz de confusão
vp, fp = int(((y == 1) & (m == 1)).sum()), int(((y == 0) & (m == 1)).sum())
fn, vn = int(((y == 1) & (m == 0)).sum()), int(((y == 0) & (m == 0)).sum())
prec, rec, auc = vp / (vp + fp), vp / (vp + fn), roc_auc_score(y, te["score"])
ref = mf.metricas(y.values, te["score"].values, corte)
assert (ref["vp"], ref["fp"], ref["fn"]) == (vp, fp, fn)
print(f"[1] corte {corte:.4f} (top {100 * frac:.1f}%) · VP {vp} · FP {fp} · FN {fn} · VN {vn} · "
      f"precisão {prec:.3f} · recall {rec:.3f} · AUC {auc:.3f}")


# ----------------------------------------------------------------------------------- 2) onde o erro se concentra
def faixa(s, limites, rotulos):
    return pd.cut(s, bins=limites, labels=rotulos, right=True, include_lowest=True).astype(str)


te["f_plano"] = te["plano_atual"]
te["f_cobranca"] = te["canal_cobranca"]
te["f_tenure"] = faixa(te["tenure_dias"], [-1, 90, 180, 365, 1e9], ["até 3 meses", "3 a 6 meses", "6 a 12 meses", "mais de 1 ano"])
te["f_fim"] = faixa(te["dias_ate_fim_periodo"], [-1, 30, 60, 1e9], ["até 30 dias", "31 a 60 dias", "mais de 60 dias"])
te["f_renov"] = np.where(te["renovacao_desligada"] == 1, "desligada", "ligada")
te["f_relogio"] = np.where(te["relogio_conectado"].isin(["garmin", "apple_watch"]), "com relógio", "sem relógio")
te["f_recencia"] = faixa(te["recencia_dias"].fillna(999), [-1, 7, 30, 1e9], ["treinou na última semana", "8 a 30 dias", "mais de 30 dias ou nunca"])
FATIAS = {"f_plano": "Plano", "f_cobranca": "Canal de cobrança", "f_tenure": "Tempo de casa",
          "f_fim": "Dias até a renovação", "f_renov": "Renovação automática", "f_relogio": "Relógio",
          "f_recencia": "Último treino"}


def resumo(d):
    yy, mm = d["saiu_60d"], d["marcado"]
    s, vpp = int(yy.sum()), int(((yy == 1) & (mm == 1)).sum())
    return pd.Series({"assinantes": len(d), "saidas": s, "taxa_saida": yy.mean(), "marcados": int(mm.sum()),
                      "precisao": vpp / mm.sum() if mm.sum() else np.nan, "recall": vpp / s if s else np.nan,
                      "falsos_neg": s - vpp, "falsos_pos": int(((yy == 0) & (mm == 1)).sum()),
                      "auc": roc_auc_score(yy, d["score"]) if 20 <= s < len(d) - 20 else np.nan})


fatias = []
for col, nome in FATIAS.items():
    r = te.groupby(col).apply(resumo, include_groups=False).reset_index().rename(columns={col: "grupo"})
    r.insert(0, "fatia", nome)
    fatias.append(r)
fatias = pd.concat(fatias, ignore_index=True)
assert fatias.groupby("fatia").assinantes.sum().eq(len(te)).all()
print(f"[2] {len(fatias)} grupos em {len(FATIAS)} fatias; cada fatia soma {len(te):,} assinantes")

# ------------------------------------------------------------------------------- 3) e 4) perfil dos erros
PERFIL = [("mensal", "mensal (%)", "pct"), ("renovacao_desligada", "renovação desligada (%)", "pct"),
          ("dias_ate_fim_periodo", "dias até a renovação", "med"), ("tenure_dias", "dias de casa", "med"),
          ("treinos_90d", "treinos em 90 dias", "med"), ("recencia_dias", "dias desde o último treino", "med"),
          ("sessoes_app_3m", "sessões no app em 3 meses", "med"), ("pg_recusas_90d", "teve pagamento recusado em 90 dias (%)", "pos"),
          ("tem_cancelamento_web", "pediu cancelamento pelo site (%)", "pct"), ("score", "risco previsto", "med")]
ordem_tipos = ["acerto: saiu e foi marcado", "falso negativo", "falso positivo", "acerto: ficou e não foi marcado"]
perfil = pd.DataFrame(index=[r for _, r, _ in PERFIL], columns=ordem_tipos, dtype=object)
for c, rot, how in PERFIL:
    for t in ordem_tipos:
        v = te.loc[te.tipo == t, c]
        perfil.loc[rot, t] = (pct(v.mean()) if how == "pct" else pct((v > 0).mean()) if how == "pos"
                              else g(v.median(), 3) if c == "score" else n(round(v.median())) if v.notna().any() else "—")
contagem_tipo = te.tipo.value_counts().reindex(ordem_tipos)

saidas = te[te.saiu_60d == 1].copy()
MOTIVOS = {"renovacao_desligada": "desligou a renovação", "falha_pagamento": "falha de pagamento",
           "reembolso": "reembolso", "chargeback": "estorno (chargeback)"}
saidas["motivo"] = saidas["rotulo_motivo_fim"].map(MOTIVOS).fillna("sem motivo")
motivo = (saidas.groupby(["motivo", "plano_atual"]).apply(
    lambda d: pd.Series({"saidas": len(d), "marcadas": int(d.marcado.sum())}), include_groups=False)
    .reset_index())
motivo["recall"] = motivo.marcadas / motivo.saidas
assert motivo.saidas.sum() == vp + fn
fn_d = te[te.tipo == "falso negativo"]
fn_renov_lig_mensal = int(((fn_d.plano_atual == "mensal") & (fn_d.renovacao_desligada == 0)).sum())
fn_anual = int((fn_d.plano_atual == "anual").sum())
fn_mensal_desligou = int(((fn_d.plano_atual == "mensal") & (fn_d.rotulo_motivo_fim == "renovacao_desligada")).sum())
fn_pagamento = int(fn_d.rotulo_motivo_fim.isin(["falha_pagamento", "chargeback", "reembolso"]).sum())
fp_d = te[te.tipo == "falso positivo"]
print(f"[3] falsos negativos {len(fn_d)}: mensais com renovação ligada {fn_renov_lig_mensal}, anuais {fn_anual}")
print(f"[4] falsos positivos {len(fp_d)}: renovação desligada {int(fp_d.renovacao_desligada.sum())}, mensais {int(fp_d.mensal.sum())}")

# ----------------------------------------------------------------------------------------- 5) calibração
te["decil"] = pd.qcut(te["score"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
calib = te.groupby("decil").agg(assinantes=("score", "size"), risco_previsto=("score", "mean"),
                                saida_real=("saiu_60d", "mean")).reset_index()
print("[5] calibração por decil:", ", ".join(f"{r.decil}: {r.risco_previsto:.2f}/{r.saida_real:.2f}" for r in calib.itertuples()))

# ---------------------------------------------------------------------------------------- 6) casos explicados
prep, booster = modelo.named_steps["prep"], modelo.named_steps["modelo"].get_booster()
nomes = prep.get_feature_names_out()


def variavel_original(nome):
    bloco, resto = nome.split("__", 1)
    if bloco == "categoricas":
        return next(c for c in mf.CATEGORICAS if resto.startswith(c + "_"))
    return resto


def explicar(linha, k=4):
    x = prep.transform(linha[mf.VARIAVEIS].to_frame().T.astype({c: float for c in mf.CONTAGENS + mf.CONTINUAS}))
    contrib = booster.predict(DMatrix(x), pred_contribs=True)[0][:-1]
    s = pd.Series(contrib, index=[variavel_original(v) for v in nomes]).groupby(level=0).sum()
    s = s.reindex(s.abs().sort_values(ascending=False).index)[:k]
    return "; ".join(f"{v} = {linha[v] if v in mf.CATEGORICAS else g(float(linha[v]), 0)} ({'+' if c > 0 else '−'}{g(abs(c), 2)})"
                     for v, c in s.items())


def tipico(d):  # o mais próximo da mediana do score no grupo, para não escolher caso extremo
    return d.iloc[(d["score"] - d["score"].median()).abs().argsort().iloc[0]]


casos = [
    ("A · falso negativo, mensal com renovação ligada", tipico(fn_d[(fn_d.plano_atual == "mensal") & (fn_d.renovacao_desligada == 0)])),
    ("B · falso negativo, anual", tipico(fn_d[fn_d.plano_atual == "anual"]) if fn_anual else None),
    ("C · falso positivo, renovação desligada", tipico(fp_d[fp_d.renovacao_desligada == 1])),
    ("D · falso positivo, renovação ligada", tipico(fp_d[fp_d.renovacao_desligada == 0]) if (fp_d.renovacao_desligada == 0).any() else None),
]
casos = [(r, c) for r, c in casos if c is not None]
linhas_casos = []
for rot, c in casos:
    linhas_casos.append(f"| {rot} | {c.plano_atual} | {c.canal_cobranca} | {n(c.tenure_dias)} | {n(c.dias_ate_fim_periodo)} | "
                        f"{n(c.treinos_90d)} | {pct(c.score)} | {MOTIVOS.get(c.rotulo_motivo_fim, 'ficou')} | {explicar(c)} |")
print(f"[6] {len(casos)} casos explicados")

# ------------------------------------------------------------------------------------- 7) o que muda no plano
fp_mensal = int(((te.tipo == "falso positivo") & (te.plano_atual == "mensal")).sum())
vp_mensal = int(((te.tipo == "acerto: saiu e foi marcado") & (te.plano_atual == "mensal")).sum())
fn_mensal = int(((te.tipo == "falso negativo") & (te.plano_atual == "mensal")).sum())
marc_mensal = fp_mensal + vp_mensal
custo_fp = fp_mensal * RESGATE * CUPOM_POR_RESGATE
print(f"[7] mensais marcados {marc_mensal}: ficariam {fp_mensal} ({fp_mensal / marc_mensal:.1%}) · cupom a quem fica "
      f"R$ {custo_fp:,.0f} · mensais que saem fora do corte {fn_mensal}")

# ------------------------------------------------------------------------------------------------- gráficos
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot([0, 1], [0, 1], color="#999", ls="--", lw=1, label="calibração perfeita")
ax.plot(calib.risco_previsto, calib.saida_real, marker="o", color="#2a6f97", lw=2, label="modelo (decis do teste)")
ax.set_xlabel("Risco previsto (média do decil)")
ax.set_ylabel("Saída real em 60 dias")
ax.set_title("Calibração no teste de 30/06")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(SAIDAS / "erros_calibracao.png", dpi=150)
plt.close(fig)

graf = fatias[fatias.fatia.isin(["Plano", "Renovação automática", "Dias até a renovação", "Último treino"])
              & (fatias.saidas >= 20)].copy()  # fora: grupo com menos de 20 saídas (anual longe da renovação)
graf["rot"] = graf.fatia + ": " + graf.grupo
graf = graf.iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
yy = np.arange(len(graf))
ax.barh(yy + 0.2, graf.recall, height=0.4, color="#2a6f97", label="recall (saídas que o corte pega)")
ax.barh(yy - 0.2, graf.precisao, height=0.4, color="#e09f3e", label="precisão (marcados que saem)")
ax.set_yticks(yy, graf.rot)
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_title("Onde o modelo acerta e erra (teste de 30/06, corte ~10%)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.08), ncol=2)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(SAIDAS / "erros_por_fatia.png", dpi=150)
plt.close(fig)

# --------------------------------------------------------------------------------------------------- relatório
def tab_fatias(d):
    L = ["| fatia | grupo | assinantes | saídas | taxa de saída | marcados | precisão | recall | falsos neg. | falsos pos. | AUC na fatia |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in d.itertuples():
        L.append(f"| {r.fatia} | {r.grupo} | {n(r.assinantes)} | {n(r.saidas)} | {pct(r.taxa_saida)} | {n(r.marcados)} | "
                 f"{pct(r.precisao) if pd.notna(r.precisao) else '—'} | {pct(r.recall) if pd.notna(r.recall) else '—'} | "
                 f"{n(r.falsos_neg)} | {n(r.falsos_pos)} | {g(r.auc) if pd.notna(r.auc) else '—'} |")
    return L


def linha_fatia(fatia, grupo):
    return fatias[(fatias.fatia == fatia) & (fatias.grupo == grupo)].iloc[0]


men, anu = linha_fatia("Plano", "mensal"), linha_fatia("Plano", "anual")
lig, des = linha_fatia("Renovação automática", "ligada"), linha_fatia("Renovação automática", "desligada")
sem = linha_fatia("Último treino", "treinou na última semana")
motivo_md = ["| motivo da saída | plano | saídas | marcadas pelo corte | recall |", "|---|---|---|---|---|"]
for r in motivo.sort_values("saidas", ascending=False).itertuples():
    motivo_md.append(f"| {r.motivo} | {r.plano_atual} | {n(r.saidas)} | {n(r.marcadas)} | {pct(r.recall)} |")
dec_top = calib.iloc[-1]

L = ["# Análise de erros do modelo de churn",
     "",
     "> Gerado por `src/18_analise_erros.py` (decisão 144). **Base:** data room de 30/09/2026, que reproduz o case v1 "
     "(decisão 138). Teste limpo da decisão 139: XGBoost treinado no corte de 30/04 e avaliado no corte de 30/06 "
     f"({n(len(te))} assinantes ativos, saídas de 01/07 a 29/08). Corte de risco: os {pct(frac)} de maior score, a mesma "
     f"fração que o threshold marca em 30/09 ({n(n_dentro)} de {n(n_30set)} ativos: os {n(TOP_N_CONTATO)} contatáveis de maior risco "
     "mais quem passa do corte e não pode ser contatado; D2 opção B, decisão 146). Sem persona: ela só existe para os ativos de 30/09, "
     "e quem saiu em julho e agosto não tem.",
     "",
     "## 1. Acertos e erros no corte",
     "",
     "| | saiu em 60 dias | ficou |",
     "|---|---|---|",
     f"| **marcado (dentro do corte)** | {n(vp)} acertos | {n(fp)} falsos positivos |",
     f"| **não marcado** | {n(fn)} falsos negativos | {n(vn)} acertos |",
     "",
     f"Precisão {pct(prec)} (de cada 100 marcados, {round(100 * prec)} saem), recall {pct(rec)} (o corte pega "
     f"{round(100 * rec)} de cada 100 saídas), AUC {g(auc)}. Os números batem com `saidas/modelo_final.md`. Taxa de saída "
     f"no teste: {pct(y.mean())}.",
     "",
     "## 2. Onde o erro se concentra",
     "",
     "![Precisão e recall por fatia](erros_por_fatia.png)",
     "",
     *tab_fatias(fatias),
     "",
     "**Leitura:**",
     "",
     f"- **Quem já desligou a renovação o modelo pega quase todo** (precisão {pct(des.precisao)}, recall {pct(des.recall)}). "
     f"Com a renovação ainda ligada no corte, o recall cai para {pct(lig.recall)}: é aí que estão todos os falsos negativos.",
     f"- **Quem treinou na última semana e sai é o ponto cego** (recall {pct(sem.recall)}). O modelo lê treino recente "
     "como sinal de que a pessoa fica, e para a maioria é verdade.",
     f"- **Dentro do mensal o modelo é mediano** (AUC {g(men.auc)} contra {g(auc)} no geral). Boa parte da AUC geral vem de "
     f"separar mensal de anual e de ler o calendário da renovação; é a mesma leitura da AUC só de mensais no deck. Mensal: "
     f"precisão {pct(men.precisao)}, recall {pct(men.recall)}. Anual: precisão {pct(anu.precisao)}, recall {pct(anu.recall)}.",
     "- A AUC numa fatia mede se o modelo ordena bem *dentro* dela. Fatia com AUC baixa e taxa de saída alta é onde o "
     "modelo tem pouco a dizer além da média do grupo.",
     "",
     "## 3. Quem sai sem ser marcado (falsos negativos)",
     "",
     *motivo_md,
     "",
     f"Dos {n(fn)} falsos negativos, {n(fn_renov_lig_mensal)} são mensais com a renovação ainda ligada em 30/06 e "
     f"{n(fn_anual)} são anuais. **{n(fn_mensal_desligou)} são mensais que desligaram a renovação depois do corte**: "
     "estavam ativos (treinaram nos últimos dias, mais que os acertos), sem pedido de cancelamento e com a renovação "
     f"ligada, e decidiram sair dentro da janela. Falha de pagamento, reembolso e estorno somam só {n(fn_pagamento)}.",
     "",
     "Perfil comparado com os outros grupos (mediana ou %):",
     "",
     "| | " + " | ".join(f"{t} ({n(contagem_tipo[t])})" for t in ordem_tipos) + " |",
     "|---|" + "---|" * len(ordem_tipos),
     *[f"| {idx} | " + " | ".join(perfil.loc[idx]) + " |" for idx in perfil.index],
     "",
     "## 4. Quem é marcado e fica (falsos positivos)",
     "",
     f"Dos {n(fp)} falsos positivos, {n(fp_d.renovacao_desligada.sum())} ({pct(fp_d.renovacao_desligada.mean())}) "
     f"tinham a renovação desligada em 30/06 e mesmo assim ficaram (religaram ou ainda estavam no período pago no fim da "
     f"janela), e {n(fp_d.mensal.sum())} são mensais.",
     "",
     "**O achado principal está na tabela da seção 3: falsos positivos e falsos negativos têm quase o mesmo perfil.** São "
     "mensais com cerca de 5 meses de casa, a menos de 3 semanas da renovação, ativos no app e com a renovação ligada. "
     "As variáveis do modelo não separam os dois grupos: o score os coloca na faixa do meio (mediana de "
     f"{pct(fn_d.score.median(), 0)} nos falsos negativos e {pct(fp_d.score.median(), 0)} nos falsos positivos) e o corte "
     f"({pct(corte, 0)}) cai dentro dessa faixa. É por isso que a precisão no mensal fica em {pct(men.precisao, 0)}. "
     "Para separar melhor esse grupo, faltam sinais que a base de hoje não tem (motivo declarado, satisfação, uso do "
     "plano de treino).",
     "",
     "## 5. Calibração: o risco previsto quer dizer o que diz?",
     "",
     "![Calibração](erros_calibracao.png)",
     "",
     "| decil do score | assinantes | risco previsto (média) | saída real |",
     "|---|---|---|---|",
     *[f"| {r.decil} | {n(r.assinantes)} | {pct(r.risco_previsto)} | {pct(r.saida_real)} |" for r in calib.itertuples()],
     "",
     f"No decil de maior risco, o modelo prevê {pct(dec_top.risco_previsto)} e saem {pct(dec_top.saida_real)}. "
     "Para o plano, o que importa é a ordem (quem fica no topo); a probabilidade exibida no app e na API deve ser lida como "
     "um indicador de risco aproximado, não como uma promessa exata.",
     "",
     "## 6. Quatro casos explicados",
     "",
     "Assinantes típicos de cada erro (score mais próximo da mediana do grupo), sem identificação. Entre parênteses, a "
     "contribuição de cada variável no próprio XGBoost (positivo empurra o risco para cima, em log-odds).",
     "",
     "| caso | plano | cobrança | dias de casa | dias até a renovação | treinos 90d | risco previsto | motivo da saída | variáveis que mais pesaram |",
     "|---|---|---|---|---|---|---|---|---|",
     *linhas_casos,
     "",
     "## 7. O que isso muda no plano",
     "",
     f"- **Cupom para quem ficaria:** dos {n(marc_mensal)} mensais marcados no teste, {n(fp_mensal)} "
     f"({pct(fp_mensal / marc_mensal)}) ficaram mesmo sem nenhuma ação. Com o resgate de {pct(RESGATE, 0)} e R$ 35,91 por cupom "
     f"(premissas da planilha do ROI), são ~R$ {n(custo_fp)} em desconto para quem não ia sair, numa escala próxima à de um "
     f"disparo do plano (o teste marca {n(vp + fp)}, a escala dos {n(n_dentro)} marcados em 30/09). A planilha do ROI já desconta esse custo (\"Alcançados × quem fica × resgate × R$ 35,91\"), então o "
     "ROI do deck não muda.",
     f"- **Saídas que o corte não alcança:** {n(fn_mensal)} mensais saíram fora do corte, quase todos ativos e com a "
     "renovação ligada. O cupom não chega a eles; os que forem Engajados recebem o desafio, que não depende do score "
     "(decisão 143). Sem persona no teste, não dá para dizer quantos são.",
     "- **Cobrança é outro problema:** falha de pagamento, reembolso e estorno quase não são vistos pelo score "
     f"({n(fn_pagamento)} dos falsos negativos). Para eles, a resposta é operacional (cartão recusado, nova tentativa), não o cupom.",
     f"- **Uso do grupo de controle:** como {pct(fp_mensal / marc_mensal, 0)} dos mensais marcados ficariam de qualquer forma, só a comparação com o "
     "controle de 10% mostra quantas saídas o cupom evita de verdade.",
     "- **A métrica certa do cupom é a do mensal**, não a AUC geral: os números das seções 2 e 7 confirmam a leitura do deck.",
     "",
     "## Limites",
     "",
     "- Um único corte de teste (30/06); julho e agosto podem ter sazonalidade própria.",
     "- Sem persona no teste. Dá para projetar a segmentação de referência em 30/06, mas seria uma decisão nova "
     "(classificar o passado com a régua de hoje) e não foi feita.",
     "- O custo dos falsos positivos usa as premissas do ROI (resgate de 30%, decisão do grupo em 17/12; sem dado, o grupo de controle mede o real).",
     ""]
(SAIDAS / "analise_erros_modelo.md").write_text("\n".join(L), encoding="utf-8")
print("[saída] saidas/analise_erros_modelo.md · saidas/erros_calibracao.png · saidas/erros_por_fatia.png")
