"""Bloco 3 do feature engineering: texto do onboarding (H8) e mapas de calor das rotas (H9).

H8  O que a pessoa disse no onboarding prevê a saída? Em especial: quem entrou com uma meta com
    data (prova, casamento, verão...) sai depois que a data passa?
H9  Onde e como a pessoa treina ao ar livre (mapa de calor dos 90 dias) diz algo sobre a saída?

Parte A  onboarding.csv -> variáveis por conta, por REGRAS (sem API):
         nível (ordinal), dias por semana pretendidos (texto livre -> número), objetivo_texto ->
         categoria, tipo de evento e data da meta. A extração por LLM fica em src/10 e é
         comparada com estas regras numa amostra rotulada.
Parte B  heatmaps_90d/ -> contagem de pixels por cor, em todas as imagens das duas datas.
         Fundo (dicionário, seção 14): verde parque, azul água, faixa areia praia, amarelo
         avenida; cinza = quadra, branco = rua. Rota = qualquer outra cor (amarelo forte ->
         laranja conforme o número de passagens). O fundo embaixo da rota é o fundo mais comum
         entre os vizinhos não-rota (janela 7x7, depois 15x15).
Parte C  variáveis na foto (assinatura x data_foto), amostras para rotulagem e cruzamentos.

Só há heatmap em 31/07 e 30/09 (não em 31/05, a foto de treino de src/03): o teste de H9 no
modelo é por validação cruzada dentro da foto de 31/07 (src/11).

Saídas:
  dados/processados/onboarding_regras.parquet     uma linha por conta
  dados/processados/heatmaps_pixels.parquet       uma linha por imagem (user_id, data)
  dados/processados/features_bloco3.parquet       uma linha por assinatura x foto
  saidas/bloco3_amostra_objetivos.csv             200 textos para rotular (sem a saída das regras)
  saidas/bloco3_amostra_objetivos_regras.csv      o que as regras disseram nesses 200
  saidas/bloco3_amostra_heatmaps.csv              48 imagens para rotular
  saidas/bloco3_cruzamentos_fotos.csv             saída em 60 dias por faixa das variáveis
"""
import difflib
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
BRUTOS = RAIZ / "dados" / "brutos"
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"
CORTE = pd.Timestamp("2026-09-30")


def log(msg, n):
    print(f"{msg}: " + f"{n:,}".replace(",", "."))


def norm(s):
    s = unicodedata.normalize("NFKD", str(s).lower())
    return "".join(c for c in s if not unicodedata.combining(c))


# =============================================================== Parte A: onboarding por regras
ob = pd.read_csv(BRUTOS / "onboarding.csv", parse_dates=["respondido_em"])
log("onboarding.csv", len(ob))
assert ob.user_id.is_unique
n_pos = (ob.respondido_em > CORTE).sum()
log("respostas depois do corte (ficam fora)", n_pos)
ob = ob[ob.respondido_em <= CORTE].copy()

# ---- nível
ob["nivel_ord"] = ob.nivel.map({"iniciante": 1, "intermediario": 2, "avancado": 3})
ob["nivel_cat"] = ob.nivel.fillna("sem_resposta")


# ---- dias por semana: "3", "3x", "3 vezes", "todos"
def dias(v):
    if pd.isna(v):
        return np.nan
    t = norm(v).strip()
    if t.startswith("todo"):
        return 7.0
    m = re.match(r"^(\d)", t)
    return float(m.group(1)) if m and 1 <= int(m.group(1)) <= 7 else np.nan


ob["dias_pretendidos"] = ob.dias_por_semana.map(dias)
nao_lidos = ob.dias_por_semana.notna() & ob.dias_pretendidos.isna()
log("dias_por_semana preenchido mas não lido", nao_lidos.sum())

# ---- objetivo_texto
LIXO = {"nada", "x", "sla", "asdf", "nao sei", "ok", "-", ".", "kkkk", "?", "..."}
MESES = ["janeiro", "fevereiro", "marco", "abril", "maio", "junho", "julho", "agosto",
         "setembro", "outubro", "novembro", "dezembro"]
NAO_MES = {"mais", "meio", "maior", "marca", "julgo", "amigo", "abri", "junto", "outro"}
# categoria do objetivo: ordem = prioridade quando há mais de uma
CATEGORIAS = [
    ("mental", ["saude mental", "disposicao", "dormir", "momento so meu", "celular", "ansiedade",
                "desligar a cabeca", "feel better", "estresse", "stress"]),
    ("saude", ["colesterol", "dor nas costas", "sedentari", "medico", "pressao", "saude",
               "healthy", "diabet"]),
    ("social", ["galera", "namorad", "grupo", "pessoal do trabalho", "companhia", "me chamou",
                "treinar junto", "treinar com o pessoal"]),
    ("estetica", ["perder", "emagrec", "secar", "barriga", "em forma", "espelho", "definir",
                  "defniir", "kg", "lose weight", "get fit", "corpo"]),
    ("performance", ["pedal", "evoluir na corrida", "pace", "planilha", "baixar meu tempo",
                     "correr mais", "half marathon", "evoluir"]),
]
EVENTOS = [
    ("prova", ["maratona", "maraotna", "amratona", "mraatona", r"\b\d+k\b", r"\d+ ?km\b", "granfondo", "desafio", "prova", "triatlo"]),
    ("casamento", ["casamento"]),
    ("formatura", ["formatura", "fromatura"]),
    ("viagem", ["viagem", "mochilao", "ferias"]),
    ("aniversario", ["aniversario", r"\b\d{2} anos"]),
    ("trabalho", ["empresa", "firma", "convencao", "investidores", "apresentacao"]),
    ("verao_fim_de_ano", ["verao", "reveillon", "fim do ano", "fim de ano"]),
]
DIA_FASE = {"comeco": 5, "inicio": 5, "meados": 15, "fim": 25, "final": 25}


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


def data_meta(t, resp):
    """Data da meta a partir do texto normalizado e da data da resposta; None se não houver."""
    m = re.search(r"daqui (?:uns |umas )?(\d+) (dia|semana|mes|meses)", t)
    if m:
        n, u = int(m.group(1)), m.group(2)
        return resp + pd.Timedelta(days=n * {"dia": 1, "semana": 7}.get(u, 30.4))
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
    # mês solto: só depois de uma preposição ("em julho", "ate dezembro", "e maio");
    # lookahead para não engolir o mês em "e em dezembro"
    for w in re.findall(r"\b(?:em|de|ate|e|no|ao|pra|pro) (?=([a-z]+))", t):
        if mes_de(w):
            return proxima(resp, mes_de(w), 15)
    if re.search(r"verao|fim do ano|fim de ano", t):
        return proxima(resp, 12, 21)
    if "reveillon" in t:
        return proxima(resp, 12, 31)
    return None


def classifica(texto, resp):
    if pd.isna(texto) or not str(texto).strip():
        return "vazio", None, None
    t = norm(texto).strip()
    if t in LIXO or not re.search(r"[a-z]{2}", t) or re.fullmatch(r"(k|h|a|s|d|f)+", t):
        return "lixo", None, None
    evento = next((e for e, kws in EVENTOS if any(re.search(k, t) for k in kws)), None)
    # a categoria olha o texto sem o nome do evento (ex.: "meia maratona" não é performance)
    cat = next((c for c, kws in CATEGORIAS if any(k in t for k in kws)), None)
    if cat is None:
        cat = "performance" if evento == "prova" else ("evento" if evento else "outro")
    dm = data_meta(t, resp)
    # "baixar meu tempo nos 10k" é objetivo, não evento: distância sem data e sem nome de prova
    if evento == "prova" and dm is None and not re.search(r"marat|maraot|amrat|mraat|prova|desafio|granfondo|triatlo", t):
        evento = None
    if dm is not None and evento is None:
        evento = "outro_evento"
    return cat, evento, dm


res = [classifica(t, r) for t, r in zip(ob.objetivo_texto, ob.respondido_em)]
ob["objetivo_cat_regra"] = [r[0] for r in res]
ob["evento_regra"] = [r[1] for r in res]
ob["data_meta_regra"] = pd.to_datetime([r[2] for r in res])
print("\nCategoria do objetivo (regras):")
print(ob.objetivo_cat_regra.value_counts().to_string())
print("\nTipo de evento (regras):")
print(ob.evento_regra.value_counts(dropna=False).to_string())
log("contas com data de meta", ob.data_meta_regra.notna().sum())

ob_out = ob[["user_id", "respondido_em", "nivel_ord", "nivel_cat", "dias_pretendidos",
             "objetivo_cat_regra", "evento_regra", "data_meta_regra"]]
ob_out.to_parquet(PROC / "onboarding_regras.parquet", index=False)

# ================================================================= Parte B: heatmaps por pixels
FUNDO = {(236, 233, 226): "quadra", (252, 252, 250): "rua", (197, 226, 175): "parque",
         (170, 207, 230): "agua", (250, 236, 190): "avenida", (240, 228, 196): "praia"}
CLASSES = ["quadra", "rua", "parque", "agua", "avenida", "praia"]
COD = {c: i for i, c in enumerate(CLASSES)}
ROTA = len(CLASSES)  # código da rota


def vizinho_mais_comum(cls, r):
    """Para cada pixel, a classe de fundo mais comum na janela (2r+1)^2 (ignora rota).
    Soma por janela com imagem integral (rápido)."""
    h, w = cls.shape
    cont = np.zeros((len(CLASSES), h, w), dtype=np.int32)
    for k in range(len(CLASSES)):
        m = np.pad((cls == k).astype(np.int32), r)
        ii = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        d = 2 * r + 1
        cont[k] = ii[d:d + h, d:d + w] - ii[:h, d:d + w] - ii[d:d + h, :w] + ii[:h, :w]
    mais = cont.argmax(0)
    mais[cont.max(0) == 0] = ROTA
    return mais


def le_heatmap(caminho):
    a = np.asarray(Image.open(caminho).convert("RGB")).astype(np.int16)
    h, w, _ = a.shape
    cls = np.full((h, w), ROTA, dtype=np.int8)
    for cor, nome in FUNDO.items():
        cls[(a[..., 0] == cor[0]) & (a[..., 1] == cor[1]) & (a[..., 2] == cor[2])] = COD[nome]
    rota = cls == ROTA
    n = int(rota.sum())
    out = {"hm_px_rota": n}
    for k in ["parque", "agua", "praia", "avenida"]:
        out[f"hm_mapa_tem_{k}"] = int((cls == COD[k]).any())
    if n == 0:
        return out
    g = a[..., 1][rota]
    # intensidade: verde alto (amarelo, poucas passagens) -> verde baixo (laranja, muitas)
    out["hm_intensidade_media"] = float(np.clip((235 - g) / 105, 0, 1).mean())
    out["hm_px_rota_forte"] = int((g < 160).sum())
    sob = vizinho_mais_comum(cls, 3)
    falta = rota & (sob == ROTA)
    if falta.any():
        sob2 = vizinho_mais_comum(cls, 7)
        sob[falta] = sob2[falta]
    s = sob[rota]
    for k in CLASSES:
        out[f"hm_pct_rota_{k}"] = float((s == COD[k]).mean())
    out["hm_pct_rota_indef"] = float((s == ROTA).mean())
    ys, xs = np.nonzero(rota)
    out["hm_celulas_rota"] = len(set(zip(ys // 16, xs // 16)))  # de 144 células 16x16
    return out


CACHE_HM = PROC / "heatmaps_pixels.parquet"
linhas = []
pastas = [] if CACHE_HM.exists() and "--refazer-heatmaps" not in sys.argv else (
    sorted((BRUTOS / "heatmaps_90d").iterdir()))
if not pastas:
    print("heatmaps: usando a leitura já feita (heatmaps_pixels.parquet); --refazer-heatmaps relê")
for pasta in pastas:
    arqs = sorted(pasta.glob("*.png"))
    log(f"heatmaps em {pasta.name}", len(arqs))
    for i, arq in enumerate(arqs):
        linhas.append({"user_id": arq.stem, "data_foto": pd.Timestamp(pasta.name), **le_heatmap(arq)})
        if (i + 1) % 4000 == 0:
            print(f"  ... {i + 1}")
hm = pd.DataFrame(linhas) if linhas else pd.read_parquet(CACHE_HM).drop(columns="hm_pct_rota_rua_quadra")
hm["hm_pct_rota_rua_quadra"] = hm.hm_pct_rota_rua + hm.hm_pct_rota_quadra
log("imagens lidas", len(hm))
log("imagens sem nenhum pixel de rota", (hm.hm_px_rota == 0).sum())
print(hm.describe().T[["mean", "50%", "max"]].round(3).to_string())
hm.to_parquet(PROC / "heatmaps_pixels.parquet", index=False)

# ===================================================================== Parte C: variáveis na foto
base = pd.read_parquet(PROC / "base_assinantes_fotos.parquet",
                       columns=["assinatura_id", "user_id", "data_foto", "churn_60d",
                                "dias_ativos_mes", "plano_atual"])
base["data_foto"] = pd.to_datetime(base.data_foto)
log("\nbase_assinantes_fotos", len(base))
n0 = len(base)
f = base.merge(ob_out, on="user_id", how="left")
assert len(f) == n0
log("assinaturas-foto sem onboarding", f.respondido_em.isna().sum())
log("assinaturas-foto com onboarding respondido depois da foto (marcadas sem resposta)",
    (f.respondido_em > f.data_foto).sum())
depois = f.respondido_em > f.data_foto
for c in ["nivel_ord", "dias_pretendidos", "data_meta_regra"]:
    f.loc[depois, c] = pd.NA if c == "data_meta_regra" else np.nan
f.loc[depois | f.respondido_em.isna(), ["nivel_cat", "objetivo_cat_regra"]] = "sem_resposta"

f["nivel_sem_resposta"] = f.nivel_ord.isna().astype(int)
f["nivel_ord"] = f.nivel_ord.fillna(2)  # imputação na moda + indicador
f["dias_pretendidos_sem_resposta"] = f.dias_pretendidos.isna().astype(int)
f["dias_pretendidos"] = f.dias_pretendidos.fillna(3)
# dias por semana de fato no mês da foto (30 dias ~ 4,3 semanas)
f["dias_semana_reais"] = f.dias_ativos_mes / (30 / 7)
f["gap_dias_semana"] = f.dias_pretendidos - f.dias_semana_reais
f["objetivo_lixo_ou_vazio"] = f.objetivo_cat_regra.isin(["lixo", "vazio"]).astype(int)
dias_meta = (f.data_meta_regra - f.data_foto).dt.days
f["tem_meta_data"] = dias_meta.notna().astype(int)
f["meta_passou_90d"] = dias_meta.between(-90, 0).astype(int)
f["meta_proximos_60d"] = dias_meta.between(1, 60).astype(int)
f["meta_passou_ha_mais_90d"] = (dias_meta < -90).astype(int)
f["meta_situacao"] = np.select(
    [dias_meta.isna(), dias_meta > 60, dias_meta > 0, dias_meta >= -90],
    ["sem_meta", "futura_60d+", "proximos_60d", "passou_ate_90d"], default="passou_90d+")
f["evento_regra"] = f.evento_regra.fillna("nenhum")

# heatmaps: só 31/07 e 30/09
f = f.merge(hm, on=["user_id", "data_foto"], how="left")
assert len(f) == n0
f["tem_heatmap"] = f.hm_px_rota.notna().astype(int)
for d in ["2026-07-31", "2026-09-30"]:
    s = f[f.data_foto == d]
    log(f"foto {d}: assinaturas", len(s))
    log(f"foto {d}: com heatmap", s.tem_heatmap.sum())
# variação 31/07 -> 30/09 para quem tem as duas imagens (só descreve: 30/09 não tem desfecho)
h7 = hm[hm.data_foto == "2026-07-31"].set_index("user_id")
h9 = hm[hm.data_foto == "2026-09-30"].set_index("user_id")
comum = h7.index.intersection(h9.index)
log("contas com heatmap nas duas datas", len(comum))
var = pd.DataFrame({"user_id": comum,
                    "hm_var_px_rota": (h9.loc[comum, "hm_px_rota"] - h7.loc[comum, "hm_px_rota"]).values,
                    "hm_var_pct_parque": (h9.loc[comum, "hm_pct_rota_parque"]
                                          - h7.loc[comum, "hm_pct_rota_parque"]).values,
                    "data_foto": pd.Timestamp("2026-09-30")})
f = f.merge(var, on=["user_id", "data_foto"], how="left")
assert len(f) == n0
f9 = f[f.data_foto == "2026-09-30"]
tinha7 = f9.user_id.isin(h7.index)
log("foto 30/09: tinham heatmap em 31/07 e não têm em 30/09 (pararam de treinar fora)",
    (tinha7 & (f9.tem_heatmap == 0)).sum())
f["hm_sumiu_desde_31jul"] = 0
f.loc[(f.data_foto == "2026-09-30") & f.user_id.isin(h7.index) & (f.tem_heatmap == 0),
      "hm_sumiu_desde_31jul"] = 1

cols = ["assinatura_id", "user_id", "data_foto", "nivel_ord", "nivel_cat", "nivel_sem_resposta",
        "dias_pretendidos", "dias_pretendidos_sem_resposta", "dias_semana_reais", "gap_dias_semana",
        "objetivo_cat_regra", "evento_regra", "objetivo_lixo_ou_vazio", "tem_meta_data",
        "meta_situacao", "meta_passou_90d", "meta_proximos_60d", "meta_passou_ha_mais_90d",
        "tem_heatmap"] + [c for c in hm.columns if c.startswith("hm_")] + \
       ["hm_var_px_rota", "hm_var_pct_parque", "hm_sumiu_desde_31jul"]
f[cols].to_parquet(PROC / "features_bloco3.parquet", index=False)
log("features_bloco3.parquet", len(f))

# ------------------------------------------------- cruzamentos: saída em 60 dias por faixa
rot = f[f.data_foto < "2026-09-30"].copy()  # fotos com desfecho observado
rot["foto"] = rot.data_foto.dt.strftime("%d/%m")
tab = []


def cruza(nome, col, df):
    g = df.groupby(["foto", col], observed=True).churn_60d.agg(["size", "mean"]).reset_index()
    g.columns = ["foto", "faixa", "n", "taxa_saida_60d"]
    g.insert(0, "variavel", nome)
    tab.append(g)


cruza("nível", "nivel_cat", rot)
cruza("objetivo (regras)", "objetivo_cat_regra", rot)
cruza("evento da meta", "evento_regra", rot)
cruza("situação da meta", "meta_situacao", rot)
rot["dias_pretendidos_f"] = rot.dias_pretendidos.where(rot.dias_pretendidos_sem_resposta == 0).astype("Int64").astype(str)
cruza("dias pretendidos", "dias_pretendidos_f", rot)
rot["gap_f"] = pd.cut(rot.gap_dias_semana, [-10, 0, 1, 2, 3, 10],
                      labels=["treina >= pretendido", "0-1 abaixo", "1-2 abaixo", "2-3 abaixo", "3+ abaixo"])
cruza("gap dias/semana", "gap_f", rot)
r7 = rot[rot.foto == "31/07"].copy()
cruza("tem heatmap (31/07)", "tem_heatmap", r7)
h = r7[r7.tem_heatmap == 1].copy()
for c, nome in [("hm_px_rota", "pixels de rota"), ("hm_pct_rota_parque", "% rota em parque"),
                ("hm_pct_rota_avenida", "% rota em avenida"), ("hm_pct_rota_praia", "% rota na praia"),
                ("hm_intensidade_media", "intensidade média"), ("hm_celulas_rota", "células com rota")]:
    h[c + "_q"] = pd.qcut(h[c].rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
    cruza(f"{nome} (quartil, 31/07)", c + "_q", h)
cz = pd.concat(tab)
cz.to_csv(SAIDAS / "bloco3_cruzamentos_fotos.csv", index=False)
pd.set_option("display.width", 200)
print("\n" + cz.round(4).to_string(index=False))

# --------------------------------------------- amostras para rotulagem (Claude pré-rotula, grupo revisa)
rng = np.random.default_rng(7)
txt = ob[ob.objetivo_texto.notna()].drop_duplicates("objetivo_texto")
log("\ntextos distintos de objetivo", len(txt))
ARQ_AM = SAIDAS / "bloco3_amostra_objetivos.csv"
if ARQ_AM.exists():
    # a amostra é fixa: nunca sobrescreve os rótulos (Claude/grupo); só refaz a saída das regras
    am = pd.read_csv(ARQ_AM, keep_default_na=False)[["id_amostra", "objetivo_texto"]]
    am = am.merge(txt.drop(columns="respondido_em"), on="objetivo_texto", how="left")
    assert len(am) == 200 and am.objetivo_cat_regra.notna().all()
    print("amostra de objetivos já existe: mantida (rótulos preservados)")
else:
    # estratifica: metade com data de meta nas regras, metade sem
    com = txt[txt.data_meta_regra.notna()].sample(100, random_state=7)
    sem = txt[txt.data_meta_regra.isna()].sample(100, random_state=7)
    am = pd.concat([com, sem]).sample(frac=1, random_state=7).reset_index(drop=True)
    am.insert(0, "id_amostra", [f"t{i:03d}" for i in range(len(am))])
    am[["id_amostra", "objetivo_texto", "respondido_em"]].assign(
        categoria_claude="", evento_claude="", data_meta_claude="",
        categoria_grupo="", evento_grupo="", data_meta_grupo="", obs_grupo=""
    ).to_csv(ARQ_AM, index=False)
am[["id_amostra", "objetivo_cat_regra", "evento_regra", "data_meta_regra"]].to_csv(
    SAIDAS / "bloco3_amostra_objetivos_regras.csv", index=False)
log("amostra de objetivos para rotular", len(am))

ARQ_HS = SAIDAS / "bloco3_amostra_heatmaps.csv"
if ARQ_HS.exists():
    print("amostra de heatmaps já existe: mantida (rótulos preservados)")
    raise SystemExit
hs = hm[hm.hm_px_rota > 0].sample(48, random_state=7).reset_index(drop=True)
hs.insert(0, "id_amostra", [f"h{i:02d}" for i in range(len(hs))])
hs["arquivo"] = "dados/brutos/heatmaps_90d/" + hs.data_foto.dt.strftime("%Y-%m-%d") + "/" + hs.user_id + ".png"
hs[["id_amostra", "arquivo"]].assign(
    onde_claude="", padrao_claude="", intensidade_claude="",
    onde_grupo="", padrao_grupo="", intensidade_grupo="", obs_grupo=""
).to_csv(SAIDAS / "bloco3_amostra_heatmaps.csv", index=False)
log("amostra de heatmaps para rotular", len(hs))
