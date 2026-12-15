"""Três assinantes reais classificados pelo modelo do grupo (item obrigatório do Board Deck, Slide 4).

Escolha por regra fixa, um assinante para cada decisão do deck, na foto de 30/09/2026:
  1. Dentro do corte e contatado: mensal de persona ativa no top 1.500. É o s_053923, o mesmo
     assinante de teste do briefing da GenAI (saidas/briefing_genai.md).
  2. Dentro do corte e excluído: o anual adormecido do top 1.500 com o score mediano desse grupo.
  3. Fora do corte: o mensal de persona ativa com o maior score abaixo do corte (o primeiro que o teto
     do WhatsApp deixa de fora).

Lê:  saidas/risco_60d_30set.csv (src/03), dados/processados/ (src/01, 06, 08, 09), dados/brutos/assinaturas.csv
Grava: saidas/tres_clientes_reais.md
"""
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"
ATIVAS = ["Treina pelo app", "Treina com relógio", "Novato em aquecimento"]

r = pd.read_csv(SAIDAS / "risco_60d_30set.csv")
print(f"risco_60d_30set: {len(r):,} linhas")
b = pd.read_parquet(PROC / "base_assinantes_fotos.parquet")
b = b[b.data_foto == b.data_foto.max()]
f2 = pd.read_parquet(PROC / "features_bloco2.parquet")
f3 = pd.read_parquet(PROC / "features_bloco3.parquet")
d = (r.merge(b.drop(columns=["plano_atual", "canal_cobranca", "receita_liq_mes", "renov_desligada"]), on="user_id")
      .merge(f2.drop(columns="user_id"), on=["assinatura_id", "data_foto"])
      .merge(f3.drop(columns="user_id"), on=["assinatura_id", "data_foto"]))
print(f"depois das junções (foto {b.data_foto.max():%d/%m/%Y}): {len(d):,} linhas")
assert len(d) == len(r)

# número da linha no arquivo bruto (linha 1 = cabeçalho)
ass = pd.read_csv(RAIZ / "dados" / "brutos" / "assinaturas.csv", usecols=["assinatura_id"])
linha = {a: i + 2 for i, a in enumerate(ass.assinatura_id)}

corte = d.loc[d.no_top_1500, "risco_60d"].min()
d["posicao"] = d.risco_60d.rank(ascending=False, method="first").astype(int)

c1 = d[d.assinatura_id == "s_053923"]
ador = d[d.no_top_1500 & (d.persona == "Anual adormecido")].sort_values("risco_60d")
c2 = ador.iloc[[len(ador) // 2]]
fora = d[~d.no_top_1500 & (d.plano_atual == "mensal") & d.persona.isin(ATIVAS)]
c3 = fora.nlargest(1, "risco_60d")
tres = pd.concat([c1, c2, c3])
c_whats = d[d.no_top_1500 & (d.plano_atual == "mensal") & d.persona.isin(ATIVAS)]
assert len(tres) == 3
print(f"corte (menor score do top 1.500): {corte:.4f}; adormecidos no top: {len(ador)}; "
      f"mensais ativos fora do corte: {len(fora):,}")

OBJ = {"lixo": "sem texto útil", "vazio": "não respondeu", "estetica": "estética"}
META = {"sem_meta": "sem meta com data", "passou_ate_90d": "passou há até 90 dias", "passou_90d+": "passou há mais de 90 dias",
        "proximos_60d": "vence nos próximos 60 dias", "futura_60d+": "vence em mais de 60 dias"}
VARIANTE = {"proximos_60d": "reta_final", "passou_ate_90d": "proxima_meta"}


def acao(x):
    if x.persona == "Anual adormecido":
        return ("**Não contatar.** O modelo põe no topo (e ele já desligou a renovação: o modelo também lê quem já "
                "decidiu, como diz o Slide 6), mas a regra do deck exclui o anual adormecido: na campanha de "
                "agosto, quem recebeu mensagem desligou mais a renovação (11,6% contra 3,9%). Fica na lista de exclusão "
                "e é acompanhado na leitura das renovações de out. a dez. (Slide 6).")
    if x.no_top_1500:
        v = VARIANTE.get(x.meta_situacao, "voltar_ao_ritmo")
        return ("**Contatar.** WhatsApp com o desconto de 30% por 3 meses (R$ 27,93) e plano personalizado, gerado pelo "
                f"app com o briefing da GenAI, variante `{v}`; também recebe o desafio por push e e-mail. "
                "Custo: R$ 0,40 de canal + até R$ 35,91 de desconto se ficar e resgatar.")
    return ("**Só o desafio por push e e-mail** (custo quase zero). Fica fora do WhatsApp porque o corte do Slide 4 é o "
            "top 1.500 do score e ele é o 1.501º. Se o grupo mantiver esse corte, ele ficou de fora porque o Conselho "
            "aceitou esse risco, e não porque o modelo errou. Mas o teto não acabou: ver a leitura abaixo.")


def fmt(v, casas=0, pct=False):
    if pd.isna(v):
        return "—"
    if pct:
        return f"{v:.0%}"
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


cab = ["", "Cliente 1", "Cliente 2", "Cliente 3"]
linhas = [
    ("Linha em `assinaturas.csv`", [str(linha[a]) for a in tres.assinatura_id]),
    ("`assinatura_id`", [f"`{a}`" for a in tres.assinatura_id]),
    ("Persona (Slide 2)", list(tres.persona)),
    ("Plano · pagamento", [f"{p} · {c}" for p, c in zip(tres.plano_atual, tres.canal_cobranca)]),
    ("**Score de saída em 60 dias**", [f"**{fmt(s, 3)}**" for s in tres.risco_60d]),
    ("Posição no ranking (de 14.753)", [fmt(p) for p in tres.posicao]),
    (f"**Dentro do corte?** (score ≥ {fmt(corte, 3)}, top 1.500)", ["**Sim**" if t else "**Não**" for t in tres.no_top_1500]),
    ("Tempo de casa (meses)", [fmt(t, 1) for t in tres.tempo_casa_meses]),
    ("Dias até a renovação", [fmt(t) for t in tres.dias_ate_renovacao]),
    ("Renovação desligada", ["sim" if t else "não" for t in tres.renov_desligada]),
    ("Dias ativos no mês · treinos em 14 dias", [f"{fmt(a, 1)} · {fmt(t)}" for a, t in zip(tres.dias_ativos_mes, tres.treinos_14d)]),
    ("Semanas paradas (de 8) · dias desde o último treino", [f"{fmt(s)} · {fmt(t)}" for s, t in zip(tres.semanas_paradas_8s, tres.dias_desde_ultimo_treino)]),
    ("Objetivo declarado · situação da meta", [f"{OBJ.get(o, o)} · {META.get(m, m)}" for o, m in zip(tres.objetivo_cat_regra, tres.meta_situacao)]),
]
md = [
    "# Três assinantes reais classificados pelo modelo do grupo",
    "",
    "> Item obrigatório do Board Deck (Slide 4 ou anexo). Foto de **30/09/2026**, score de saída em 60 dias da "
    "regressão logística (`src/03`), personas de `src/02`. O corte é o do Slide 4: os 1.500 de maior risco, teto "
    "do WhatsApp. Gerado por `src/13_tres_clientes.py`.",
    "",
    "**Como foram escolhidos** (regra fixa, sem escolher a dedo): um assinante para cada decisão do deck.",
    "1. **Dentro do corte e contatado:** `s_053923`, o mesmo assinante de teste do briefing da GenAI.",
    "2. **Dentro do corte e excluído:** o anual adormecido do top 1.500 com o score mediano desse grupo "
    f"({len(ador)} adormecidos no top).",
    "3. **Fora do corte:** o mensal de persona ativa com o maior score abaixo do corte, o primeiro que fica de fora "
    f"({fmt(len(fora))} mensais ativos estão fora do corte).",
    "",
    "| " + " | ".join(cab) + " |",
    "|" + "---|" * len(cab),
]
for rot, vals in linhas:
    md.append(f"| {rot} | " + " | ".join(vals) + " |")
md += ["", "## O que a Vitaliza faz com cada um", ""]
for i, (_, x) in enumerate(tres.iterrows(), 1):
    md.append(f"{i}. `{x.assinatura_id}` ({x.persona}, score {fmt(x.risco_60d, 3)}): {acao(x)}")
md += [
    "",
    "## Leitura",
    "",
    "- O score sozinho não decide. O cliente 2 tem score mais alto do que o cliente 1, mas fica de fora pela regra "
    "do anual adormecido. É o grupo \"não acordar\" do passo a passo.",
    "- O corte não é o ponto em que o modelo deixa de ver risco: o cliente 3 tem risco parecido com o do cliente 1 "
    "e fica fora só pela posição no ranking. Ele ainda recebe o desafio, que quase não custa.",
    f"- **Ponto para a D2:** dos 1.500 do corte, {len(ador)} são anuais adormecidos (excluídos) e 10% dos mensais "
    f"ativos vão para o controle. O WhatsApp é usado em {fmt(round(len(c_whats) * 0.9))} envios, e sobram "
    f"{fmt(1500 - round(len(c_whats) * 0.9))} do teto. Descer o corte até completar o teto com mensais ativos "
    "incluiria o cliente 3. É uma escolha do grupo: mais alcance, com precisão menor e mais custo de cupom.",
    "- Qualquer um dos três pode cair no grupo de controle de 10%, sorteado. Nesse caso, não recebe nada.",
    "- Não sabemos se eles saíram: a análise não usa nada depois de 30/09. O acerto do modelo foi medido no teste "
    "de 31/07 (64% das saídas nos 10% de maior risco).",
    "",
    "**Falta:** a captura de tela da mensagem que o app da Tecnologia gerar para o cliente 1, com o segmento e o "
    "score que entraram no prompt (Slide 5 ou anexo).",
]
(SAIDAS / "tres_clientes_reais.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("gravado: saidas/tres_clientes_reais.md")
print(tres[["assinatura_id", "persona", "plano_atual", "risco_60d", "posicao", "no_top_1500", "renov_desligada"]].to_string())
