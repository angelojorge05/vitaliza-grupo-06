"""H8 por LLM: extrai categoria, evento e prazo do objetivo_texto com Claude e compara com as regras.

Uso:
  python src/10_objetivo_llm.py estimar   conta tokens e estima o custo (não gera texto, custo ~0)
  python src/10_objetivo_llm.py amostra   roda só nos 200 textos de saidas/bloco3_amostra_objetivos.csv
  python src/10_objetivo_llm.py todos     roda em todos os textos distintos (Message Batches, 50% off)
  python src/10_objetivo_llm.py comparar  acerto das regras x LLM contra os rótulos da amostra
  opcional: --modelo <id>  (padrão claude-opus-5-5)

Credencial: `ant auth login` ou ANTHROPIC_API_KEY no .env (lido com python-dotenv, nunca impresso).
Privacidade: só o texto do objetivo vai para a API, sem user_id e sem data. O LLM devolve o prazo em
partes (daqui N semanas, dia/mês, mês, verão) e a data é calculada aqui, a partir de respondido_em,
com a mesma função das regras (src/09).

Saídas:
  dados/processados/objetivo_llm_<amostra|todos>.parquet   uma linha por texto distinto
  saidas/bloco3_llm_custo.csv                              tokens, custo e custo por assinante
  saidas/bloco3_regras_x_llm.csv                           acerto por campo (modo comparar)
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PROC = RAIZ / "dados" / "processados"
SAIDAS = RAIZ / "saidas"
BRUTOS = RAIZ / "dados" / "brutos"
MODO = sys.argv[1] if len(sys.argv) > 1 else "estimar"
MODELO = sys.argv[sys.argv.index("--modelo") + 1] if "--modelo" in sys.argv else "claude-opus-5-5"
POR_PEDIDO = 50  # textos por chamada
# US$ por milhão de tokens (entrada, saída), tabela de 03/11/2026; lotes custam metade
PRECO = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0),
         "claude-haiku-5-5": (0.10, 0.50)}

CATS = ["saude", "mental", "social", "estetica", "performance", "evento", "lixo", "outro"]
EVENTOS = ["nenhum", "prova", "casamento", "formatura", "viagem", "aniversario", "trabalho",
           "verao_fim_de_ano", "outro_evento"]
SISTEMA = """Você classifica respostas livres de um questionário de entrada de um app de treino.
A pergunta foi "Qual o seu objetivo com a Vitaliza?". As respostas têm erros de digitação, emojis,
inglês e às vezes não dizem nada.

Para cada resposta, devolva:
- categoria (o objetivo principal; se houver objetivo e evento, a categoria vem do objetivo):
  saude = saúde física ou orientação médica (colesterol, pressão, dor, sedentarismo);
  mental = bem-estar mental, sono, disposição, ansiedade, desligar, tempo para si;
  social = treinar com outras pessoas, companhia, grupo;
  estetica = peso, corpo, aparência, "ficar em forma";
  performance = melhorar como atleta (pace, tempo, distância, nível, planilha) ou se preparar
  para uma prova quando não há outro objetivo;
  evento = só se preparar para um evento não esportivo, sem outro objetivo;
  lixo = não diz nada ("nada", "ok", "asdf", só emoji ou pontuação);
  outro = diz algo, mas não cabe acima.
- evento: o evento com data mencionado, ou "nenhum". prova = corrida, maratona, 5k, 10k, pedal,
  desafio, granfondo. verao_fim_de_ano = verão, réveillon, fim do ano.
- prazo: como a data do evento aparece no texto.
  prazo_tipo: nenhum | daqui (daqui N dias/semanas/meses) | dia_mes (dia e mês, ex. 18/12 ou
  24 de maio) | mes (só o mês, com ou sem começo/meados/fim) | verao_fim_de_ano (sem mês explícito).
  Preencha daqui_n e daqui_unidade só para "daqui"; dia só para "dia_mes"; mes para "dia_mes" e
  "mes" (1-12); fase (comeco, meados, fim) só para "mes" quando houver. Campos que não se aplicam:
  0 ou "". Não invente data que o texto não traz."""

ITEM = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "categoria": {"type": "string", "enum": CATS},
        "evento": {"type": "string", "enum": EVENTOS},
        "prazo_tipo": {"type": "string", "enum": ["nenhum", "daqui", "dia_mes", "mes", "verao_fim_de_ano"]},
        "daqui_n": {"type": "integer"},
        "daqui_unidade": {"type": "string", "enum": ["", "dia", "semana", "mes"]},
        "dia": {"type": "integer"},
        "mes": {"type": "integer"},
        "fase": {"type": "string", "enum": ["", "comeco", "meados", "fim"]},
    },
    "required": ["id", "categoria", "evento", "prazo_tipo", "daqui_n", "daqui_unidade", "dia", "mes", "fase"],
    "additionalProperties": False,
}
FORMATO = {"format": {"type": "json_schema", "schema": {
    "type": "object", "properties": {"itens": {"type": "array", "items": ITEM}},
    "required": ["itens"], "additionalProperties": False}}}


def textos(modo):
    if modo in ("amostra", "comparar"):
        am = pd.read_csv(SAIDAS / "bloco3_amostra_objetivos.csv")
        return am[["id_amostra", "objetivo_texto"]].rename(columns={"id_amostra": "id"})
    ob = pd.read_csv(BRUTOS / "onboarding.csv", usecols=["objetivo_texto"])
    t = ob.objetivo_texto.dropna().drop_duplicates().reset_index(drop=True)
    return pd.DataFrame({"id": [f"x{i:05d}" for i in range(len(t))], "objetivo_texto": t})


def pedidos(df):
    for i in range(0, len(df), POR_PEDIDO):
        bloco = df.iloc[i:i + POR_PEDIDO]
        corpo = "\n".join(json.dumps({"id": r.id, "texto": r.objetivo_texto}, ensure_ascii=False)
                          for r in bloco.itertuples())
        yield f"lote{i // POR_PEDIDO:04d}", {
            "model": MODELO, "max_tokens": 16000, "system": SISTEMA,
            "output_config": {**FORMATO, "effort": "low"},
            "messages": [{"role": "user", "content": "Classifique cada resposta (uma por linha, em JSON):\n" + corpo}],
        }


def cliente():
    try:
        from dotenv import load_dotenv
        load_dotenv(RAIZ / ".env")  # não imprime nada
    except ImportError:
        pass
    import anthropic
    return anthropic.Anthropic()


def custo(tok_in, tok_out, lote):
    p_in, p_out = PRECO.get(MODELO, (float("nan"), float("nan")))
    f = 0.5 if lote else 1.0
    return f * (tok_in * p_in + tok_out * p_out) / 1e6


def salva_custo(modo, n_textos, tok_in, tok_out, lote):
    ob = pd.read_csv(BRUTOS / "onboarding.csv", usecols=["objetivo_texto"])
    n_contas = ob.objetivo_texto.notna().sum()
    usd = custo(tok_in, tok_out, lote)
    linha = {"modo": modo, "modelo": MODELO, "lote_50pct": lote, "textos": n_textos,
             "tokens_entrada": tok_in, "tokens_saida": tok_out, "custo_usd": usd,
             "custo_por_texto_usd": usd / n_textos,
             # projeção: todos os textos distintos cobrem todas as contas com objetivo preenchido
             "contas_com_objetivo": n_contas}
    arq = SAIDAS / "bloco3_llm_custo.csv"
    pd.concat([pd.read_csv(arq), pd.DataFrame([linha])] if arq.exists() else [pd.DataFrame([linha])]) \
        .to_csv(arq, index=False)
    print(pd.Series(linha).to_string())


def guarda(itens, modo):
    df = pd.DataFrame(itens)
    df.to_parquet(PROC / f"objetivo_llm_{modo}.parquet", index=False)
    print(f"{len(df):,} textos classificados -> objetivo_llm_{modo}.parquet".replace(",", "."))
    print(df.categoria.value_counts().to_string())


if MODO == "estimar":
    c = cliente()
    df = textos("todos")
    ps = list(pedidos(df))
    amostra = ps[:: max(1, len(ps) // 10)]
    tok = [c.messages.count_tokens(**{k: v for k, v in p.items() if k in ("model", "system", "messages")}
                                   ).input_tokens for _, p in amostra]
    tok_in = sum(tok) / len(tok) * len(ps)
    tok_out = len(df) * 70  # ~70 tokens de JSON por texto (o pensamento em effort low soma pouco)
    print(f"{len(df):,} textos distintos em {len(ps)} pedidos".replace(",", "."))
    print(f"entrada estimada: {tok_in:,.0f} tokens; saída estimada: {tok_out:,.0f} tokens".replace(",", "."))
    print(f"custo estimado com {MODELO}: US$ {custo(tok_in, tok_out, False):.2f} "
          f"(lote: US$ {custo(tok_in, tok_out, True):.2f})")

elif MODO == "amostra":
    import anthropic
    c = cliente()
    df = textos("amostra")
    itens, t_in, t_out = [], 0, 0
    for cid, p in pedidos(df):
        try:
            r = c.beta.messages.create(**p, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        except anthropic.APIStatusError as e:
            print(f"{cid}: erro {e.status_code} {e.message}")
            continue
        if r.stop_reason in ("refusal", "max_tokens"):
            print(f"{cid}: parou por {r.stop_reason}")
            continue
        t_in += r.usage.input_tokens
        t_out += r.usage.output_tokens
        itens += json.loads(next(b.text for b in r.content if b.type == "text"))["itens"]
    guarda(itens, "amostra")
    salva_custo("amostra", len(df), t_in, t_out, lote=False)

elif MODO == "todos":
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    c = cliente()
    df = textos("todos")
    df.to_parquet(PROC / "objetivo_llm_textos_todos.parquet", index=False)  # id -> texto
    lote = c.messages.batches.create(requests=[
        Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**p)) for cid, p in pedidos(df)])
    print(f"lote criado: {lote.id}")
    while (lote := c.messages.batches.retrieve(lote.id)).processing_status != "ended":
        print(f"  {lote.processing_status}: {lote.request_counts.processing} em processamento")
        time.sleep(60)
    itens, t_in, t_out = [], 0, 0
    for res in c.messages.batches.results(lote.id):
        if res.result.type != "succeeded":
            print(f"{res.custom_id}: {res.result.type}")
            continue
        m = res.result.message
        if m.stop_reason in ("refusal", "max_tokens"):
            print(f"{res.custom_id}: parou por {m.stop_reason}")
            continue
        t_in += m.usage.input_tokens
        t_out += m.usage.output_tokens
        itens += json.loads(next(b.text for b in m.content if b.type == "text"))["itens"]
    guarda(itens, "todos")
    salva_custo("todos", len(df), t_in, t_out, lote=True)

elif MODO == "comparar":
    am =pd.read_csv(SAIDAS / "bloco3_amostra_objetivos.csv", parse_dates=["respondido_em"])
    rg = pd.read_csv(SAIDAS / "bloco3_amostra_objetivos_regras.csv", parse_dates=["data_meta_regra"])
    llm = pd.read_parquet(PROC / "objetivo_llm_amostra.parquet").rename(columns={"id": "id_amostra"})
    df = am.merge(rg, on="id_amostra").merge(llm, on="id_amostra", how="left")
    # rótulo de referência: o do grupo quando revisado, senão o pré-rótulo do Claude
    for campo in ["categoria", "evento", "data_meta"]:
        g = df[f"{campo}_grupo"].astype("string").str.strip().replace("", pd.NA)
        df[f"{campo}_ref"] = g.fillna(df[f"{campo}_claude"].astype("string"))
    df["revisado_pelo_grupo"] = df.categoria_grupo.notna() & (df.categoria_grupo.astype(str).str.strip() != "")

    def data_llm(r):
        resp = r.respondido_em
        if r.prazo_tipo == "daqui":
            return resp + pd.Timedelta(days=r.daqui_n * {"dia": 1, "semana": 7}.get(r.daqui_unidade, 30.4))
        if r.prazo_tipo in ("dia_mes", "mes") and 1 <= r.mes <= 12:
            dia = r.dia if r.prazo_tipo == "dia_mes" and r.dia else {"comeco": 5, "fim": 25}.get(r.fase, 15)
            dia = min(dia, 28 if r.mes == 2 else 30)
            d = pd.Timestamp(resp.year, r.mes, dia)
            return d if d > resp else pd.Timestamp(resp.year + 1, r.mes, dia)
        if r.prazo_tipo == "verao_fim_de_ano":
            d = pd.Timestamp(resp.year, 12, 21)
            return d if d > resp else pd.Timestamp(resp.year + 1, 12, 21)
        return pd.NaT

    df["data_meta_llm"] = df.apply(data_llm, axis=1)
    df["evento_regra"] = df.evento_regra.fillna("nenhum")
    ref_data = pd.to_datetime(df.data_meta_ref, errors="coerce")

    def acerto_data(pred):
        ambos_nulos = pred.isna() & ref_data.isna()
        perto = (pred - ref_data).abs().dt.days <= 7  # tolerância de uma semana
        return (ambos_nulos | perto.fillna(False)).mean()

    linhas = []
    for fonte, cat, ev, dt in [("regras", "objetivo_cat_regra", "evento_regra", "data_meta_regra"),
                               ("LLM", "categoria", "evento", "data_meta_llm")]:
        linhas.append({"fonte": fonte, "n": len(df), "revisados_pelo_grupo": int(df.revisado_pelo_grupo.sum()),
                       "acerto_categoria": (df[cat].astype(str) == df.categoria_ref).mean(),
                       "acerto_evento": (df[ev].astype(str) == df.evento_ref).mean(),
                       "acerto_data_meta_7d": acerto_data(pd.to_datetime(df[dt]))})
    out = pd.DataFrame(linhas)
    out.to_csv(SAIDAS / "bloco3_regras_x_llm.csv", index=False)
    print(out.round(3).to_string(index=False))
    print("\nOnde regras e LLM discordam da referência na categoria:")
    erro = df[(df.objetivo_cat_regra != df.categoria_ref) | (df.categoria != df.categoria_ref)]
    print(erro[["id_amostra", "objetivo_texto", "categoria_ref", "objetivo_cat_regra", "categoria"]]
          .to_string(index=False))
else:
    sys.exit(__doc__)
