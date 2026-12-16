"""Lógica do app de retenção, sem interface (decisão 142). A tela fica em app/app_retencao.py.

1. Risco: o modelo congelado e a validação de entrada são os da API (api/main.py), então app e API dão o mesmo resultado.
2. Explicação: quanto cada variável empurra o risco deste assinante (contribuições do próprio XGBoost, em log-odds).
3. Travas antes da IA (saidas/briefing_genai.md, seções 1 e 7): Parado, plano anual, fora do corte e grupo de controle
   não recebem mensagem.
4. Prompt: instrução de sistema do briefing (app/prompt_sistema.md) + só os campos da seção 4, sem dado pessoal.
5. Mensagem: Claude com a resposta presa ao esquema JSON da seção 7; depois, conferência das regras da seção 6.
A chave da API vem do .env (ANTHROPIC_API_KEY), lida pelo SDK; nunca é impressa nem gravada.
"""
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel
from xgboost import DMatrix

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from api.main import PACOTE, PIPELINE, THRESHOLD, Assinante, preparar, prever  # noqa: E402  (carrega o .env)
from config.parametros import (  # noqa: E402
    ACAO_DESAFIO, PERSONAS_DESAFIO,
    CAMBIO_USD_BRL, ESFORCO_GENAI, LIMITE_CHAMADO, LIMITE_EMOJIS, LIMITE_MENSAGEM, MODELO_GENAI, MODELOS_COM_RESERVA,
    OFERTA_CUPOM, PRECO_GENAI_US_POR_MILHAO,
)

PERFIL = RAIZ / "dados" / "processados" / "perfil_app_30set.parquet"
SISTEMA = (RAIZ / "app" / "prompt_sistema.md").read_text(encoding="utf-8").strip()
CAMPOS_MODELO = list(Assinante.model_fields)
VARIANTES = ["reta_final", "proxima_meta", "voltar_ao_ritmo"]

# casos citados no deck e no briefing (saidas/tres_clientes.md e saidas/briefing_genai.md, seção 9)
CASOS = {
    "Esfriando mensal dentro do corte (tres_clientes)": "u_fab47867",
    "Parado dentro do corte (tres_clientes)": "u_63077ab8",
    "Engajado no app fora do corte (tres_clientes)": "u_5761aebf",
    "Assinante de teste s_060134 · Esfriando (briefing)": "s_060134",
    "Assinante de teste s_053923 · Engajado no app (briefing)": "s_053923",
}

ROTULOS = {
    "renovacao_desligada": "Renovação automática desligada", "mensal": "Plano mensal",
    "dias_ate_fim_periodo": "Dias até o fim do período pago", "tenure_dias": "Tempo de casa (dias)",
    "recencia_dias": "Dias desde o último treino", "tendencia": "Tendência de treinos",
    "pct_relogio_90d": "% dos treinos vindos do relógio", "treinos_90d": "Treinos em 90 dias",
    "minutos_90d": "Minutos de treino em 90 dias", "n_modalidades_90d": "Modalidades em 90 dias",
    "sessoes_app_3m": "Sessões no app por mês (3 meses)", "n_seguidores": "Seguidores",
    "n_posts_90d": "Posts em 90 dias", "n_tickets_90d": "Chamados ao suporte em 90 dias",
    "pg_recusas_90d": "Pagamentos recusados em 90 dias", "pg_estornos": "Estornos",
    "tem_cancelamento_web": "Pediu cancelamento pelo site", "canal_cobranca": "Canal de cobrança",
    "sistema": "Sistema do celular", "relogio_conectado": "Relógio conectado", "canal_aquisicao": "Canal de aquisição",
    "nivel_declarado": "Nível declarado",
}


# ------------------------------------------------------------------------------------------------- dados e risco
def carregar_perfil() -> pd.DataFrame:
    return pd.read_parquet(PERFIL)


def achar(perfil: pd.DataFrame, chave: str) -> pd.Series:
    """Linha do assinante por user_id (u_...) ou assinatura_id (s_...)."""
    col = "assinatura_id" if chave.startswith("s_") else "user_id"
    linha = perfil[perfil[col] == chave]
    if len(linha) != 1:
        raise KeyError(f"{chave} não está entre os ativos de 30/09")
    return linha.iloc[0]


def corpo_api(r: pd.Series) -> dict:
    """Pedido da API com os dados da linha (binárias True/False viram 0/1)."""
    out = {}
    for k in CAMPOS_MODELO:
        if k not in r.index:
            continue
        v = r[k]
        v = None if (not isinstance(v, str) and pd.isna(v)) else (v.item() if hasattr(v, "item") else v)
        out[k] = int(v) if isinstance(v, bool) else v
    return out


def pontuar(r: pd.Series) -> dict:
    """Mesma resposta de POST /prever: probabilidade, threshold, classe e ação da persona."""
    return prever(Assinante(**corpo_api(r)), _usuario="app")


def explicar(r: pd.Series, n: int = 5) -> pd.DataFrame:
    """As n variáveis que mais empurram o risco deste assinante (soma das colunas one-hot de cada variável)."""
    x = preparar(Assinante(**corpo_api(r)))
    prep, modelo = PIPELINE.named_steps["prep"], PIPELINE.named_steps["modelo"]
    xt = prep.transform(x)
    contrib = modelo.get_booster().predict(DMatrix(xt), pred_contribs=True)[0][:-1]  # a última coluna é o viés
    nomes = prep.get_feature_names_out()
    cats = PACOTE["categoricas"]
    soma: dict[str, float] = {}
    for nome, c in zip(nomes, contrib):
        cru = nome.split("__", 1)[1]
        var = next((k for k in cats if cru.startswith(k + "_") or cru == k), cru)
        soma[var] = soma.get(var, 0.0) + float(c)
    linhas = []
    for var, c in sorted(soma.items(), key=lambda kv: -abs(kv[1]))[:n]:
        v = x[var].iloc[0]
        linhas.append({"variável": ROTULOS.get(var, var), "valor do assinante": _fmt(v),
                       "efeito no risco": "aumenta" if c > 0 else "reduz", "peso (log-odds)": round(c, 2)})
    return pd.DataFrame(linhas)


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "sim" if v else "não"
    if isinstance(v, (int, np.integer)):
        return f"{int(v)}" if v not in (0, 1) else ("sim" if v else "não")
    if isinstance(v, (float, np.floating)):
        return "—" if math.isnan(v) else (f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}".replace(".", ","))
    return str(v)


# ------------------------------------------------------------------------------------------- travas e prompt
def travas(r: pd.Series, risco: dict) -> tuple[bool, str]:
    """Pode gerar mensagem? Mesmas regras do briefing; a IA recusa de novo se receber algo fora delas."""
    if r["persona"] == "Parado (anual dormente)":
        return False, "Parado (anual dormente): grupo 'não acordar'. Na campanha de agosto, o contato elevou o desligamento da renovação de 6,7% para 35,3% (decisão 52)."
    if r["plano_atual"] != "mensal":
        return False, "Plano anual: a oferta do briefing é só do mensal. Para Engajados anuais, a ação é o desafio por push e e-mail, com ou sem risco."
    if risco["classe"] != "risco":
        if r["persona"] in PERSONAS_DESAFIO:
            return False, (f"Abaixo do corte de risco ({THRESHOLD:.4f}): sem cupom por WhatsApp. Como Engajado, "
                           "recebe o desafio de 6 semanas por push e e-mail, que não depende do score.")
        return False, f"Abaixo do corte de risco ({THRESHOLD:.4f}): sem contato ativo, só monitorar."
    if bool(r["grupo_controle"]):
        return False, "Grupo de controle (10%, sorteado): não recebe nada, para medir se a mensagem funciona."
    faltando = [k for k in ["persona", "variante", "treinos_14d", "semanas_paradas_8s", "dias_ativos_mes"] if pd.isna(r[k])]
    if faltando:
        return False, f"Faltam dados para a mensagem: {', '.join(faltando)}."
    return True, "Mensal em risco de uma persona contatável, fora do grupo de controle: recebe WhatsApp com plano e cupom."


def entrada_prompt(r: pd.Series) -> dict:
    """Só categorias e números de comportamento (briefing, seção 4). Sem user_id, idade, sexo, cidade ou texto livre."""
    def inteiro(v):
        return None if pd.isna(v) else int(math.floor(float(v)))
    familia = r["familia"] if isinstance(r["familia"], str) else "Sem texto"
    return {
        "persona": r["persona"],
        "plano": r["plano_atual"],
        "variante": r["variante"],
        "objetivo_cat": "sem objetivo declarado" if familia == "Sem texto" else familia,
        "evento": "com evento" if (not pd.isna(r["objetivo_com_evento"]) and bool(r["objetivo_com_evento"])) else "nenhum",
        "nivel": r["nivel_declarado"],
        "dias_pretendidos": inteiro(r["dias_semana_declarado"]) if not pd.isna(r["dias_semana_declarado"]) else "não informado",
        "dias_ativos_mes": inteiro(r["dias_ativos_mes"]),
        "treinos_14d": inteiro(r["treinos_14d"]),
        "semanas_paradas_8s": inteiro(r["semanas_paradas_8s"]),
        "pct_ar_livre": "sem treino nos 90 dias" if pd.isna(r["pct_ar_livre_90d"]) else f"{inteiro(r['pct_ar_livre_90d'])}%",
        "usa_relogio": "sim" if float(r["pct_relogio_90d"]) > 50 else "não",
        "renovacao_desligada": "sim" if bool(r["renovacao_desligada"]) else "não",
        "oferta": f"{OFERTA_CUPOM}, R$ 27,93/mês",
    }


# --------------------------------------------------------------------------------------------- IA generativa
class Resposta(BaseModel):
    gerar: bool
    variante: str
    mensagem: str
    chamado: str
    oferta: str
    motivo_recusa: str


ESQUEMA = {
    "type": "object",
    "properties": {
        "gerar": {"type": "boolean"},
        "variante": {"type": "string", "enum": VARIANTES},
        "mensagem": {"type": "string"},
        "chamado": {"type": "string"},
        "oferta": {"type": "string"},
        "motivo_recusa": {"type": "string"},
    },
    "required": ["gerar", "variante", "mensagem", "chamado", "oferta", "motivo_recusa"],
    "additionalProperties": False,
}


def tem_chave() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def mensagem_usuario(entrada: dict) -> str:
    return "Dados do assinante (JSON):\n" + json.dumps(entrada, ensure_ascii=False, indent=1)


def custo_brl(modelo: str, tok_in: int, tok_out: int) -> float:
    p_in, p_out = PRECO_GENAI_US_POR_MILHAO.get(modelo, PRECO_GENAI_US_POR_MILHAO[MODELO_GENAI])
    return (tok_in * p_in + tok_out * p_out) / 1e6 * CAMBIO_USD_BRL


def gerar_mensagem(entrada: dict, cliente=None) -> dict:
    """Chama a Claude com a resposta presa ao esquema; devolve a resposta validada, os tokens, o custo e o tempo."""
    import anthropic
    cliente = cliente or anthropic.Anthropic()
    t0 = time.time()
    pedido = dict(
        model=MODELO_GENAI,
        max_tokens=16000,
        system=SISTEMA,
        messages=[{"role": "user", "content": mensagem_usuario(entrada)}],
        output_config={"effort": ESFORCO_GENAI, "format": {"type": "json_schema", "schema": ESQUEMA}},
    )
    if MODELO_GENAI in MODELOS_COM_RESERVA:  # se recusar por política, a API tenta outro modelo na mesma chamada
        r = cliente.beta.messages.create(**pedido, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    else:
        r = cliente.messages.create(**pedido)
    segundos = time.time() - t0
    if r.stop_reason == "refusal":
        raise RuntimeError(f"O modelo recusou o pedido ({getattr(r.stop_details, 'category', None)}).")
    if r.stop_reason == "max_tokens":
        raise RuntimeError("A resposta foi cortada pelo limite de tokens.")
    texto = next(b.text for b in r.content if b.type == "text")
    resposta = Resposta.model_validate(json.loads(texto))
    tok_in, tok_out = r.usage.input_tokens, r.usage.output_tokens
    return {"resposta": resposta, "modelo": r.model, "tokens_entrada": tok_in, "tokens_saida": tok_out,
            "custo_brl": custo_brl(r.model, tok_in, tok_out), "segundos": segundos, "request_id": r._request_id}


# ------------------------------------------------------------------------------------ conferência da resposta
PROIBIDAS = ["cancel", "strava", "nike run", "adidas running", "sentimos sua falta", "você sumiu", "voce sumiu",
             "só hoje", "so hoje", "últimas horas", "emagrec", "perder peso", "lesão", "lesao", "remédio", "remedio",
             "médic", "medic", "doença", "doenca", "grátis", "gratis", "brinde", "pausa"]
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\U0001F900-\U0001F9FF]")
PRECO = re.compile(r"R\$\s?(\d+(?:[.,]\d{2})?)")
LINK = re.compile(r"https?://|www\.|bit\.ly|\.com\b|\.br\b", re.I)


def conferir(res: Resposta, entrada: dict) -> list[str]:
    """Regras da seção 6 do briefing que dá para conferir no texto. Lista vazia = passou em tudo."""
    if not res.gerar:
        return [] if res.motivo_recusa.strip() else ["Recusou sem dizer o motivo."]
    m = res.mensagem
    baixo = m.lower()
    problemas = []
    if len(m) > LIMITE_MENSAGEM:
        problemas.append(f"Mensagem com {len(m)} caracteres (limite {LIMITE_MENSAGEM}).")
    if len(res.chamado) > LIMITE_CHAMADO:
        problemas.append(f"Chamado com {len(res.chamado)} caracteres (limite {LIMITE_CHAMADO}).")
    n_emoji = len(EMOJI.findall(m))
    if n_emoji > LIMITE_EMOJIS:
        problemas.append(f"{n_emoji} emojis (limite {LIMITE_EMOJIS}).")
    achadas = [p for p in PROIBIDAS if p in baixo]
    if achadas:
        problemas.append("Termos proibidos: " + ", ".join(achadas) + ".")
    precos = {p.replace(".", ",") for p in PRECO.findall(m)} - {"27,93", "39,90"}
    if precos:
        problemas.append("Preço fora da oferta: R$ " + ", R$ ".join(sorted(precos)) + ".")
    if "30%" not in m and "30 %" not in m:
        problemas.append("A mensagem não cita o desconto de 30%.")
    if LINK.search(m):
        problemas.append("A mensagem tem link.")
    if res.variante != entrada["variante"]:
        problemas.append(f"Variante trocada: pedida {entrada['variante']}, usada {res.variante}.")
    if res.oferta.strip() != OFERTA_CUPOM:
        problemas.append(f"Campo oferta diferente de '{OFERTA_CUPOM}'.")
    janelas = {"2", "8", "14", "60", "90"}  # "últimas 2 semanas" = 14 dias; "8 semanas"; 60 e 90 dias
    permitidos = janelas | {"30", "3", "27,93", "39,90", "27", "93", "39"} | {
        str(v) for v in entrada.values() if isinstance(v, int)} | {re.sub(r"\D", "", str(v)) for v in entrada.values()}
    numeros = set(re.findall(r"\d+(?:,\d+)?", m)) - permitidos
    if numeros:
        problemas.append("Números que não vieram dos dados: " + ", ".join(sorted(numeros)) + ".")
    return problemas
