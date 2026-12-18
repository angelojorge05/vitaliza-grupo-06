# -*- coding: utf-8 -*-
"""Parâmetros do case Vitaliza — fonte única para todos os scripts.

Origem: enunciado do case (Inteli, Módulo 2) e dicionário de dados.
Qualquer mudança aqui deve ser registrada em docs/decisoes.md.
"""

# Corte temporal da base
DATA_CORTE = "2026-09-30"          # último dia com dados
FUSO = "America/Sao_Paulo"          # fuso de referência das análises

# Preços (R$)
PRECO_MENSAL_ATE_FEV26 = 34.90
PRECO_MENSAL_DESDE_MAR26 = 39.90    # reajuste em 01/03/2026
PRECO_ANUAL = 299.90
PRECO_ANUAL_CUPOM_INFLUENCER = 239.90  # 1º ano

# Taxas por método de cobrança (fração da cobrança retida pelo intermediário)
TAXAS = {
    "app_store": 0.15,
    "google_play": 0.15,
    "cartao": 0.035,
    "pix_automatico": 0.0099,
}

# Custos (R$)
CUSTO_SERVIR_MES = 4.20
CAC_2026 = 118.00

# Canais de contato: custo unitário e teto mensal (nov/dez 2026)
CANAIS = {
    "push":     {"custo": 0.00, "teto": None, "obs": "máx. 1 por assinante/semana"},
    "email":    {"custo": 0.01, "teto": None},
    "whatsapp": {"custo": 0.40, "teto": 1500},
    "cs":       {"custo": 18.00, "teto": 300},
}

ORCAMENTO_CRM_MES = 40_000.00  # inclui descontos concedidos e custo de IA generativa

# Chave de duplicidade funcional em pagamentos.csv
# (registros com pagamento_id distintos mas idênticos nesta combinação = duplicata)
CHAVE_DEDUP_PAGAMENTOS = [
    "user_id", "dt_brt", "valor_num", "metodo", "status", "tentativa",
]

# ---------------------------------------------------------------- modelo final e API (decisão 139)
SEMENTE = 2026  # random_state de todos os modelos do modelo final

# Threshold (D2, opção B, decisão 146): score do TOP_N_CONTATO-ésimo assinante de maior risco em 30/09 entre os que
# o plano permite contatar (`contatavel`) = teto de WhatsApp do case. Único lugar a mudar; depois, rodar
# src/13_modelo_final.py para regravar o threshold no .joblib.
TOP_N_CONTATO = 1500

# Ação por persona (segmentação de referência, decisão 47), plano e corte de risco. Premissas decididas pelo grupo em 17/12 (Anexo A, decisões 146 e 147).
# O desafio vai para todos os Engajados, dentro ou fora do corte, porque não depende do score (deck, slide 4; decisão 143).
# O cupom por WhatsApp vai só para os mensais contatáveis dentro do corte.
ACAO_DESAFIO = "desafio de 6 semanas por push e e-mail"
PERSONAS_DESAFIO = {"Engajado no app", "Engajado com relógio"}
ACAO_POR_PERSONA = {  # dentro do corte
    ("Engajado no app", "mensal"): "cupom de 30% por 3 meses via WhatsApp + " + ACAO_DESAFIO,
    ("Engajado no app", "anual"): ACAO_DESAFIO,
    ("Engajado com relógio", "mensal"): "cupom de 30% por 3 meses via WhatsApp + " + ACAO_DESAFIO,
    ("Engajado com relógio", "anual"): ACAO_DESAFIO,
    ("Esfriando", "mensal"): "WhatsApp com plano personalizado e cupom de 30% por 3 meses (decisão 53)",
    ("Esfriando", "anual"): "não contatar: indício de piora com o contato (decisão 52)",
    ("Parado (anual dormente)", "mensal"): "não contatar: grupo 'não acordar' (decisão 52)",
    ("Parado (anual dormente)", "anual"): "não contatar: grupo 'não acordar' (decisão 52)",
}
ACAO_FORA_DO_CORTE = "sem contato ativo; monitorar"


def contatavel(persona: str | None, plano: str) -> bool:
    """Pode receber contato ativo? Não: Parado (qualquer plano) e Esfriando anual (decisões 52 e 53)."""
    return persona is not None and not ACAO_POR_PERSONA[(persona, plano)].startswith("não contatar")


def acao_do_plano(persona: str | None, plano: str, dentro_do_corte: bool) -> str:
    """Ação do plano para um assinante: única regra, usada pela API, pelo app e por src/15."""
    if persona is None:
        return ("dentro do corte: informar a persona para definir a ação" if dentro_do_corte else
                "fora do corte: sem cupom; informar a persona (os Engajados recebem o desafio)")
    if dentro_do_corte:
        return ACAO_POR_PERSONA[(persona, plano)]
    return ACAO_DESAFIO if persona in PERSONAS_DESAFIO else ACAO_FORA_DO_CORTE

# ---------------------------------------------------------------- app de retenção com IA generativa (decisão 142)
# Modelo que escreve a mensagem: o mesmo da planilha do ROI (Premissas, linhas 31 e 32: US$ 0,10 e 0,50 por milhão
# de tokens = Haiku 5.5). Trocar aqui muda o app inteiro; se trocar, atualize também a planilha.
MODELO_GENAI = "claude-haiku-5-5"
ESFORCO_GENAI = "low"  # mensagem curta: esforço baixo basta
# modelos com modelo reserva no servidor quando recusam por política (o Haiku 5.5 não tem)
MODELOS_COM_RESERVA = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"}
PRECO_GENAI_US_POR_MILHAO = {  # (entrada, saída), tabela da Anthropic de 03/11/2026
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
CAMBIO_USD_BRL = 5.5  # mesmo câmbio da planilha do ROI (Premissas, linha 33)
OFERTA_CUPOM = "30% por 3 meses"
PRECO_COM_CUPOM = "R$ 27,93"
LIMITE_MENSAGEM = 450  # caracteres (briefing, seção 5)
LIMITE_CHAMADO = 25
LIMITE_EMOJIS = 2
