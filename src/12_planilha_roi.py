"""Planilha do ROI do plano de retenção (Board Deck, Slide 5), com fórmulas abertas.

Lê:  saidas/score_30set_referencia.csv (score do modelo final e persona de referência de cada pagante em 30/09,
     gerado por src/15 a partir de src/13; decisões 47, 139 e 140)
     saidas/board_deck_numeros.json (bloco "referencia": personas, efeitos da campanha de 10/08 por persona de
     referência, gerado por src/15; bloco "v1": números do case v1, gerado por src/05)
Grava: saidas/roi_plano_retencao.xlsx

Os números vindos dos dados entram como valores (azul, com a fonte ao lado). Tudo o que é conta
é fórmula: trocar uma premissa (amarelo) muda o resultado. Recalcular com o Excel ou o LibreOffice.
"""
import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

RAIZ = Path(__file__).resolve().parents[1]
SAIDAS = RAIZ / "saidas"
ARQ = SAIDAS / "roi_plano_retencao.xlsx"

risco = pd.read_csv(SAIDAS / "score_30set_referencia.csv")
num = json.loads((SAIDAS / "board_deck_numeros.json").read_text(encoding="utf-8"))
if "v1" not in num or "referencia" not in num:
    # cópia local anterior à decisão 138 (case v1): usa a versão da main do grupo
    import subprocess
    num = json.loads(subprocess.run(["git", "show", "origin/main:saidas/board_deck_numeros.json"], cwd=RAIZ,
                                    capture_output=True, check=True).stdout.decode("utf-8"))
    print("board_deck_numeros.json lido de origin/main")
ref = num["referencia"]
up = ref["efeitos"]
v1 = num.get("v1", {})
print(f"score_30set_referencia: {len(risco):,} pagantes; dentro do corte: {int(risco.dentro_do_corte.sum()):,}")

# ---------- estilos ----------
F = "Arial"
AZUL = Font(name=F, color="0000FF")
PRETO = Font(name=F)
VERDE = Font(name=F, color="008000")
NEG = Font(name=F, bold=True)
TIT = Font(name=F, bold=True, size=14)
SUB = Font(name=F, bold=True, size=11, color="FFFFFF")
CINZA = Font(name=F, italic=True, color="666666", size=9)
AMARELO = PatternFill("solid", fgColor="FFFF00")
FUNDO_SUB = PatternFill("solid", fgColor="1F3864")
FUNDO_TOT = PatternFill("solid", fgColor="E7E6E6")
FINA = Side(style="thin", color="BFBFBF")
CAIXA = Border(top=FINA, bottom=FINA)
BRL = 'R$ #,##0;(R$ #,##0);"-"'
BRL2 = 'R$ #,##0.00;(R$ #,##0.00);"-"'
BRL4 = 'R$ #,##0.0000;(R$ #,##0.0000);"-"'
PCT = '0.0%;(0.0%);"-"'
PP = '0.00%;-0.00%;"-"'
INT = '#,##0;(#,##0);"-"'
DEC1 = '#,##0.0;(#,##0.0);"-"'
X = '0.0"x";(0.0"x");"-"'

wb = Workbook()


def cel(ws, ref, valor, fonte=PRETO, fmt=None, fill=None, nota=None):
    c = ws[ref]
    c.value = valor
    c.font = fonte
    if fmt:
        c.number_format = fmt
    if fill:
        c.fill = fill
    if nota:
        c.comment = Comment(nota, "grupo 06")
    return c


def faixa(ws, linha, texto, ate="F"):
    for col in "ABCDEFGHIJK"[: "ABCDEFGHIJK".index(ate) + 1]:
        ws[f"{col}{linha}"].fill = FUNDO_SUB
    cel(ws, f"A{linha}", texto, SUB)


# =====================================================================
# Premissas
# =====================================================================
P = wb.active
P.title = "Premissas"
P.column_dimensions["A"].width = 52
P.column_dimensions["B"].width = 14
P.column_dimensions["C"].width = 12
P.column_dimensions["D"].width = 90
cel(P, "A1", "Premissas do ROI · plano de retenção nov.–dez. 2026", TIT)
cel(P, "A2", "Azul = número de fonte externa (case v1 ou arquivo). Amarelo = premissa do grupo: "
             "troque o valor e a planilha inteira recalcula. Preto = fórmula.", CINZA)
cel(P, "A4", "Indicador", NEG); cel(P, "B4", "Valor", NEG); cel(P, "C4", "Unidade", NEG); cel(P, "D4", "Fonte", NEG)

faixa(P, 5, "Números do case v1", "D")
case = [
    # linha, rótulo, valor, fmt, unidade, fonte
    (6, "Assinantes pagantes ativos em 30/09/2026", v1.get("base", 14753), INT, "contas", "Case v1"),
    (7, "Receita líquida por mensalidade · loja (taxa de 15%)", v1.get("liq_loja", 33.92), BRL2, "R$/mês", "Case v1"),
    (8, "Receita líquida por mensalidade · cartão", v1.get("liq_cartao", 38.50), BRL2, "R$/mês", "Case v1"),
    (9, "Receita líquida por mensalidade · Pix", v1.get("liq_pix", 39.50), BRL2, "R$/mês", "Case v1"),
    (10, "Mix de pagamento · loja", v1.get("mix_loja", 0.70), PCT, "%", "Case v1"),
    (11, "Mix de pagamento · cartão", v1.get("mix_cartao", 0.203), PCT, "%", "Case v1"),
    (12, "Mix de pagamento · Pix", v1.get("mix_pix", 0.095), PCT, "%", "Case v1 (os três somam 99,8% por arredondamento do case)"),
    (14, "Custo de servir", v1.get("custo_servir", 4.20), BRL2, "R$/mês", "Case v1"),
    (16, "Custo da oferta · mensal 30% por 3 meses", v1.get("cupom_mensal", 35.91), BRL2, "R$/oferta", "Case v1 (R$ 39,90 × 30% × 3)"),
    (17, "Custo do canal · push", 0, BRL2, "R$/envio", "Case v1 (custo desprezível, até 1 por semana)"),
    (18, "Custo do canal · e-mail", v1.get("custo_email", 0.01), BRL2, "R$/envio", "Case v1"),
    (19, "Custo do canal · WhatsApp", v1.get("custo_whatsapp", 0.40), BRL2, "R$/envio", "Case v1"),
    (20, "Teto do WhatsApp", v1.get("teto_whatsapp", 1500), INT, "envios/mês", "Case v1"),
    (21, "Orçamento de CRM (inclui descontos e IA generativa)", v1.get("orcamento_crm", 40000), BRL, "R$/mês", "Case v1"),
    (22, "CAC 2026", v1.get("cac", 118), BRL, "R$/assinante", "Case v1"),
]
for ln, rot, val, fmt, un, fonte in case:
    cel(P, f"A{ln}", rot); cel(P, f"B{ln}", val, AZUL, fmt); cel(P, f"C{ln}", un); cel(P, f"D{ln}", fonte, CINZA)
cel(P, "A13", "Receita líquida mensal no mix (média ponderada)")
cel(P, "B13", "=SUMPRODUCT(B7:B9,B10:B12)/SUM(B10:B12)", PRETO, BRL2); cel(P, "C13", "R$/mês")
cel(P, "D13", "Conta: média das três receitas líquidas pesada pelo mix (o case não dá o canal por assinante na oferta)", CINZA)
cel(P, "A15", "Margem mensal do mensalista no mix")
cel(P, "B15", "=B13-B14", PRETO, BRL2); cel(P, "C15", "R$/mês"); cel(P, "D15", "Conta: receita líquida no mix − custo de servir", CINZA)

faixa(P, 24, "Premissas do grupo (amarelo: decidir e registrar no Diário de decisões)", "D")
prem = [
    (25, "Horizonte de valor do cliente retido", 6, INT, "meses",
     "Premissa do grupo (decisão 112). É a premissa mais frágil: com 3 meses, ver aba ROI, bloco de sensibilidade"),
    (26, "Grupo de controle permanente (não recebe nada)", 0.10, PCT, "% dos elegíveis",
     "Premissa do grupo (Slide 5). Sem controle não há como medir o uplift"),
    (27, "Resgate do cupom entre quem fica", 0.30, PCT, "%",
     "Premissa do grupo (decisão 147), SEM DADO: o arquivo da campanha de agosto não diz quem resgatou. O ponto de empate está na aba ROI"),
    (28, "Linha da aba Efeitos usada para o cupom (6 ou 7)", 6, INT, "linha",
     f"6 = cupom nos mensais contatáveis: Engajados e Esfriando ({up['cupom_mensais_contataveis_saida']['uplift_pp']:.1f} pp, mais amplo). 7 = só no mensal Engajado no app ({up['cupom_app_mensal_saida']['uplift_pp']:.1f} pp, amostra menor). Decisão do grupo".replace(".", ",")),
    (29, "Tokens de entrada por mensagem gerada (prompt + dados do cliente)", 1500, INT, "tokens",
     "Premissa do grupo: briefing + segmento + score + 5 a 10 variáveis. Conferir com o app da Tecnologia"),
    (30, "Tokens de saída por mensagem gerada", 250, INT, "tokens", "Premissa do grupo: mensagem curta de WhatsApp ou e-mail"),
    (31, "Preço por milhão de tokens de entrada", 0.10, '"US$" #,##0.00', "US$/MTok",
     "Tabela da Anthropic para Claude Haiku 5.5 (prompts de até 100 mil tokens). Trocar se o app usar outro modelo"),
    (32, "Preço por milhão de tokens de saída", 0.50, '"US$" #,##0.00', "US$/MTok", "Idem"),
    (33, "Câmbio", 5.50, BRL2, "R$/US$", "Premissa do grupo"),
    (34, "Infraestrutura do score e do app (servidor, pipeline diário)", 0, BRL, "R$/mês",
     "A PREENCHER pela Tecnologia. Hoje em zero: o ROI abaixo não tem custo de infraestrutura"),
]
for ln, rot, val, fmt, un, fonte in prem:
    cel(P, f"A{ln}", rot); cel(P, f"B{ln}", val, AZUL, fmt, AMARELO); cel(P, f"C{ln}", un); cel(P, f"D{ln}", fonte, CINZA)
cel(P, "A35", "Custo de IA por mensagem gerada", NEG)
cel(P, "B35", "=(B29*B31+B30*B32)/1000000*B33", PRETO, BRL4); cel(P, "C35", "R$/mensagem")
cel(P, "D35", "Conta: (tokens de entrada × preço + tokens de saída × preço) ÷ 1 milhão × câmbio", CINZA)

# =====================================================================
# Segmentos
# =====================================================================
S = wb.create_sheet("Segmentos")
for col, w in zip("ABCDEFGHIJ", [26, 13, 11, 15, 15, 15, 15, 12, 14, 70]):
    S.column_dimensions[col].width = w
cel(S, "A1", "Personas em 30/09/2026 e topo do score", TIT)
cel(S, "A2", "Fonte: segmentação de referência decidida pelo grupo (decisão 47). Assinantes, % mensal e receita: "
             "saidas/matriz_persona_plano.md. Corte: saidas/score_30set_referencia.csv (modelo final XGBoost, src/13; "
             "top 1.500 entre os contatáveis = D2 opção B, decisão 146). As colunas E a G vêm da segmentação refeita neste ambiente, "
             "que difere da oficial em até 45 contas por persona (decisão 139).", CINZA)
cab = ["Persona", "Assinantes", "% mensal", "Receita líq. média (R$/mês)", "Top 1.500 · mensal",
       "Top 1.500 · anual", "Score médio do top mensal", "Desafio?", "WhatsApp aos mensais do corte?", "Por quê"]
for i, t in enumerate(cab):
    c = S.cell(row=4, column=i + 1, value=t); c.font = NEG; c.alignment = Alignment(wrap_text=True); c.border = CAIXA
ordem = ["Engajado no app", "Engajado com relógio", "Esfriando", "Parado (anual dormente)"]
porque = {
    "Engajado no app": "Desafio para todos (reduziu a saída na campanha); cupom por WhatsApp para os mensais do corte",
    "Engajado com relógio": "Idem",
    "Esfriando": "Só os mensais do corte, por WhatsApp (decisão 53). O anual fica fora: na campanha, o contato piorou a saída (indício, decisão 52)",
    "Parado (anual dormente)": "NÃO ACORDAR: na campanha, as três mensagens levaram o desligamento da renovação de 6,7% a 35,3% (decisão 52)",
}
seg_desafio = {"Engajado no app": "Sim", "Engajado com relógio": "Sim", "Esfriando": "Não", "Parado (anual dormente)": "Não"}
seg_whats = {"Engajado no app": "Sim", "Engajado com relógio": "Sim", "Esfriando": "Sim", "Parado (anual dormente)": "Não"}
for i, p in enumerate(ordem):
    ln = 5 + i
    d = risco[risco.persona == p]
    top = d[d.dentro_do_corte == 1]
    tm = top[top.plano_atual == "mensal"]
    rp = ref["personas"][p]
    cel(S, f"A{ln}", p)
    cel(S, f"B{ln}", rp["contas"], AZUL, INT)
    cel(S, f"C{ln}", round(rp["mensais"] / rp["contas"], 4), AZUL, PCT)
    cel(S, f"D{ln}", round(rp["ticket_liq"], 2), AZUL, BRL2)
    cel(S, f"E{ln}", len(tm), AZUL, INT)
    cel(S, f"F{ln}", int((top.plano_atual == "anual").sum()), AZUL, INT)
    cel(S, f"G{ln}", round(float(tm.score.mean()), 4) if len(tm) else 0, AZUL, PCT)
    cel(S, f"H{ln}", seg_desafio[p], AZUL, fill=AMARELO)
    cel(S, f"I{ln}", seg_whats[p], AZUL, fill=AMARELO)
    cel(S, f"J{ln}", porque[p], CINZA)
cel(S, "A9", "Total", NEG)
for col in "BEF":
    cel(S, f"{col}9", f"=SUM({col}5:{col}8)", NEG, INT)
for col in "ABCDEFGHIJ":
    S[f"{col}9"].fill = FUNDO_TOT
cel(S, "A11", "Entram na ação", NEG)
cel(S, "B11", '=SUMIFS(B5:B8,H5:H8,"Sim")', PRETO, INT)
cel(S, "D11", '=SUMPRODUCT((H5:H8="Sim")*B5:B8*D5:D8)/B11', PRETO, BRL2)
cel(S, "E11", '=SUMIFS(E5:E8,I5:I8,"Sim")', PRETO, INT)
cel(S, "J11", "B e D: personas do desafio (receita média ponderada pelo tamanho). E: mensais do corte elegíveis ao WhatsApp com cupom", CINZA)
cel(S, "A13", "Parado com a renovação ligada em 30/09")
cel(S, "B13", ref["nao_acordar_parado"]["n_renovacao_ligada"], AZUL, INT)
cel(S, "J13", "Só nesses o contato pode fazer desligar a renovação (o efeito foi medido em quem estava com ela ligada)", CINZA)
cel(S, "A14", "Fração do desafio que pode sair em 60 dias")
cel(S, "B14", round(ref["desafio_engajados"]["frac_pode_sair"], 4), AZUL, PCT)
cel(S, "J14", "Sorteados Engajados que podiam sair na janela da campanha (mensal ou anual no aniversário): o efeito na saída foi medido nesses", CINZA)

# =====================================================================
# Efeitos (campanha de 10/08)
# =====================================================================
E = wb.create_sheet("Efeitos")
for col, w in zip("ABCDEFGHIJK", [22, 30, 20, 9, 9, 12, 12, 11, 11, 11, 60]):
    E.column_dimensions[col].width = w
cel(E, "A1", "Efeito medido na campanha de 10/08/2026 (sorteio com grupo de controle)", TIT)
cel(E, "A2", "Fonte: saidas/board_deck_numeros.json → referencia.efeitos (src/15, sobre a base de src/uplift_campanha.py). "
             "Saída até 30/09, entre quem podia sair. Uplift = churn do controle − churn de quem recebeu; IC de 95% (aproximação normal). "
             "Pessimista = limite inferior do IC, realista = estimativa, otimista = limite superior.", CINZA)
cab = ["Ação", "Segmento", "Desfecho", "n recebeu", "n controle", "Churn controle", "Churn recebeu",
       "Uplift", "IC 95% inf.", "IC 95% sup.", "Observação"]
for i, t in enumerate(cab):
    c = E.cell(row=4, column=i + 1, value=t); c.font = NEG; c.alignment = Alignment(wrap_text=True); c.border = CAIXA
ef = [
    (5, "Desafio de 6 semanas", "Engajados (app e relógio)", "saiu em 60 dias", up["desafio_engajados_saida"], "Base do bloco do desafio"),
    (6, "Cupom 30% por 3 meses", "Mensais de Engajados e Esfriando", "saiu em 60 dias", up["cupom_mensais_contataveis_saida"], "Opção ampla para o cupom (padrão)"),
    (7, "Cupom 30% por 3 meses", "Mensal Engajado no app", "saiu em 60 dias", up["cupom_app_mensal_saida"], "Amostra menor"),
    (8, "Desafio, cupom e conteúdo", "Parado (anual dormente)", "desligou a renovação", up["contato_parado_desligou"], "Efeito NEGATIVO: o contato fez desligar mais"),
]
for ln, acao, seg, desf, u, obs in ef:
    cel(E, f"A{ln}", acao); cel(E, f"B{ln}", seg); cel(E, f"C{ln}", desf)
    cel(E, f"D{ln}", u["n_trat"], AZUL, INT); cel(E, f"E{ln}", u["n_ctl"], AZUL, INT)
    cel(E, f"F{ln}", round(u["controle"], 5), AZUL, PCT); cel(E, f"G{ln}", round(u["tratado"], 5), AZUL, PCT)
    cel(E, f"H{ln}", f"=F{ln}-G{ln}", PRETO, PP)
    cel(E, f"I{ln}", round(u["ic_inf_pp"] / 100, 5), AZUL, PP); cel(E, f"J{ln}", round(u["ic_sup_pp"] / 100, 5), AZUL, PP)
    cel(E, f"K{ln}", obs, CINZA)

# =====================================================================
# ROI
# =====================================================================
R = wb.create_sheet("ROI")
for col, w in zip("ABCDEF", [50, 12, 15, 15, 15, 78]):
    R.column_dimensions[col].width = w
cel(R, "A1", "ROI mensal do plano de retenção · três cenários", TIT)
cel(R, "A2", "Os cenários mudam só o efeito da ação (uplift): pessimista = IC inferior, realista = estimativa, "
             "otimista = IC superior. Verde = vem de outra aba; preto = conta nesta aba.", CINZA)
for col, t in zip("ABCDEF", ["", "Unidade", "Pessimista", "Realista", "Otimista", "Conta"]):
    cel(R, f"{col}4", t, NEG); R[f"{col}4"].border = CAIXA
SC = ["C", "D", "E"]
ICOL = {"C": "I", "D": "H", "E": "J"}  # coluna da aba Efeitos por cenário


def linha(ln, rot, un, formulas, fmt, conta, fonte=PRETO, negrito=False, total=False):
    cel(R, f"A{ln}", rot, NEG if negrito else PRETO)
    cel(R, f"B{ln}", un, CINZA)
    for col in SC:
        f = formulas(col) if callable(formulas) else formulas
        cel(R, f"{col}{ln}", f, NEG if negrito else fonte, fmt)
    cel(R, f"F{ln}", conta, CINZA)
    if total:
        for col in "ABCDEF":
            R[f"{col}{ln}"].fill = FUNDO_TOT


# ---- Bloco 1: desafio ----
faixa(R, 5, "1 · Desafio de 6 semanas por push e e-mail · Engajados (app e relógio)")
linha(6, "Elegíveis (Engajados)", "contas", "=Segmentos!$B$11", INT, "Aba Segmentos, coluna Desafio? = Sim", VERDE)
linha(7, "Alcançados (fora do grupo de controle)", "contas", lambda c: f"=ROUND({c}6*(1-Premissas!$B$26),0)", INT, "Elegíveis × (1 − controle)")
linha(8, "Churn do segmento em 60 dias (controle da campanha)", "%", "=Efeitos!$F$5", PCT, "Efeitos, linha 5", VERDE)
linha(9, "Efeito da ação (redução relativa do churn)", "%", lambda c: f"=Efeitos!${ICOL[c]}$5/{c}8", PCT,
      "Uplift do cenário ÷ churn do controle: o efeito vem do sorteio de agosto, não de benchmark")
linha(10, "Cancelamentos evitados", "contas", lambda c: f"={c}7*Segmentos!$B$14*{c}8*{c}9", DEC1,
      "Alcançados × fração que pode sair em 60 dias × churn do segmento × efeito da ação")
linha(11, "Margem mensal por retido (receita média dos Engajados − custo de servir)", "R$/mês",
      "=Segmentos!$D$11-Premissas!$B$14", BRL2, "Mistura mensal e anual dos Engajados", VERDE)
linha(12, "Receita preservada no horizonte", "R$", lambda c: f"={c}10*{c}11*Premissas!$B$25", BRL,
      "Evitados × margem × meses do horizonte. Quem ficaria de qualquer jeito não entra: só conta o evitado")
linha(13, "Custo de canal (push + e-mail)", "R$", lambda c: f"={c}7*(Premissas!$B$17+Premissas!$B$18)", BRL, "Alcançados × (push + e-mail)")
linha(14, "Custo de IA (uma mensagem gerada por alcançado)", "R$", lambda c: f"={c}7*Premissas!$B$35", BRL, "Alcançados × custo por mensagem")
linha(15, "Custo de oferta", "R$", 0, BRL, "Desafio não tem desconto")
linha(16, "Custo total do bloco", "R$", lambda c: f"=SUM({c}13:{c}15)", BRL, "Canal + IA + oferta", negrito=True, total=True)

# ---- Bloco 2: cupom ----
faixa(R, 18, "2 · Cupom de 30% por 3 meses no WhatsApp · mensais contatáveis do topo do score")
linha(19, "Elegíveis (mensais contatáveis entre os 1.500 de maior risco)", "contas", "=Segmentos!$E$11", INT,
      "Aba Segmentos. O Parado e o Esfriando anual do topo ficam de fora", VERDE)
linha(20, "Alcançados (fora do controle, dentro do teto)", "contas",
      lambda c: f"=MIN(ROUND({c}19*(1-Premissas!$B$26),0),Premissas!$B$20)", INT, "MIN(elegíveis × (1 − controle); teto do WhatsApp)")
linha(21, "Churn do segmento em 60 dias (controle da campanha)", "%",
      "=INDEX(Efeitos!$F:$F,Premissas!$B$28)", PCT,
      "Conservador: usa o churn do controle de agosto, não o score do topo (que é maior; ver Segmentos, coluna G)", VERDE)
linha(22, "Efeito da ação (redução relativa do churn)", "%",
      lambda c: f"=INDEX(Efeitos!${ICOL[c]}:${ICOL[c]},Premissas!$B$28)/{c}21", PCT, "Uplift do cenário ÷ churn do controle")
linha(23, "Cancelamentos evitados", "contas", lambda c: f"={c}20*{c}21*{c}22", DEC1, "Alcançados × churn × efeito")
linha(24, "Margem mensal por retido (mensalista no mix)", "R$/mês", "=Premissas!$B$15", BRL2, "Premissas, linha 15", VERDE)
linha(25, "Receita preservada no horizonte", "R$", lambda c: f"={c}23*{c}24*Premissas!$B$25", BRL, "Evitados × margem × meses")
linha(26, "Custo de canal (WhatsApp)", "R$", lambda c: f"={c}20*Premissas!$B$19", BRL, "Alcançados × R$ 0,40")
linha(27, "Custo de IA", "R$", lambda c: f"={c}20*Premissas!$B$35", BRL, "Alcançados × custo por mensagem")
linha(28, "Custo de oferta (inclui quem ficaria de qualquer jeito)", "R$",
      lambda c: f"={c}20*(1-({c}21-{c}21*{c}22))*Premissas!$B$27*Premissas!$B$16", BRL,
      "Alcançados × quem fica (1 − churn após a ação) × resgate × R$ 35,91")
linha(29, "Custo total do bloco", "R$", lambda c: f"=SUM({c}26:{c}28)", BRL, "Canal + IA + oferta", negrito=True, total=True)

# ---- Bloco 3: consolidado ----
faixa(R, 31, "3 · Consolidado do mês")
linha(32, "Assinantes contatados", "contas", lambda c: f"={c}7+{c}20", INT, "Desafio + cupom (o mensal do topo recebe os dois)")
linha(33, "Cancelamentos evitados", "contas", lambda c: f"={c}10+{c}23", DEC1, "Soma dos blocos")
linha(34, "Receita preservada no horizonte", "R$", lambda c: f"={c}12+{c}25", BRL, "Soma dos blocos")
linha(35, "Infraestrutura", "R$", "=Premissas!$B$34", BRL, "Premissas, linha 34 (a preencher pela Tecnologia)", VERDE)
linha(36, "Custo total do mês", "R$", lambda c: f"={c}16+{c}29+{c}35", BRL, "Desafio + cupom + infraestrutura", negrito=True, total=True)
linha(37, "ROI", "x", lambda c: f"=IF({c}36=0,0,({c}34-{c}36)/{c}36)", X, "(receita preservada − custo) ÷ custo", negrito=True)
linha(38, "Payback", "meses", lambda c: f"=IF(({c}10*{c}11+{c}23*{c}24)=0,0,{c}36/({c}10*{c}11+{c}23*{c}24))", DEC1,
      "Custo ÷ margem preservada por mês (evitados × margem mensal)")
linha(39, "Uso do orçamento de CRM", "%", lambda c: f"={c}36/Premissas!$B$21", PCT, "Custo ÷ R$ 40 mil")
linha(40, "Cabe nos R$ 40 mil por mês?", "", lambda c: f'=IF({c}36<=Premissas!$B$21,"Sim","Não")', None, "")
linha(41, "Reposição evitada a CAC (referência, não somada ao ROI)", "R$", lambda c: f"={c}33*Premissas!$B$22", BRL,
      "Evitados × CAC de R$ 118: quanto custaria repor essas saídas com aquisição")

# ---- Bloco 4: sensibilidade ----
faixa(R, 43, "4 · Sensibilidade e exclusão")
linha(44, "Resgate do cupom no ponto de empate", "%",
      lambda c: f"=IF({c}20=0,0,({c}25-{c}26-{c}27)/({c}20*(1-({c}21-{c}21*{c}22))*Premissas!$B$16))", PCT,
      "Resgate em que o cupom deixa de se pagar: (receita − canal − IA) ÷ (alcançados que ficam × R$ 35,91)")
linha(45, "Receita preservada se o retido ficar só 3 meses", "R$", lambda c: f"=({c}10*{c}11+{c}23*{c}24)*3", BRL,
      "Testa a premissa mais frágil (horizonte)")
linha(46, "ROI se o retido ficar só 3 meses", "x", lambda c: f"=IF({c}36=0,0,({c}45-{c}36)/{c}36)", X, "")
linha(47, "Parado: desligamentos evitados por NÃO contatar", "contas",
      lambda c: f"=-Segmentos!$B$13*Efeitos!${ICOL[c]}$8", DEC1,
      "Parados com a renovação ligada × efeito negativo medido em agosto (pessimista aqui = menor dano evitado)")
linha(48, "Margem protegida pela exclusão no horizonte", "R$",
      lambda c: f"={c}47*(SUMIFS(Segmentos!$D$5:$D$8,Segmentos!$A$5:$A$8,\"Parado (anual dormente)\")-Premissas!$B$14)*Premissas!$B$25", BRL,
      "Desligamentos evitados × (receita média do Parado − custo de servir) × meses")
# o IC do Parado é negativo: o limite "inferior" é o dano maior. Inverter para que pessimista = menor dano.
R["C47"].value = '=-Segmentos!$B$13*Efeitos!$J$8'
R["E47"].value = '=-Segmentos!$B$13*Efeitos!$I$8'

for ws in (P, S, E, R):
    ws.freeze_panes = "A5"
    ws.sheet_view.showGridLines = False

# =====================================================================
# Leia-me (primeira aba)
# =====================================================================
L = wb.create_sheet("Leia-me", 0)
L.column_dimensions["A"].width = 120
texto = [
    ("Planilha do ROI · Board Deck Vitaliza, Slide 5 · grupo 06", TIT),
    ("", PRETO),
    ("Como usar", NEG),
    ("1. Troque só as células amarelas (aba Premissas e a coluna 'Entra na ação?' da aba Segmentos). Todo o resto é fórmula.", PRETO),
    ("2. O resultado está na aba ROI, em três cenários que mudam só o efeito da ação (uplift da campanha de agosto).", PRETO),
    ("3. Cores: azul = número de fonte (case v1 ou arquivo, com a fonte ao lado); amarelo = premissa do grupo; "
     "preto = conta; verde = vem de outra aba.", PRETO),
    ("", PRETO),
    ("De onde vem cada número", NEG),
    ("• Case v1: preço, receitas líquidas, mix de pagamento, custo de servir, canais, tetos, ofertas, CAC e orçamento.", PRETO),
    ("• Modelo final do grupo (src/13, XGBoost, decisão 139): quem está entre os 1.500 de maior risco em 30/09 (aba Segmentos).", PRETO),
    ("• Personas: segmentação de referência decidida pelo grupo (decisão 47), números de saidas/matriz_persona_plano.md.", PRETO),
    ("• Campanha de 10/08 (src/uplift_campanha.py e src/15): churn do controle e uplift de cada ação, com IC de 95% (aba Efeitos). "
     "É a premissa justificada com dado do próprio grupo.", PRETO),
    ("• Premissas do grupo: horizonte, controle, resgate do cupom, tokens, câmbio e infraestrutura (aba Premissas).", PRETO),
    ("", PRETO),
    ("Decisões do grupo em 17/12 (decisões 146 e 147) e o que segue em aberto", NEG),
    ("• D2, threshold (decidido, opção B): o cupom usa os 1.500 de maior risco entre os contatáveis (teto do WhatsApp; TOP_N_CONTATO em config/parametros.py). "
     "Outro corte: mudar o parâmetro e rodar src/13, src/15 e src/12.", PRETO),
    ("• Efeito do cupom (decidido): linha 6 da aba Efeitos, mensais de Engajados e Esfriando (5,4 pp).", PRETO),
    ("• Resgate do cupom (decidido: 30%, sem dado): perto do ponto de empate da aba ROI, linha 44; o grupo de controle mede o real.", PRETO),
    ("• Infraestrutura: em zero até a Tecnologia informar o custo.", PRETO),
    ("", PRETO),
    ("Limites", NEG),
    ("• Custos contados no mês do disparo; a receita preservada se espalha pelo horizonte.", PRETO),
    ("• O churn usado é o do controle de agosto (conservador); quem está no topo do score sai mais do que isso.", PRETO),
    ("• Gerada por src/12_planilha_roi.py. Abrir no Excel ou no LibreOffice recalcula as fórmulas.", PRETO),
]
for i, (t, f) in enumerate(texto, 1):
    c = L.cell(row=i, column=1, value=t); c.font = f; c.alignment = Alignment(wrap_text=True)
L.sheet_view.showGridLines = False

wb.save(ARQ)
print(f"gravado: {ARQ.relative_to(RAIZ)}")
