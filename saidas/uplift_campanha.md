# Campanha de 10/08: uplift, sleeping dogs e reversão medida (persona Esfriando)

> **Atenção (12/12/2026, decisão 138):** os valores em R$ (seções 9 e 10) ainda usam o LTV de R$ 287 do case v2, que não vale; o script já usa a margem de 6 meses do case v1 (R$ 187,10) e precisa ser rodado de novo. Os efeitos em p.p. e os intervalos não mudam. A base (data room de 30/09/2026) já é a do case v1.

> Mede o que a análise do threshold supunha: se o contato faz alguém sair (sleeping dogs) e quanto ele reverte. Gerado por `src/uplift_campanha.py`.

## 1. Desenho

- **Experimento:** `campanha_ago26.csv`, sorteio de 10/08 entre os pagantes ativos (controle, conteúdo, desafio, cupom), por **push + e-mail**. Cupom: anual = `1_mes_gratis`, mensal = `30pct_3_meses`.
- **Variáveis antes do sorteio:** base de 2026-07-31 (`base_assinantes.construir()`, gravada em `base_assinantes_2026-07-31.parquet`). Em 09/08 o `uso_mensal` de agosto já traria dias depois da campanha.
- **Segmento** da segmentação de referência (refeita igual à salva em 100,00%) e **score** da árvore A (profundidade 5), aplicados em 2026-07-31 sem reajuste.
- **Desfechos entre 10/08 e 30/09** (52 dias, não 60: nada depois do corte): **saiu** (data_fim na janela; só quem pode sair: mensal, ou anual com aniversário até 30/09) e **desligou a renovação** (evento na janela, entre quem estava com ela ligada).
- **Intenção de tratar:** todos os sorteados de cada braço, sem filtrar por quem abriu ou clicou (isso viria depois do sorteio).
- **Efeito** = taxa no braço − taxa no controle, IC de 95%. Células com menos de 150 contas por braço ficam marcadas e não são lidas.

## 2. Contagens

| passo | linhas |
|---|---|
| ativos em 2026-07-31 (sem cortesia/teste) | 14.032 |
| campanha_ago26.csv | 14.120 |
| sorteados que não estavam ativos em 2026-07-31 (fora) | 342 |
| sorteados com variáveis de 2026-07-31 | 13.778 |
| ↳ podem sair até 30/09 (desfecho saída) | 6.859 |
| ↳ Esfriando que podem sair | 1.007 |

| grupo | contas | esfriando | pode_sair | saiu |
|---|---|---|---|---|
| conteudo | 3.462 | 664 | 1.704 | 321 |
| controle | 3.497 | 703 | 1.733 | 343 |
| cupom | 3.381 | 658 | 1.680 | 273 |
| desafio | 3.438 | 662 | 1.742 | 303 |

## 3. O sorteio está equilibrado?

Diferença padronizada de cada braço contra o controle, nas variáveis de 2026-07-31 (equilibrado se |d| < 0,1):

| variável | conteudo | desafio | cupom |
|---|---|---|---|
| treinos_90d | 0,023 | -0,006 | -0,010 |
| recencia_dias | 0,009 | -0,002 | 0,036 |
| sessoes_app_3m | -0,015 | -0,025 | -0,015 |
| tenure_dias | 0,004 | -0,032 | 0,032 |
| mensal | 0,019 | 0,024 | 0,012 |
| ja_desligada | -0,005 | -0,005 | -0,003 |
| score_A | 0,006 | 0,031 | 0,031 |
| esfriando | -0,023 | -0,021 | -0,016 |

Maior |d|: **0,036** → equilibrado: a diferença entre braços pode ser lida como efeito do contato.

## 4. Efeito na saída (quem pode sair até 30/09)

Base toda:

| braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|
| conteudo | 1.733 | 1.704 | 19,7% | 18,7% | -1,0 p.p. | -3,6 p.p. a +1,6 p.p. | não dá para distinguir de zero |
| desafio | 1.733 | 1.742 | 19,7% | 17,4% | -2,3 p.p. | -4,9 p.p. a +0,2 p.p. | não dá para distinguir de zero |
| cupom | 1.733 | 1.680 | 19,7% | 16,1% | -3,6 p.p. | -6,2 p.p. a -1,0 p.p. | reduz |

Por segmento:

| persona | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|
| Engajado com relógio | conteudo | 548 | 575 | 14,8% | 13,0% | -1,7 p.p. | -5,8 p.p. a +2,3 p.p. | não dá para distinguir de zero |
| Engajado com relógio | desafio | 548 | 593 | 14,8% | 11,5% | -3,3 p.p. | -7,2 p.p. a +0,6 p.p. | não dá para distinguir de zero |
| Engajado com relógio | cupom | 548 | 534 | 14,8% | 11,8% | -3,0 p.p. | -7,0 p.p. a +1,1 p.p. | não dá para distinguir de zero |
| Engajado no app | conteudo | 880 | 827 | 14,8% | 14,0% | -0,7 p.p. | -4,1 p.p. a +2,6 p.p. | não dá para distinguir de zero |
| Engajado no app | desafio | 880 | 844 | 14,8% | 10,5% | -4,2 p.p. | -7,4 p.p. a -1,1 p.p. | reduz |
| Engajado no app | cupom | 880 | 849 | 14,8% | 8,7% | -6,1 p.p. | -9,1 p.p. a -3,0 p.p. | reduz |
| Esfriando | conteudo | 256 | 255 | 40,2% | 36,1% | -4,2 p.p. | -12,6 p.p. a +4,3 p.p. | não dá para distinguir de zero |
| Esfriando | desafio | 256 | 254 | 40,2% | 44,1% | +3,9 p.p. | -4,7 p.p. a +12,4 p.p. | não dá para distinguir de zero |
| Esfriando | cupom | 256 | 242 | 40,2% | 43,0% | +2,7 p.p. | -5,9 p.p. a +11,4 p.p. | não dá para distinguir de zero |
| Parado (anual dormente) | conteudo | 49 | 47 | 57,1% | 76,6% | +19,5 p.p. | +1,1 p.p. a +37,9 p.p. | indício de sleeping dog (célula pequena) |
| Parado (anual dormente) | desafio | 49 | 51 | 57,1% | 66,7% | +9,5 p.p. | -9,4 p.p. a +28,5 p.p. | célula pequena |
| Parado (anual dormente) | cupom | 49 | 55 | 57,1% | 54,5% | -2,6 p.p. | -21,7 p.p. a +16,5 p.p. | célula pequena |

Esfriando por plano:

| plano | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|
| anual | conteudo | 100 | 84 | 73,0% | 78,6% | +5,6 p.p. | -6,8 p.p. a +17,9 p.p. | célula pequena |
| anual | desafio | 100 | 102 | 73,0% | 80,4% | +7,4 p.p. | -4,2 p.p. a +19,0 p.p. | célula pequena |
| anual | cupom | 100 | 96 | 73,0% | 85,4% | +12,4 p.p. | +1,2 p.p. a +23,6 p.p. | indício de sleeping dog (célula pequena) |
| mensal | conteudo | 156 | 171 | 19,2% | 15,2% | -4,0 p.p. | -12,2 p.p. a +4,2 p.p. | não dá para distinguir de zero |
| mensal | desafio | 156 | 152 | 19,2% | 19,7% | +0,5 p.p. | -8,3 p.p. a +9,4 p.p. | não dá para distinguir de zero |
| mensal | cupom | 156 | 146 | 19,2% | 15,1% | -4,2 p.p. | -12,6 p.p. a +4,3 p.p. | célula pequena |

Esfriando por faixa de score da árvore A:

| banda | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|
| score < 0,20 | conteudo | 36 | 58 | 19,4% | 13,8% | -5,7 p.p. | -21,3 p.p. a +10,0 p.p. | célula pequena |
| score < 0,20 | desafio | 36 | 48 | 19,4% | 27,1% | +7,6 p.p. | -10,4 p.p. a +25,7 p.p. | célula pequena |
| score < 0,20 | cupom | 36 | 47 | 19,4% | 12,8% | -6,7 p.p. | -22,7 p.p. a +9,4 p.p. | célula pequena |
| 0,20 a 0,50 | conteudo | 147 | 136 | 33,3% | 30,9% | -2,5 p.p. | -13,3 p.p. a +8,4 p.p. | célula pequena |
| 0,20 a 0,50 | desafio | 147 | 133 | 33,3% | 35,3% | +2,0 p.p. | -9,1 p.p. a +13,1 p.p. | célula pequena |
| 0,20 a 0,50 | cupom | 147 | 131 | 33,3% | 38,2% | +4,8 p.p. | -6,4 p.p. a +16,1 p.p. | célula pequena |
| score ≥ 0,50 | conteudo | 73 | 61 | 64,4% | 68,9% | +4,5 p.p. | -11,5 p.p. a +20,5 p.p. | célula pequena |
| score ≥ 0,50 | desafio | 73 | 73 | 64,4% | 71,2% | +6,8 p.p. | -8,3 p.p. a +22,0 p.p. | célula pequena |
| score ≥ 0,50 | cupom | 73 | 64 | 64,4% | 75,0% | +10,6 p.p. | -4,7 p.p. a +25,9 p.p. | célula pequena |

## 5. Efeito no desligamento da renovação (sleeping dogs)

Entre quem estava com a renovação **ligada** em 31/07. Num anual fora da janela, o dano do contato não aparece como saída (ele ainda não pode sair), e sim como desligar a renovação.

Por segmento e janela:

| persona | janela | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|---|
| Engajado com relógio | anual fora da janela | conteudo | 397 | 427 | 8,1% | 9,6% | +1,5 p.p. | -2,3 p.p. a +5,4 p.p. | não dá para distinguir de zero |
| Engajado com relógio | anual fora da janela | desafio | 397 | 399 | 8,1% | 3,8% | -4,3 p.p. | -7,6 p.p. a -1,0 p.p. | reduz |
| Engajado com relógio | anual fora da janela | cupom | 397 | 377 | 8,1% | 9,5% | +1,5 p.p. | -2,5 p.p. a +5,5 p.p. | não dá para distinguir de zero |
| Engajado com relógio | pode sair até 30/09 | conteudo | 531 | 551 | 13,6% | 7,6% | -5,9 p.p. | -9,6 p.p. a -2,3 p.p. | reduz |
| Engajado com relógio | pode sair até 30/09 | desafio | 531 | 571 | 13,6% | 7,0% | -6,6 p.p. | -10,1 p.p. a -3,0 p.p. | reduz |
| Engajado com relógio | pode sair até 30/09 | cupom | 531 | 511 | 13,6% | 5,7% | -7,9 p.p. | -11,4 p.p. a -4,3 p.p. | reduz |
| Engajado no app | anual fora da janela | conteudo | 664 | 657 | 7,2% | 7,3% | +0,1 p.p. | -2,7 p.p. a +2,9 p.p. | não dá para distinguir de zero |
| Engajado no app | anual fora da janela | desafio | 664 | 641 | 7,2% | 5,0% | -2,2 p.p. | -4,8 p.p. a +0,4 p.p. | não dá para distinguir de zero |
| Engajado no app | anual fora da janela | cupom | 664 | 633 | 7,2% | 8,8% | +1,6 p.p. | -1,3 p.p. a +4,6 p.p. | não dá para distinguir de zero |
| Engajado no app | pode sair até 30/09 | conteudo | 861 | 797 | 12,0% | 9,9% | -2,1 p.p. | -5,1 p.p. a +0,9 p.p. | não dá para distinguir de zero |
| Engajado no app | pode sair até 30/09 | desafio | 861 | 825 | 12,0% | 7,0% | -4,9 p.p. | -7,7 p.p. a -2,1 p.p. | reduz |
| Engajado no app | pode sair até 30/09 | cupom | 861 | 825 | 12,0% | 6,1% | -5,9 p.p. | -8,6 p.p. a -3,2 p.p. | reduz |
| Esfriando | anual fora da janela | conteudo | 184 | 178 | 13,6% | 14,6% | +1,0 p.p. | -6,2 p.p. a +8,2 p.p. | não dá para distinguir de zero |
| Esfriando | anual fora da janela | desafio | 184 | 176 | 13,6% | 15,3% | +1,8 p.p. | -5,5 p.p. a +9,0 p.p. | não dá para distinguir de zero |
| Esfriando | anual fora da janela | cupom | 184 | 193 | 13,6% | 16,6% | +3,0 p.p. | -4,2 p.p. a +10,2 p.p. | não dá para distinguir de zero |
| Esfriando | pode sair até 30/09 | conteudo | 176 | 184 | 14,2% | 10,9% | -3,3 p.p. | -10,2 p.p. a +3,5 p.p. | não dá para distinguir de zero |
| Esfriando | pode sair até 30/09 | desafio | 176 | 174 | 14,2% | 10,3% | -3,9 p.p. | -10,7 p.p. a +3,0 p.p. | não dá para distinguir de zero |
| Esfriando | pode sair até 30/09 | cupom | 176 | 165 | 14,2% | 12,1% | -2,1 p.p. | -9,3 p.p. a +5,1 p.p. | não dá para distinguir de zero |
| Parado (anual dormente) | anual fora da janela | conteudo | 109 | 114 | 6,4% | 36,8% | +30,4 p.p. | +20,4 p.p. a +40,4 p.p. | indício de sleeping dog (célula pequena) |
| Parado (anual dormente) | anual fora da janela | desafio | 109 | 96 | 6,4% | 35,4% | +29,0 p.p. | +18,4 p.p. a +39,6 p.p. | indício de sleeping dog (célula pequena) |
| Parado (anual dormente) | anual fora da janela | cupom | 109 | 118 | 6,4% | 34,7% | +28,3 p.p. | +18,6 p.p. a +38,1 p.p. | indício de sleeping dog (célula pequena) |
| Parado (anual dormente) | pode sair até 30/09 | conteudo | 26 | 17 | 7,7% | 41,2% | +33,5 p.p. | +7,9 p.p. a +59,0 p.p. | indício de sleeping dog (célula pequena) |
| Parado (anual dormente) | pode sair até 30/09 | desafio | 26 | 22 | 7,7% | 31,8% | +24,1 p.p. | +2,1 p.p. a +46,1 p.p. | indício de sleeping dog (célula pequena) |
| Parado (anual dormente) | pode sair até 30/09 | cupom | 26 | 32 | 7,7% | 31,2% | +23,6 p.p. | +4,5 p.p. a +42,6 p.p. | indício de sleeping dog (célula pequena) |

Esfriando por plano e janela:

| plano | janela | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|---|
| anual | anual fora da janela | conteudo | 184 | 178 | 13,6% | 14,6% | +1,0 p.p. | -6,2 p.p. a +8,2 p.p. | não dá para distinguir de zero |
| anual | anual fora da janela | desafio | 184 | 176 | 13,6% | 15,3% | +1,8 p.p. | -5,5 p.p. a +9,0 p.p. | não dá para distinguir de zero |
| anual | anual fora da janela | cupom | 184 | 193 | 13,6% | 16,6% | +3,0 p.p. | -4,2 p.p. a +10,2 p.p. | não dá para distinguir de zero |
| anual | pode sair até 30/09 | conteudo | 25 | 16 | 8,0% | 12,5% | +4,5 p.p. | -14,9 p.p. a +23,9 p.p. | célula pequena |
| anual | pode sair até 30/09 | desafio | 25 | 26 | 8,0% | 7,7% | -0,3 p.p. | -15,1 p.p. a +14,5 p.p. | célula pequena |
| anual | pode sair até 30/09 | cupom | 25 | 24 | 8,0% | 33,3% | +25,3 p.p. | +3,7 p.p. a +47,0 p.p. | indício de sleeping dog (célula pequena) |
| mensal | pode sair até 30/09 | conteudo | 151 | 168 | 15,2% | 10,7% | -4,5 p.p. | -11,9 p.p. a +2,9 p.p. | não dá para distinguir de zero |
| mensal | pode sair até 30/09 | desafio | 151 | 148 | 15,2% | 10,8% | -4,4 p.p. | -12,0 p.p. a +3,2 p.p. | célula pequena |
| mensal | pode sair até 30/09 | cupom | 151 | 141 | 15,2% | 8,5% | -6,7 p.p. | -14,1 p.p. a +0,6 p.p. | célula pequena |

## 6. Qualquer contato × controle (os três braços somados)

Cada braço sozinho tem poucas contas por célula. Somar os três responde à pergunta do sleeping dog (*o contato, qualquer que seja, faz mal?*) com o triplo de contas no lado tratado. O controle continua do mesmo tamanho: a regra de 150 por lado vale igual.

Saída (quem pode sair até 30/09), por segmento e plano:

| persona | plano | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|---|
| Engajado com relógio | anual | contato | 90 | 221 | 22,2% | 20,8% | -1,4 p.p. | -11,5 p.p. a +8,7 p.p. | célula pequena |
| Engajado com relógio | mensal | contato | 458 | 1.481 | 13,3% | 10,8% | -2,5 p.p. | -6,0 p.p. a +1,0 p.p. | não dá para distinguir de zero |
| Engajado no app | anual | contato | 106 | 300 | 18,9% | 13,7% | -5,2 p.p. | -13,6 p.p. a +3,2 p.p. | célula pequena |
| Engajado no app | mensal | contato | 774 | 2.220 | 14,2% | 10,7% | -3,5 p.p. | -6,3 p.p. a -0,7 p.p. | reduz |
| Esfriando | anual | contato | 100 | 282 | 73,0% | 81,6% | +8,6 p.p. | -1,2 p.p. a +18,4 p.p. | célula pequena |
| Esfriando | mensal | contato | 156 | 469 | 19,2% | 16,6% | -2,6 p.p. | -9,6 p.p. a +4,4 p.p. | não dá para distinguir de zero |
| Parado (anual dormente) | anual | contato | 48 | 147 | 58,3% | 66,7% | +8,3 p.p. | -7,6 p.p. a +24,2 p.p. | célula pequena |
| Parado (anual dormente) | mensal | contato | 1 | 6 | 0,0% | 33,3% | +33,3 p.p. | -4,4 p.p. a +71,1 p.p. | célula pequena |

Desligamento da renovação (quem estava com ela ligada), por segmento e janela:

| persona | janela | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|---|
| Engajado com relógio | anual fora da janela | contato | 397 | 1.203 | 8,1% | 7,6% | -0,4 p.p. | -3,5 p.p. a +2,7 p.p. | não dá para distinguir de zero |
| Engajado com relógio | pode sair até 30/09 | contato | 531 | 1.633 | 13,6% | 6,8% | -6,8 p.p. | -9,9 p.p. a -3,6 p.p. | reduz |
| Engajado no app | anual fora da janela | contato | 664 | 1.931 | 7,2% | 7,0% | -0,2 p.p. | -2,5 p.p. a +2,1 p.p. | não dá para distinguir de zero |
| Engajado no app | pode sair até 30/09 | contato | 861 | 2.447 | 12,0% | 7,6% | -4,3 p.p. | -6,7 p.p. a -1,9 p.p. | reduz |
| Esfriando | anual fora da janela | contato | 184 | 547 | 13,6% | 15,5% | +2,0 p.p. | -3,9 p.p. a +7,8 p.p. | não dá para distinguir de zero |
| Esfriando | pode sair até 30/09 | contato | 176 | 523 | 14,2% | 11,1% | -3,1 p.p. | -8,9 p.p. a +2,7 p.p. | não dá para distinguir de zero |
| Parado (anual dormente) | anual fora da janela | contato | 109 | 328 | 6,4% | 35,7% | +29,2 p.p. | +22,3 p.p. a +36,2 p.p. | indício de sleeping dog (célula pequena) |
| Parado (anual dormente) | pode sair até 30/09 | contato | 26 | 71 | 7,7% | 33,8% | +26,1 p.p. | +11,1 p.p. a +41,1 p.p. | indício de sleeping dog (célula pequena) |

## 7. Reversão medida no Esfriando, por plano (substitui a premissa de 10% / 15% / 25%)

Esfriando que podem sair até 30/09. Reversão = redução da saída ÷ saída do controle. Valor por contato = redução × LTV (R$ 287, case v2) − custo. Custo: push + e-mail R$ 0,01; no cupom, mais a oferta do plano × taxa de clique do braço (**premissa do grupo**: quem clicou resgatou).

| plano | braço | n controle | n braço | saída controle | saída braço | redução | IC da redução | reversão medida | reversão (IC) | custo | valor por contato |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mensal | conteudo | 156 | 171 | 19,2% | 15,2% | 4,0 p.p. | -4,2 a 12,2 | 20,9% | -21,7% a 63,6% | R$ 0,01 | R$ 11,54 |
| mensal | desafio | 156 | 152 | 19,2% | 19,7% | -0,5 p.p. | -9,4 a 8,3 | -2,6% | -48,6% a 43,4% | R$ 0,01 | R$ -1,46 |
| mensal | cupom | 156 | 146 | 19,2% | 15,1% | 4,2 p.p. | -4,3 a 12,6 | 21,6% | -22,5% a 65,7% | R$ 7,14 | R$ 4,80 |
| mensal | contato | 156 | 469 | 19,2% | 16,6% | 2,6 p.p. | -4,4 a 9,6 | 13,5% | -23,1% a 50,1% | R$ 0,01 | R$ 7,45 |
| anual | conteudo | 100 | 84 | 73,0% | 78,6% | -5,6 p.p. | -17,9 a 6,8 | -7,6% | -24,6% a 9,3% | R$ 0,01 | R$ -16,00 |
| anual | desafio | 100 | 102 | 73,0% | 80,4% | -7,4 p.p. | -19,0 a 4,2 | -10,1% | -26,0% a 5,8% | R$ 0,01 | R$ -21,23 |
| anual | cupom | 100 | 96 | 73,0% | 85,4% | -12,4 p.p. | -23,6 a -1,2 | -17,0% | -32,4% a -1,7% | R$ 1,57 | R$ -37,21 |
| anual | contato | 100 | 282 | 73,0% | 81,6% | -8,6 p.p. | -18,4 a 1,2 | -11,7% | -25,2% a 1,7% | R$ 0,01 | R$ -24,58 |

## 8. Sleeping dogs encontrados (qualquer contato × controle)

Células com piora de IC inteiro acima de zero: **2**.

| desfecho | persona | plano | janela | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|---|---|---|
| desligou a renovação | Parado (anual dormente) | — | anual fora da janela | contato | 109 | 328 | 6,4% | 35,7% | +29,2 p.p. | +22,3 p.p. a +36,2 p.p. | indício de sleeping dog (célula pequena) |
| desligou a renovação | Parado (anual dormente) | — | pode sair até 30/09 | contato | 26 | 71 | 7,7% | 33,8% | +26,1 p.p. | +11,1 p.p. a +41,1 p.p. | indício de sleeping dog (célula pequena) |

Células com piora só na estimativa pontual (IC cruza zero): 4.

| desfecho | persona | plano | janela | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|---|---|---|
| saiu | Esfriando | anual | — | contato | 100 | 282 | 73,0% | 81,6% | +8,6 p.p. | -1,2 p.p. a +18,4 p.p. | célula pequena |
| saiu | Parado (anual dormente) | anual | — | contato | 48 | 147 | 58,3% | 66,7% | +8,3 p.p. | -7,6 p.p. a +24,2 p.p. | célula pequena |
| saiu | Parado (anual dormente) | mensal | — | contato | 1 | 6 | 0,0% | 33,3% | +33,3 p.p. | -4,4 p.p. a +71,1 p.p. | célula pequena |
| desligou a renovação | Esfriando | — | anual fora da janela | contato | 184 | 547 | 13,6% | 15,5% | +2,0 p.p. | -3,9 p.p. a +7,8 p.p. | não dá para distinguir de zero |

## 9. Leitura

- **A campanha funciona na média:** na base que pode sair, o cupom reduz a saída em 3,6 p.p. (IC -6,2 p.p. a -1,0 p.p.); o efeito vem dos engajados.
- **Sleeping dog claro: Parado (anual dormente).** Fora da janela, o contato leva o desligamento da renovação de 6,4% para 35,7% (+29,2 p.p., IC +22,3 p.p. a +36,2 p.p.; 109 no controle, abaixo do mínimo de 150). Os três braços dão o mesmo resultado (seção 5): é o grupo que o case chama de "não acordar".
- **Esfriando anual parece sleeping dog também:** entre os que podem sair, o contato leva a saída de 73,0% para 81,6% (+8,6 p.p., IC -1,2 p.p. a +18,4 p.p.). O IC cruza zero: é indício, não prova.
- **Esfriando mensal responde ao contato:** saída de 19,2% no controle e 16,6% com contato (-2,6 p.p., IC -9,6 p.p. a +4,4 p.p.). Reversão medida de **13,5%** (IC -23,1% a 50,1%): perto da premissa de 15%, mas sem poder excluir zero.
- **Consequência para o threshold:** o score da árvore põe no topo justamente os anuais perto do aniversário, onde o contato parece fazer mal. O threshold tem de valer **só para o Esfriando mensal**; o Esfriando anual sai da lista de contato ativo até um teste com controle mostrar o contrário.

## 10. Threshold revisto · Esfriando mensal (teste de 30/06)

Mesma árvore A. Saldo em 60 dias = VP × reversão medida × LTV − alcance × WhatsApp (R$ 0,40). A reversão vem da campanha (push + e-mail); usar o mesmo número no WhatsApp é **premissa do grupo**. Supõe-se que o efeito do contato é proporcional ao risco.

| threshold | alcance | VP | precisão | recall | saldo · pessimista (IC inferior) | saldo · medida | saldo · otimista (IC superior) |
|---|---|---|---|---|---|---|---|
| 0,799 | 45 | 27 | 60,0% | 14,9% | R$ -18 | R$ 1.030 | R$ 3.868 |
| 0,544 | 84 | 42 | 50,0% | 23,2% | R$ -34 | R$ 1.596 | R$ 6.011 |
| 0,358 | 138 | 54 | 39,1% | 29,8% | R$ -55 | R$ 2.040 | R$ 7.716 |
| 0,346 | 264 | 99 | 37,5% | 54,7% | R$ -106 | R$ 3.735 | R$ 14.141 |
| 0,248 | 276 | 102 | 37,0% | 56,4% | R$ -110 | R$ 3.847 | R$ 14.568 |
| 0,216 | 299 | 106 | 35,5% | 58,6% | R$ -120 | R$ 3.993 | R$ 15.135 |
| 0,202 | 461 | 147 | 31,9% | 81,2% | R$ -184 | R$ 5.519 | R$ 20.970 |
| 0,177 | 507 | 157 | 31,0% | 86,7% | R$ -203 | R$ 5.888 | R$ 22.391 |
| 0,116 | 533 | 162 | 30,4% | 89,5% | R$ -213 | R$ 6.072 | R$ 23.100 |
| 0,110 | 619 | 181 | 29,2% | 100,0% | R$ -248 | R$ 6.775 | R$ 25.800 |

### Frase revista (substitui a do `threshold_esfriando.md`)

> Para o segmento **Esfriando mensal**, acreditamos que o **recall** pesa mais: o contato custa R$ 0,40 e, na campanha de agosto, reverteu 13,5% das saídas desse grupo. Com threshold de 0,110, alcançamos 619 contas no teste com precisão de 29,2% e recall de 100,0%. O **Esfriando anual fica fora** do contato ativo: na campanha, a estimativa foi de piora (+8,6 p.p., IC -1,2 p.p. a +18,4 p.p.), e o vizinho Parado é sleeping dog claro. Queremos verificar, com grupo controle, se a reversão no WhatsApp é maior que zero: na campanha, o intervalo ainda inclui zero.

Em 30/09: 704 Esfriando mensais e 2.120 anuais; 704 mensais passam do threshold (cabem no teto de 1.500 WhatsApp por mês).

## 11. Limites

- A campanha foi por push + e-mail. O efeito de um **WhatsApp** ou de um contato de CS continua sendo premissa: a campanha dá a ordem de grandeza.
- Janela de 52 dias (10/08 a 30/09), não 60. Saídas depois de 30/09 não entram.
- O cupom não é a mesma oferta nos dois planos (mensal 30% por 3 meses; anual 1 mês grátis).
- Muitas células: com tantas comparações, uma ou outra sai "significativa" por acaso. Só vale o que for coerente entre células.
- Base: data room de 30/09/2026, que reproduz o case v1 (decisão 138).

---
Conferências: `assinaturas.csv` inalterado · `eventos_assinatura.csv` inalterado · `usuarios.csv` inalterado · `campanha_ago26.csv` inalterado · `uso_mensal.csv` inalterado · `pagamentos.csv` inalterado.