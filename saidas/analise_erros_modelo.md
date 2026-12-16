# Análise de erros do modelo de churn

> Gerado por `src/18_analise_erros.py` (decisão 144). **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Teste limpo da decisão 139: XGBoost treinado no corte de 30/04 e avaliado no corte de 30/06 (14.059 assinantes ativos, saídas de 01/07 a 29/08). Corte de risco: os 10,2% de maior score, a mesma fração dos 1.500 de 30/09 (14.753 ativos). Sem persona: ela só existe para os ativos de 30/09, e quem saiu em julho e agosto não tem.

## 1. Acertos e erros no corte

| | saiu em 60 dias | ficou |
|---|---|---|
| **marcado (dentro do corte)** | 926 acertos | 504 falsos positivos |
| **não marcado** | 749 falsos negativos | 11.880 acertos |

Precisão 64,8% (de cada 100 marcados, 65 saem), recall 55,3% (o corte pega 55 de cada 100 saídas), AUC 0,915. Os números batem com `saidas/modelo_final.md`. Taxa de saída no teste: 11,9%.

## 2. Onde o erro se concentra

![Precisão e recall por fatia](erros_por_fatia.png)

| fatia | grupo | assinantes | saídas | taxa de saída | marcados | precisão | recall | falsos neg. | falsos pos. | AUC na fatia |
|---|---|---|---|---|---|---|---|---|---|---|
| Plano | anual | 8.212 | 546 | 6,6% | 512 | 91,2% | 85,5% | 79 | 45 | 0,994 |
| Plano | mensal | 5.847 | 1.129 | 19,3% | 918 | 50,0% | 40,7% | 670 | 459 | 0,735 |
| Canal de cobrança | app_store | 5.061 | 516 | 10,2% | 374 | 68,4% | 49,6% | 260 | 118 | 0,905 |
| Canal de cobrança | google_play | 4.769 | 607 | 12,7% | 583 | 63,8% | 61,3% | 235 | 211 | 0,925 |
| Canal de cobrança | web_cartao | 2.862 | 367 | 12,8% | 331 | 63,4% | 57,2% | 157 | 121 | 0,923 |
| Canal de cobrança | web_pix | 1.367 | 185 | 13,5% | 142 | 62,0% | 47,6% | 97 | 54 | 0,885 |
| Tempo de casa | 3 a 6 meses | 2.798 | 318 | 11,4% | 278 | 45,3% | 39,6% | 192 | 152 | 0,869 |
| Tempo de casa | 6 a 12 meses | 3.497 | 562 | 16,1% | 515 | 79,6% | 73,0% | 152 | 105 | 0,942 |
| Tempo de casa | até 3 meses | 2.619 | 391 | 14,9% | 299 | 49,5% | 37,9% | 243 | 151 | 0,837 |
| Tempo de casa | mais de 1 ano | 5.145 | 404 | 7,9% | 338 | 71,6% | 59,9% | 162 | 96 | 0,938 |
| Dias até a renovação | 31 a 60 dias | 616 | 279 | 45,3% | 260 | 87,7% | 81,7% | 51 | 32 | 0,911 |
| Dias até a renovação | até 30 dias | 6.395 | 1.393 | 21,8% | 1.160 | 60,0% | 50,0% | 697 | 464 | 0,780 |
| Dias até a renovação | mais de 60 dias | 7.048 | 3 | 0,0% | 10 | 20,0% | 66,7% | 1 | 8 | — |
| Renovação automática | desligada | 2.336 | 737 | 31,5% | 768 | 96,0% | 100,0% | 0 | 31 | 0,995 |
| Renovação automática | ligada | 11.723 | 938 | 8,0% | 662 | 28,5% | 20,1% | 749 | 473 | 0,829 |
| Relógio | com relógio | 5.402 | 679 | 12,6% | 624 | 64,9% | 59,6% | 274 | 219 | 0,923 |
| Relógio | sem relógio | 8.657 | 996 | 11,5% | 806 | 64,6% | 52,3% | 475 | 285 | 0,910 |
| Último treino | 8 a 30 dias | 2.273 | 470 | 20,7% | 595 | 66,6% | 84,3% | 74 | 199 | 0,961 |
| Último treino | mais de 30 dias ou nunca | 1.756 | 296 | 16,9% | 311 | 87,1% | 91,6% | 25 | 40 | 0,992 |
| Último treino | treinou na última semana | 10.030 | 909 | 9,1% | 524 | 49,4% | 28,5% | 650 | 265 | 0,850 |

**Leitura:**

- **Quem já desligou a renovação o modelo pega quase todo** (precisão 96,0%, recall 100,0%). Com a renovação ainda ligada no corte, o recall cai para 20,1%: é aí que estão todos os falsos negativos.
- **Quem treinou na última semana e sai é o ponto cego** (recall 28,5%). O modelo lê treino recente como sinal de que a pessoa fica, e para a maioria é verdade.
- **Dentro do mensal o modelo é mediano** (AUC 0,735 contra 0,915 no geral). Boa parte da AUC geral vem de separar mensal de anual e de ler o calendário da renovação; é a mesma leitura da AUC só de mensais no deck. Mensal: precisão 50,0%, recall 40,7%. Anual: precisão 91,2%, recall 85,5%.
- A AUC numa fatia mede se o modelo ordena bem *dentro* dela. Fatia com AUC baixa e taxa de saída alta é onde o modelo tem pouco a dizer além da média do grupo.

## 3. Quem sai sem ser marcado (falsos negativos)

| motivo da saída | plano | saídas | marcadas pelo corte | recall |
|---|---|---|---|---|
| desligou a renovação | mensal | 1.037 | 447 | 43,1% |
| desligou a renovação | anual | 530 | 465 | 87,7% |
| falha de pagamento | mensal | 89 | 12 | 13,5% |
| falha de pagamento | anual | 11 | 1 | 9,1% |
| reembolso | anual | 5 | 1 | 20,0% |
| estorno (chargeback) | mensal | 3 | 0 | 0,0% |

Dos 749 falsos negativos, 670 são mensais com a renovação ainda ligada em 30/06 e 79 são anuais. **590 são mensais que desligaram a renovação depois do corte**: estavam ativos (treinaram nos últimos dias, mais que os acertos), sem pedido de cancelamento e com a renovação ligada, e decidiram sair dentro da janela. Falha de pagamento, reembolso e estorno somam só 94.

Perfil comparado com os outros grupos (mediana ou %):

| | acerto: saiu e foi marcado (926) | falso negativo (749) | falso positivo (504) | acerto: ficou e não foi marcado (11.880) |
|---|---|---|---|---|
| mensal (%) | 49,6% | 89,5% | 91,1% | 35,9% |
| renovação desligada (%) | 79,6% | 0,0% | 6,2% | 13,2% |
| dias até a renovação | 19 | 18 | 20 | 108 |
| dias de casa | 324 | 152 | 150 | 267 |
| treinos em 90 dias | 10 | 25 | 24 | 24 |
| dias desde o último treino | 15 | 2 | 7 | 2 |
| sessões no app em 3 meses | 3 | 7 | 5 | 6 |
| teve pagamento recusado em 90 dias (%) | 2,5% | 3,5% | 5,6% | 1,4% |
| pediu cancelamento pelo site (%) | 12,3% | 0,1% | 0,2% | 1,3% |
| risco previsto | 0,972 | 0,165 | 0,387 | 0,001 |

## 4. Quem é marcado e fica (falsos positivos)

Dos 504 falsos positivos, 31 (6,2%) tinham a renovação desligada em 30/06 e mesmo assim ficaram (religaram ou ainda estavam no período pago no fim da janela), e 459 são mensais.

**O achado principal está na tabela da seção 3: falsos positivos e falsos negativos têm quase o mesmo perfil.** São mensais com cerca de 5 meses de casa, a menos de 3 semanas da renovação, ativos no app e com a renovação ligada. Entre eles, metade sai e metade fica, e as variáveis do modelo não separam os dois grupos: o score os coloca na faixa do meio (16% a 39%) e o corte cai bem no meio dessa faixa. É por isso que a precisão no mensal fica em torno de 50%. Para separar melhor esse grupo, faltam sinais que a base de hoje não tem (motivo declarado, satisfação, uso do plano de treino).

## 5. Calibração: o risco previsto quer dizer o que diz?

![Calibração](erros_calibracao.png)

| decil do score | assinantes | risco previsto (média) | saída real |
|---|---|---|---|
| 1 | 1.406 | 0,0% | 0,0% |
| 2 | 1.406 | 0,0% | 0,0% |
| 3 | 1.406 | 0,0% | 0,0% |
| 4 | 1.406 | 0,1% | 0,0% |
| 5 | 1.406 | 0,2% | 0,1% |
| 6 | 1.405 | 5,5% | 6,5% |
| 7 | 1.406 | 10,8% | 11,3% |
| 8 | 1.406 | 16,0% | 15,1% |
| 9 | 1.406 | 24,2% | 20,7% |
| 10 | 1.406 | 71,9% | 65,4% |

No decil de maior risco, o modelo prevê 71,9% e saem 65,4%. Para o plano, o que importa é a ordem (quem fica no topo); a probabilidade exibida no app e na API deve ser lida como um indicador de risco aproximado, não como uma promessa exata.

## 6. Quatro casos explicados

Assinantes típicos de cada erro (score mais próximo da mediana do grupo), sem identificação. Entre parênteses, a contribuição de cada variável no próprio XGBoost (positivo empurra o risco para cima, em log-odds).

| caso | plano | cobrança | dias de casa | dias até a renovação | treinos 90d | risco previsto | motivo da saída | variáveis que mais pesaram |
|---|---|---|---|---|---|---|---|---|
| A · falso negativo, mensal com renovação ligada | mensal | app_store | 446 | 4 | 76 | 16,7% | desligou a renovação | minutos_90d = 5586 (+0,63); n_posts_90d = 5 (+0,57); renovacao_desligada = 0 (−0,53); sistema = ios (−0,31) |
| B · falso negativo, anual | anual | web_cartao | 330 | 35 | 36 | 14,7% | desligou a renovação | dias_ate_fim_periodo = 35 (+0,79); renovacao_desligada = 0 (−0,57); mensal = 0 (−0,56); canal_aquisicao = parceria_corporativa (−0,19) |
| C · falso positivo, renovação desligada | anual | app_store | 669 | 61 | 5 | 93,4% | ficou | renovacao_desligada = 1 (+3,26); recencia_dias = 26 (+0,72); mensal = 0 (−0,52); dias_ate_fim_periodo = 61 (+0,49) |
| D · falso positivo, renovação ligada | mensal | google_play | 38 | 22 | 23 | 37,9% | ficou | dias_ate_fim_periodo = 22 (+0,86); renovacao_desligada = 0 (−0,49); tenure_dias = 38 (+0,40); canal_aquisicao = influenciador (+0,37) |

## 7. O que isso muda no plano

- **Cupom para quem ficaria:** dos 918 mensais marcados no teste, 459 (50,0%) ficaram mesmo sem nenhuma ação. Com o resgate de 50% e R$ 35,91 por cupom (premissas da planilha do ROI), são ~R$ 8.241 em desconto para quem não ia sair, numa escala próxima à de um disparo do plano (o teste marca perto de 1.430, a escala dos 1.500 de 30/09). A planilha do ROI já desconta esse custo ("Alcançados × quem fica × resgate × R$ 35,91"), então o ROI do deck não muda.
- **Saídas que o corte não alcança:** 670 mensais saíram fora do corte, quase todos ativos e com a renovação ligada. O cupom não chega a eles; os que forem Engajados recebem o desafio, que não depende do score (decisão 143). Sem persona no teste, não dá para dizer quantos são.
- **Cobrança é outro problema:** falha de pagamento, reembolso e estorno quase não são vistos pelo score (94 dos falsos negativos). Para eles, a resposta é operacional (cartão recusado, nova tentativa), não o cupom.
- **Uso do grupo de controle:** como metade dos mensais marcados ficaria de qualquer forma, só a comparação com o controle de 10% mostra quantas saídas o cupom evita de verdade.
- **A métrica certa do cupom é a do mensal**, não a AUC geral: os números das seções 2 e 7 confirmam a leitura do deck.

## Limites

- Um único corte de teste (30/06); julho e agosto podem ter sazonalidade própria.
- Sem persona no teste. Dá para projetar a segmentação de referência em 30/06, mas seria uma decisão nova (classificar o passado com a régua de hoje) e não foi feita.
- O custo dos falsos positivos usa as premissas do ROI (resgate de 50%), ainda a confirmar pelo grupo.
