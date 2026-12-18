# Análise de erros do modelo de churn

> Gerado por `src/18_analise_erros.py` (decisão 144). **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Teste limpo da decisão 139: XGBoost treinado no corte de 30/04 e avaliado no corte de 30/06 (14.059 assinantes ativos, saídas de 01/07 a 29/08). Corte de risco: os 13,7% de maior score, a mesma fração que o threshold marca em 30/09 (2.016 de 14.753 ativos: os 1.500 contatáveis de maior risco mais quem passa do corte e não pode ser contatado; D2 opção B, decisão 146). Sem persona: ela só existe para os ativos de 30/09, e quem saiu em julho e agosto não tem.

## 1. Acertos e erros no corte

| | saiu em 60 dias | ficou |
|---|---|---|
| **marcado (dentro do corte)** | 1.037 acertos | 885 falsos positivos |
| **não marcado** | 638 falsos negativos | 11.499 acertos |

Precisão 54,0% (de cada 100 marcados, 54 saem), recall 61,9% (o corte pega 62 de cada 100 saídas), AUC 0,915. Os números batem com `saidas/modelo_final.md`. Taxa de saída no teste: 11,9%.

## 2. Onde o erro se concentra

![Precisão e recall por fatia](erros_por_fatia.png)

| fatia | grupo | assinantes | saídas | taxa de saída | marcados | precisão | recall | falsos neg. | falsos pos. | AUC na fatia |
|---|---|---|---|---|---|---|---|---|---|---|
| Plano | anual | 8.212 | 546 | 6,6% | 546 | 87,0% | 87,0% | 71 | 71 | 0,994 |
| Plano | mensal | 5.847 | 1.129 | 19,3% | 1.376 | 40,8% | 49,8% | 567 | 814 | 0,735 |
| Canal de cobrança | app_store | 5.061 | 516 | 10,2% | 484 | 57,9% | 54,3% | 236 | 204 | 0,905 |
| Canal de cobrança | google_play | 4.769 | 607 | 12,7% | 794 | 52,5% | 68,7% | 190 | 377 | 0,925 |
| Canal de cobrança | web_cartao | 2.862 | 367 | 12,8% | 443 | 53,5% | 64,6% | 130 | 206 | 0,923 |
| Canal de cobrança | web_pix | 1.367 | 185 | 13,5% | 201 | 51,2% | 55,7% | 82 | 98 | 0,885 |
| Tempo de casa | 3 a 6 meses | 2.798 | 318 | 11,4% | 420 | 38,8% | 51,3% | 155 | 257 | 0,869 |
| Tempo de casa | 6 a 12 meses | 3.497 | 562 | 16,1% | 585 | 72,0% | 74,9% | 141 | 164 | 0,942 |
| Tempo de casa | até 3 meses | 2.619 | 391 | 14,9% | 491 | 40,9% | 51,4% | 190 | 290 | 0,837 |
| Tempo de casa | mais de 1 ano | 5.145 | 404 | 7,9% | 426 | 59,2% | 62,4% | 152 | 174 | 0,938 |
| Dias até a renovação | 31 a 60 dias | 616 | 279 | 45,3% | 285 | 82,5% | 84,2% | 44 | 50 | 0,911 |
| Dias até a renovação | até 30 dias | 6.395 | 1.393 | 21,8% | 1.627 | 49,2% | 57,4% | 593 | 827 | 0,780 |
| Dias até a renovação | mais de 60 dias | 7.048 | 3 | 0,0% | 10 | 20,0% | 66,7% | 1 | 8 | — |
| Renovação automática | desligada | 2.336 | 737 | 31,5% | 768 | 96,0% | 100,0% | 0 | 31 | 0,995 |
| Renovação automática | ligada | 11.723 | 938 | 8,0% | 1.154 | 26,0% | 32,0% | 638 | 854 | 0,829 |
| Relógio | com relógio | 5.402 | 679 | 12,6% | 806 | 55,7% | 66,1% | 230 | 357 | 0,923 |
| Relógio | sem relógio | 8.657 | 996 | 11,5% | 1.116 | 52,7% | 59,0% | 408 | 528 | 0,910 |
| Último treino | 8 a 30 dias | 2.273 | 470 | 20,7% | 707 | 59,4% | 89,4% | 50 | 287 | 0,961 |
| Último treino | mais de 30 dias ou nunca | 1.756 | 296 | 16,9% | 333 | 82,6% | 92,9% | 21 | 58 | 0,992 |
| Último treino | treinou na última semana | 10.030 | 909 | 9,1% | 882 | 38,8% | 37,6% | 567 | 540 | 0,850 |

**Leitura:**

- **Quem já desligou a renovação o modelo pega quase todo** (precisão 96,0%, recall 100,0%). Com a renovação ainda ligada no corte, o recall cai para 32,0%: é aí que estão todos os falsos negativos.
- **Quem treinou na última semana e sai é o ponto cego** (recall 37,6%). O modelo lê treino recente como sinal de que a pessoa fica, e para a maioria é verdade.
- **Dentro do mensal o modelo é mediano** (AUC 0,735 contra 0,915 no geral). Boa parte da AUC geral vem de separar mensal de anual e de ler o calendário da renovação; é a mesma leitura da AUC só de mensais no deck. Mensal: precisão 40,8%, recall 49,8%. Anual: precisão 87,0%, recall 87,0%.
- A AUC numa fatia mede se o modelo ordena bem *dentro* dela. Fatia com AUC baixa e taxa de saída alta é onde o modelo tem pouco a dizer além da média do grupo.

## 3. Quem sai sem ser marcado (falsos negativos)

| motivo da saída | plano | saídas | marcadas pelo corte | recall |
|---|---|---|---|---|
| desligou a renovação | mensal | 1.037 | 540 | 52,1% |
| desligou a renovação | anual | 530 | 473 | 89,2% |
| falha de pagamento | mensal | 89 | 21 | 23,6% |
| falha de pagamento | anual | 11 | 1 | 9,1% |
| reembolso | anual | 5 | 1 | 20,0% |
| estorno (chargeback) | mensal | 3 | 1 | 33,3% |

Dos 638 falsos negativos, 567 são mensais com a renovação ainda ligada em 30/06 e 71 são anuais. **497 são mensais que desligaram a renovação depois do corte**: estavam ativos (treinaram nos últimos dias, mais que os acertos), sem pedido de cancelamento e com a renovação ligada, e decidiram sair dentro da janela. Falha de pagamento, reembolso e estorno somam só 84.

Perfil comparado com os outros grupos (mediana ou %):

| | acerto: saiu e foi marcado (1.037) | falso negativo (638) | falso positivo (885) | acerto: ficou e não foi marcado (11.499) |
|---|---|---|---|---|
| mensal (%) | 54,2% | 88,9% | 92,0% | 34,0% |
| renovação desligada (%) | 71,1% | 0,0% | 3,5% | 13,6% |
| dias até a renovação | 19 | 18 | 20 | 116 |
| dias de casa | 317 | 163 | 142 | 271 |
| treinos em 90 dias | 12 | 26 | 24 | 24 |
| dias desde o último treino | 13 | 1 | 5 | 2 |
| sessões no app em 3 meses | 3 | 7 | 6 | 6 |
| teve pagamento recusado em 90 dias (%) | 2,7% | 3,3% | 5,4% | 1,3% |
| pediu cancelamento pelo site (%) | 11,0% | 0,2% | 0,1% | 1,3% |
| risco previsto | 0,963 | 0,152 | 0,323 | 0,001 |

## 4. Quem é marcado e fica (falsos positivos)

Dos 885 falsos positivos, 31 (3,5%) tinham a renovação desligada em 30/06 e mesmo assim ficaram (religaram ou ainda estavam no período pago no fim da janela), e 814 são mensais.

**O achado principal está na tabela da seção 3: falsos positivos e falsos negativos têm quase o mesmo perfil.** São mensais com cerca de 5 meses de casa, a menos de 3 semanas da renovação, ativos no app e com a renovação ligada. As variáveis do modelo não separam os dois grupos: o score os coloca na faixa do meio (mediana de 15% nos falsos negativos e 32% nos falsos positivos) e o corte (25%) cai dentro dessa faixa. É por isso que a precisão no mensal fica em 41%. Para separar melhor esse grupo, faltam sinais que a base de hoje não tem (motivo declarado, satisfação, uso do plano de treino).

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
| A · falso negativo, mensal com renovação ligada | mensal | google_play | 34 | 26 | 15 | 15,3% | desligou a renovação | dias_ate_fim_periodo = 26 (+0,82); renovacao_desligada = 0 (−0,49); mensal = 1 (+0,26); recencia_dias = 2 (−0,19) |
| B · falso negativo, anual | anual | web_pix | 314 | 51 | 29 | 13,0% | desligou a renovação | dias_ate_fim_periodo = 51 (+0,83); renovacao_desligada = 0 (−0,52); mensal = 0 (−0,40); tenure_dias = 314 (+0,27) |
| C · falso positivo, renovação desligada | anual | app_store | 669 | 61 | 5 | 93,4% | ficou | renovacao_desligada = 1 (+3,26); recencia_dias = 26 (+0,72); mensal = 0 (−0,52); dias_ate_fim_periodo = 61 (+0,49) |
| D · falso positivo, renovação ligada | mensal | app_store | 650 | 10 | 24 | 32,0% | ficou | recencia_dias = 21 (+1,10); dias_ate_fim_periodo = 10 (+0,77); renovacao_desligada = 0 (−0,51); mensal = 1 (+0,24) |

## 7. O que isso muda no plano

- **Cupom para quem ficaria:** dos 1.376 mensais marcados no teste, 814 (59,2%) ficaram mesmo sem nenhuma ação. Com o resgate de 30% e R$ 35,91 por cupom (premissas da planilha do ROI), são ~R$ 8.769 em desconto para quem não ia sair, numa escala próxima à de um disparo do plano (o teste marca 1.922, a escala dos 2.016 marcados em 30/09). A planilha do ROI já desconta esse custo ("Alcançados × quem fica × resgate × R$ 35,91"), então o ROI do deck não muda.
- **Saídas que o corte não alcança:** 567 mensais saíram fora do corte, quase todos ativos e com a renovação ligada. O cupom não chega a eles; os que forem Engajados recebem o desafio, que não depende do score (decisão 143). Sem persona no teste, não dá para dizer quantos são.
- **Cobrança é outro problema:** falha de pagamento, reembolso e estorno quase não são vistos pelo score (84 dos falsos negativos). Para eles, a resposta é operacional (cartão recusado, nova tentativa), não o cupom.
- **Uso do grupo de controle:** como 59% dos mensais marcados ficariam de qualquer forma, só a comparação com o controle de 10% mostra quantas saídas o cupom evita de verdade.
- **A métrica certa do cupom é a do mensal**, não a AUC geral: os números das seções 2 e 7 confirmam a leitura do deck.

## Limites

- Um único corte de teste (30/06); julho e agosto podem ter sazonalidade própria.
- Sem persona no teste. Dá para projetar a segmentação de referência em 30/06, mas seria uma decisão nova (classificar o passado com a régua de hoje) e não foi feita.
- O custo dos falsos positivos usa as premissas do ROI (resgate de 30%, decisão do grupo em 17/12; sem dado, o grupo de controle mede o real).
