# Threshold e precisão × recall · persona Esfriando (insumo do Slide 4)

> **Atenção (12/12/2026, decisão 138): os valores em R$ e os p\* deste relatório ainda usam o LTV de R$ 287 do case v2, que não vale no Artefato 2.** O script já foi corrigido para o case v1 (valor do cliente = margem de 6 meses do mensal, R$ 187,10) e precisa ser rodado de novo. A base (data room, 14.753 ativos em 30/09/2026) já é a do case v1 e não muda; contagens, precisão e recall também não. Conta de controle com a fórmula da seção 6: com a reversão medida de 13,5%, p\* do WhatsApp com plano personalizado sobe de 0,010 para 0,016, ainda abaixo do threshold 0,110 da decisão 53, que deve se manter. Com a oferta do mensal (R$ 36,31) e reversão de 15%, p\* passa de 0,843 para 1,29: acima de 1, a oferta para todos os Esfriando deixa de se pagar em qualquer score.

> **Atualizado em 24/11:** a frase e o threshold das seções 6 e 7 supõem que o contato nunca faz mal. A campanha de 10/08 mostrou sleeping dogs nos anuais parados e indício de piora no Esfriando anual. **A frase e o threshold válidos estão em `uplift_campanha.md`, seção 10** (só Esfriando mensal; reversão medida).

Gerado por `src/arvore_threshold_esfriando.py`. Gráficos interativos em `notebooks/threshold_esfriando.py`.

## 1. Conceitos: o que cada erro custa

| | o modelo diz **sai** | o modelo diz **fica** |
|---|---|---|
| **saiu de fato** | verdadeiro positivo (VP): contato certo | falso negativo (FN): saiu sem ninguém falar com ele |
| **ficou** | falso positivo (FP): contato em quem não ia sair | verdadeiro negativo |

- **Precisão** = VP ÷ (VP + FP): dos que contatamos, quantos iam mesmo sair. Pesa quando o contato é caro (desconto, hora de CS) ou pode acordar quem estava quieto.
- **Recall** = VP ÷ (VP + FN): dos que iam sair, quantos alcançamos. Pesa quando perder o cliente custa muito mais que o contato.
- **Threshold** = score mínimo para contatar. Contatar vale a pena quando score × reversão × LTV ≥ custo do contato, ou seja, **p\* = custo ÷ (reversão × LTV)**.

## 2. Persona e contagens

Persona escolhida: **Esfriando** (grupo 3 da segmentação de referência, decisão 47): poucos treinos, última atividade há cerca de 13 dias, pouco app, metade com a renovação desligada. É o grupo com a maior saída e o que ainda treina, então é onde o contato pode mudar o desfecho.

K-means de referência refeito com a mesma semente: igual ao salvo em 100,00% das contas; aplicado a cada corte pelo centro mais próximo, sem reajuste (decisão 44).

| corte | Engajado no app | Engajado com relógio | Esfriando | Parado (anual dormente) | saída em 60 dias |
|---|---|---|---|---|---|
| 2026-04-30 | 6.791 | 4.281 | 2.369 | 678 | 12,6% |
| 2026-05-31 | 6.745 | 4.303 | 2.338 | 716 | 12,1% |
| 2026-06-30 | 6.597 | 4.219 | 2.490 | 753 | 11,9% |
| 2026-09-30 | 6.779 | 4.390 | 2.824 | 760 | — |

Teste (30/06): 14.059 ativos, 2.490 no Esfriando, saída em 60 dias de **18,4%** no Esfriando contra 11,9% na base.

## 3. Árvore de decisão (validação prática)

- Treino em 30/04 + 31/05 (28.221 linhas), teste fora do tempo em 30/06 (14.059). Mesmo desenho do logit.
- Variáveis da especificação A: comportamento (treinos_90d, minutos_por_treino_90d, recencia_dias, tendencia, pct_ar_livre, n_modalidades_90d, pct_relogio_90d, sessoes_app_3m, n_seguidores, n_posts_90d, n_tickets_90d, pg_recusas_90d), tempo de casa, estornos, plano mensal, canal de cobrança, sistema, relógio, canal de aquisição e nível. **Fora:** idade e sexo (descrevem, não são gatilho), marcas de qualidade e os sinais de saída (decisão 43).
- Folha mínima de 282 linhas (1% do treino); sem peso de classe, para o score ser a taxa real de saída da folha.
- Profundidade escolhida por validação cruzada por assinante (5 partes; a mais rasa a até 0,005 da melhor): **5**.

| profundidade | AUC média (validação) | dp |
|---|---|---|
| 2 | 0,744 | 0,006 |
| 3 | 0,801 | 0,006 |
| 4 | 0,852 | 0,005 |
| 5 | 0,866 | 0,004 |
| 6 | 0,870 | 0,004 |

| modelo | AUC fora do tempo (30/06) | AUC só no Esfriando |
|---|---|---|
| árvore A (profundidade 5) | 0,864 | 0,927 |
| árvore B (A + renovação desligada e dias até o fim; profundidade 5) | 0,911 | 0,960 |
| logit A (`churn_efeitos_fixos.md`) | 0,748 | — |
| só o segmento | 0,571 | — |

### O que a árvore aprendeu: a janela do contrato

O anual só pode sair no aniversário. Sem a variável `dias_ate_fim_periodo` (fora da especificação A), a árvore achou o mesmo sinal pelo `tenure_dias`: anual com 305 a 365 dias de casa = primeiro aniversário nos próximos 60 dias. Por isso a AUC da árvore A (0,864) passa a do logit A (0,748, que usa o tempo de casa como reta). **Só entre os mensais**, onde não há janela, a AUC cai para **0,650** (árvore A) e 0,724 (árvore B): essa é a parte que vem do comportamento.

Saída em 60 dias dos anuais no teste, pela janela (`dias_ate_fim_periodo` ≤ 60):

| grupo | janela | contas | saída em 60 dias |
|---|---|---|---|
| outros segmentos | aniversário depois de 60 dias | 5.508 | 0,0% |
| outros segmentos | aniversário em até 60 dias | 833 | 32,2% |
| Esfriando | aniversário depois de 60 dias | 1.540 | 0,1% |
| Esfriando | aniversário em até 60 dias | 331 | 83,1% |

**Consequência para o Esfriando:** 1.540 dos 2.490 Esfriando de 30/06 são anuais com o aniversário depois de 60 dias: não podem sair na janela e recebem score perto de zero. Eles ficam fora do threshold **porque não podem sair agora, não porque o modelo errou**; o contato deles vai para os 60 dias antes do aniversário.

Árvore A em texto:

```
|--- mensal <= 0.5
|   |--- treinos_90d <= 6.5
|   |   |--- tenure_dias <= 304.5
|   |   |   |--- tenure_dias <= 39.0
|   |   |   |   |--- class: 0
|   |   |   |--- tenure_dias >  39.0
|   |   |   |   |--- class: 0
|   |   |--- tenure_dias >  304.5
|   |   |   |--- tenure_dias <= 364.5
|   |   |   |   |--- recencia_dias <= 47.5
|   |   |   |   |   |--- class: 1
|   |   |   |   |--- recencia_dias >  47.5
|   |   |   |   |   |--- class: 1
|   |   |   |--- tenure_dias >  364.5
|   |   |   |   |--- tenure_dias <= 669.5
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- tenure_dias >  669.5
|   |   |   |   |   |--- class: 0
|   |--- treinos_90d >  6.5
|   |   |--- tenure_dias <= 304.5
|   |   |   |--- tenure_dias <= 21.5
|   |   |   |   |--- class: 0
|   |   |   |--- tenure_dias >  21.5
|   |   |   |   |--- class: 0
|   |   |--- tenure_dias >  304.5
|   |   |   |--- tenure_dias <= 363.5
|   |   |   |   |--- tendencia <= 0.9
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- tendencia >  0.9
|   |   |   |   |   |--- class: 0
|   |   |   |--- tenure_dias >  363.5
|   |   |   |   |--- treinos_90d <= 11.5
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- treinos_90d >  11.5
|   |   |   |   |   |--- class: 0
|--- mensal >  0.5
|   |--- recencia_dias <= 10.5
|   |   |--- pct_ar_livre <= 39.6
|   |   |   |--- tendencia <= 0.6
|   |   |   |   |--- class: 0
|   |   |   |--- tendencia >  0.6
|   |   |   |   |--- canal_aquisicao=influenciador <= 0.5
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- canal_aquisicao=influenciador >  0.5
|   |   |   |   |   |--- class: 0
|   |   |--- pct_ar_livre >  39.6
|   |   |   |--- sistema=ios <= 0.5
|   |   |   |   |--- tenure_dias <= 161.5
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- tenure_dias >  161.5
|   |   |   |   |   |--- class: 0
|   |   |   |--- sistema=ios >  0.5
|   |   |   |   |--- tenure_dias <= 218.5
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- tenure_dias >  218.5
|   |   |   |   |   |--- class: 0
|   |--- recencia_dias >  10.5
|   |   |--- tendencia <= 0.3
|   |   |   |--- class: 1
|   |   |--- tendencia >  0.3
|   |   |   |--- sistema=android <= 0.5
|   |   |   |   |--- class: 0
|   |   |   |--- sistema=android >  0.5
|   |   |   |   |--- class: 1
```

Folhas (score = taxa de saída no treino):

| folha | regra | treino | score | teste | saída no teste | Esfriando no teste | saída Esfriando |
|---|---|---|---|---|---|---|---|
| 8 | mensal ≤ 0,5 e treinos_90d ≤ 6,5 e tenure_dias > 304,5 e tenure_dias ≤ 364,5 e recencia_dias ≤ 47,5 | 322 | 90,4% | 164 | 92,7% | 141 | 94,3% |
| 39 | mensal > 0,5 e recencia_dias > 10,5 e tendencia ≤ 0,3 | 283 | 79,9% | 137 | 65,7% | 45 | 60,0% |
| 9 | mensal ≤ 0,5 e treinos_90d ≤ 6,5 e tenure_dias > 304,5 e tenure_dias ≤ 364,5 e recencia_dias > 47,5 | 297 | 72,7% | 141 | 71,6% | 49 | 77,6% |
| 42 | mensal > 0,5 e recencia_dias > 10,5 e tendencia > 0,3 e sistema = android | 340 | 54,4% | 181 | 42,5% | 39 | 38,5% |
| 19 | mensal ≤ 0,5 e treinos_90d > 6,5 e tenure_dias > 304,5 e tenure_dias ≤ 363,5 e tendencia ≤ 0,9 | 292 | 38,4% | 200 | 41,5% | 30 | 83,3% |
| 41 | mensal > 0,5 e recencia_dias > 10,5 e tendencia > 0,3 e sistema ≠ android | 346 | 35,8% | 195 | 28,2% | 54 | 22,2% |
| 33 | mensal > 0,5 e recencia_dias ≤ 10,5 e pct_ar_livre > 39,6 e sistema ≠ ios e tenure_dias ≤ 161,5 | 1.565 | 34,6% | 642 | 32,2% | 126 | 35,7% |
| 27 | mensal > 0,5 e recencia_dias ≤ 10,5 e pct_ar_livre ≤ 39,6 e tendencia ≤ 0,6 | 464 | 24,8% | 396 | 17,7% | 12 | 25,0% |
| 12 | mensal ≤ 0,5 e treinos_90d ≤ 6,5 e tenure_dias > 304,5 e tenure_dias > 364,5 e tenure_dias > 669,5 | 623 | 23,1% | 380 | 36,6% | 158 | 45,6% |
| 34 | mensal > 0,5 e recencia_dias ≤ 10,5 e pct_ar_livre > 39,6 e sistema ≠ ios e tenure_dias > 161,5 | 1.820 | 21,6% | 808 | 16,1% | 23 | 17,4% |
| 36 | mensal > 0,5 e recencia_dias ≤ 10,5 e pct_ar_livre > 39,6 e sistema = ios e tenure_dias ≤ 218,5 | 1.885 | 20,2% | 921 | 20,7% | 162 | 25,3% |
| 30 | mensal > 0,5 e recencia_dias ≤ 10,5 e pct_ar_livre ≤ 39,6 e tendencia > 0,6 e canal_aquisicao = influenciador | 666 | 17,7% | 324 | 16,4% | 46 | 21,7% |
| 20 | mensal ≤ 0,5 e treinos_90d > 6,5 e tenure_dias > 304,5 e tenure_dias ≤ 363,5 e tendencia > 0,9 | 431 | 12,3% | 185 | 14,1% | 3 | 0,0% |
| 37 | mensal > 0,5 e recencia_dias ≤ 10,5 e pct_ar_livre > 39,6 e sistema = ios e tenure_dias > 218,5 | 1.370 | 11,6% | 710 | 11,1% | 26 | 19,2% |
| 29 | mensal > 0,5 e recencia_dias ≤ 10,5 e pct_ar_livre ≤ 39,6 e tendencia > 0,6 e canal_aquisicao ≠ influenciador | 3.398 | 11,0% | 1.533 | 11,5% | 86 | 22,1% |
| 22 | mensal ≤ 0,5 e treinos_90d > 6,5 e tenure_dias > 304,5 e tenure_dias > 363,5 e treinos_90d ≤ 11,5 | 345 | 5,2% | 178 | 6,2% | 88 | 5,7% |
| 15 | mensal ≤ 0,5 e treinos_90d > 6,5 e tenure_dias ≤ 304,5 e tenure_dias ≤ 21,5 | 285 | 1,1% | 111 | 0,0% | 69 | 0,0% |
| 23 | mensal ≤ 0,5 e treinos_90d > 6,5 e tenure_dias > 304,5 e tenure_dias > 363,5 e treinos_90d > 11,5 | 4.436 | 0,6% | 2.341 | 1,5% | 66 | 4,5% |
| 4 | mensal ≤ 0,5 e treinos_90d ≤ 6,5 e tenure_dias ≤ 304,5 e tenure_dias ≤ 39,0 | 283 | 0,4% | 125 | 0,0% | 107 | 0,0% |
| 11 | mensal ≤ 0,5 e treinos_90d ≤ 6,5 e tenure_dias > 304,5 e tenure_dias > 364,5 e tenure_dias ≤ 669,5 | 1.071 | 0,3% | 551 | 0,0% | 273 | 0,0% |
| 5 | mensal ≤ 0,5 e treinos_90d ≤ 6,5 e tenure_dias ≤ 304,5 e tenure_dias > 39,0 | 1.449 | 0,0% | 749 | 0,0% | 520 | 0,0% |
| 16 | mensal ≤ 0,5 e treinos_90d > 6,5 e tenure_dias ≤ 304,5 e tenure_dias > 21,5 | 6.250 | 0,0% | 3.087 | 0,0% | 367 | 0,0% |

## 4. Precisão × recall no Esfriando (teste, 30/06)

Cada linha é um threshold possível (os scores da árvore são as taxas das folhas). Saldo em 60 dias = VP × reversão × LTV − custo dos contatos (oferta do mensal para mensais e do anual para anuais), com reversão realista de 15%.

| threshold (score ≥) | alcance | VP | FP | precisão | recall | lift | saldo realista · WhatsApp + plano personalizado | saldo realista · WhatsApp + oferta do plano |
|---|---|---|---|---|---|---|---|---|
| 0,904 | 141 | 133 | 8 | 94,3% | 29,1% | 5,14 | R$ 5.669 | R$ 2.144 |
| 0,799 | 186 | 160 | 26 | 86,0% | 35,0% | 4,69 | R$ 6.814 | R$ 1.673 |
| 0,727 | 235 | 198 | 37 | 84,3% | 43,3% | 4,59 | R$ 8.430 | R$ 2.064 |
| 0,544 | 274 | 213 | 61 | 77,7% | 46,6% | 4,24 | R$ 9.060 | R$ 1.294 |
| 0,384 | 304 | 238 | 66 | 78,3% | 52,1% | 4,27 | R$ 10.124 | R$ 1.608 |
| 0,358 | 358 | 250 | 108 | 69,8% | 54,7% | 3,80 | R$ 10.619 | R$ 164 |
| 0,346 | 484 | 295 | 189 | 61,0% | 64,6% | 3,32 | R$ 12.506 | R$ -2.474 |
| 0,248 | 496 | 298 | 198 | 60,1% | 65,2% | 3,27 | R$ 12.630 | R$ -2.781 |
| 0,231 | 654 | 370 | 284 | 56,6% | 81,0% | 3,08 | R$ 15.667 | R$ -3.694 |
| 0,216 | 677 | 374 | 303 | 55,2% | 81,8% | 3,01 | R$ 15.830 | R$ -4.357 |
| 0,202 | 839 | 415 | 424 | 49,5% | 90,8% | 2,70 | R$ 17.530 | R$ -8.474 |
| 0,177 | 885 | 425 | 460 | 48,0% | 93,0% | 2,62 | R$ 17.942 | R$ -9.714 |
| 0,123 | 888 | 425 | 463 | 47,9% | 93,0% | 2,61 | R$ 17.941 | R$ -9.790 |
| 0,116 | 914 | 430 | 484 | 47,0% | 94,1% | 2,56 | R$ 18.146 | R$ -10.519 |
| 0,110 | 1.000 | 449 | 551 | 44,9% | 98,2% | 2,45 | R$ 18.929 | R$ -12.824 |
| 0,052 | 1.088 | 454 | 634 | 41,7% | 99,3% | 2,27 | R$ 19.109 | R$ -14.844 |
| 0,011 | 1.157 | 454 | 703 | 39,2% | 99,3% | 2,14 | R$ 19.082 | R$ -16.596 |
| 0,006 | 1.223 | 457 | 766 | 37,4% | 100,0% | 2,04 | R$ 19.185 | R$ -18.144 |
| 0,004 | 1.330 | 457 | 873 | 34,4% | 100,0% | 1,87 | R$ 19.142 | R$ -20.861 |
| 0,003 | 1.603 | 457 | 1.146 | 28,5% | 100,0% | 1,55 | R$ 19.033 | R$ -27.796 |
| 0,000 | 2.490 | 457 | 2.033 | 18,4% | 100,0% | 1,00 | R$ 18.678 | R$ -50.325 |

Base toda (referência):

| threshold | alcance | precisão | recall |
|---|---|---|---|
| 0,904 | 164 | 92,7% | 9,1% |
| 0,799 | 301 | 80,4% | 14,4% |
| 0,727 | 442 | 77,6% | 20,5% |
| 0,544 | 623 | 67,4% | 25,1% |
| 0,384 | 823 | 61,1% | 30,0% |
| 0,358 | 1.018 | 54,8% | 33,3% |
| 0,346 | 1.660 | 46,1% | 45,7% |
| 0,248 | 2.056 | 40,6% | 49,9% |
| 0,231 | 2.436 | 40,0% | 58,1% |
| 0,216 | 3.244 | 34,0% | 65,9% |
| 0,202 | 4.165 | 31,1% | 77,3% |
| 0,177 | 4.489 | 30,0% | 80,5% |
| 0,123 | 4.674 | 29,4% | 82,0% |
| 0,116 | 5.384 | 27,0% | 86,7% |
| 0,110 | 6.917 | 23,6% | 97,3% |
| 0,052 | 7.095 | 23,1% | 98,0% |
| 0,011 | 7.206 | 22,8% | 98,0% |
| 0,006 | 9.547 | 17,5% | 100,0% |
| 0,004 | 9.672 | 17,3% | 100,0% |
| 0,003 | 10.223 | 16,4% | 100,0% |
| 0,000 | 14.059 | 11,9% | 100,0% |

## 5. Cruzamento de custos

| premissa | valor | origem |
|---|---|---|
| ltv | R$ 287,00 | LTV médio · case v2 |
| whatsapp | R$ 0,40 | custo por WhatsApp · docs/contexto_case.md |
| oferta_mensal | R$ 35,91 | oferta do mensal: 30% por 3 meses · docs/contexto_case.md |
| oferta_anual | R$ 25,00 | oferta do anual: 1 mês grátis · docs/contexto_case.md |
| teto_whatsapp_mes | 1.500 | teto de WhatsApp por mês · docs/contexto_case.md |
| reversão pessimista | 10% | **premissa do grupo** (nunca 100%) |
| reversão realista | 15% | **premissa do grupo** (nunca 100%) |
| reversão otimista | 25% | **premissa do grupo** (nunca 100%) |

Threshold de equilíbrio p\* (abaixo dele o contato custa mais do que salva):

| intervenção | plano | custo por contato | p* pessimista (10%) | p* realista (15%) | p* otimista (25%) |
|---|---|---|---|---|---|
| WhatsApp + plano personalizado | mensal | R$ 0,40 | 0,014 | 0,009 | 0,006 |
| WhatsApp + plano personalizado | anual | R$ 0,40 | 0,014 | 0,009 | 0,006 |
| WhatsApp + oferta do plano | mensal | R$ 36,31 | 1,265 | 0,843 | 0,506 |
| WhatsApp + oferta do plano | anual | R$ 25,40 | 0,885 | 0,590 | 0,354 |

Melhor threshold por cenário (maior saldo no teste de 30/06):

| intervenção | cenário | threshold | alcance | precisão | recall | saldo em 60 dias |
|---|---|---|---|---|---|---|
| WhatsApp + plano personalizado | pessimista (10%) | 0,006 | 1.223 | 37,4% | 100,0% | R$ 12.627 |
| WhatsApp + plano personalizado | realista (15%) | 0,006 | 1.223 | 37,4% | 100,0% | R$ 19.185 |
| WhatsApp + plano personalizado | otimista (25%) | 0,006 | 1.223 | 37,4% | 100,0% | R$ 32.301 |
| WhatsApp + oferta do plano | pessimista (10%) | 0,904 | 141 | 94,3% | 29,1% | R$ 236 |
| WhatsApp + oferta do plano | realista (15%) | 0,904 | 141 | 94,3% | 29,1% | R$ 2.144 |
| WhatsApp + oferta do plano | otimista (25%) | 0,384 | 304 | 78,3% | 52,1% | R$ 8.438 |

**Leitura:** com a intervenção barata (WhatsApp + plano personalizado), p\* fica perto de zero: qualquer Esfriando vale o contato, e o limite real é o **teto de 1.500 WhatsApp por mês**, não o custo. Aí o erro caro é o falso negativo e o **recall** pesa mais. Com oferta para todos, p\* passa do score de quase todas as folhas: a oferta só se paga em quem tem risco muito alto, e a **precisão** passa a mandar.

## 6. Frase de 24/11 (para a aula de 26/11)

> Para o segmento **Esfriando**, acreditamos que o **recall** pesa mais porque deixar um cliente sair custa cerca de R$ 287 de LTV e o contato por WhatsApp com plano personalizado custa R$ 0,40 (p\* = 0,009). Com threshold de 0,006 no score da árvore, alcançamos 1.223 Esfriando com precisão de 37,4% e recall de 100,0%. Queremos verificar se essa precisão se mantém no arquivo de 4.000 do case v2 e se cabe no teto de 1.500 WhatsApp por mês.

> Contraponto: se o contato levar a **oferta do plano** (R$ 36,31 no mensal, R$ 25,40 no anual), p\* sobe para 0,843 no mensal e a **precisão** passa a pesar mais: o melhor threshold realista é 0,904, com 141 contatos e saldo de R$ 2.144.

Em 30/09 há 2.824 ativos no Esfriando; 1.408 ficam com score ≥ 0,006 (alcance do threshold acima).

## 7. Hipótese testável

> Entre os assinantes **Esfriando** com **mensal ≤ 0,5 e treinos_90d ≤ 6,5 e tenure_dias > 304,5 e tenure_dias ≤ 364,5 e recencia_dias ≤ 47,5**, a saída em 60 dias é de pelo menos 27,5% (1,5 × a média de 18,4% do segmento). Refuta-se se, fora do tempo, a taxa ficar abaixo disso.

Resultado no teste de 30/06 (não usado no ajuste): 141 Esfriando nessa folha, saída de **94,3%** → hipótese **confirmada** neste corte. Score da folha no treino: 90,4%.

Leitura: essa folha é, na prática, o **anual que chega ao primeiro aniversário treinando pouco**. A hipótese diz *quando* agir (antes do primeiro aniversário), não só *em quem*. Como parte dessas contas já desligou a renovação, o contato tem de vir antes do desligamento; o teste embutido é contatar metade dessa folha 60 a 90 dias antes do aniversário e comparar a renovação com a outra metade.

## 8. Números do relatório PDF que não batem com o repositório (para o Anexo B)

| PDF diz | repositório | arquivo |
|---|---|---|
| silhueta 0,461 (K-means base) | 0,247 (k = 4) | `segmentacao_kmeans.md` |
| silhueta 0,387 (ampliada) | 0,222 (k = 4) | `segmentacao_ampliada.md` |
| classificação por Random Forest | não há Random Forest; contas classificadas pelo centro mais próximo | `segmentacao_ampliada.md` |
| `segmentacao_ampliada_importancia_rf.png` | não existe (`segmentacao_ampliada_importancia.png`) | `saidas/` |
| Engajado no app: 29 treinos, recência 2,0, 1,0 seguidor | 29 treinos é da segmentação antiga; na ampliada: recência 1,0 e 2,0 seguidores | `segmentacao_ampliada.md` seção 7 |

## 9. Limites

- Base antiga (14.753): refazer no arquivo de 4.000 do case v2 e escalar com 27.901 assinantes.
- A reversão é premissa: nenhum dado do arquivo mede o efeito do contato (a campanha de agosto pode calibrar isso depois).
- Teste em um só corte (30/06). A árvore usa poucos cortes de score, então o threshold só pode cair nas taxas das folhas.
- O threshold final é o da aula de 26/11, calibrado no score do modelo da Tecnologia.

---
Conferências: `base_assinantes_painel_rotulado.parquet` inalterado · `base_assinantes_2026-09-30.parquet` inalterado · `segmentos_ampliada_30set.parquet` inalterado · `base_master.parquet` inalterado · `atividades_limpa_v2.parquet` inalterado · `usuarios.csv` inalterado.