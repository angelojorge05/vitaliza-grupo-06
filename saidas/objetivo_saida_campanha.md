# O objetivo do onboarding muda a leitura da saída e da campanha? (passo 5)

> **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Gerado por `src/objetivo_saida_campanha.py`. Família e marca de evento dos passos 3 (régua do grupo + embeddings; decisões 55 e 56).

## 1. Contagens e conferências

| passo | linhas |
|---|---|
| painel rotulado sem contas de teste (3 cortes) | 42.280 |
| sorteados da campanha com variáveis de 31/07 | 13.778 |
| contas classificadas (painel ∪ campanha ∪ ativos 30/09) | 19.068 |
| ↳ com texto de conteúdo | 13.338 |
| ↳ sem questionário (sem linha no onboarding) | 1.638 |
| textos diferentes / novos (fora dos ativos de 30/09, embedding calculado agora) | 5.596 / 1.246 |

- **Por que recalcular:** as famílias do passo 3 cobrem só os ativos em 30/09. Quem saiu antes não estaria lá, e a saída ficaria subestimada (viés de sobrevivência). Aqui toda conta do painel e da campanha recebe a família, com a mesma régua e o mesmo modelo.
- Nos ativos de 30/09, a família recalculada é igual à do passo 3 em **100,0%** das contas, e a marca de evento em 100,0%.
- Segmento de cada corte: K-means de referência refeito, igual ao salvo em 100,00% das contas.

## 2. Saída em 60 dias por família e por evento (30/06, uma linha por conta)

| familia | contas | saíram | saída em 60 dias | IC 95% |
|---|---|---|---|---|
| Saúde física | 2.061 | 172 | 8,3% | 7,2% a 9,5% |
| Corpo / peso | 1.791 | 311 | 17,4% | 15,6% a 19,1% |
| Desempenho | 1.759 | 220 | 12,5% | 11,0% a 14,1% |
| Social | 1.658 | 197 | 11,9% | 10,3% a 13,4% |
| Mente / bem-estar | 1.902 | 177 | 9,3% | 8,0% a 10,6% |
| Evento com prazo | 690 | 99 | 14,3% | 11,7% a 17,0% |
| Sem texto | 4.198 | 499 | 11,9% | 10,9% a 12,9% |
| **todas** | 14.059 | 1.675 | 11,9% | |

| evento_txt | contas | saíram | saída em 60 dias | IC 95% |
|---|---|---|---|---|
| com evento/prazo | 2.670 | 399 | 14,9% | 13,6% a 16,3% |
| sem evento/prazo | 7.191 | 777 | 10,8% | 10,1% a 11,5% |
| **todas** | 9.861 | 1.176 | 11,9% | |

Tempo de casa mediano (dias): com evento/prazo 230; sem evento/prazo 274. Quem cita evento não é mais antigo de casa (o que levantaria a suspeita de prazo já vencido); mesmo assim, o tempo de casa entra no controle da seção 3.

## 3. Controlando por persona, plano, janela do anual e tempo de casa

Regressão logística nos 3 cortes (30/04, 31/05, 30/06; 42.280 linhas), erro-padrão agrupado por conta. Referência: Saúde física. Razão de chances > 1 = sai mais que a referência, com o resto igual.

**Base toda**

| variável | razão de chances | IC 95% | p |
|---|---|---|---|
| Corpo / peso | 1,98 | 1,68 a 2,34 | < 0,001 |
| Desempenho | 2,26 | 1,89 a 2,71 | < 0,001 |
| Social | 1,41 | 1,19 a 1,66 | < 0,001 |
| Mente / bem-estar | 1,01 | 0,86 a 1,20 | 0,871 |
| Evento com prazo | 1,68 | 1,30 a 2,18 | < 0,001 |
| Sem texto | 1,48 | 1,28 a 1,70 | < 0,001 |
| objetivo com evento/prazo | 1,27 | 1,11 a 1,46 | < 0,001 |

Teste conjunto (família + evento = 0): p = < 0,001.

**Só mensais** (sem janela do contrato; com treinos em 90 dias e recência também no controle)

| variável | razão de chances | IC 95% | p |
|---|---|---|---|
| Corpo / peso | 1,90 | 1,57 a 2,30 | < 0,001 |
| Desempenho | 2,34 | 1,91 a 2,87 | < 0,001 |
| Social | 1,43 | 1,18 a 1,73 | < 0,001 |
| Mente / bem-estar | 0,98 | 0,81 a 1,19 | 0,843 |
| Evento com prazo | 1,65 | 1,23 a 2,21 | < 0,001 |
| Sem texto | 1,39 | 1,18 a 1,63 | < 0,001 |
| objetivo com evento/prazo | 1,34 | 1,15 a 1,57 | < 0,001 |

Teste conjunto: p = < 0,001.

## 4. Acrescenta previsão? (árvore A, teste fora do tempo em 30/06)

Mesma árvore A (profundidade 5, folha mínima 1% do treino), com e sem as colunas da família e do evento. A logística usa as mesmas variáveis da árvore A + a janela do anual, padronizadas; foi acrescentada depois de ver que a árvore rasa quase não usava o objetivo (importância abaixo de 1%).

| modelo | AUC base toda | AUC mensais | AUC Esfriando mensal |
|---|---|---|---|
| árvore A | 0,864 | 0,650 | 0,603 |
| árvore A + objetivo | 0,864 | 0,650 | 0,604 |
| logística A | 0,885 | 0,674 | 0,651 |
| logística A + objetivo | 0,892 | 0,698 | 0,665 |
| só família + evento (taxa da célula no treino), mensais | — | 0,605 | — |

Importância das colunas do objetivo na árvore A + objetivo: 0,4% do total.

## 5. Campanha de 10/08: o efeito do contato muda com o objetivo?

Qualquer contato (3 braços somados) × controle; intenção de tratar; mesmas regras de `uplift_campanha.md` (células com menos de 150 por lado ficam marcadas).

**Saída, por família** (quem pode sair até 30/09)

| familia | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|
| Corpo / peso | contato | 197 | 661 | 26,4% | 27,2% | +0,8 p.p. | -6,2 p.p. a +7,9 p.p. | não dá para distinguir de zero |
| Desempenho | contato | 156 | 478 | 34,0% | 26,2% | -7,8 p.p. | -16,2 p.p. a +0,6 p.p. | não dá para distinguir de zero |
| Evento com prazo | contato | 71 | 211 | 32,4% | 21,8% | -10,6 p.p. | -22,8 p.p. a +1,6 p.p. | célula pequena |
| Mente / bem-estar | contato | 296 | 774 | 11,8% | 10,7% | -1,1 p.p. | -5,4 p.p. a +3,2 p.p. | não dá para distinguir de zero |
| Saúde física | contato | 284 | 797 | 12,3% | 10,7% | -1,7 p.p. | -6,0 p.p. a +2,7 p.p. | não dá para distinguir de zero |
| Sem texto | contato | 499 | 1.585 | 20,4% | 17,4% | -3,1 p.p. | -7,1 p.p. a +0,9 p.p. | não dá para distinguir de zero |
| Social | contato | 230 | 620 | 18,3% | 16,0% | -2,3 p.p. | -8,1 p.p. a +3,5 p.p. | não dá para distinguir de zero |

**Saída, por evento** (quem pode sair até 30/09)

| evento | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|
| False | contato | 1.469 | 4.288 | 18,0% | 15,9% | -2,1 p.p. | -4,3 p.p. a +0,2 p.p. | não dá para distinguir de zero |
| True | contato | 264 | 838 | 29,5% | 25,3% | -4,2 p.p. | -10,5 p.p. a +2,0 p.p. | não dá para distinguir de zero |

Interação contato × evento (logit com persona e plano): razão de chances 0,97, p = 0,885. p alto = o efeito do contato não muda com o evento.

**Desligamento da renovação, por evento e janela** (quem estava com ela ligada)

| evento | janela | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|---|
| False | anual fora da janela | contato | 1.086 | 3.196 | 7,6% | 9,3% | +1,7 p.p. | -0,2 p.p. a +3,5 p.p. | não dá para distinguir de zero |
| False | pode sair até 30/09 | contato | 1.360 | 3.952 | 11,8% | 7,4% | -4,4 p.p. | -6,3 p.p. a -2,5 p.p. | reduz |
| True | anual fora da janela | contato | 268 | 813 | 10,8% | 16,4% | +5,5 p.p. | +1,0 p.p. a +10,0 p.p. | **sleeping dog** (contato aumenta) |
| True | pode sair até 30/09 | contato | 234 | 722 | 17,5% | 11,9% | -5,6 p.p. | -11,0 p.p. a -0,2 p.p. | reduz |

**Esfriando mensal (o grupo da ação), saída por evento**

| evento | braço | n controle | n braço | controle | braço  | efeito | IC 95% | leitura |
|---|---|---|---|---|---|---|---|---|
| False | contato | 127 | 391 | 15,7% | 16,1% | +0,4 p.p. | -6,9 p.p. a +7,7 p.p. | célula pequena |
| True | contato | 29 | 78 | 34,5% | 19,2% | -15,3 p.p. | -34,6 p.p. a +4,1 p.p. | célula pequena |

## 6. Família × persona em 30/09: a diferença é maior que o acaso?

- Família × persona (inclui "Sem texto"): qui-quadrado p = < 0,001, V de Cramér = 0,070 (0 = nenhuma associação; abaixo de 0,1 = fraca).
- Evento × persona (só quem tem texto): p = < 0,001.

## 7. Limites

- O objetivo é escrito no cadastro; o prazo pode já ter passado e não sabemos a data do evento.
- Campanha por push + e-mail, janela de 52 dias, células pequenas: ler só o que for coerente.
- A família vem de uma régua do grupo (decisão 55); o acerto do encaixe foi medido só no gabarito automático.
- Base: data room de 30/09/2026, que reproduz o case v1 (decisão 138).

---
Conferências: lê só `dados/processados/` (e `usuarios.csv`/treinos via `montar_painel`, sem alterar).
