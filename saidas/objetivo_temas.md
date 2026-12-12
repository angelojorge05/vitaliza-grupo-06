# Objetivo do onboarding · famílias e evento com prazo (passo 3)

> **Base:** data room de 30/09/2026 (14.753 ativos), que reproduz o case v1 (decisão 138). Gerado por `src/temas_objetivo_onboarding.py`. Rodou localmente.

## 1. Contagens

| passo | linhas |
|---|---|
| ativos | 14.753 |
| ↳ com conteúdo (recebem família) | 10.312 |
| ↳ sem texto (sem resposta ou sem conteúdo) | 4.441 |
| textos diferentes encaixados | 4.350 |
| base gravada (`objetivo_tema_ativos.parquet`) | 14.753 |

## 2. Por que não k-means (tentativa descartada)

Primeiro tentamos agrupar os vetores com k-means, k de 4 a 15, com a regra fixada antes de ver o resultado: ARI médio ≥ 0,90 em 10 bootstraps de contas. **Nenhum k passou** (ARI médio de 0,53 a 0,71). O motivo: por baixo das variações de escrita há só cerca de 30 objetivos-base, e com 4 a 15 grupos cada rodada os junta de um jeito diferente. Os grupos só ficam estáveis com k perto de 40 (ARI 0,91), o que apenas separa os objetivos-base. Por isso a família passou a ser definida por uma régua do grupo (opção 2), e o embedding faz o encaixe dos textos na régua.

## 3. A régua (decisão do grupo)

| família | objetivos-base |
|---|---|
| Saúde física | baixar o colesterol; controlar a pressão; parar de sentir dor nas costas; meu médico mandou eu me mexer; cuidar da saúde, tô sedentário há anos; stay healthy |
| Corpo / peso | perder peso; definir o corpo; secar a barriga; emagrecer e me sentir bem no espelho; ficar em forma de novo; quero perder uns 10kg; lose weight; get fit |
| Desempenho | correr mais rápido; subir de nível no pedal; evoluir na corrida; baixar meu tempo nos 10k; treinar com planilha de verdade; melhorar meu pace |
| Social | treinar com o pessoal do trabalho; treinar junto com meu namorado; achar uma galera pra correr; ter companhia pra treinar; fazer parte de um grupo; minha amiga me chamou pra gente treinar junto |
| Mente / bem-estar | ter mais disposição no dia a dia; dormir melhor; ter um momento só meu; cuidar da saúde mental; desligar a cabeça do trabalho; sair um pouco do celular; aliviar a ansiedade; feel better |
| Evento com prazo | quem só escreveu o evento: "preciso estar pronto(a) pra/pro ..." (tolerando erro de digitação) e "run a half marathon" |

Ambíguos decididos pelo usuário em 02/12/2026: "ter mais disposição no dia a dia" e "dormir melhor" → Mente / bem-estar; "ficar em forma de novo" e "get fit" → Corpo / peso; só evento → 6ª família.

## 4. Encaixe e acerto

Cada texto é comparado (cosseno entre embeddings) com os objetivos-base das 5 famílias de motivação e herda a família do mais parecido. A família Evento não entra na comparação: assim, em "definir o corpo até a festa da firma", o pedaço do evento não puxa o texto.

**Gabarito automático:** textos cuja forma-base (sem acento, emoji e a parte do evento) é igual a um objetivo da régua. Cobre 3.802 textos e 9.650 das 10.312 contas.

| medida | valor |
|---|---|
| acerto por conta, encaixe por embedding (sem o "só evento") | **99,9%** |
| acerto por conta, tudo | 99,9% |
| contas erradas no gabarito | 11 |

Erros (todos são textos com objetivo + evento, em que o evento puxou para outra família):

| texto | gabarito | encaixe | contas |
|---|---|---|---|
| a viagem com as amigas é 28 de fevereiro, perder peso 💪🏃 | Corpo / peso | Social | 1 |
| aliviar a ansiedade até uma prova de 10k em meados de agosto | Mente / bem-estar | Desempenho | 1 |
| aliviar a ansiedade. tenho minha meia maratona daqui uns 3 meses 🚴 | Mente / bem-estar | Social | 1 |
| cuidar da saúde mental. tenho a apresentação pros investidores daqui uns 3 meses | Mente / bem-estar | Saúde física | 1 |
| definir o corpo até uma prova de 10k em março 😩 | Corpo / peso | Desempenho | 1 |
| meu médico mandou eu me mexer até a viagem com as amigas dia 14/03 🙏 | Saúde física | Social | 1 |
| o casamento do meu melhor amigo é daqui uns 3 meses, aliviar a ansiedade | Mente / bem-estar | Saúde física | 1 |
| perder peso. tenho a viagem com as amigas 28 de dzeembro | Corpo / peso | Social | 1 |
| perder peso. tenho a viagem com as amigas daqui 5 semanas | Corpo / peso | Social | 1 |
| quero perder uns 6kg. tenho a viagem com as amigas dia 20/01 🥵🏃‍♀️ | Corpo / peso | Social | 1 |
| uma prova de 10k é daqui 20 semanas, definir o corpo | Corpo / peso | Desempenho | 1 |

**Fora do gabarito** (548 textos, 662 contas): erros de digitação e moldes que a forma-base não cobre. Amostra de 25 para conferir à mão (a validação formal é o passo 4):

| texto | família | objetivo-base mais parecido |
|---|---|---|
| ter mais disposição no dia ad ia até uma prova de 10k no começo de janeiro 😅 | Mente / bem-estar | ter mais disposição no dia a dia |
| um 5k é dia 17/03, subir de nível n opedal | Desempenho | subir de nível no pedal |
| treinar com planilha de vredade | Desempenho | treinar com planilha de verdade |
| aliviar a anisedade | Mente / bem-estar | aliviar a ansiedade |
| treinar junto comm eu namorado 🙏 | Social | treinar junto com meu namorado |
| evoluir n acorrida | Desempenho | evoluir na corrida |
| meu médico manduo eu me mexer | Saúde física | meu médico mandou eu me mexer |
| melhorra meu pace 🥵 | Desempenho | melhorar meu pace |
| o mochilão éd ia 14/06, treinar com o pessoal do trabalho | Social | treinar com o pessoal do trabalho |
| evoluir nac orrida | Desempenho | evoluir na corrida |
| fica rem forma de novo | Corpo / peso | ficar em forma de novo |
| cuidar da saúde, tô sednetário há anos 💪 | Saúde física | cuidar da saúde, tô sedentário há anos |
| a festa de fim de ano da firma é daqui 8 semanas, cuidar da saúde, tô sedentário há anos 😂 | Saúde física | cuidar da saúde, tô sedentário há anos |
| evoluir na corirda. tenho a viagem com as amigas dia 18/07 😩 | Social | minha amiga me chamou pra gente treinar junto |
| emagrecer e me senitr bem no espelho 😅 | Corpo / peso | emagrecer e me sentir bem no espelho |
| emagrecer e me snetir bem no espelho 🥵😂 | Corpo / peso | emagrecer e me sentir bem no espelho |
| melohrar meu pace | Desempenho | melhorar meu pace |
| baixar oc olesterol | Saúde física | baixar o colesterol |
| parar de sentir dorn as costas | Saúde física | parar de sentir dor nas costas |
| dorimr melhor | Mente / bem-estar | dormir melhor |
| fazer aprte de um grupo | Social | fazer parte de um grupo |
| parra de sentir dor nas costas | Saúde física | parar de sentir dor nas costas |
| meu medioc mandou eu me mexer | Saúde física | meu médico mandou eu me mexer |
| melhoarr meu pace. tenho a maratona daqui uns 3 meses ❤️ | Desempenho | melhorar meu pace |
| ter maisd isposição no dia a dia até minha formatura daqui 12 semanas | Mente / bem-estar | ter mais disposição no dia a dia |

**Limiar de "não classificado": não aplicado.** O e5 dá cossenos altos para quase tudo (menor similaridade ao objetivo-base escolhido: 0,831), então um corte fixo não separa "parecido" de "não parecido". Os 15 textos menos parecidos com a régua, para conferir:

| texto | família | objetivo-base | cosseno |
|---|---|---|---|
| definir o cropo até o mochilão dia 27/05 | Saúde física | baixar o colesterol | 0,831 |
| definir oc orpo | Corpo / peso | definir o corpo | 0,846 |
| definir o ocrpo | Corpo / peso | definir o corpo | 0,854 |
| o réveillon é em meados de dezembro, definir o corpo ✨ | Corpo / peso | definir o corpo | 0,855 |
| o casamento do meu melhor amigo é no começo de janeiro, definir o corpo | Corpo / peso | definir o corpo | 0,861 |
| definir o cropo 😩😩 | Corpo / peso | definir o corpo | 0,863 |
| uma prova de 10k é em meados de agosto, definir o corpo | Corpo / peso | definir o corpo | 0,864 |
| um 5k é 21 de junho, definir o corpo 🥵🔥 | Corpo / peso | definir o corpo | 0,864 |
| minha meia maratona é 28 de dezembro, definir o corpo 🚴 | Corpo / peso | definir o corpo | 0,865 |
| o réveillon é daqui 22 semanas, definir o corpo 💪 | Corpo / peso | definir o corpo | 0,865 |
| a viagem com as amigas é no fim de junho, definir o corpo | Corpo / peso | definir o corpo | 0,865 |
| definir o corpo até a viagem pro nordeste em meados de julho 🔥🏃 | Corpo / peso | definir o corpo | 0,865 |
| meu casamento é 10 de julho, aliviar a ansiedade | Mente / bem-estar | aliviar a ansiedade | 0,866 |
| a festa de fim de ano da firma é em meados de fevereiro, definir o corpo | Corpo / peso | definir o corpo | 0,866 |
| definir o cropo 😩 | Corpo / peso | definir o corpo | 0,867 |

## 5. Famílias

| família | contas | % das com texto | com evento |
|---|---|---|---|
| Saúde física | 2.211 | 21,4% | 7,6% |
| Corpo / peso | 1.885 | 18,3% | 44,0% |
| Desempenho | 1.798 | 17,4% | 47,0% |
| Social | 1.698 | 16,5% | 6,8% |
| Mente / bem-estar | 1.973 | 19,1% | 6,5% |
| Evento com prazo | 747 | 7,2% | 100,0% |

<details><summary>Contas por objetivo-base</summary>

| família | objetivo-base | contas |
|---|---|---|
| Corpo / peso | quero perder uns 10kg | 358 |
| Corpo / peso | definir o corpo | 311 |
| Corpo / peso | ficar em forma de novo | 299 |
| Corpo / peso | emagrecer e me sentir bem no espelho | 290 |
| Corpo / peso | secar a barriga | 280 |
| Corpo / peso | perder peso | 268 |
| Corpo / peso | lose weight | 47 |
| Corpo / peso | get fit | 32 |
| Desempenho | correr mais rápido | 324 |
| Desempenho | subir de nível no pedal | 324 |
| Desempenho | evoluir na corrida | 305 |
| Desempenho | baixar meu tempo nos 10k | 288 |
| Desempenho | treinar com planilha de verdade | 286 |
| Desempenho | melhorar meu pace | 271 |
| Evento com prazo | (só evento) | 747 |
| Mente / bem-estar | ter mais disposição no dia a dia | 408 |
| Mente / bem-estar | dormir melhor | 271 |
| Mente / bem-estar | ter um momento só meu | 264 |
| Mente / bem-estar | cuidar da saúde mental | 255 |
| Mente / bem-estar | desligar a cabeça do trabalho | 252 |
| Mente / bem-estar | sair um pouco do celular | 244 |
| Mente / bem-estar | aliviar a ansiedade | 234 |
| Mente / bem-estar | feel better | 45 |
| Saúde física | cuidar da saúde, tô sedentário há anos | 468 |
| Saúde física | baixar o colesterol | 443 |
| Saúde física | meu médico mandou eu me mexer | 426 |
| Saúde física | parar de sentir dor nas costas | 421 |
| Saúde física | controlar a pressão | 405 |
| Saúde física | stay healthy | 48 |
| Social | treinar com o pessoal do trabalho | 308 |
| Social | treinar junto com meu namorado | 291 |
| Social | achar uma galera pra correr | 289 |
| Social | ter companhia pra treinar | 278 |
| Social | minha amiga me chamou pra gente treinar junto | 268 |
| Social | fazer parte de um grupo | 264 |

</details>

## 6. Marca de evento com prazo (`objetivo_com_evento`)

Independente da família. O texto cita **prazo** (daqui, dia N, data, mês, meados, semanas, meses, dias, fim do ano) **ou** um **evento** (formatura, casamento, viagem, mochilão, aniversário, maratona, prova, granfondo, festa, convenção, apresentação, verão, férias, réveillon, desafio, pedal, 5k, evento da empresa), ou é "só evento".

Conferência à mão feita antes de fixar a regra: prazo sem nome de evento eram todos eventos (5k, desafio de 100 km, réveillon, "30 anos em julho"); evento sem prazo eram os do verão; "quero perder uns 10kg" e "baixar meu tempo nos 10k" sozinhos não são evento.

- Contas com evento: **2.834** de 10.312 com texto (27,5%).
- Por persona: Engajado com relógio 25,4%; Engajado no app 24,0%; Esfriando 36,3%; Parado (anual dormente) 37,2%.

## 7. Família × persona

Percentual de cada persona em cada família (colunas somam 100%); última coluna, a base toda.

| família | Engajado com relógio | Engajado no app | Esfriando | Parado (anual dormente) | base |
|---|---|---|---|---|---|
| Saúde física | 15,6% | 16,0% | 12,3% | 12,4% | 15,0% |
| Corpo / peso | 13,1% | 11,2% | 14,7% | 17,5% | 12,8% |
| Desempenho | 10,4% | 11,4% | 16,0% | 15,0% | 12,2% |
| Social | 12,2% | 11,6% | 10,5% | 10,3% | 11,5% |
| Mente / bem-estar | 14,6% | 14,8% | 9,3% | 9,1% | 13,4% |
| Evento com prazo | 4,6% | 4,4% | 6,7% | 8,0% | 5,1% |
| Sem texto | 29,5% | 30,6% | 30,5% | 27,8% | 30,1% |
| contas | 4.390 | 6.779 | 2.824 | 760 | 14.753 |

## 8. Limites

- A divisão em famílias é decisão do grupo (régua), não dos dados.
- O objetivo é escrito uma vez, no cadastro, e pode estar antigo; o prazo citado pode já ter passado.
- O gabarito automático só cobre textos de forma-base exata; a validação à mão é o passo 4.
- A base parece gerada a partir de poucos moldes de frase: o embedding aqui serve mais para absorver a escrita (digitação, emoji, inglês) do que para descobrir temas.
- Base: data room de 30/09/2026, que reproduz o case v1 (decisão 138).

---
Conferências: nenhum arquivo de `dados/brutos/` foi lido neste passo.
