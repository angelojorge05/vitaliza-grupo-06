# Três assinantes reais classificados pelo modelo do grupo

> Item obrigatório do Board Deck (Slide 4 ou anexo). Foto de **30/09/2026**, score de saída em 60 dias da regressão logística (`src/03`), personas de `src/02`. O corte é o do Slide 4: os 1.500 de maior risco, teto do WhatsApp. Gerado por `src/13_tres_clientes.py`.

**Como foram escolhidos** (regra fixa, sem escolher a dedo): um assinante para cada decisão do deck.
1. **Dentro do corte e contatado:** `s_053923`, o mesmo assinante de teste do briefing da GenAI.
2. **Dentro do corte e excluído:** o anual adormecido do top 1.500 com o score mediano desse grupo (595 adormecidos no top).
3. **Fora do corte:** o mensal de persona ativa com o maior score abaixo do corte, o primeiro que fica de fora (5.383 mensais ativos estão fora do corte).

|  | Cliente 1 | Cliente 2 | Cliente 3 |
|---|---|---|---|
| Linha em `assinaturas.csv` | 28362 | 21128 | 32356 |
| `assinatura_id` | `s_053923` | `s_038597` | `s_062813` |
| Persona (Slide 2) | Treina pelo app | Anual adormecido | Novato em aquecimento |
| Plano · pagamento | mensal · web_cartao | anual · google_play | mensal · web_cartao |
| **Score de saída em 60 dias** | **0,273** | **0,958** | **0,227** |
| Posição no ranking (de 14.753) | 1.203 | 438 | 1.501 |
| **Dentro do corte?** (score ≥ 0,227, top 1.500) | **Sim** | **Sim** | **Não** |
| Tempo de casa (meses) | 4,2 | 10,6 | 0,2 |
| Dias até a renovação | 25 | 41 | 24 |
| Renovação desligada | não | sim | não |
| Dias ativos no mês · treinos em 14 dias | 7,0 · 2 | 1,3 · 1 | 1,0 · 4 |
| Semanas paradas (de 8) · dias desde o último treino | 2 · 7 | 5 · 9 | 7 · 3 |
| Objetivo declarado · situação da meta | estética · passou há até 90 dias | performance · passou há mais de 90 dias | sem texto útil · sem meta com data |

## O que a Vitaliza faz com cada um

1. `s_053923` (Treina pelo app, score 0,273): **Contatar.** WhatsApp com o desconto de 30% por 3 meses (R$ 27,93) e plano personalizado, gerado pelo app com o briefing da GenAI, variante `proxima_meta`; também recebe o desafio por push e e-mail. Custo: R$ 0,40 de canal + até R$ 35,91 de desconto se ficar e resgatar.
2. `s_038597` (Anual adormecido, score 0,958): **Não contatar.** O modelo põe no topo (e ele já desligou a renovação: o modelo também lê quem já decidiu, como diz o Slide 6), mas a regra do deck exclui o anual adormecido: na campanha de agosto, quem recebeu mensagem desligou mais a renovação (11,6% contra 3,9%). Fica na lista de exclusão e é acompanhado na leitura das renovações de out. a dez. (Slide 6).
3. `s_062813` (Novato em aquecimento, score 0,227): **Só o desafio por push e e-mail** (custo quase zero). Fica fora do WhatsApp porque o corte do Slide 4 é o top 1.500 do score e ele é o 1.501º. Se o grupo mantiver esse corte, ele ficou de fora porque o Conselho aceitou esse risco, e não porque o modelo errou. Mas o teto não acabou: ver a leitura abaixo.

## Leitura

- O score sozinho não decide. O cliente 2 tem score mais alto do que o cliente 1, mas fica de fora pela regra do anual adormecido. É o grupo "não acordar" do passo a passo.
- O corte não é o ponto em que o modelo deixa de ver risco: o cliente 3 tem risco parecido com o do cliente 1 e fica fora só pela posição no ranking. Ele ainda recebe o desafio, que quase não custa.
- **Ponto para a D2:** dos 1.500 do corte, 595 são anuais adormecidos (excluídos) e 10% dos mensais ativos vão para o controle. O WhatsApp é usado em 777 envios, e sobram 723 do teto. Descer o corte até completar o teto com mensais ativos incluiria o cliente 3. É uma escolha do grupo: mais alcance, com precisão menor e mais custo de cupom.
- Qualquer um dos três pode cair no grupo de controle de 10%, sorteado. Nesse caso, não recebe nada.
- Não sabemos se eles saíram: a análise não usa nada depois de 30/09. O acerto do modelo foi medido no teste de 31/07 (64% das saídas nos 10% de maior risco).

**Falta:** a captura de tela da mensagem que o app da Tecnologia gerar para o cliente 1, com o segmento e o score que entraram no prompt (Slide 5 ou anexo).
