# Personas e rede neural de saída · Vitaliza · grupo 06

> **Atualização de 08/12/2026:** este relatório descreve a primeira versão do modelo, com a
> MLP pontuando a lista. Desde então, o modelo ganhou `momento_renovacao` (Bloco 1), cinco
> variáveis de uso recente e rede social (Bloco 2) e duas do onboarding: situação da meta com
> data e categoria do objetivo (Bloco 3). Com elas, a **regressão logística** passou a MLP e
> agora pontua a lista: no teste de 31/07, AUC 0,928 contra 0,922 da MLP e 0,926 do boosting,
> e os 10% de maior risco concentram 64% das saídas. A lista atual está em
> `risco_60d_30set.csv`. Os números das seções 3 e 4 abaixo são da versão original. Os atuais
> estão em `rede_neural_*.csv`, `bloco1_hipoteses.md`, `bloco2_hipoteses.md` e
> `bloco3_hipoteses.md`.

Data de corte: 30/09/2026. Código em `src/01_base_assinantes.py`, `src/02_personas.py` e
`src/03_rede_neural.py`. Decisões de limpeza em `decisoes.md`.

## 1. Base

| Foto | Assinantes pagantes ativos | Saíram em 60 dias | Taxa |
|---|---:|---:|---:|
| 31/05/2026 (treino) | 14.102 | 1.703 | 12,1% |
| 31/07/2026 (teste) | 14.032 | 1.469 | 10,5% |
| 30/09/2026 (corte) | 14.753 | ainda não se sabe | |

A foto de 30/09 bate com os 14.753 pagantes do enunciado. A situação de cada assinante em
cada data vem de `eventos_assinatura.csv`, com os horários das lojas convertidos de UTC.

**Achado de qualidade:** `uso_mensal.csv` só conta treinos registrados no app. Os treinos
sincronizados de Garmin e Apple Health ficam de fora, e cerca de 40% das contas têm relógio.
Usado sem correção, esse arquivo faz quem treina com relógio parecer inativo. Por isso,
treinos, minutos e dias ativos vêm de `atividades.parquet`, com o horário do Garmin
convertido de UTC.

## 2. Personas (k-means, k = 4, sem usar quem saiu)

Variáveis: tempo de casa, plano, canal (loja ou site), relógio, dias ativos, treinos,
minutos e sessões no app por mês (média de 3 meses), % de treino ao ar livre e tendência
de dias ativos. Escolhi k = 4 porque teve a maior silhouette entre 4 e 7 (0,20; ver
`personas_escolha_k.csv`). Uma silhouette baixa assim quer dizer que os grupos se tocam
nas bordas.

| Persona | Assinantes em 30/09 | % da base | Casa (mediana) | % anual | Dias ativos/mês | Sessões app/mês | % renovação desligada | Receita líq./mês | Saída 60d (histórico) | Resto | Dif. | Cobertura das saídas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anual adormecido | 2.808 | 19,0% | 11,4 m | 99% | 0,9 | 1,9 | 62% | R$ 62,7 mil | 17,6% | 9,9% | +7,7 pp | 28% |
| Novato em aquecimento | 2.433 | 16,5% | 1,1 m | 34% | 3,9 | 4,7 | 3% | R$ 75,2 mil | 13,8% | 10,8% | +3,0 pp | 18% |
| Treina com relógio | 3.634 | 24,6% | 10,8 m | 50% | 9,3 | 4,3 | 5% | R$ 104,2 mil | 9,2% | 12,0% | −2,8 pp | 21% |
| Treina pelo app | 5.878 | 39,8% | 10,6 m | 52% | 9,4 | 15,2 | 5% | R$ 167,8 mil | 8,9% | 12,9% | −4,0 pp | 32% |

"Saída 60d (histórico)" é a média das fotos de 31/05 e 31/07, com cada assinante
classificado pelos mesmos centróides. Idade média (47 a 48 anos) e % feminino (49% a 50%)
quase não mudam entre as personas, então não as diferenciam.

- **Anual adormecido:** paga o anual e quase não treina (último treino há 38 dias, na
  mediana). Seis em cada dez já desligaram a renovação automática. É a persona com mais
  risco. O plano anual adia a saída para a data de renovação.
- **Novato em aquecimento:** está no primeiro mês e o treino ainda está subindo. Dois terços
  estão no mensal.
- **Treina com relógio:** treina tanto quanto o grupo do app, mas abre o app três vezes
  menos, porque o treino entra pela sincronização do relógio.
- **Treina pelo app:** treina e abre o app com frequência. É o maior grupo e o que mais traz
  receita.

## 3. Rede neural

O modelo é uma MLP com duas camadas ocultas (32 e 16 neurônios, ReLU), regularização L2 e
parada antecipada.
- **Treino:** foto de 31/05; **teste:** foto de 31/07, que o modelo não viu.
- **Comparações:** regressão logística como referência e boosting de árvores.
- Idade e sexo ficam fora do modelo.

| Modelo | AUC | PR-AUC | Precisão nos 1.500 de maior risco | Saídas captadas nos 1.500 |
|---|---:|---:|---:|---:|
| Regressão logística | 0,892 | 0,680 | 56,4% | 57,6% |
| **Rede neural (MLP)** | **0,899** | **0,695** | **58,7%** | **60,0%** |
| Boosting (referência) | 0,918 | 0,724 | 61,1% | 62,4% |

Sem a variável "renovação desligada", a MLP cai para AUC 0,886 e capta 54% das saídas.

**Leitura honesta:** a rede neural ganha pouco da logística e perde do boosting. É o
resultado esperado em dados de tabela desse tamanho. Para a lista de contato, o boosting
erra menos.

### Por persona (teste, foto 31/07)

| Persona | Saída real | Risco médio previsto | AUC MLP | AUC logística | AUC boosting | Entre os 1.500 de maior risco | Saídas reais entre os 1.500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anual adormecido | 19,0% | 18,7% | 0,973 | 0,969 | 0,992 | 643 | 473 |
| Novato em aquecimento | 11,5% | 14,8% | 0,769 | 0,759 | 0,788 | 292 | 91 |
| Treina com relógio | 8,2% | 9,2% | 0,865 | 0,855 | 0,876 | 203 | 128 |
| Treina pelo app | 7,4% | 9,6% | 0,870 | 0,862 | 0,876 | 362 | 189 |

- **Anual adormecido:** a rede acerta quase sempre. Mas o que ela aprende é quase só
  calendário: anual com renovação nos próximos 60 dias e renovação desligada. Entre os
  adormecidos, quem renova em 60 dias tem risco previsto de 64%; quem não renova, 1%.
- **Novato em aquecimento:** é onde a rede acerta menos (AUC 0,77). Ela superestima o risco
  (14,8% previsto contra 11,5% real), e só 91 dos 292 novatos que entram nos 1.500 de maior
  risco saíram de fato. Os sinais de uso dos primeiros dias ainda não separam bem quem fica
  de quem sai.
- **Personas ativas:** o acerto é bom (AUC 0,87). O risco previsto fica um pouco acima do
  real (cerca de 2 pp).
- **Importância das variáveis:** dias até a renovação e renovação desligada dominam em todas
  as personas (`rede_neural_importancia_por_persona.csv`).
  - As variáveis de uso pesam pouco, depois de controlar pelo calendário de cobrança.
  - A própria persona não acrescenta nada ao modelo (importância 0), porque a informação
    dela já está nas variáveis.
- **Campanha de 10/08:** ela caiu na janela do teste, mas o modelo ordena bem tanto o grupo
  de controle (AUC 0,87) quanto os grupos contatados (0,88 a 0,90). Os 254 "fora da
  campanha" são assinantes que expiraram entre 31/07 e 10/08.

### Risco previsto em 30/09 (saída até 29/11), modelo retreinado em 31/05 + 31/07

| Persona | Assinantes | Risco médio | Saídas esperadas | Receita líq./mês | Receita em risco/mês | Entre os 1.500 de maior risco |
|---|---:|---:|---:|---:|---:|---:|
| Anual adormecido | 2.808 | 17,2% | 483 | R$ 62,7 mil | R$ 10,8 mil | 565 |
| Novato em aquecimento | 2.433 | 13,0% | 315 | R$ 75,2 mil | R$ 11,2 mil | 375 |
| Treina com relógio | 3.634 | 8,4% | 305 | R$ 104,2 mil | R$ 10,5 mil | 216 |
| Treina pelo app | 5.878 | 8,2% | 482 | R$ 167,8 mil | R$ 16,5 mil | 344 |

Gráfico: `rede_neural_matriz_valor_risco.png`. Lista por assinante: `risco_60d_30set.csv`
(desde 08/12/2026 pontuada pela regressão logística; a lista da MLP foi substituída).

O que a lista dos 1.500 de maior risco mostra:
- **49% já desligaram a renovação automática.**
  - No anual adormecido são 93%.
  - Para quem paga pela loja, a única janela de ação é o intervalo entre os dois avisos
    (renovação desligada e expiração).
- **Os novatos entram na lista por outro motivo:** só 12% deles desligaram a renovação. São
  mensais no primeiro ciclo, ainda a tempo de uma ação antes da decisão.

## 4. Limites

- **Risco não é efeito do contato.** O modelo diz quem vai sair, não quem fica se for
  contatado. Separar persuadíveis de perdidos exige o uplift da campanha de agosto
  (objetivo 6).
- **O risco vem quase todo do calendário de cobrança.** Um modelo que sabe só a data de
  renovação e o status da renovação automática já capta a maior parte do sinal. O ganho da
  rede neural está nos casos de borda.
- **O valor é a receita líquida mensal pelas premissas da seção 03 do enunciado.** Não inclui
  descontos de cupom de influenciador nem o preço antigo de R$ 34,90.
- **Textos e heatmaps ficaram de fora** (objetivo 5).
