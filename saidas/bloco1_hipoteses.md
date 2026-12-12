# Bloco 1 · Por que o churn subiu em 2026

Código: `src/06_features_hipoteses.py`. Série mensal reconstruída de `eventos_assinatura.csv` com a
regra do enunciado (perdas no mês ÷ ativos no início do mês). Confere com o enunciado: jan/25 com
8.540 ativos, abr/26 com 1.154 perdas sobre 14.237 (8,1%), média de 5,62% em 2025 e de 6,62% em
jan–set/2026.

Limite: cruzamentos e comparações no tempo apontam suspeitos, não provam causa.

## Resumo

| Hipótese | Veredito | Evidência principal |
|---|---|---|
| **H1 · Reajuste do mensal** | **Sustentada: principal suspeita** | Churn do mensal em mar–set: +2,1 p.p. acima do esperado pela sazonalidade de 2025; o anual não piorou |
| H2 · Cupom de influenciador | Sustentada, mas com efeito pequeno na subida | 57,7% saem na 1ª renovação anual contra 47,4% dos demais; são só 478 casos |
| H3 · Coorte e ciclo | Parcial | A onda de 1ªs renovações anuais existe (2,8× mais casos), mas a taxa ficou estável; a hipótese de "coorte de ano novo" foi derrubada |
| H4 · Perda involuntária | **Derrubada** como causa | Involuntária ficou em 0,43% → 0,46% ao mês; a voluntária subiu de 5,12% para 6,09% |
| H10 · Mix × taxa | **Taxa** | Da alta de +1,00 p.p., +0,89 vem de grupos que pioraram e +0,21 da mudança de composição |

## H1 · Reajuste do mensal (R$ 34,90 → R$ 39,90 em 01/03/2026)

Diferença-em-diferenças sazonal: compara jan–fev com mar–set em 2026 e desconta a mesma variação
de 2025.

| Plano | 2025 jan–fev | 2025 mar–set | 2026 jan–fev | 2026 mar–set |
|---|---|---|---|---|
| Mensal | 10,0% | 8,9% | 10,1% | **11,1%** |
| Anual | 2,0% | 2,6% | 3,8% | 3,2% |

- Antes do reajuste, o mensal de 2026 estava igual ao de 2025 (10,0% e 10,1%). Depois, ficou
  +2,1 p.p. acima do esperado. O anual, que não teve reajuste, melhorou no mesmo período.
- Mensais que entraram a R$ 34,90 tiveram churn de 11,2% em mar/26, **14,8% em abr** e 12,6% em
  mai. No mesmo recorte de 2025: 9,5%, 8,7% e 8,6%. O pior mês da série (abril) é do mensal: 932
  das 1.154 perdas, contra 438 em abr/25.
- A coorte de mensais de jan–fev/2026 sentiu o reajuste no 2º e no 3º mês de casa (15,7% e 16,1%,
  contra 9,5% e 10,2% em 2025). Quem já entrou a R$ 39,90 volta ao padrão de 2025 a partir do
  4º mês.
- O efeito se dissipa: em ago e set/26 o mensal ficou abaixo de 2025 (9,2% e 6,4%). Duas leituras
  possíveis, que este bloco não separa: quem era sensível a preço já saiu, ou a campanha de
  10/08 teve efeito. O uplift está em `saidas/uplift_campanha_pipeline_fe.md`.

## H2 · Cupom de influenciador (R$ 239,90 no 1º ano do anual)

| Grupo | n | Saiu na 1ª renovação | IC 95% |
|---|---|---|---|
| Entrou com cupom | 478 | **57,7%** | 53,3%–62,1% |
| Demais anuais | 4.686 | 47,4% | 45,9%–48,8% |

- São +10 p.p., com intervalos que não se sobrepõem, tanto em 2025 quanto em 2026. Para comparar,
  a saída na 2ª renovação é de 38,2%.
- Pesa pouco na subida: são só 1.360 assinaturas com cupom em toda a base.
- Ressalva: 351 anuais da janela começaram antes do log de pagamentos (02/07/2024). Para elas não
  dá para saber se houve cupom, e ficaram de fora.
- Nas fotos, quem tem cupom e renova nos próximos 60 dias sai mais (59,6% e 50,0%). A média das
  1ªs renovações anuais é de 49,6% a 49,9%, e os grupos são pequenos (57 e 72 pessoas).

## H3 · Coorte e ciclo

- **Onda de 1ªs renovações anuais.** Como a base anual cresceu em 2025, os assinantes anuais em
  mês de 1ª renovação passaram de 1.312 (jan–set/25) para 3.611 (jan–set/26). A taxa de saída
  nessa renovação ficou estável, perto de 47%. Sozinha, essa onda soma cerca de +0,7 p.p. ao
  churn. Ela explica o pico de jan/26 (242 perdas na 1ª renovação contra 28 em jan/25).
- Essa onda é compensada pela menor fatia de mensais novos na base (−0,5 p.p.). Ver H10.
- **Coorte de ano novo: derrubada.** Em 2025, mensais que começaram em jan–fev saíram *menos* que
  os de outros meses em todos os meses de casa. Em 2026 saíram mais, e no 2º e 3º mês de casa, o
  que coincide com o reajuste (H1). Nas fotos, `coorte_jan_fev` aparece com churn menor, mas
  isso se confunde com o plano.

## H4 · Perda involuntária (cobrança recusada)

| | Voluntária | Involuntária | Chargeback/reembolso |
|---|---|---|---|
| Média mensal 2025 | 5,12% | 0,43% | 0,07% |
| Média mensal jan–set/2026 | **6,09%** | 0,46% | 0,07% |

- Toda a subida é voluntária. A involuntária pesa mais no site (13% das perdas) que na loja
  (4–5%).
- Mesmo sem explicar a subida, `recusas_90d` ajuda a prever: 22% de saída com uma recusa, contra
  10–12% sem recusa. São só cerca de 250 pessoas por foto.

## H10 · Mix × taxa (jan–set/2025 → jan–set/2026)

Segmentos: plano × canal (loja/site) × fase (mensal até 3 meses, 4–12 meses e 13+ meses; anual na
1ª renovação, na 2ª ou posterior e fora do mês de renovação).

- Churn de 5,61% → 6,61% (+1,00 p.p.): **efeito taxa +0,89**, efeito mix +0,21 e interação −0,10.
- A piora de taxa está toda no **mensal com até 12 meses de casa**, na loja e no site:
  - loja, até 3 meses: 8,4% → 11,3%;
  - loja, 4–12 meses: 9,9% → 11,8%;
  - site, até 3 meses: 9,8% → 14,0%;
  - site, 4–12 meses: 10,9% → 12,7%.
- Com a base de 2025 inteira como referência, o resultado é o mesmo: taxa +0,98, mix +0,10.

## Variáveis novas para o modelo

Ficam em `dados/processados/features_bloco1.parquet`, uma linha por assinante e foto (42.887),
com chave `assinatura_id` + `data_foto`, e se juntam a `base_assinantes_fotos.parquet`.

| Variável | Churn 60d na foto de 31/05 (31/07) | Observação |
|---|---|---|
| `momento_renovacao` | 1ª renovação anual em 60d: 49,6% (49,9%); anual sem renovação: 0,1% | A mais forte; organiza o plano anual |
| `mensal_pre_reajuste` | Entre mensais: 19,5% contra 23,9% | Confundida com tempo de casa; usar junto com `tempo_casa_meses` |
| `recusas_90d` | 1+: 22,6% (21,7%) contra 11,9% (10,2%) | Grupo pequeno |
| `entrou_com_cupom`, `cupom_renova_60d` | Cupom em 60d: 59,6% (50,0%) | Grupo pequeno |
| `cupom_sem_info` | 6,5% (5,5%) | Na prática, marca assinaturas antigas, de antes de 07/2024 |
| `coorte_jan_fev` | 10,4% (5,6%) contra 12,5% (11,7%) | Confundida com o plano |
| `n_cobrancas_aprovadas` | Pico em 4–6 cobranças: 25,9% (17,9%) | Truncada antes de 07/2024 |
| `chargeback_estorno_hist` | Quase ninguém ativo tem (0 a 2 pessoas) | **Descartar** |

## Ganho no modelo (`src/07_ganho_bloco1.py`)

Mesmo setup de `src/03`: treino na foto de 31/05 (14.102 assinantes, 12,1% saíram), teste na de
31/07 (14.032, 10,5%) e top 1.500, que é o teto de WhatsApp. As diferenças vêm com IC de 95% por
bootstrap pareado no teste, com 300 reamostragens.

| Modelo (sem `renov_desligada`) | AUC atual → com Bloco 1 | Saídas no top 1.500 |
|---|---|---|
| Regressão logística | 0,873 → **0,894** (+0,021 [+0,017; +0,025]) | 702 → **791** (+89 [+63; +114]) |
| Rede neural (MLP) | 0,886 → **0,898** (+0,012 [+0,008; +0,015]) | 797 → **831** (+34 [+14; +51]) |
| Boosting | 0,903 → 0,903 (0,000 [−0,002; +0,002]) | 825 → 829 (+4, não significativo) |

Com `renov_desligada` o padrão se repete: logística +0,023, MLP +0,011 e boosting sem ganho.
A MLP varia um pouco conforme a ordem das colunas, porque a ordem muda os pesos iniciais. Os
números acima vêm da rodada atual de `src/07` (o CSV salvo).

**Leitura**
- **Todo o ganho vem de `momento_renovacao`.** Sozinha, ela leva a logística de 0,873 para
  0,894. Cada uma das outras sete variáveis muda a AUC em menos de 0,001, nos dois modelos.
- `momento_renovacao` não traz informação nova. Ela cruza o plano com os dias até a renovação,
  e as duas coisas o modelo já tinha. O boosting aprende esse cruzamento sozinho, e por isso não
  ganha nada. Para a logística e para a MLP, deixar o cruzamento pronto ajuda: a logística quase
  alcança o boosting e continua lida como regras.
- **Cupom, reajuste, coorte e recusas explicam a subida de 2026, mas não ajudam a prever quem
  sai depois de 30/09.** O choque do reajuste já passou: o mensal de set/26 está abaixo de 2025.
  O cupom e as recusas atingem poucas pessoas. E boa parte do sinal dessas variáveis já está em
  tempo de casa, plano e canal.

**Recomendação:** incluir `momento_renovacao` em `src/03` (logística e MLP) e deixar as demais
variáveis do Bloco 1 fora do modelo, usando-as só no diagnóstico. O boosting continua sendo o
melhor modelo em AUC, com ou sem o Bloco 1.

**Aplicado em 08/12/2026:** `momento_renovacao` entrou em `src/03`, e 03, 04 e 05 rodaram de novo.
- No teste de 31/07, a MLP foi de AUC 0,899 para 0,910 e as saídas captadas no top 1.500, de 60,0%
  para 62,4%.
- Os 10% de maior risco passaram a concentrar 61% das saídas (antes, 59%), e os 20% de maior
  risco, 73% (antes, 70%).
- O top 1.500 de 30/09 trocou 259 assinantes. O ranking anterior e o novo têm correlação de
  Spearman de 0,85.
- A recomendação por persona e o resultado em reais do uplift não mudaram. Mudaram só as faixas
  de risco em `uplift_por_segmento.csv`.

## Arquivos

- `saidas/bloco1_churn_mensal_segmentos.csv`: série mensal por plano × canal × fase
- `saidas/bloco1_h1_reajuste.csv`, `bloco1_h2_cupom.csv`, `bloco1_h3_fases.csv`,
  `bloco1_h3_coorte_jan_fev.csv`, `bloco1_h4_tipo_perda.csv`, `bloco1_h10_mix_taxa.csv`
- `saidas/bloco1_cruzamentos_fotos.csv`: churn_60d por variável nova, com IC de 95%
