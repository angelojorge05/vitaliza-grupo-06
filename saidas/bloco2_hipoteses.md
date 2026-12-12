# Bloco 2 · Uso fino, rede social e suporte

Código: `src/08_features_bloco2.py` (variáveis e cruzamentos) e
`src/07_ganho_bloco1.py bloco2 | bloco2_selecao` (ganho no modelo).

Limite: cruzamentos apontam suspeitos, não provam causa.

## Resumo

| Hipótese | Explica a subida de 2026? | Ajuda a prever a saída? |
|---|---|---|
| **H5 · Uso fino** | Não dá para testar (ver abaixo) | **Sim**: `treinos_14d` é a melhor variável nova |
| H6 · Rede social | Não: posts por assinante estáveis | Pouco: `posts_90d` e companhia de treino |
| **H7 · Suporte** | Não no geral, mas **achou um incidente**: falha de GPS no Android em mai–jun/2026 | Não: nenhum ganho no modelo |

## Mudou em 2026?

Comparo jul–set/2025 com jul–set/2026. São os únicos meses em que as três fontes existem nos dois
anos.

| Por assinante ativo | jul–set/2025 | jul–set/2026 |
|---|---|---|
| Posts por 100 | 54,0 | 53,0 |
| Chamados por 1.000 | 16,2 | 17,4 |
| Chamados de cancelamento por 1.000 | 3,6 | 3,7 |

- **H5 não é testável com os dados disponíveis.**
  - `atividades.parquet` só cobre 2026.
  - `uso_mensal` muda de medição em 2026: em jan passa de ~14 mil para ~41 mil linhas/mês, porque
    entram contas de pouca atividade.
  - Em mar, as sessões por dia ativo caem de 3,0 para 1,6 de uma vez, igual em todos os sistemas e
    versões do app. Por isso as sessões por assinante (15,3 → 9,9) não indicam queda real de uso.
  - Para o modelo isso não é problema: as janelas das três fotos ficam todas depois de mar/26.
- **H6 e H7 no geral:** sem mudança. A rede social e o suporte não explicam a subida.

## O incidente de GPS (mai–jun/2026)

- Os chamados técnicos saltaram de ~1,5 para **25 por 1.000 assinantes** em maio e para 21 em
  junho. Os textos falam em "GPS parou de funcionar no meu android", "distância zerada" e "não grava
  meu percurso desde a atualização".
- Em `atividades.parquet`, `gps_ok = False` aparece **só em mai–jun/2026, só em treinos gravados
  pelo app e só no Android**: 15,7% dos treinos do app no Android falharam. Antes e depois, a falha
  é zero, e treinos de Garmin, Apple Health e iOS não foram afetados.
- Entre quem treina principalmente ao ar livre, os assinantes afetados na foto de 31/05 saíram mais
  em jun–jul: **17,8% contra 12,2%**. Dentro do próprio Android, 16,1% contra 13,0%.
- O efeito passou: na foto de 31/07 os afetados não saíram mais que os outros (8–10% contra
  10,9%).
- Leitura: o incidente não explica a subida de jan–abr, que veio antes dele. É um suspeito
  plausível para parte das saídas de jun–jul. Dá para fazer uma ação pontual: contatar quem foi
  afetado.

## Cruzamentos nas fotos (churn em 60 dias, 31/05 e 31/07)

| Variável | Achado |
|---|---|
| `treinos_14d` | 0–1 treino nos últimos 14 dias: 18,6% e 19,1%. Com 6 ou mais: 9,5% e 5,4% |
| `semanas_paradas_8s` | 5–8 semanas paradas: 18,1% e 18,8%. Com 0–1: 9,4% e 6,3% |
| `poucos_dias_treino_90d` | Menos de 4 dias de treino em 90 dias: 18,3% e 21,6%, contra 11,2% e 8,7% |
| `queda_minutos_4s` | Queda forte de minutos nas últimas 4 semanas: 17,3% e 14,3% |
| `pct_treinos_companhia_90d` | Treina com companhia: cerca de 8%, contra 12,4% e 10,7%. Só ~8% dos assinantes |
| Seguidores, seguindo, contágio | Diferenças pequenas, dentro do intervalo de confiança |
| `chamado_cobranca_90d` | 25,4% (31/05) e 13,7% (31/07). Grupo pequeno (118 e 146) |
| `chamado_cancelamento_90d` | 16,8% e 18,9%. Grupo pequeno (143 e 201) |

## Ganho no modelo

Referência: o modelo atual de `src/03`, já com `momento_renovacao`. Treino na foto de 31/05 e teste
na de 31/07. O IC de 95% vem de bootstrap pareado.

**Bloco inteiro (18 variáveis), sem `renov_desligada`**

| Modelo | AUC | Saídas no top 1.500 |
|---|---|---|
| Logística | 0,894 → 0,903 (+0,009 [+0,006; +0,013]) | +23 [+3; +50] |
| MLP | 0,898 → 0,900 (+0,001, não significativo) | +13 (não significativo) |
| Boosting | 0,903 → **0,911** (+0,008 [+0,004; +0,011]) | **+42** [+23; +66] |

Por grupo, no boosting: rede social +0,004, uso fino +0,002 e suporte −0,001. Por variável, a
melhor é `treinos_14d`: +0,003 no boosting e +0,009 na logística.

**Seleção enxuta (5 variáveis)**: `treinos_14d`, `queda_minutos_4s`, `semanas_paradas_8s`,
`posts_90d` e `pct_treinos_companhia_90d`. Ficam de fora o suporte, que não teve ganho, e
`curtidas`, que pode conter curtidas recebidas depois da foto.

| Modelo | AUC sem `renov_desligada` | Com `renov_desligada` |
|---|---|---|
| Logística | 0,894 → **0,905** (+0,011; +38 saídas no top) | 0,917 → **0,923** |
| MLP | 0,898 → 0,898 (sem ganho) | 0,910 → 0,914 |
| Boosting | 0,903 → 0,908 (+0,005; +16 saídas no top) | 0,917 → 0,920 |

## Leitura e recomendação

1. **O ganho é modesto e vem do uso recente.** O modelo já tinha uso em média de 3 meses e dias
   desde o último treino. As últimas duas semanas acrescentam um pouco. A rede social acrescenta
   menos ainda, e o suporte nada.
2. **A rede neural, que pontua a lista em `src/03`, não ganha nada com o Bloco 2.** Com a seleção,
   a logística (0,923) e o boosting (0,920) passam a MLP (0,914). Vale decidir se a lista de 30/09
   deve ser pontuada pela logística, que também é a mais fácil de explicar ao conselho.
3. Se a MLP continuar, não vale incluir o Bloco 2 nela. Se o modelo mudar para logística ou
   boosting, incluir a seleção enxuta.
**Aplicado em 08/12/2026:** `src/03` passou a pontuar com a regressão logística e a usar a
seleção enxuta em todos os modelos.
- Teste de 31/07: AUC 0,923, com captura de 62% das saídas nos 10% de maior risco e de 76% nos
  20% de maior risco. Antes, com a MLP, eram 61% e 73%.
- O top 1.500 de 30/09 trocou 348 nomes. A correlação de Spearman com o ranking anterior é 0,91.
- A lista agora está em `saidas/risco_60d_30set.csv`; o arquivo antigo `risco_60d_30set_mlp.csv`
  foi removido.
- A recomendação e o resultado em reais do uplift não mudaram.
- O deck foi atualizado: "regressão logística", AUC 0,92, 62% e 76%.

4. **O incidente de GPS é um achado de negócio, não de modelo:** a lista de afetados no Android
   pode receber um contato de desculpas e reconquista.

## Arquivos

- `dados/processados/features_bloco2.parquet`: 18 variáveis × 42.887 linhas (chave
  `assinatura_id` + `data_foto`)
- `saidas/bloco2_mensal_uso_posts_chamados.csv`: série mensal por assinante ativo
- `saidas/bloco2_cruzamentos_fotos.csv`: churn em 60 dias por faixa de cada variável, com IC de 95%
- `saidas/bloco2_ganho_modelo.csv`, `bloco2_ganho_por_variavel.csv`,
  `bloco2_selecao_ganho_modelo.csv`, `bloco2_selecao_ganho_por_variavel.csv`
