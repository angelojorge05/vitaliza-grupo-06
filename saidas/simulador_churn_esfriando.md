# Simulador de churn · rede neural na persona Esfriando

> **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Gerado por `src/simulador_churn_esfriando.py`. Treino em 30/04 + 31/05, teste fora do tempo em 30/06.

## 1. Contas

| passo | linhas |
|---|---|
| painel rotulado, sem contas de teste | 42.280 |
| só Esfriando (3 cortes) | 7.197 |
| + família do objetivo (m:1) | 7.197 |
| só mensais (opção 1) | 1.933 |
| treino (30/04 + 31/05) | 1.314 linhas · 386 saídas (29,38%) · 1.185 contas |
| teste (30/06) | 619 linhas · 181 saídas (29,24%) |

## 2. Por que só os mensais

Na primeira rodada, com todo o Esfriando (mensal + anual), a rede deu AUC 0,952 no teste; quase tudo vinha do calendário do anual (permutação: `janela_anual` −0,343 de AUC, `mensal` −0,188; recência −0,007). AUC por plano: anual 0,987, mensal 0,641. O anual só sai quando o período vence:

| grupo | treino: contas | treino: saída | teste: contas | teste: saída |
|---|---|---|---|---|
| anual fora da janela | 2.802 | 0,18% | 1.540 | 0,06% |
| anual na janela | 591 | 83,08% | 331 | 83,08% |
| mensal | 1.314 | 29,38% | 619 | 29,24% |

Decisão do usuário (opção 1): a rede só nos mensais, onde o comportamento decide; o anual entra no simulador como regra de calendário (taxa do treino).

## 3. Variáveis

- Comportamento e conta (modelo A): `treinos_90d`, `minutos_por_treino_90d`, `recencia_dias`, `tendencia`, `pct_ar_livre`, `n_modalidades_90d`, `pct_relogio_90d`, `sessoes_app_3m`, `n_seguidores`, `n_posts_90d`, `n_tickets_90d`, `pg_recusas_90d`, `tenure_dias`, `pg_estornos`.
- Binária: `evento` (objetivo cita prazo/evento). Plano e janela do anual ficam fora: a rede só vê mensais.
- Categóricas (one-hot): `canal_cobranca`, `sistema`, `relogio_conectado`, `canal_aquisicao`, `nivel_declarado`, `familia`.
- Pré-processamento ajustado só no treino: teto no p99, log nas contagens, padronização (z).

## 4. Rede escolhida (validação cruzada em 5 dobras agrupadas por conta, só no treino)

| camadas ocultas | alpha (L2) | AUC na CV |
|---|---|---|
| (8,) | 0,00 | 0,655 |
| (8,) | 0,01 | 0,654 |
| (8,) | 0,10 | 0,659 |
| (8,) | 1,00 | 0,664 |
| (16,) | 0,00 | 0,648 |
| (16,) | 0,01 | 0,645 |
| (16,) | 0,10 | 0,644 |
| (16,) | 1,00 | 0,679 |
| (32,) | 0,00 | 0,649 |
| (32,) | 0,01 | 0,648 |
| (32,) | 0,10 | 0,653 |
| (32,) | 1,00 | 0,674 |
| (16, 8) | 0,00 | 0,625 |
| (16, 8) | 0,01 | 0,617 |
| (16, 8) | 0,10 | 0,633 |
| (16, 8) | 1,00 | 0,644 |

Regra: a menor rede a até 0,005 da melhor AUC, com o maior alpha. Escolhida: **(16,)**, alpha 1,000, ReLU, Adam, 400 épocas. Threshold = maior F1 fora da dobra no treino: **0,259**.

## 5. Métricas no teste (30/06)

| métrica | rede neural | logística (régua) |
|---|---|---|
| AUC | 0,651 | 0,651 |
| threshold (escolhido no treino) | 0,259 | 0,262 |
| precisão | 39,27% | 39,47% |
| recall | 59,67% | 66,30% |
| F1 | 0,474 | 0,495 |
| 10% de maior risco: contas | 62 | 62 |
| 10% de maior risco: precisão | 64,52% | 62,90% |
| 10% de maior risco: recall | 22,10% | 21,55% |
| 10% de maior risco: lift sobre a média | 2,21× | 2,15× |

Taxa média de saída no teste: 29,24%. AUC da rede com 5 sementes diferentes: 0,651 a 0,670.

**Matriz de confusão da rede (teste):**

|  | previsto: sai | previsto: fica |
|---|---|---|
| saiu de fato | 108 | 73 |
| ficou de fato | 167 | 271 |

## 6. O que mais pesa na rede (permutação no teste, queda de AUC)

| variável | queda de AUC |
|---|---|
| `recencia_dias` | 0,029 |
| `sistema` | 0,022 |
| `pct_ar_livre` | 0,017 |
| `canal_aquisicao` | 0,015 |
| `tenure_dias` | 0,015 |
| `n_posts_90d` | 0,009 |
| `n_seguidores` | 0,007 |
| `pct_relogio_90d` | 0,007 |
| `relogio_conectado` | 0,006 |
| `evento` | 0,006 |
| `treinos_90d` | 0,005 |
| `pg_estornos` | 0,000 |
| `sessoes_app_3m` | -0,000 |
| `canal_cobranca` | -0,001 |
| `minutos_por_treino_90d` | -0,002 |
| `pg_recusas_90d` | -0,004 |
| `tendencia` | -0,005 |
| `n_modalidades_90d` | -0,006 |
| `n_tickets_90d` | -0,006 |
| `nivel_declarado` | -0,008 |
| `familia` | -0,011 |

## 7. O que o modelo traz para o negócio

- Dentro do Esfriando, todo mundo já está esfriando; mesmo assim o modelo ordena: nos 10% de maior risco, **64,52%** saem, 2,2× a média do grupo (29,24%), e esses 10% pegam 22,10% de todas as saídas.
- No threshold do treino (0,259) o modelo marca 275 contas: acerta 108 das 181 saídas e erra 167 que ficariam. O threshold certo depende do custo do contato e do teto de WhatsApp (o simulador mostra a troca).
- Leitura com cuidado: a campanha de 10/08 não mostrou efeito maior em quem tem mais risco; o modelo diz **quem** tende a sair, não **quem** responde ao contato.

## 8. Limites

- Base: data room de 30/09/2026, que reproduz o case v1 (decisão 138). Uma conta aparece em mais de um corte do treino (CV agrupada por conta).
- A família do objetivo vem da régua do grupo (decisão 55), sem a validação à mão do passo 4.
- Conferência: a conta da rede refeita à mão (como no simulador) bate com o scikit-learn (maior diferença 0.0e+00).

---
Conferências: `base_assinantes_painel_rotulado.parquet` inalterado; `segmentos_ampliada_30set.parquet` inalterado; `objetivo_familia_contas.parquet` inalterado.