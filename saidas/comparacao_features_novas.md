# As variáveis novas do feature engineering melhoram os modelos de churn por persona?

Pedido de 12/12/2026. Variáveis novas recalculadas nos nossos cortes por `src/features_novas_cortes.py` (lógica do branch `feature-engineering-hipoteses`): `treinos_14d`, `semanas_paradas_8s`, `queda_minutos_4s`, `pct_treinos_companhia_90d`, `meta_situacao`. Fora: `momento_renovacao` (constante nos mensais), `recusas_90d` e `posts_90d` (já temos `pg_recusas_90d` e `n_posts_90d`), `objetivo_cat_regra` (já temos a família do objetivo e a marca de evento).

Desenho igual a `saidas/comparacao_modelos_churn.md`: só mensais; treino 30/04 + 31/05, teste fora do tempo 30/06; hiperparâmetros e threshold escolhidos de novo em cada versão, só no treino. Δ = (base + novas) − base no mesmo modelo, IC 95% por bootstrap pareado das linhas do teste (1.000 reamostragens).

## Engajado no app (mensais)

Treino 6.598 linhas (1.369 saídas); teste 3.185 linhas (575 saídas, 18,1%).

| modelo | AUC base | AUC + novas | Δ AUC (IC 95%) | top 10% base | top 10% + novas | Δ top 10% (IC 95%) | precisão no threshold | recall no threshold | F1 |
|---|---|---|---|---|---|---|---|---|---|
| Árvore de decisão | 0,687 | 0,686 | -0,001 [-0,021; 0,020] | 44,4% | 43,4% | -1,0 p.p. [-5,8; 3,2] | 27,4% → 28,7% | 68,7% → 58,8% | 0,391 → 0,385 |
| Regressão logística | 0,699 | 0,713 | 0,015 [0,003; 0,026] | 45,8% | 50,8% | 5,0 p.p. [0,6; 9,0] | 31,1% → 31,7% | 55,0% → 59,0% | 0,397 → 0,412 |
| Random forest | 0,728 | 0,734 | 0,006 [-0,001; 0,013] | 48,3% | 54,9% | 6,6 p.p. [1,3; 9,7] | 33,9% → 36,4% | 59,3% → 53,0% | 0,432 → 0,431 |
| XGBoost | 0,727 | 0,741 | 0,014 [0,007; 0,021] | 51,7% | 55,5% | 3,8 p.p. [0,8; 8,6] | 30,7% → 38,5% | 63,3% → 54,4% | 0,414 → 0,451 |
| Rede neural (MLP) | 0,714 | 0,725 | 0,011 [-0,001; 0,023] | 50,5% | 52,0% | 1,6 p.p. [-3,0; 6,0] | 33,8% → 35,0% | 53,7% → 51,7% | 0,415 → 0,417 |

**Variável por variável** (base + 1, configuração da base, refit no treino; Δ no teste, sem IC):

| modelo | variável | Δ AUC | Δ top 10% |
|---|---|---|---|
| Regressão logística | `treinos_14d` | 0,0115 | 2,5 p.p. |
| Regressão logística | `semanas_paradas_8s` | 0,0017 | 1,3 p.p. |
| Regressão logística | `queda_minutos_4s` | 0,0010 | 0,3 p.p. |
| Regressão logística | `pct_treinos_companhia_90d` | -0,0020 | 0,3 p.p. |
| Regressão logística | `meta_situacao` | 0,0070 | 3,8 p.p. |
| XGBoost | `treinos_14d` | 0,0043 | 2,2 p.p. |
| XGBoost | `semanas_paradas_8s` | 0,0003 | -0,3 p.p. |
| XGBoost | `queda_minutos_4s` | 0,0028 | 0,0 p.p. |
| XGBoost | `pct_treinos_companhia_90d` | 0,0014 | -0,6 p.p. |
| XGBoost | `meta_situacao` | 0,0124 | 6,0 p.p. |

**O que mais pesa em XGBoost com as novas** (queda de AUC ao embaralhar no teste):

| variável | queda de AUC |
|---|---|
| `tenure_dias` | 0,034 |
| `recencia_dias` | 0,023 |
| `meta_situacao` (nova) | 0,021 |
| `pct_ar_livre` | 0,016 |
| `sistema` | 0,013 |
| `familia` | 0,012 |
| `tendencia` | 0,011 |
| `n_posts_90d` | 0,010 |
| `treinos_14d` (nova) | 0,004 |
| `sessoes_app_3m` | 0,002 |

## Esfriando (mensais)

Treino 1.314 linhas (386 saídas); teste 619 linhas (181 saídas, 29,2%).

| modelo | AUC base | AUC + novas | Δ AUC (IC 95%) | top 10% base | top 10% + novas | Δ top 10% (IC 95%) | precisão no threshold | recall no threshold | F1 |
|---|---|---|---|---|---|---|---|---|---|
| Árvore de decisão | 0,643 | 0,600 | -0,043 [-0,084; 0,000] | 53,6% | 35,6% | -18,0 p.p. [-27,5; -9,6] | 46,4% → 35,2% | 45,9% → 69,1% | 0,461 → 0,466 |
| Regressão logística | 0,651 | 0,663 | 0,013 [-0,004; 0,029] | 62,9% | 59,7% | -3,2 p.p. [-9,7; 6,5] | 39,5% → 39,4% | 66,3% → 68,5% | 0,495 → 0,500 |
| Random forest | 0,681 | 0,676 | -0,005 [-0,022; 0,011] | 66,1% | 61,3% | -4,8 p.p. [-9,7; 4,8] | 40,4% → 40,9% | 64,1% → 66,9% | 0,496 → 0,507 |
| XGBoost | 0,682 | 0,690 | 0,008 [-0,006; 0,023] | 64,5% | 69,4% | 4,8 p.p. [-4,8; 10,0] | 38,8% → 47,9% | 69,6% → 57,5% | 0,498 → 0,523 |
| Rede neural (MLP) | 0,651 | 0,655 | 0,004 [-0,024; 0,030] | 64,5% | 69,4% | 4,8 p.p. [-6,7; 13,4] | 39,3% → 36,8% | 59,7% → 61,3% | 0,474 → 0,460 |

**Variável por variável** (base + 1, configuração da base, refit no treino; Δ no teste, sem IC):

| modelo | variável | Δ AUC | Δ top 10% |
|---|---|---|---|
| Regressão logística | `treinos_14d` | 0,0073 | 1,6 p.p. |
| Regressão logística | `semanas_paradas_8s` | 0,0001 | 0,0 p.p. |
| Regressão logística | `queda_minutos_4s` | 0,0055 | 1,6 p.p. |
| Regressão logística | `pct_treinos_companhia_90d` | 0,0016 | 0,0 p.p. |
| Regressão logística | `meta_situacao` | 0,0032 | -1,6 p.p. |
| XGBoost | `treinos_14d` | -0,0005 | -3,2 p.p. |
| XGBoost | `semanas_paradas_8s` | 0,0013 | -1,6 p.p. |
| XGBoost | `queda_minutos_4s` | 0,0002 | 0,0 p.p. |
| XGBoost | `pct_treinos_companhia_90d` | 0,0010 | 0,0 p.p. |
| XGBoost | `meta_situacao` | 0,0071 | 0,0 p.p. |

**O que mais pesa em XGBoost com as novas** (queda de AUC ao embaralhar no teste):

| variável | queda de AUC |
|---|---|
| `tenure_dias` | 0,032 |
| `canal_aquisicao` | 0,023 |
| `sistema` | 0,021 |
| `pct_ar_livre` | 0,013 |
| `sessoes_app_3m` | 0,010 |
| `recencia_dias` | 0,010 |
| `n_posts_90d` | 0,008 |
| `treinos_14d` (nova) | 0,005 |
| `meta_situacao` (nova) | 0,005 |
| `tendencia` | 0,005 |

## Limites

- Um único teste fora do tempo (30/06); diferenças pequenas não se distinguem de zero.
- A precisão no threshold depende do threshold escolhido no treino; a precisão nos 10% de maior risco compara listas do mesmo tamanho.
- `meta_situacao` usa as regras de texto do colega, sem revisão manual (o relatório dele pede revisão das categorias).

---
Conferências: `base_assinantes_painel_rotulado.parquet` inalterado; `segmentos_ampliada_30set.parquet` inalterado; `objetivo_familia_contas.parquet` inalterado; `features_novas_cortes.parquet` inalterado.