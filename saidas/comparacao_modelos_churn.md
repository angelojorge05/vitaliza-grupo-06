# Cinco modelos de churn por persona (mensais)

> **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Gerado por `src/comparar_modelos_churn.py`. Treino em 30/04 + 31/05, teste fora do tempo em 30/06; mesmo desenho do simulador do Esfriando (decisão 59).

## Resumo

- **Engajado no app:** maior AUC no teste = Random forest (0,728); maior AUC na validação do treino = XGBoost (0,735). Diferença de AUC contra a logística sem distinguir de zero em: Árvore de decisão.
- **Esfriando:** maior AUC no teste = XGBoost (0,682); maior AUC na validação do treino = Random forest (0,691). Diferença de AUC contra a logística sem distinguir de zero em: Árvore de decisão, Random forest, Rede neural (MLP).

## 1. Contas

| persona | painel | na persona (3 cortes) | só mensais | treino | teste |
|---|---|---|---|---|---|
| Engajado no app | 42.280 | 20.133 | 9.783 | 6.598 (1.369 saídas, 20,75%; 3.731 contas) | 3.185 (575 saídas, 18,05%) |
| Esfriando | 42.280 | 7.197 | 1.933 | 1.314 (386 saídas, 29,38%; 1.185 contas) | 619 (181 saídas, 29,24%) |

Por que só mensais: o anual fora da janela de vencimento quase não sai (0,0% a 0,2% no teste, em todas as personas) e o da janela sai por calendário; com ele junto, a AUC mede o calendário (decisão 59).

## 2. Engajado no app (mensais)

| modelo | configuração escolhida | AUC CV (treino) | AUC teste (IC 95%) | Δ AUC vs logística (IC 95%) | threshold | precisão | recall | F1 | top 10%: precisão | top 10%: recall | top 10%: lift |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Árvore de decisão | profundidade 5, folha mín. 66 | 0,666 | **0,687** (0,661–0,711) | -0,012 (-0,035 a 0,010) | 0,170 | 27,35% | 68,70% | 0,391 | 44,44% | 28,52% | 2,46× |
| Regressão logística | C 0,01 | 0,713 | **0,699** (0,675–0,722) | — | 0,248 | 31,07% | 54,96% | 0,397 | 45,77% | 25,39% | 2,54× |
| Random forest | 300 árvores, profundidade 6, folha mín. 20 | 0,727 | **0,728** (0,703–0,751) | 0,029 (0,012 a 0,046) | 0,222 | 33,93% | 59,30% | 0,432 | 48,28% | 26,78% | 2,67× |
| XGBoost | 200 árvores, profundidade 2, taxa 0,05 | 0,735 | **0,727** (0,703–0,750) | 0,029 (0,014 a 0,043) | 0,212 | 30,74% | 63,30% | 0,414 | 51,72% | 28,70% | 2,87× |
| Rede neural (MLP) | camadas (16,), alpha 1,000 | 0,723 | **0,714** (0,691–0,737) | 0,016 (0,007 a 0,025) | 0,245 | 33,77% | 53,74% | 0,415 | 50,47% | 28,00% | 2,80× |

Taxa média de saída no teste: 18,05%; top 10% = 319 contas.

**Matrizes de confusão no teste** (VP = saiu e foi marcado; FN = saiu sem aviso; FP = marcado e ficou; VN = ficou e não foi marcado):

| modelo | VP | FN | FP | VN | marcados |
|---|---|---|---|---|---|
| Árvore de decisão | 395 | 180 | 1.049 | 1.561 | 1.444 |
| Regressão logística | 316 | 259 | 701 | 1.909 | 1.017 |
| Random forest | 341 | 234 | 664 | 1.946 | 1.005 |
| XGBoost | 364 | 211 | 820 | 1.790 | 1.184 |
| Rede neural (MLP) | 309 | 266 | 606 | 2.004 | 915 |

**O que mais pesa em XGBoost** (maior AUC na CV; queda de AUC ao embaralhar a variável no teste):

| variável | queda de AUC |
|---|---|
| `tenure_dias` | 0,043 |
| `recencia_dias` | 0,033 |
| `tendencia` | 0,025 |
| `pct_ar_livre` | 0,017 |
| `familia` | 0,015 |
| `sistema` | 0,013 |
| `evento` | 0,010 |
| `n_posts_90d` | 0,009 |
| `sessoes_app_3m` | 0,002 |
| `n_modalidades_90d` | 0,001 |

<details><summary>Validação cruzada de todas as configurações</summary>

**Árvore de decisão**

| configuração | AUC CV |
|---|---|
| profundidade 2, folha mín. 66 | 0,614 |
| profundidade 3, folha mín. 66 | 0,639 |
| profundidade 4, folha mín. 66 | 0,657 |
| profundidade 5, folha mín. 66 | 0,666 |
| profundidade 6, folha mín. 66 | 0,669 |
| profundidade 7, folha mín. 66 | 0,671 |

**Regressão logística**

| configuração | AUC CV |
|---|---|
| C 0,01 | 0,713 |
| C 0,10 | 0,714 |
| C 1,00 | 0,714 |

**Random forest**

| configuração | AUC CV |
|---|---|
| 300 árvores, profundidade 4, folha mín. 5 | 0,721 |
| 300 árvores, profundidade 4, folha mín. 20 | 0,720 |
| 300 árvores, profundidade 6, folha mín. 5 | 0,725 |
| 300 árvores, profundidade 6, folha mín. 20 | 0,727 |
| 300 árvores, profundidade 8, folha mín. 5 | 0,728 |
| 300 árvores, profundidade 8, folha mín. 20 | 0,729 |
| 300 árvores, profundidade livre, folha mín. 5 | 0,727 |
| 300 árvores, profundidade livre, folha mín. 20 | 0,730 |

**XGBoost**

| configuração | AUC CV |
|---|---|
| 200 árvores, profundidade 2, taxa 0,05 | 0,735 |
| 200 árvores, profundidade 3, taxa 0,05 | 0,735 |
| 200 árvores, profundidade 4, taxa 0,05 | 0,732 |
| 400 árvores, profundidade 2, taxa 0,05 | 0,734 |
| 400 árvores, profundidade 3, taxa 0,05 | 0,730 |
| 400 árvores, profundidade 4, taxa 0,05 | 0,723 |

**Rede neural (MLP)**

| configuração | AUC CV |
|---|---|
| camadas (8,), alpha 0,001 | 0,689 |
| camadas (8,), alpha 0,010 | 0,689 |
| camadas (8,), alpha 0,100 | 0,697 |
| camadas (8,), alpha 1,000 | 0,718 |
| camadas (16,), alpha 0,001 | 0,683 |
| camadas (16,), alpha 0,010 | 0,681 |
| camadas (16,), alpha 0,100 | 0,697 |
| camadas (16,), alpha 1,000 | 0,723 |
| camadas (32,), alpha 0,001 | 0,643 |
| camadas (32,), alpha 0,010 | 0,645 |
| camadas (32,), alpha 0,100 | 0,672 |
| camadas (32,), alpha 1,000 | 0,720 |
| camadas (16, 8), alpha 0,001 | 0,648 |
| camadas (16, 8), alpha 0,010 | 0,647 |
| camadas (16, 8), alpha 0,100 | 0,665 |
| camadas (16, 8), alpha 1,000 | 0,714 |

</details>

## 3. Esfriando (mensais)

| modelo | configuração escolhida | AUC CV (treino) | AUC teste (IC 95%) | Δ AUC vs logística (IC 95%) | threshold | precisão | recall | F1 | top 10%: precisão | top 10%: recall | top 10%: lift |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Árvore de decisão | profundidade 4, folha mín. 13 | 0,645 | **0,643** (0,594–0,687) | -0,008 (-0,050 a 0,037) | 0,265 | 46,37% | 45,86% | 0,461 | 53,57% | 24,86% | 1,83× |
| Regressão logística | C 0,10 | 0,678 | **0,651** (0,602–0,700) | — | 0,262 | 39,47% | 66,30% | 0,495 | 62,90% | 21,55% | 2,15× |
| Random forest | 300 árvores, profundidade 8, folha mín. 5 | 0,691 | **0,681** (0,635–0,727) | 0,030 (-0,003 a 0,061) | 0,266 | 40,42% | 64,09% | 0,496 | 66,13% | 22,65% | 2,26× |
| XGBoost | 200 árvores, profundidade 2, taxa 0,05 | 0,685 | **0,682** (0,632–0,728) | 0,031 (0,003 a 0,060) | 0,241 | 38,77% | 69,61% | 0,498 | 64,52% | 22,10% | 2,21× |
| Rede neural (MLP) | camadas (16,), alpha 1,000 | 0,679 | **0,651** (0,600–0,701) | 0,001 (-0,032 a 0,035) | 0,259 | 39,27% | 59,67% | 0,474 | 64,52% | 22,10% | 2,21× |

Taxa média de saída no teste: 29,24%; top 10% = 62 contas.

**Matrizes de confusão no teste** (VP = saiu e foi marcado; FN = saiu sem aviso; FP = marcado e ficou; VN = ficou e não foi marcado):

| modelo | VP | FN | FP | VN | marcados |
|---|---|---|---|---|---|
| Árvore de decisão | 83 | 98 | 96 | 342 | 179 |
| Regressão logística | 120 | 61 | 184 | 254 | 304 |
| Random forest | 116 | 65 | 171 | 267 | 287 |
| XGBoost | 126 | 55 | 199 | 239 | 325 |
| Rede neural (MLP) | 108 | 73 | 167 | 271 | 275 |

**O que mais pesa em Random forest** (maior AUC na CV; queda de AUC ao embaralhar a variável no teste):

| variável | queda de AUC |
|---|---|
| `canal_aquisicao` | 0,029 |
| `pct_ar_livre` | 0,011 |
| `sistema` | 0,011 |
| `recencia_dias` | 0,009 |
| `n_posts_90d` | 0,007 |
| `sessoes_app_3m` | 0,007 |
| `tenure_dias` | 0,006 |
| `nivel_declarado` | 0,005 |
| `n_seguidores` | 0,003 |
| `canal_cobranca` | 0,003 |

<details><summary>Validação cruzada de todas as configurações</summary>

**Árvore de decisão**

| configuração | AUC CV |
|---|---|
| profundidade 2, folha mín. 13 | 0,613 |
| profundidade 3, folha mín. 13 | 0,633 |
| profundidade 4, folha mín. 13 | 0,645 |
| profundidade 5, folha mín. 13 | 0,629 |
| profundidade 6, folha mín. 13 | 0,626 |
| profundidade 7, folha mín. 13 | 0,625 |

**Regressão logística**

| configuração | AUC CV |
|---|---|
| C 0,01 | 0,672 |
| C 0,10 | 0,678 |
| C 1,00 | 0,678 |

**Random forest**

| configuração | AUC CV |
|---|---|
| 300 árvores, profundidade 4, folha mín. 5 | 0,681 |
| 300 árvores, profundidade 4, folha mín. 20 | 0,683 |
| 300 árvores, profundidade 6, folha mín. 5 | 0,687 |
| 300 árvores, profundidade 6, folha mín. 20 | 0,687 |
| 300 árvores, profundidade 8, folha mín. 5 | 0,691 |
| 300 árvores, profundidade 8, folha mín. 20 | 0,688 |
| 300 árvores, profundidade livre, folha mín. 5 | 0,693 |
| 300 árvores, profundidade livre, folha mín. 20 | 0,690 |

**XGBoost**

| configuração | AUC CV |
|---|---|
| 200 árvores, profundidade 2, taxa 0,05 | 0,685 |
| 200 árvores, profundidade 3, taxa 0,05 | 0,684 |
| 200 árvores, profundidade 4, taxa 0,05 | 0,684 |
| 400 árvores, profundidade 2, taxa 0,05 | 0,683 |
| 400 árvores, profundidade 3, taxa 0,05 | 0,681 |
| 400 árvores, profundidade 4, taxa 0,05 | 0,677 |

**Rede neural (MLP)**

| configuração | AUC CV |
|---|---|
| camadas (8,), alpha 0,001 | 0,655 |
| camadas (8,), alpha 0,010 | 0,654 |
| camadas (8,), alpha 0,100 | 0,659 |
| camadas (8,), alpha 1,000 | 0,664 |
| camadas (16,), alpha 0,001 | 0,648 |
| camadas (16,), alpha 0,010 | 0,645 |
| camadas (16,), alpha 0,100 | 0,644 |
| camadas (16,), alpha 1,000 | 0,679 |
| camadas (32,), alpha 0,001 | 0,649 |
| camadas (32,), alpha 0,010 | 0,648 |
| camadas (32,), alpha 0,100 | 0,653 |
| camadas (32,), alpha 1,000 | 0,674 |
| camadas (16, 8), alpha 0,001 | 0,625 |
| camadas (16, 8), alpha 0,010 | 0,617 |
| camadas (16, 8), alpha 0,100 | 0,633 |
| camadas (16, 8), alpha 1,000 | 0,644 |

</details>

## Limites

- Base: data room de 30/09/2026, que reproduz o case v1 (decisão 138). A mesma conta aparece nos dois cortes do treino (CV agrupada por conta).
- Hiperparâmetros numa grade pequena; a regra de simplicidade (a até 0,005 da melhor AUC na CV) foi fixada antes de rodar.
- AUC do teste com IC por bootstrap das linhas; diferenças pequenas entre modelos não se distinguem de zero.

---
Conferências: `base_assinantes_painel_rotulado.parquet` inalterado; `segmentos_ampliada_30set.parquet` inalterado; `objetivo_familia_contas.parquet` inalterado.