# A intenção do onboarding muda a segmentação? (passo 6, ativos em 30/09/2026)

> **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Gerado por `src/segmentacao_com_objetivo.py`. Só leitura; a segmentação de referência (`segmentos_ampliada_30set.parquet`, decisões 45 a 47) não foi alterada.

## Resposta

Pela regra fixada antes de rodar (ARI com a referência ≥ 0,90 = não muda), a família do objetivo + a marca de evento **não muda a clusterização**: ARI **0,965** com a referência, **1,4%** das contas mudam de grupo; estabilidade do modelo com objetivo: ARI K-fold 0,996, bootstrap 0,988.

## 1. Contas

| passo | antes | depois | observação |
|---|---|---|---|
| ativos em 30/09 (base master) | 64.948 | 14.753 | `ativo_no_corte` |
| + família e marca de evento (objetivo_tema_ativos, passo 3) | 14.753 | 14.753 | junção 1:1 por `user_id`; nenhuma conta sem família |
| ativos em 30/06 (base_assinantes) + família (objetivo_familia_contas) | 14.059 | 14.059 | junções 1:1; todas com família |

A referência foi reproduzida antes (mesmas 10 variáveis, k = 4): grupo idêntico nas 14.753 contas.

## 2. O que entrou

- As 10 numéricas da referência: `minutos_por_treino_90d`, `recencia_dias`, `tendencia`, `n_modalidades_90d`, `pct_relogio_90d`, `sessoes_app_3m`, `n_seguidores`, `n_posts_90d`, `dias_desde_cadastro`, `dias_semana`.
- `familia` (7 categorias: as 5 da régua, Evento com prazo e Sem texto) e `evento` (sim/não, marca do passo 3; sem texto = não).
- Mesmo tratamento das categóricas da segmentação: dummy padronizada × 1/√m, ou seja, cada variável do objetivo pesa o mesmo que uma numérica (2 de 12 variáveis).

| família | contas |
|---|---|
| Sem texto | 4.441 |
| Saúde física | 2.211 |
| Mente / bem-estar | 1.973 |
| Corpo / peso | 1.885 |
| Desempenho | 1.798 |
| Social | 1.698 |
| Evento com prazo | 747 |

## 3. Escolha de k

Com o objetivo:

| k | silhueta | Calinski-Harabasz | Davies-Bouldin | ARI bootstrap | menor grupo % |
|---|---|---|---|---|---|
| 2 | 0,388 | 3.227 | 1,170 | 0,965 | 8,0 |
| 3 | 0,171 | 2.916 | 1,889 | 0,838 | 6,9 |
| 4 | 0,176 | 2.706 | 1,796 | 0,987 | 5,2 |
| 5 | 0,179 | 2.507 | 1,708 | 0,921 | 5,1 |
| 6 | 0,186 | 2.400 | 1,607 | 0,741 | 5,1 |
| 7 | 0,179 | 2.306 | 1,587 | 0,844 | 5,1 |
| 8 | 0,165 | 2.203 | 1,573 | 0,805 | 5,0 |
| 9 | 0,157 | 2.108 | 1,602 | 0,778 | 5,0 |
| 10 | 0,145 | 1.998 | 1,659 | 0,858 | 4,6 |

Referência (sem o objetivo, `segmentacao_ampliada_escolha_k.csv`):

| k | silhueta | Calinski-Harabasz | Davies-Bouldin | ARI bootstrap |
|---|---|---|---|---|
| 2 | 0,435 | 4.036 | 1,029 | 0,965 |
| 3 | 0,213 | 3.792 | 1,630 | 0,940 |
| 4 | 0,222 | 3.627 | 1,521 | 0,985 |
| 5 | 0,233 | 3.425 | 1,418 | 0,946 |
| 6 | 0,230 | 3.318 | 1,419 | 0,830 |
| 7 | 0,201 | 3.198 | 1,394 | 0,764 |
| 8 | 0,205 | 3.100 | 1,436 | 0,893 |
| 9 | 0,198 | 2.993 | 1,464 | 0,945 |
| 10 | 0,195 | 2.848 | 1,465 | 0,733 |

Entre os k estáveis, a maior silhueta fica em **k = 2**, como já acontecia na referência sem o objetivo (silhueta 0,435). Na decisão 41 esse k foi descartado porque só separa ativo de parado; o cruzamento abaixo mostra o mesmo, sem nada do objetivo (ARI com a referência 0,132). Pelo mesmo critério da referência, fica k = 4. Em todos os k, silhueta e Calinski-Harabasz pioram com o objetivo.

| persona | 1 | 2 |
|---|---|---|
| Engajado com relógio | 4390 | 0 |
| Engajado no app | 6779 | 0 |
| Esfriando | 2404 | 420 |
| Parado (anual dormente) | 0 | 760 |

## 4. k = 4 com o objetivo × referência

| medida | valor |
|---|---|
| ARI com a referência | 0,965 |
| contas que mudam de grupo (rótulos casados pela maior sobreposição) | 201 (1,4%) |
| ARI K-fold (5 partes) | 0,996 |
| ARI bootstrap (50) | 0,988 (p5 0,979) |
| ARI sementes (20) | 0,751 (mín 0,099) |

Cruzamento (linhas = persona da referência; colunas = grupo com objetivo, nomeado pela persona com que mais se sobrepõe):

| persona | Engajado com relógio | Engajado no app | Esfriando | Parado (anual dormente) |
|---|---|---|---|---|
| Engajado com relógio | 4359 | 0 | 31 | 0 |
| Engajado no app | 0 | 6734 | 45 | 0 |
| Esfriando | 43 | 82 | 2699 | 0 |
| Parado (anual dormente) | 0 | 0 | 0 | 760 |

## 5. Quanto cada variável pesa nos grupos com objetivo

Permutação: a variável é embaralhada e as contas reclassificadas; retirada: o K-means é refeito sem ela (ruído de base, refazendo sem retirar nada: 1 − ARI máx 0,000).

| variável | % mudam (permutação) | 1 − ARI (retirada) | efeito |
|---|---|---|---|
| `pct_relogio_90d` | 34,4 | 0,805 | 0,779 (η²) |
| `sessoes_app_3m` | 14,3 | 0,484 | 0,724 (η²) |
| `n_modalidades_90d` | 12,6 | 0,467 | 0,728 (η²) |
| `minutos_por_treino_90d` | 5,9 | 0,430 | 0,936 (η²) |
| `n_posts_90d` | 4,7 | 0,480 | 0,176 (η²) |
| `tendencia` | 3,9 | 0,117 | 0,081 (η²) |
| `recencia_dias` | 3,5 | 0,097 | 0,749 (η²) |
| `dias_semana` | 1,8 | 0,036 | 0,027 (η²) |
| `n_seguidores` | 1,8 | 0,039 | 0,022 (η²) |
| `evento` | 1,1 | 0,034 | 0,128 (V de Cramér) |
| `dias_desde_cadastro` | 1,1 | 0,028 | 0,019 (η²) |
| `familia` | 0,2 | 0,006 | 0,081 (V de Cramér) |

## 6. Família do objetivo dentro de cada grupo (% das contas do grupo)

Referência:

| persona | Corpo / peso | Desempenho | Evento com prazo | Mente / bem-estar | Saúde física | Sem texto | Social |
|---|---|---|---|---|---|---|---|
| Engajado com relógio | 13,1 | 10,4 | 4,6 | 14,6 | 15,6 | 29,5 | 12,2 |
| Engajado no app | 11,2 | 11,4 | 4,4 | 14,8 | 16,0 | 30,6 | 11,6 |
| Esfriando | 14,7 | 16,0 | 6,7 | 9,3 | 12,3 | 30,5 | 10,5 |
| Parado (anual dormente) | 17,5 | 15,0 | 8,0 | 9,1 | 12,4 | 27,8 | 10,3 |

Com objetivo:

| grupo_obj | Corpo / peso | Desempenho | Evento com prazo | Mente / bem-estar | Saúde física | Sem texto | Social |
|---|---|---|---|---|---|---|---|
| Engajado com relógio | 12,8 | 10,2 | 4,4 | 14,7 | 15,7 | 29,9 | 12,2 |
| Engajado no app | 11,0 | 11,3 | 4,2 | 15,0 | 16,0 | 30,9 | 11,7 |
| Esfriando | 15,7 | 16,8 | 7,5 | 8,5 | 12,0 | 29,2 | 10,3 |
| Parado (anual dormente) | 17,5 | 15,0 | 8,0 | 9,1 | 12,4 | 27,8 | 10,3 |

## 7. Saída em 60 dias (ativos de 30/06 classificados pelo centro mais próximo)

| grupo | referência: contas | referência: saída | com objetivo: contas | com objetivo: saída |
|---|---|---|---|---|
| Engajado no app | 6.597 | 9,9% | 6.621 | 9,9% |
| Engajado com relógio | 4.219 | 10,6% | 4.240 | 10,7% |
| Esfriando | 2.490 | 18,4% | 2.445 | 18,3% |
| Parado (anual dormente) | 753 | 16,1% | 753 | 16,1% |

## 8. Sensibilidade: objetivo sem o peso 1/√m (não decide)

Cada dummy do objetivo pesa como uma numérica (a família passa a pesar 7, o evento 2, contra 10 numéricas). ARI com a referência **0,073**, 57,0% mudam de grupo, ARI bootstrap 0,688 (20 reamostragens).

Cruzamento (linhas = persona da referência; colunas = grupo da sensibilidade):

| persona | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Engajado com relógio | 1297 | 0 | 787 | 2306 |
| Engajado no app | 2071 | 0 | 1130 | 3578 |
| Esfriando | 858 | 33 | 711 | 1222 |
| Parado (anual dormente) | 0 | 759 | 1 | 0 |

Família dentro de cada grupo da sensibilidade (%):

| grupo | Corpo / peso | Desempenho | Evento com prazo | Mente / bem-estar | Saúde física | Sem texto | Social |
|---|---|---|---|---|---|---|---|
| 1 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 100,0 | 0,0 |
| 2 | 17,6 | 14,9 | 7,6 | 9,3 | 12,9 | 27,1 | 10,6 |
| 3 | 29,2 | 29,8 | 26,1 | 4,7 | 6,0 | 0,0 | 4,1 |
| 4 | 13,8 | 12,6 | 0,0 | 25,0 | 27,4 | 0,0 | 21,2 |

## 9. Limites

- A família vem da régua do grupo (decisão 55); o passo 4 (validação à mão) não foi feito.
- Base: data room de 30/09/2026, que reproduz o case v1 (decisão 138).
- A sensibilidade sem peso dá ao objetivo um peso escolhido por nós; serve só para ver se, forçando, a intenção cria grupos próprios.
- ARI por sementes (0,751, mín 0,099) usa um só início (n_init = 1): alguns inícios caem num mínimo ruim. O modelo usa 20 inícios, e K-fold e bootstrap (que também reajustam) ficam acima de 0,97.

---
Conferências: `base_master.parquet` inalterado; `segmentos_ampliada_30set.parquet` inalterado; `usuarios.csv` inalterado; `atividades_limpa_v2.parquet` inalterado; `objetivo_tema_ativos.parquet` inalterado; `objetivo_familia_contas.parquet` inalterado; `base_assinantes_2026-06-30.parquet` inalterado.