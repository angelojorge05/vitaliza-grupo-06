# Busca de variáveis para o XGBoost de churn por persona (mensais)

Pedido de 12/12/2026. Base = decisão 61 (modelo A + família do objetivo + marca de evento + `meta_situacao` + `treinos_14d`). Treino 30/04 + 31/05; teste fora do tempo 30/06, usado uma vez no fim. Seleção só no treino: CV estratificada e agrupada por conta, 5 dobras × 3 repetições; entra a variável de maior Δ AUC se Δ ≥ 0,002 e positiva em ≥ 9 de 15 dobras (regra fixada antes de rodar). Parado (anual dormente) fica fora: 15 mensais.

Fora da busca por vazarem o desfecho: `renovacao_desligada` e `tem_cancelamento_web` (98% de saída); aparecem só na linha de sensibilidade. Também fora: `n_renovacoes` e `n_carencia` do painel, que só são contadas para quem já desligou ou religou a renovação automática (substituto de `renovacao_desligada`); no lugar, `n_renovacoes_ate_corte` e `n_carencia_ate_corte`, contadas para todos. Os componentes dos embeddings incluem os textos de quem saiu antes de 30/09 (o arquivo da decisão 54 só tinha os ativos em 30/09).

## Resumo

| persona | variáveis que entraram | AUC teste base → final | Δ AUC (IC 95%) | top 10% base → final | IC Δ top 10% | precisão no threshold | recall no threshold | AUC com sinais de saída (sensibilidade) |
|---|---|---|---|---|---|---|---|---|
| Engajado no app | nenhuma | 0,740 → **0,740** | 0,000 [0,000; 0,000] | 57,4% → **57,4%** | 0,0 a 0,0 p.p. | 35,8% → 35,8% | 56,5% → 56,5% | 0,772 |
| Engajado com relógio | nenhuma | 0,744 → **0,744** | 0,000 [0,000; 0,000] | 53,4% → **53,4%** | 0,0 a 0,0 p.p. | 36,0% → 36,0% | 61,6% → 61,6% | 0,774 |
| Esfriando | `obj_pc1` | 0,686 → **0,690** | 0,004 [-0,008; 0,016] | 61,3% → **66,1%** | -3,2 a 10,6 p.p. | 44,8% → 44,8% | 64,1% → 57,5% | 0,728 |

## Famílias (Δ AUC na CV do treino, contra a base)

| família | Engajado no app | Engajado com relógio | Esfriando |
|---|---|---|---|
| A · painel | 0,0007 (10/15) | -0,0013 (4/15) | -0,0132 (5/15) |
| B · branch do colega | -0,0015 (4/15) | -0,0001 (7/15) | -0,0017 (7/15) |
| C · embeddings do objetivo | -0,0036 (1/15) | -0,0063 (3/15) | 0,0032 (8/15) |
| D · combinações | -0,0015 (3/15) | 0,0001 (8/15) | -0,0056 (5/15) |

## Cada variável nas três personas (triagem: base + 1, Δ AUC na CV do treino; dobras positivas de 15)

| fam. | variável | Engajado no app | Engajado com relógio | Esfriando |
|---|---|---|---|---|
| C | `obj_pc1` | -0,0013 (6) | -0,0030 (4) | 0,0092 (12) ✔ |
| C | `obj_pc2` | -0,0019 (4) | -0,0013 (6) | 0,0036 (9) |
| C | `obj_pc5` | -0,0013 (4) | 0,0008 (10) | 0,0025 (9) |
| B | `seguidores_novos_90d` | -0,0005 (7) | 0,0022 (11) | -0,0002 (7) |
| A | `dias_ate_fim_periodo` | 0,0019 (12) | 0,0020 (11) | -0,0038 (6) |
| A | `n_tickets` | -0,0003 (9) | 0,0019 (12) | -0,0010 (4) |
| A | `n_carencia_ate_corte` | -0,0005 (7) | 0,0019 (11) | -0,0008 (6) |
| B | `poucos_dias_treino_90d` | constante | 0,0019 (11) | -0,0009 (7) |
| B | `chamado_cobranca_90d` | -0,0004 (7) | 0,0019 (11) | -0,0008 (6) |
| B | `chamado_cancelamento_90d` | -0,0005 (7) | 0,0019 (11) | -0,0008 (6) |
| B | `sofreu_reajuste` | -0,0005 (6) | 0,0019 (11) | -0,0021 (6) |
| C | `sem_embedding` | -0,0005 (7) | 0,0019 (11) | -0,0006 (7) |
| A | `dias_por_semana_nao_informado` | -0,0005 (7) | 0,0018 (10) | -0,0003 (7) |
| A | `pg_pct_recusa` | 0,0002 (8) | 0,0017 (11) | -0,0009 (6) |
| D | `razao_treinos_30d_90d` | -0,0008 (5) | 0,0017 (12) | -0,0015 (5) |
| A | `flag_email_repetido` | -0,0004 (7) | 0,0016 (9) | -0,0008 (6) |
| B | `pct_gps_falha_90d` | -0,0003 (6) | 0,0016 (10) | 0,0016 (10) |
| B | `chamado_pendente` | -0,0005 (7) | 0,0016 (11) | -0,0008 (6) |
| A | `minutos_30d` | -0,0005 (5) | 0,0015 (9) | -0,0050 (1) |
| A | `n_seguindo` | -0,0004 (7) | 0,0015 (11) | 0,0011 (8) |
| B | `seguidos_que_sairam_90d` | -0,0005 (6) | 0,0014 (9) | -0,0006 (6) |
| A | `treinos_60d` | -0,0000 (7) | 0,0013 (11) | -0,0028 (4) |
| A | `n_renovacoes_ate_corte` | -0,0010 (4) | 0,0013 (9) | -0,0011 (7) |
| D | `razao_sessoes_mes_3m` | -0,0008 (7) | 0,0013 (12) | -0,0034 (6) |
| B | `chamado_tecnico_90d` | -0,0005 (7) | 0,0011 (10) | -0,0008 (6) |
| A | `dias_ativos_mes` | -0,0007 (6) | 0,0010 (10) | -0,0013 (5) |
| A | `treinos_30d` | -0,0005 (7) | 0,0009 (9) | -0,0018 (6) |
| A | `ticket_categoria_principal` | -0,0008 (6) | 0,0009 (9) | -0,0010 (6) |
| B | `irregularidade_90d` | -0,0008 (4) | 0,0009 (9) | -0,0028 (5) |
| A | `km_90d` | -0,0016 (4) | 0,0008 (10) | -0,0032 (6) |
| A | `sessoes_app_mes` | -0,0006 (7) | 0,0008 (9) | -0,0022 (7) |
| A | `dias_semana_declarado` | -0,0002 (7) | 0,0006 (8) | -0,0022 (6) |
| A | `pg_valor_medio` | -0,0010 (4) | 0,0006 (8) | 0,0003 (9) |
| A | `pg_metodo_principal` | -0,0013 (5) | 0,0000 (8) | 0,0006 (9) |
| A | `idade` | -0,0012 (5) | 0,0005 (8) | -0,0028 (8) |
| A | `sexo` | -0,0014 (3) | 0,0005 (8) | -0,0010 (10) |
| D | `razao_min_treino_30d_90d` | -0,0014 (4) | 0,0005 (9) | -0,0018 (7) |
| A | `minutos_mes` | -0,0016 (4) | 0,0004 (11) | -0,0009 (8) |
| C | `obj_pc3` | -0,0003 (5) | -0,0011 (6) | -0,0038 (5) |
| D | `gap_dias_semana` | -0,0015 (4) | -0,0005 (6) | -0,0031 (6) |
| A | `uf` | -0,0014 (6) | -0,0006 (7) | -0,0026 (4) |
| C | `obj_pc4` | -0,0009 (6) | -0,0006 (9) | -0,0024 (6) |

✔ = entrou no modelo final da persona.

## Engajado no app

Mensais: 9.783 de 20.133 linhas da persona; treino 6.598 (1.369 saídas); teste 3.185 (575 saídas, 18,1%). XGBoost da base: 200 árvores, profundidade 2, taxa 0,05; do final: 200 árvores, profundidade 2, taxa 0,05.

**Seleção para a frente** (Δ contra o conjunto do passo anterior):

| passo | variável | Δ AUC CV | dobras + | AUC CV | decisão |
|---|---|---|---|---|---|
| 1 | `dias_ate_fim_periodo` | 0,0019 | 12/15 | 0,7457 | para |

**O que mais pesa no modelo final** (queda de AUC ao embaralhar no teste):

| variável | queda de AUC |
|---|---|
| `tenure_dias` | 0,035 |
| `meta_situacao` | 0,023 |
| `recencia_dias` | 0,021 |
| `tendencia` | 0,019 |
| `sistema` | 0,017 |
| `pct_ar_livre` | 0,016 |
| `familia` | 0,013 |
| `n_posts_90d` | 0,010 |
| `treinos_14d` | 0,007 |
| `treinos_90d` | 0,002 |
| `sessoes_app_3m` | 0,001 |
| `minutos_por_treino_90d` | 0,001 |

## Engajado com relógio

Mensais: 6.253 de 12.803 linhas da persona; treino 4.214 (857 saídas); teste 2.039 (372 saídas, 18,2%). XGBoost da base: 200 árvores, profundidade 2, taxa 0,05; do final: 200 árvores, profundidade 2, taxa 0,05.

**Seleção para a frente** (Δ contra o conjunto do passo anterior):

| passo | variável | Δ AUC CV | dobras + | AUC CV | decisão |
|---|---|---|---|---|---|
| 1 | `razao_treinos_30d_90d` | 0,0017 | 12/15 | 0,7212 | para |

**O que mais pesa no modelo final** (queda de AUC ao embaralhar no teste):

| variável | queda de AUC |
|---|---|
| `tenure_dias` | 0,031 |
| `meta_situacao` | 0,023 |
| `treinos_14d` | 0,021 |
| `n_posts_90d` | 0,017 |
| `recencia_dias` | 0,017 |
| `pct_ar_livre` | 0,015 |
| `familia` | 0,014 |
| `canal_aquisicao` | 0,008 |
| `tendencia` | 0,008 |
| `n_tickets_90d` | 0,006 |
| `treinos_90d` | 0,006 |
| `sistema` | 0,002 |

## Esfriando

Mensais: 1.933 de 7.197 linhas da persona; treino 1.314 (386 saídas); teste 619 (181 saídas, 29,2%). XGBoost da base: 200 árvores, profundidade 2, taxa 0,05; do final: 200 árvores, profundidade 2, taxa 0,05.

**Seleção para a frente** (Δ contra o conjunto do passo anterior):

| passo | variável | Δ AUC CV | dobras + | AUC CV | decisão |
|---|---|---|---|---|---|
| 1 | `obj_pc1` | 0,0092 | 12/15 | 0,7057 | entra |
| 2 | `obj_pc2` | 0,0008 | 9/15 | 0,7065 | para |

**O que mais pesa no modelo final** (queda de AUC ao embaralhar no teste):

| variável | queda de AUC |
|---|---|
| `canal_aquisicao` | 0,027 |
| `obj_pc1` (nova) | 0,026 |
| `tenure_dias` | 0,024 |
| `sistema` | 0,019 |
| `pct_ar_livre` | 0,012 |
| `recencia_dias` | 0,011 |
| `n_posts_90d` | 0,008 |
| `sessoes_app_3m` | 0,008 |
| `n_modalidades_90d` | 0,002 |
| `minutos_por_treino_90d` | 0,002 |
| `nivel_declarado` | 0,002 |
| `n_seguidores` | 0,001 |

## Limites

- Um único teste fora do tempo (30/06); no Esfriando, 619 linhas: diferenças pequenas não se distinguem de zero.
- A busca usa a configuração do XGBoost escolhida na base; o modelo final escolhe a sua de novo, na mesma grade.
- Os componentes dos embeddings resumem 27% da variação do texto; `meta_situacao` usa as regras do colega, sem revisão manual.
- A linha de sensibilidade mostra o teto com sinais quase iguais ao desfecho; não serve para agir antes da saída.

---
Conferências: `base_assinantes_painel_rotulado.parquet` inalterado; `segmentos_ampliada_30set.parquet` inalterado; `objetivo_familia_contas.parquet` inalterado; `features_novas_cortes.parquet` inalterado; `features_candidatas_cortes.parquet` inalterado.