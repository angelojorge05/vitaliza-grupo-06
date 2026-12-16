# Modelo final de saída em 60 dias (congelado para a API)

> Gerado por `src/13_modelo_final.py` (decisão 139). Base: data room de 30/09/2026, que reproduz o case v1. Threshold = score do assinante na posição 1.500 em 30/09 (teto de WhatsApp do case): **plano B do plano de finalização, a confirmar pelo grupo (D2)**. Para trocar, mude `TOP_N_CONTATO` em `config/parametros.py` e rode de novo.

## 1. Teste fora do tempo (corte de 30/06, rótulo de 01/07 a 29/08)

Precisão e recall no topo de 10,2% do teste (a mesma fração dos 1.500 de 30/09). Taxa de saída no teste: 11,9% de 14.059.

| modelo | AUC | PR-AUC | precisão | recall | VP | FP | FN | VN |
|---|---|---|---|---|---|---|---|---|
| Logística · treino 30/04 (sem sobreposição) | 0,879 | 0,640 | 58,9% | 50,3% | 842 | 588 | 833 | 11.796 |
| XGBoost · treino 30/04 (sem sobreposição) | 0,915 | 0,706 | 64,8% | 55,3% | 926 | 504 | 749 | 11.880 |
| Logística · treino 30/04 + 31/05 (desenho anterior) | 0,879 | 0,642 | 59,4% | 50,7% | 850 | 580 | 825 | 11.804 |

Leitura: o desenho anterior deixava o rótulo do treino de 31/05 (saídas até 30/07) entrar na janela do teste. A diferença entre as duas linhas da logística mede esse efeito. O **XGBoost é o congelado**: tem a maior AUC e a maior precisão no teste limpo, como na comparação por persona (decisão 60). A logística fica para ler a direção de cada variável.

## 2. Modelo congelado e threshold

- Treino final: cortes de 30/04, 31/05 e 30/06 (42.280 linhas); o último rótulo termina em 29/08, antes de 30/09.
- **Threshold: 0,2702** (score do 1.500º assinante em 30/09). Arquivo: `modelos/modelo_churn.joblib`.
- Com esse mesmo threshold numérico, o modelo do teste marca 1.754 de 14.059 no corte de 30/06, com precisão de 56,8% e recall de 59,5%.

## 3. Quem fica dentro do corte em 30/09 (segmentação de referência)

| persona | assinantes | dentro do corte | mensais dentro | score médio |
|---|---|---|---|---|
| Engajado com relógio | 4.390 | 301 | 248 | 0,103 |
| Engajado no app | 6.779 | 462 | 412 | 0,099 |
| Esfriando | 2.824 | 592 | 234 | 0,187 |
| Parado (anual dormente) | 760 | 145 | 3 | 0,167 |
| **Total** | 14.753 | 1.500 | 897 | 0,120 |

A ação por persona e plano (quem recebe desafio, cupom ou nada) está em `config/parametros.py` (`acao_do_plano`) e é aplicada pela API. O desafio vai para todos os Engajados, dentro ou fora do corte (decisão 143). O Parado e o Esfriando anual ficam fora do contato ativo mesmo dentro do corte (decisões 52 e 53).

## 4. O que mais pesa no score

Importância = participação no ganho do XGBoost; direção = sinal do coeficiente da logística (variáveis padronizadas).

| variável | importância | direção na logística |
|---|---|---|
| `renovacao_desligada` | 42,9% | mais risco |
| `mensal` | 21,0% | mais risco |
| `dias_ate_fim_periodo` | 9,2% | menos risco |
| `sistema_ios` | 3,2% | menos risco |
| `recencia_dias` | 3,1% | mais risco |
| `tenure_dias` | 2,5% | menos risco |
| `sistema_android` | 1,6% | menos risco |
| `treinos_90d` | 1,2% | menos risco |
| `n_posts_90d` | 1,0% | mais risco |
| `canal_aquisicao_influenciador` | 0,9% | menos risco |
| `canal_cobranca_app_store` | 0,9% | menos risco |
| `tendencia` | 0,8% | menos risco |

## 5. Limites

- A renovação desligada e os dias até o fim do período pesam muito: parte do acerto vem do calendário de cobrança (quem já decidiu sair). Por isso a ação prioriza mensais e respeita a lista de não contato.
- Treino de um só corte no teste limpo; a AUC do modelo congelado em 30/09 só poderá ser medida depois de 29/11.
- Idade e sexo ficam fora do modelo.
