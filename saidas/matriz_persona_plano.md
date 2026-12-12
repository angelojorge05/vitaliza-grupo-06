# Matriz persona × plano: tamanho, receita e saída

> **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Gerado por `src/matriz_persona_plano.py`. Personas da segmentação de referência (decisão 47).

## Como ler

- **Contas e receita:** ativos em 30/09/2026. Receita mensal = última cobrança aprovada até 30/09 (anual ÷ 12); líquida = sem a taxa do método de cobrança (App Store e Google Play 15%, cartão 3,5%, Pix 0,99%; `config/parametros.py`). 0 ativos sem cobrança no log recebem o preço de tabela do plano.
- **Saída em 60 dias:** média dos cortes de 30/04, 31/05 e 30/06 (painel rotulado; a mesma conta pode estar em mais de um corte).
- **Receita em risco em 60 dias:** receita líquida mensal da célula × saída da célula; nos totais, a soma das células. É uma ordem de grandeza, não uma previsão.

## Matriz

| persona | mensal | anual | total |
|---|---|---|---|
| Engajado no app | **3.372** contas (22,9%) · R$ 119,4 mil/mês · saída **19,9% ± 0,8** · risco R$ 23,7 mil | **3.407** contas (23,1%) · R$ 73,9 mil/mês · saída **1,9% ± 0,3** · risco R$ 1,4 mil | **6.779** contas (45,9%) · R$ 193,3 mil/mês · saída **10,6% ± 0,4** · risco R$ 25,1 mil |
| Engajado com relógio | **2.196** contas (14,9%) · R$ 77,8 mil/mês · saída **19,7% ± 1,0** · risco R$ 15,3 mil | **2.194** contas (14,9%) · R$ 47,4 mil/mês · saída **2,5% ± 0,4** · risco R$ 1,2 mil | **4.390** contas (29,8%) · R$ 125,1 mil/mês · saída **10,9% ± 0,5** · risco R$ 16,5 mil |
| Esfriando | **704** contas (4,8%) · R$ 24,9 mil/mês · saída **29,3% ± 2,0** · risco R$ 7,3 mil | **2.120** contas (14,4%) · R$ 45,7 mil/mês · saída **14,7% ± 1,0** · risco R$ 6,7 mil | **2.824** contas (19,1%) · R$ 70,6 mil/mês · saída **18,6% ± 0,9** · risco R$ 14,0 mil |
| Parado (anual dormente) | **3** contas (0,0%) · R$ 111/mês · saída **40,0% (n = 15)** · risco R$ 44 | **757** contas (5,1%) · R$ 16,4 mil/mês · saída **13,3% ± 1,4** · risco R$ 2,2 mil | **760** contas (5,2%) · R$ 16,5 mil/mês · saída **13,5% ± 1,4** · risco R$ 2,2 mil |
| **Total** | **6.275** contas (42,5%) · R$ 222,2 mil/mês · saída **20,8% ± 0,6** · risco R$ 46,4 mil | **8.478** contas (57,5%) · R$ 183,3 mil/mês · saída **5,8% ± 0,3** · risco R$ 11,5 mil | **14.753** contas (100,0%) · R$ 405,5 mil/mês · saída **12,2% ± 0,3** · risco R$ 57,8 mil |

## Números da matriz

| persona | plano | contas 30/09 | % da base | receita bruta/mês | receita líquida/mês | ticket líquido (R$) | linhas no painel | saídas | saída 60d | ± IC 95% (p.p.) | receita em risco 60d | novatos (≤ 90 dias) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Engajado no app | mensal | 3.372 | 22,9% | R$ 134,5 mil | R$ 119,4 mil | 35,42 | 9.783 | 1.944 | 19,9% | 0,8 | R$ 23,7 mil | 765 |
| Engajado no app | anual | 3.407 | 23,1% | R$ 83,4 mil | R$ 73,9 mil | 21,69 | 10.350 | 193 | 1,9% | 0,3 | R$ 1,4 mil | 455 |
| Engajado no app | total | 6.779 | 45,9% | R$ 217,9 mil | R$ 193,3 mil | 28,52 | 20.133 | 2.137 | 10,6% | 0,4 | R$ 25,1 mil | 1.220 |
| Engajado com relógio | mensal | 2.196 | 14,9% | R$ 87,6 mil | R$ 77,8 mil | 35,41 | 6.253 | 1.229 | 19,7% | 1,0 | R$ 15,3 mil | 544 |
| Engajado com relógio | anual | 2.194 | 14,9% | R$ 53,5 mil | R$ 47,4 mil | 21,58 | 6.550 | 166 | 2,5% | 0,4 | R$ 1,2 mil | 337 |
| Engajado com relógio | total | 4.390 | 29,8% | R$ 141,2 mil | R$ 125,1 mil | 28,50 | 12.803 | 1.395 | 10,9% | 0,5 | R$ 16,5 mil | 881 |
| Esfriando | mensal | 704 | 4,8% | R$ 28,1 mil | R$ 24,9 mil | 35,37 | 1.933 | 567 | 29,3% | 2,0 | R$ 7,3 mil | 544 |
| Esfriando | anual | 2.120 | 14,4% | R$ 51,5 mil | R$ 45,7 mil | 21,57 | 5.264 | 772 | 14,7% | 1,0 | R$ 6,7 mil | 365 |
| Esfriando | total | 2.824 | 19,1% | R$ 79,6 mil | R$ 70,6 mil | 25,01 | 7.197 | 1.339 | 18,6% | 0,9 | R$ 14,0 mil | 909 |
| Parado (anual dormente) | mensal | 3 | 0,0% | R$ 120 | R$ 111 | 36,97 | 15 | 6 | 40,0% | 24,8 | R$ 44 | 3 |
| Parado (anual dormente) | anual | 757 | 5,1% | R$ 18,4 mil | R$ 16,4 mil | 21,61 | 2.132 | 284 | 13,3% | 1,4 | R$ 2,2 mil | 2 |
| Parado (anual dormente) | total | 760 | 5,2% | R$ 18,6 mil | R$ 16,5 mil | 21,67 | 2.147 | 290 | 13,5% | 1,4 | R$ 2,2 mil | 5 |
| Total | mensal | 6.275 | 42,5% | R$ 250,4 mil | R$ 222,2 mil | 35,41 | 17.984 | 3.746 | 20,8% | 0,6 | R$ 46,4 mil | 1.856 |
| Total | anual | 8.478 | 57,5% | R$ 206,9 mil | R$ 183,3 mil | 21,63 | 24.296 | 1.415 | 5,8% | 0,3 | R$ 11,5 mil | 1.159 |
| Total | total | 14.753 | 100,0% | R$ 457,3 mil | R$ 405,5 mil | 27,49 | 42.280 | 5.161 | 12,2% | 0,3 | R$ 57,8 mil | 3.015 |

## Anual: a saída vem do calendário

Saída em 60 dias do plano anual, dentro e fora da janela de renovação (vence em até 60 dias):

| persona | anual na janela | anual fora da janela |
|---|---|---|
| Engajado no app | 18,6% (n = 1.014) | 0,0% (n = 9.336) |
| Engajado com relógio | 24,3% (n = 678) | 0,0% (n = 5.872) |
| Esfriando | 83,1% (n = 922) | 0,1% (n = 4.342) |
| Parado (anual dormente) | 62,1% (n = 446) | 0,4% (n = 1.686) |

## Novatos: até 90 dias de casa

Saída em 60 dias por tempo de casa no corte:

| persona | plano | até 90 dias | mais de 90 dias |
|---|---|---|---|
| Engajado no app | mensal | 23,7% (n = 2.193) | 18,8% (n = 7.590) |
| Engajado no app | anual | 0,1% (n = 1.583) | 2,2% (n = 8.767) |
| Engajado com relógio | mensal | 22,9% (n = 1.467) | 18,7% (n = 4.786) |
| Engajado com relógio | anual | 0,0% (n = 1.021) | 3,0% (n = 5.529) |
| Esfriando | mensal | 28,5% (n = 1.466) | 31,9% (n = 467) |
| Esfriando | anual | 0,2% (n = 907) | 17,7% (n = 4.357) |
| Parado (anual dormente) | mensal | 40,0% (n = 15) | — |
| Parado (anual dormente) | anual | 0,0% (n = 5) | 13,4% (n = 2.127) |

## Limites

- Base do case v1 (14.753 ativos em 30/09/2026). Receita do data room, líquida das taxas de `config/parametros.py`.
- A receita usa a última cobrança: quem pagou com cupom ou antes do reajuste aparece pelo valor que pagou.
- A saída é histórica (abr–jun) e a receita é de 30/09: a receita em risco supõe que a taxa se repete.

---
Conferências: `base_assinantes_2026-09-30.parquet` inalterado; `segmentos_ampliada_30set.parquet` inalterado; `base_assinantes_painel_rotulado.parquet` inalterado; `pagamentos.csv` inalterado.