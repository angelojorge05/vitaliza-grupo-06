# Três clientes reais pontuados pela API (30/09/2026)

> Gerado por `src/14_testar_api.py`, que chama `POST /prever` da API (`api/main.py`) com os dados de 30/09 de cada cliente. Em cada grupo foi escolhido o cliente de score mediano. Threshold = top 1.500 (D2, a confirmar pelo grupo). A probabilidade devolvida pela API confere com `score_30set_modelo_final.parquet`.

| caso | user_id | persona | plano | renovação desligada | dias até fim do período | treinos 90d | recência (dias) | probabilidade | classe | ação devolvida | clientes no grupo |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Esfriando mensal dentro do corte | `u_fab47867` | Esfriando | mensal | não | 14 | 1 | 12 | 33,8% | risco | WhatsApp com plano personalizado e cupom de 30% por 3 meses (decisão 53) | 234 |
| Parado dentro do corte | `u_63077ab8` | Parado (anual dormente) | anual | sim | 23 | 0 | 90 | 96,3% | risco | não contatar: grupo 'não acordar' (decisão 52) | 142 |
| Engajado no app mensal fora do corte | `u_5761aebf` | Engajado no app | mensal | não | 1 | 15 | 2 | 12,7% | sem_risco | desafio de 6 semanas por push e e-mail | 2.960 |

Leitura:

- O primeiro caso é o público que o plano manda contatar: mensal, perto da renovação e com risco acima do threshold. A mensagem do app para ele é a do Esfriando.
- O segundo mostra que estar dentro do corte não basta: o Parado anual fica fora do contato porque o contato tende a lembrá-lo de cancelar (decisão 52).
- O terceiro está abaixo do threshold: sem cupom por WhatsApp. Como é Engajado, recebe o desafio de 6 semanas por push e e-mail, que vai para todos os Engajados e não depende do score (decisão 143).

Como reproduzir: `python src/13_modelo_final.py` e depois `python src/14_testar_api.py` (da raiz do repositório).
