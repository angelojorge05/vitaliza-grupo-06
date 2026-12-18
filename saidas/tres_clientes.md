# Três clientes reais pontuados pela API (30/09/2026)

> Gerado por `src/14_testar_api.py`, que chama `POST /prever` da API (`api/main.py`) com os dados de 30/09 de cada cliente. Em cada grupo foi escolhido o cliente de score mediano. Threshold = score do 1.500º assinante contatável em 30/09 (D2, opção B, decisão 146). A probabilidade devolvida pela API confere com `score_30set_modelo_final.parquet`.

| caso | user_id | persona | plano | renovação desligada | dias até fim do período | treinos 90d | recência (dias) | probabilidade | classe | ação devolvida | clientes no grupo |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Esfriando mensal dentro do corte | `u_04870750` | Esfriando | mensal | não | 21 | 7 | 0 | 30,5% | risco | WhatsApp com plano personalizado e cupom de 30% por 3 meses (decisão 53) | 333 |
| Parado dentro do corte | `u_829c292e` | Parado (anual dormente) | anual | sim | 42 | 0 | 90 | 95,7% | risco | não contatar: grupo 'não acordar' (decisão 52) | 149 |
| Engajado no app mensal fora do corte | `u_1d76d919` | Engajado no app | mensal | não | 29 | 34 | 1 | 11,9% | sem_risco | desafio de 6 semanas por push e e-mail | 2.707 |

Leitura:

- O primeiro caso é o público que o plano manda contatar: mensal, perto da renovação e com risco acima do threshold. A mensagem do app para ele é a do Esfriando.
- O segundo mostra que estar dentro do corte não basta: o Parado anual fica fora do contato porque o contato tende a lembrá-lo de cancelar (decisão 52).
- O terceiro está abaixo do threshold: sem cupom por WhatsApp. Como é Engajado, recebe o desafio de 6 semanas por push e e-mail, que vai para todos os Engajados e não depende do score (decisão 143).

Como reproduzir: `python src/13_modelo_final.py` e depois `python src/14_testar_api.py` (da raiz do repositório).
