# Heatmaps valem o custo? (Objetivo 5 · imagem) — análise nos lotes completos

Gerado por `src/heatmaps_extracao.py` → `src/heatmaps_reconciliacao.py` → `src/heatmaps_valor.py` → `src/heatmaps_churn_real.py` → `src/heatmaps_grafico.py`, executados em 02/12/2026 sobre os PNGs brutos e o data room local (só leitura; nenhum número reaproveitado de análises externas). Figura: `heatmaps_valor.png`.

**Resposta em uma linha: a imagem não acrescenta poder preditivo — nem contra um sinal de risco no corte (Δ AUC +0,001, IC95% [−0,000; +0,003]) nem contra CHURN REAL em 60 dias (Δ −0,001, IC95% [−0,003; +0,001]), onde a imagem sozinha é quase uma moeda (AUC 0,517). Não vale o custo para prever; pode valer, por custo ~zero, para escolher a mensagem.**

## 1. Inventário e população (linhas antes e depois)

Lotes completos recebidos via ZIP do Drive do professor em 02/12 (antes disso a análise rodou numa amostra de 500 — mesma conclusão):

| lote | PNGs no ZIP | declarado no data/README | casadas com ativos | órfãs | sem tinta |
|---|---|---|---|---|---|
| 31/07/2026 | 12.445 (+5 lixo `__MACOSX` descartado) | 12.426 | **12.426** ✔ | 19 | 1.435 (11,5%) |
| 30/09/2026 | 13.051 | 13.047 | **13.047** ✔ | 4 | 1.578 (12,1%) |

As contagens "casadas" batem exatamente com o declarado — as órfãs são imagens de contas fora da base de pagantes ativos. Imagens sem nenhuma tinta foram conferidas visualmente: mapa gerado, trimestre sem rota — categoria real, mantida fora dos testes.

| população (30/09) | contagem |
|---|---|
| Pagantes ativos no corte | 14.753 |
| ↳ com imagem | 13.047 (**88,4%**) |
| ↳ sem imagem | 1.706 |
| Entram nos testes de valor (com tinta) | 11.470 |

## 2. Extração: 10 variáveis por pixel (definidas aqui)

Paleta fixa do mapa (fundo/ruas, verde = parque, azul = água, amarelo = avenida, laranja→vermelho = rota com intensidade) classificada por regra de cor; **0,86% dos pixels fora da paleta** (QA da regra). Variáveis: `share_tinta`, `share_tinta_forte`, `n_componentes`, `dispersao`, `elongacao`, `share_tinta_no_verde`, `share_verde_mapa`, `share_agua_mapa`, `px_tinta`, `px_nao_classificado` — definições formais no docstring de `src/heatmaps_extracao.py`. Custo: **8 ms/imagem** (25.496 imagens ≈ 3,5 min de máquina).

## 3. Viés de disponibilidade (por que "ter imagem" não pode virar variável ingênua)

Base inteira de ativos em 30/09:

| grupo | n | % anual | treinos 90d (med.) | % com treino outdoor | atividades 3m (med.) |
|---|---|---|---|---|---|
| Com imagem | 13.047 | 53,7% | 26 | 100% | 14 |
| Sem imagem | 1.706 | **86,6%** | 1 | 55,8% | 0 |

Ter imagem é quase sinônimo de treinar ao ar livre; quem não tem é desproporcionalmente anual e inativo. "Tem imagem" como variável mediria engajamento já tabelado.

## 4. Redundância: quanto da imagem a tabela já explica (n = 11.470)

| variável de pixel | R² sobre 17 tabulares | maior correlação |
|---|---|---|
| share_tinta | **0,303** | ar_livre_ult3m (r = 0,43) |
| share_tinta_no_verde | 0,136 | n_treinos_90d |
| share_tinta_forte / elongacao | 0,079 | n_treinos_90d / ar_livre |
| dispersao | 0,061 | ar_livre_ult3m |
| n_componentes | 0,026 | ar_livre_ult3m |
| contexto do mapa (verde/água) | ≤ 0,043 | — |

A variável mais forte da imagem é, em boa parte, o contador de treinos ao ar livre desenhado — painel B da figura.

## 5. Ablação 1 — sinal de risco no corte (lote 30/09)

Desfecho: renovação automática desligada em 30/09, reconstruída dos eventos (1.010 positivos / 11.470; 8,8%). Variáveis de renovação fora dos preditores. Logística, 5-fold estratificado:

| modelo | AUC |
|---|---|
| Só tabular (17) | **0,9062** |
| Tabular + pixel (25) | 0,9074 |
| Só pixel (8) | 0,6652 |

Δ = **+0,0012**, IC95% bootstrap (2.000 reamostras) **[−0,0004; +0,0029]** → ganho indistinguível de zero.

## 6. Ablação 2 — CHURN REAL em 60 dias (lote 31/07) · o teste definitivo

O lote de 31/07 permite rótulo verdadeiro dentro dos dados: **assinatura encerrada até 29/09/2026** (60 dias após o corte da foto). Sem desfecho-proxy.

- Coorte: **14.032 ativos em 31/07** (sem cortesias); **1.469 saíram em 60 dias (10,47%)**.
- Anti-vazamento: todos os preditores usam só informação ≤ 31/07 (treinos 03/05–31/07, uso mai–jul, pagamentos/tickets/social até 31/07). Exceção documentada: `plano` vem do retrato de 01/10 (o arquivo não guarda histórico de plano; risco baixo). Renovação desligada fora dos preditores (decisão 43: é mecanismo da saída).
- 12.426 imagens casadas; **10.994 com tinta** no teste; 978 saídas (8,9%).

| modelo | AUC |
|---|---|
| Só tabular | **0,7716** |
| Tabular + pixel | 0,7705 |
| Só pixel | **0,5173** (≈ aleatório) |

Δ = **−0,0011**, IC95% **[−0,0031; +0,0010]** → zero. Contra churn de verdade, a imagem sozinha quase não tem sinal: o AUC 0,665 da Ablação 1 era engajamento refletido, não "visão".

**Validações cruzadas de graça**: os 14.032 ativos em 31/07 conferem com o número (até então não auditado) da segmentação por regras do grupo; as 12.426 imagens casadas conferem com o `data/README.md`.

## 7. O ângulo prescritivo (onde a imagem ainda pode pagar)

Nos 1.010 em risco (renov. desligada, 30/09), a tinta separa dois perfis do mesmo tamanho: rota **ativa** (≥ mediana; 12 treinos/90d) × rota **apagada** (6 treinos/90d). Uso certo: não *pontuar* risco, e sim *escolher a mensagem* de quem já foi pontuado — o engajado-sensível-a-valor (mostrar o próprio mapa, falar de preço) × o desengajado (falar de recomeço). Custo ≈ zero: as variáveis já estão extraídas.

## 8. Conta de custo × benefício e veredito

- CPU: 8 ms/imagem → lotes inteiros ≈ 3,5 min. O custo real é **engenharia/manutenção** de mais um pipeline no scoring + o risco do viés de disponibilidade (seção 3).
- Benefício preditivo medido: **zero nos dois desenhos** (seções 5 e 6).
- **Veredito: fora do modelo de previsão; manter a extração como enriquecimento opcional da camada de mensagem.**

## 9. Limitações

1. `plano` na Ablação 2 vem do retrato de 01/10 (documentado; sem alternativa no data room).
2. Logística linear — um modelo de árvores poderia capturar interações; dado o Δ ≈ 0 e a redundância medida, a prioridade disso é baixa.
3. As 23 imagens órfãs (19 + 4) ficaram fora; flag `imagem_vazia`/`imagem_orfa` se a camada de mensagem for implementada.
