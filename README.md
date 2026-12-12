# Vitaliza · grupo 06

Projeto do MBA em IA e Dados para Negócios (Módulo 2, Trilha de Tecnologia).

## Sobre o projeto
A Vitaliza é um app brasileiro de assinatura (fictício) para quem treina: registro de treino com GPS, treinos em vídeo e rede social, com plano mensal e anual. Em 30/09/2026, data de corte da base, tinha 14.753 assinantes pagantes, mas o churn mensal subiu de 5,6% em 2025 para 6,6% em 2026 e a empresa não sabe explicar por quê.

Este projeto usa a base da Vitaliza para responder ao que a empresa não consegue sozinha: quem vai sair, em quem vale a pena agir, com qual mensagem e quanto isso rende. O trabalho percorre, ao longo do módulo, um sistema de cinco peças: dados, extração com IA generativa, previsão, decisão de contato e mensagem. Os objetivos vão da análise descritiva (contar e medir a base) e diagnóstica (explicar a subida de 2026) até a clusterização, a previsão de saída nos 60 dias seguintes ao corte, o cálculo do valor do contato dentro do orçamento de CRM de R$ 40.000 por mês e a escrita das mensagens.

Todo o processo segue o CRISP-DM, com as regras do grupo no CLAUDE.md e cada decisão de limpeza registrada no decisoes.md.

## Estrutura
- `CLAUDE.md`: regras do grupo, lidas pelo agente no início de cada sessão
- `decisoes.md`: registro de cada decisão de limpeza
- `docs/`: enunciado e dicionário de dados
- `dados/brutos/`: arquivos originais (só leitura, fora do git)
- `dados/processados/`: tabelas intermediárias (fora do git)
- `notebooks/`, `src/`: código
- `saidas/`: resultados, tabelas e gráficos

## Fluxo
1. Abrir a pasta no Claude Code.
2. Pedir o plano antes de executar; conferir o resultado.
3. Commit antes de cada pedido grande.

## Objetivo 5 · análise dos heatmaps (Felipe)
Vale a pena usar as imagens de rota (heatmaps) para prever a saída? Resposta: não. As imagens não entram no modelo de churn, e os clusters de rota ficam para a camada de mensagem e produto.
- Relatórios: `saidas/heatmaps_valor.md` (análise própria) e `saidas/heatmaps_auditoria_prof_cesar.md` (os 4 passos do prompt do professor)
- Scripts, na ordem: `src/heatmaps_extracao.py` → `heatmaps_reconciliacao.py` → `heatmaps_zonas.py` → `heatmaps_clusters.py` → `heatmaps_valor.py` → `heatmaps_churn_real.py` → `heatmaps_benchmark_ml.py` → `heatmaps_grafico.py`
- Dependências: `src/base_analitica.py`, `src/reconciliacao_pagamentos.py` e `config/parametros.py` (base por assinante no corte, pagamentos deduplicados e fuso de Brasília)
- Imagens em `dados/brutos/heatmaps_2026-07-31/` e `dados/brutos/heatmaps_2026-09-30/` (fora do Git). Decisões 89 a 96 no `decisoes.md`
- Rodar da raiz do repositório; os argumentos e pré-requisitos de cada script estão no cabeçalho dele (a extração roda uma vez por lote, 31/07 e 30/09)
