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

## Entrega final · modelo, API e ROI (decisões 139 e 140)
Modelo final de saída em 60 dias (XGBoost, teste limpo em 30/06: AUC 0,915), servido por uma API com senha, e os números do deck e do ROI na segmentação de referência (decisão 47).

**Instalar** (Python 3.13): `pip install -r requirements.txt -r requirements-api.txt` (o torch é opcional, só para os embeddings do onboarding).

**Refazer os dados** (da raiz; os 12 arquivos do data room em `dados/brutos/`):
1. `python src/preparar_atividades.py` → `limpar_outliers_atividades.py` → `contas_treinos.py`
2. `python src/padronizar_onboarding.py` → `marcas_completude_onboarding.py` → `base_conta_onboarding.py`
3. `python src/base_master.py` → `base_assinantes.py`
4. `python src/segmentacao_kmeans.py --k 4` → `segmentacao_ampliada.py --k 4` (segmentação de referência)
5. `python src/uplift_campanha.py` (grava a base da campanha de 10/08 com a persona de referência)

**Modelo, API e números**:
1. `python src/13_modelo_final.py` → `modelos/modelo_churn.joblib` e `saidas/modelo_final.md`. O threshold (top 1.500, D2 a confirmar) muda em `TOP_N_CONTATO` (`config/parametros.py`)
2. `python src/15_numeros_referencia.py` → `saidas/score_30set_referencia.csv` e bloco `referencia` de `saidas/board_deck_numeros.json`
3. `python src/12_planilha_roi.py` → `saidas/roi_plano_retencao.xlsx` (abrir no Excel ou LibreOffice para recalcular)
4. `python src/14_testar_api.py` → testes da API e `saidas/tres_clientes.md`

**Subir a API**: copie `.env.example` para `.env`, preencha `API_USUARIO` e `API_SENHA` e rode `uvicorn api.main:app --host 127.0.0.1 --port 8000`.
- `GET /saude`: modelo, versão, threshold e AUC do teste (sem senha)
- `POST /prever` (com senha): JSON com **todas** as 23 variáveis do assinante em 30/09 (ver `Assinante` em `api/main.py`); devolve probabilidade, classe (risco ou sem risco) e a ação da persona. Pedido incompleto, categoria que o modelo não viu no treino, persona inexistente ou campo desconhecido devolvem 422 (decisão 141)
- Exemplo (o Esfriando mensal de `saidas/tres_clientes.md`): `curl -u usuario:senha -X POST 127.0.0.1:8000/prever -H "content-type: application/json" -d @api/exemplo_prever.json`
- Documentação interativa: `http://127.0.0.1:8000/docs`

**Monitoramento**: `docs/monitoramento.md` (drift por PSI, acerto com 60 dias de atraso, gatilhos de novo treino).
