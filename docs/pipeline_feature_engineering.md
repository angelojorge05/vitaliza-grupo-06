# Pipeline de feature engineering · personas, modelo de saída e hipóteses

> Este pipeline foi feito numa cópia local do projeto e trazido para o repositório do grupo
> sem alterar o que já existia. É paralelo ao pipeline `base_*.py` / `segmentacao_*.py`:
> refaz a base de assinantes por foto (31/05, 31/07, 30/09), as personas, o modelo de saída em
> 60 dias, o uplift da campanha de agosto e o teste das hipóteses (`saidas/bloco1_hipoteses.md`,
> `bloco2_hipoteses.md`, `bloco3_hipoteses.md`). As regras do grupo continuam no CLAUDE.md;
> abaixo ficam o contexto e os comandos deste pipeline. Os CSVs de resultado não estão no git
> (regra do .gitignore do grupo): rode os scripts para gerá-los.

## O case
A Vitaliza é um app de assinatura para quem treina. O grupo estuda a saída de assinantes:
quem sai, por quê e em quem vale a pena agir. Enunciado e dicionário de dados estão em docs/.

## Os dados
- Os arquivos originais estão em dados/brutos/. Nunca altere, mova ou apague esses arquivos.
- Data de corte: 30/09/2026. Nenhuma análise usa informação posterior ao corte.
- assinaturas.csv é um retrato de 01/10/2026, não um histórico. Para a situação de um
  assinante numa data, use eventos_assinatura.csv.
- As lojas gravam horários em UTC (terminados em "Z"); o site grava em horário de Brasília.
- atividades.parquet é lido com pandas e pyarrow.

## Como trabalhar
- Antes de uma tarefa com mais de um passo, apresente o plano e espere a aprovação.
- Código em notebooks/ ou src/; resultados em saidas/; tabelas intermediárias em dados/processados/.
- Mostre os números intermediários: linhas antes e depois de cada filtro e de cada junção.
- Toda decisão de limpeza (corrigir, remover ou marcar) vai para decisoes.md, com motivo,
  critério e quantidade de linhas afetadas.
- Quando o significado de uma coluna não estiver claro, consulte o dicionário e diga o que
  não encontrou, em vez de supor.

## O que não fazer
- Não coloque chaves de API, senhas ou tokens em nenhum arquivo do projeto, exceto no .env.
- Nunca mostre o conteúdo do .env na tela.
- Não processe o data room inteiro de uma vez: use só os arquivos que a pergunta da vez pede.

## Comandos
- Ambiente: Python 3.13 em .venv (pacotes em requirements.txt).
  Criar: `python -m venv .venv` e `.venv/Scripts/python -m pip install -r requirements.txt`
- Personas e rede neural, em ordem: `.venv/Scripts/python src/01_base_assinantes.py`,
  `src/02_personas.py`, `src/06_features_hipoteses.py`, `src/08_features_bloco2.py`,
  `src/09_features_bloco3.py`, `src/03_rede_neural.py`, `src/04_uplift_campanha.py`,
  `src/05_numeros_deck.py`
  (o 03 usa variáveis geradas pelo 06, pelo 08 e pelo 09 e pontua com a regressão logística;
  o 09 lê ~25 mil heatmaps na 1ª vez e depois reaproveita dados/processados/heatmaps_pixels.parquet).
  Opcional: `src/07_ganho_bloco1.py bloco1|bloco2|bloco2_selecao|bloco3` (ganho de cada bloco no
  modelo) e `src/11_ganho_heatmaps.py` (ganho dos heatmaps, validação cruzada em 31/07).
  Planilha do ROI do Slide 5: `src/12_planilha_roi.py` (depois do 03 e do 05; grava
  `saidas/roi_plano_retencao.xlsx`, com premissas em amarelo e fórmulas abertas).
  Três clientes reais do Slide 4: `src/13_tres_clientes.py` (depois do 03; grava `saidas/tres_clientes_reais.md`).
  Extração por LLM: `src/10_objetivo_llm.py estimar|amostra|todos|comparar` (requer
  `pip install anthropic python-dotenv` e credencial; não faz parte do fluxo padrão).
