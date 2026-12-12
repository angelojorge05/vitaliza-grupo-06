# Bloco 3 · Texto do onboarding e mapas de calor

Código:

- `src/09_features_bloco3.py`: regras, pixels, cruzamentos e amostras.
- `src/07_ganho_bloco1.py bloco3`: ganho do onboarding no modelo.
- `src/11_ganho_heatmaps.py`: ganho dos mapas, por validação cruzada em 31/07.
- `src/10_objetivo_llm.py`: extração por LLM. Está escrito, mas ainda não rodou (ver "Pendente").

Limite: cruzamentos apontam suspeitos, não provam causa.

## Resumo

| Hipótese | Ajuda a prever a saída? | Leitura de negócio |
|---|---|---|
| **H8 · Meta com data** | **Sim**: +0,004 de AUC sozinha | Quem entrou por uma data sai quando a data chega ou acaba de passar |
| H8 · Categoria do objetivo | Um pouco: +0,002 | Estética sai mais (15%); saúde e bem-estar mental, menos (7–9%) |
| H8 · Nível e dias por semana | Não | O gap pretendido × real só repete o uso, que o modelo já tem |
| **H9 · Mapas de calor** | Não (+0,0005, IC cruza zero) | Treinar ao ar livre protege, mas o modelo já sabe pelo uso |

## H8 · O que a pessoa disse ao entrar

São 63.929 respostas, uma por conta, nenhuma depois do corte. Todas as 42.887 assinaturas-foto têm
resposta, e nenhuma foi respondida depois da foto.

**Do texto à variável (regras):**

| Categoria do objetivo | Contas |
|---|---|
| lixo ("nada", "ok", "asdf", só emoji) | 13.768 |
| estética | 11.561 |
| performance | 8.409 |
| saúde | 7.863 |
| social | 7.148 |
| mental | 6.898 |
| vazio | 5.467 |
| evento sem outro objetivo | 1.974 |
| outro (quase tudo erro de digitação) | 841 |

13.776 contas citam um evento com data: prova, viagem, verão, casamento, trabalho, aniversário ou
formatura.

**Saída em 60 dias pela situação da meta na foto:**

| Situação da meta | Taxa em 31/05 | Taxa em 31/07 |
|---|---|---|
| sem meta com data | 11,6% | 9,9% |
| meta daqui a mais de 60 dias | 12,0% | 4,7% |
| **meta nos próximos 60 dias** | **22,6%** | **17,5%** |
| **meta passou há até 90 dias** | **20,6%** | **18,9%** |
| meta passou há mais de 90 dias | 10,2% | 11,7% |

As duas faixas próximas da data têm cerca de 800 assinaturas por foto, e a taxa delas é quase o
dobro da base. É o padrão "atingiu a meta (ou desistiu dela) e saiu". Quem já passou da data há
mais de 90 dias e ficou volta ao nível da base.

**Gap entre dias pretendidos e reais:** a saída sobe de 6% (treina o que pretendia) para 14% (3+
dias abaixo), em 31/07. No modelo isso não acrescenta, porque ele já tem `dias_ativos_mes`.

**No modelo** (treino 31/05, teste 31/07; referência = modelo atual de src/03):

| Modelo | AUC sem → com Bloco 3 | Saídas no top 1.500 |
|---|---|---|
| Regressão logística, com renov | 0,923 → 0,928 (+0,006 [+0,004; +0,008]) | +36 [+23; +53] |
| Regressão logística, sem renov | 0,905 → 0,910 (+0,005 [+0,003; +0,007]) | +21 [+6; +43] |
| Boosting, sem renov | 0,908 → 0,914 (+0,006) | +27 [+13; +46] |

Por variável, na logística sem renov:

- `meta_situacao`: +0,0038 de AUC, +17 saídas no top.
- `objetivo_cat_regra`: +0,0020.
- Nível, dias pretendidos e gap: nada.

**Seleção aplicada em src/03:** `meta_situacao` e `objetivo_cat_regra` (ver "Aplicado em 08/12/2026").

**Uso na campanha:** `meta_situacao` dá um gatilho de ação com data marcada. Uma ideia é mandar uma
mensagem "e depois da prova?" com um novo desafio 2 a 4 semanas antes da data e logo depois dela.

## Regras × rótulo humano (amostra de 200 textos)

A amostra tem 100 textos com data e 100 sem, todos distintos. O Claude pré-rotulou só pelo texto,
sem ver o que as regras disseram. **O grupo ainda precisa revisar**: as colunas `*_grupo` em
`saidas/bloco3_amostra_objetivos.csv`.

| Campo | Acerto das regras contra o pré-rótulo |
|---|---|
| categoria | 95,0% |
| evento | 99,5% |
| data da meta (±7 dias) | 99,0% |

- Os erros que sobram são de digitação: "companiha", "perssão", "dorimr", "emf orma", "di a2/06".
- A comparação já serviu para achar e corrigir um bug: "é em dezembro" não era lido como mês.
- A amostra quase não tem respostas "lixo": são só ~10 textos distintos, muito repetidos. As regras
  as pegam por lista.

## H9 · Mapas de calor

Foram lidas todas as 25.473 imagens: 12.426 de 31/07 e 13.047 de 30/09.

- **Leitura por pixels.** O fundo tem 6 cores fixas. Rota é qualquer outra cor, do amarelo
  (poucas passagens) ao laranja (muitas). O que está embaixo da rota é a classe mais comum entre os
  vizinhos.
- **Variáveis.** Pixels de rota, pixels fortes, intensidade, espalhamento (células com rota) e a
  % da rota em parque, água, praia, avenida e rua.
- **Pixels × olho humano (48 imagens pré-rotuladas):** os pixels concordam com o olho.
  - Mapas marcados como "parque" têm 77% da rota em verde; os de "rua", 17%.
  - Intensidade mediana: 0,22 nos "fracos" e 0,69 nos "fortes".
  - "Voltas repetidas" têm 89% da rota em verde.
- **Achado:**
  - Ter heatmap em 31/07 (treinar fora) separa bem: 9,4% de saída com mapa, 18,7% sem.
  - Mais pixels de rota também: 11,7% no 1º quartil, 8,2% no 4º.
  - Mas no modelo o ganho é +0,0005 de AUC na logística e +0,002 no boosting, ambos com IC
    cruzando zero. O uso (`pct_ar_livre`, minutos, dias) já conta isso.
- **Onde treina não importa:** a saída é parecida em todos os quartis de % em parque e em avenida.
- **Descritivo para 30/09:**
  - 688 assinantes tinham mapa em 31/07 e não têm em 30/09: pararam de treinar fora.
  - 10.546 têm as duas imagens, com a variação guardada em `hm_var_px_rota`.
  - Não há desfecho para testar.
- **Dúvida para o grupo:** ovais cor salmão em volta de lagos aparecem em 11 de 48 imagens, às
  vezes longe de qualquer rota. Podem ser decoração do mapa (pista), e não treino. Por ora contam
  como rota.

## Aplicado em 08/12/2026

`src/03` passou a usar `meta_situacao` e `objetivo_cat_regra` em todos os modelos, como
categóricas. A regressão logística continua pontuando a lista.

| Teste de 31/07 | Antes | Depois |
|---|---|---|
| AUC logística / MLP / boosting | 0,923 / 0,914 / 0,920 | 0,928 / 0,922 / 0,926 |
| Saídas captadas nos 10% de maior risco | 62% | 64% |
| Saídas captadas nos 20% de maior risco | 76% | 77% |
| Precisão nos 10% de maior risco | 65% | 67% |
| Saídas captadas nos 5% de maior risco | 46% | 46% |

- O top 1.500 de 30/09 trocou 274 nomes. A correlação de Spearman com o ranking anterior é 0,99.
- Na importância por permutação, `meta_situacao` pesa mais nos novatos em aquecimento (0,021 de
  queda de AUC), que são os que mais entram com meta de prova ou evento.
- A recomendação e o resultado em reais do uplift não mudaram. Mudaram só as faixas de score em
  `uplift_por_segmento.csv`.
- O deck foi atualizado: AUC 0,93, 64% e 77% na captura, e "2 de cada 3" sairiam de fato no corte
  dos 10%. Antes eram AUC 0,92, 62%, 76% e "6 de cada 10".

## Pendente

1. **LLM × regras (`src/10`).** O script está pronto, mas não rodou: faltam o pacote e uma
   credencial.
   - Instalar: `pip install anthropic python-dotenv`.
   - Credencial: `ant auth login` ou `ANTHROPIC_API_KEY` no `.env`.
   - Rodar `estimar` (custo ~0), depois `amostra` (200 textos) e por fim `comparar`.
   - Só o texto vai para a API, sem user_id e sem data.
   - Modelo padrão: `claude-opus-5-5`. Dá para trocar com `--modelo`.
   - `todos` usa a API de lotes (50% mais barata) e preenche `saidas/bloco3_llm_custo.csv` com o
     custo por assinante.
   - Com regras em 95–99%, o LLM só se paga se corrigir os erros de digitação a um custo baixo.
2. **Revisão humana das duas amostras** (colunas `*_grupo`).
