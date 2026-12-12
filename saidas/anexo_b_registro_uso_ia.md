# Anexo B · Registro de uso de IA do grupo 06

> **Rascunho para o grupo completar.** Cada linha sai de um registro que existe: os commits (quem
> enviou e se há coautoria do Claude), o `decisoes.md`, os relatórios de `saidas/` e as sessões do
> Claude Code. Os trechos entre aspas são do que a IA escreveu. Os campos **[grupo preenche]** só quem
> usou a ferramenta sabe: a ferramenta exata e o que o grupo decidiu fazer com a proposta.
>
> Retrato do repositório em 12/12/2026: 48 commits de Ângelo em coautoria com o Claude e 15 sem coautoria,
> 7 commits com autoria do próprio Claude, todos da frente do Felipe (07/11, 08/11 e 12/12), 4 de João, todos em coautoria
> com o Claude. Nenhum dos PRs de #2 a #8 teve revisão registrada no GitHub.

| # | Data | Quem | Ferramenta | Para quê | O que a IA propôs (trecho) | O que o grupo fez e por quê |
|---|---|---|---|---|---|---|
| 1 | 09/11 a 10/11 | Ângelo | Claude Code | Preparação dos dados e segmentação (K-means) | Decisão 45: "sexo pelo nome do e-mail (acerto 100,0% na validação cruzada); nível vazio = iniciante" | **Manteve** na entrega parcial. A devolutiva (3.3) apontou que isso cria um dado pessoal que a pessoa não informou e que não entra no modelo. **[grupo preenche: retirar?]** |
| 2 | 11/11 | Johnatan | **[grupo preenche]** | Relatório executivo e cartões de persona (Drive) | Números que não existem no repositório: "silhueta 0,461", "silhueta 0,387", "classificação por Random Forest" | **Descartados** depois da conferência (`threshold_esfriando.md`, seção 8): o repositório tem 0,247 e 0,222 e não tem Random Forest. A devolutiva também apontou o gabarito do "Confira" (0,88 → 0,02) apresentado como resultado. O executivo precisa ser reescrito |
| 3 | 15/11 | João | Claude Code | EDA (caderno e 10 gráficos, PR #2) | **[grupo preenche]** um trecho do que o Claude propôs para a EDA | **[grupo preenche]**. Seis dos dez gráficos ficaram sobre churn, e a devolutiva (3.2) pediu descrever a base e as variáveis do K-means antes de agrupar |
| 4 | 02/12 | Ângelo | Modelo de embeddings `multilingual-e5-small`, rodando local (IA não generativa) | Agrupar o objetivo escrito no onboarding | Famílias de objetivo por régua + embeddings (decisões 55 e 56) | **Mudou o uso:** a intenção ficou como camada por cima das personas, não como segmentação, porque não mudava os grupos (ARI 0,965) e a versão sem peso era instável (decisão 58) |
| 5 | 02/12 a 05/12 | Felipe | Claude Code (com o prompt de auditoria do Prof. César); LLM multimodal numa amostra de 6 imagens | Heatmaps: extração, clusters e ganho no modelo | "Posicionamento final: DESCARTAR as imagens na esteira preditiva de churn e reaproveitar os clusters de rota na camada de produto/personalização" | **Manteve**, conferido por um segundo caminho independente (entrada 7, `src/11`): as imagens não acrescentam ao modelo. A visão por LLM ficou só na amostra, pelo custo por imagem |
| 6 | 03/12 | Ângelo | Claude Code | Simulador de churn do Esfriando com rede neural | Modelo com mensais e anuais juntos, AUC 0,952 no teste | **Mudou:** o grupo ficou com o modelo só dos mensais (AUC 0,651), porque o 0,952 vinha do calendário de renovação do anual e não do comportamento (decisão 59) |
| 7 | 03/12 a 08/12 | João | Claude Code | Feature engineering: teste das hipóteses de saída (blocos 1 a 3), modelo de 60 dias e uplift da campanha | Para o objetivo do onboarding, três caminhos; para os heatmaps, pixels em todas as imagens e visão numa amostra. Rótulos de 200 objetivos e 48 heatmaps pré-preenchidos pelo Claude | João escolheu "regras + LLM, comparar" e "Claude pré-rotula, o grupo revisa". **Mudou:** na conferência, a regra lia "perder uns 10kg" como prova e "junot" como mês; as regras foram corrigidas (decisão 133, para o "10kg"; o mês solto passou a exigir preposição antes). **Pendente:** o caminho por LLM (`src/10`) não foi rodado (sem credencial), e a revisão humana das amostras (colunas `*_grupo`) não foi feita |
| 8 | 08/12 → 12/12 | João (geração) e Felipe (correção) | Claude Code | Board Deck (`src/05` e `board_deck.html`) | O deck gerado na sessão de João usava números do case v2: "27.901 assinantes, churn 10,2%, LTV R$ 287, CAC R$ 142" | **Corrigido** no PR #6: só case v1, sem escalar o data room (decisão 138). Motivo: o passo a passo do Board Deck lista esses números como inválidos |
| 9 | 12/12 | João | Claude Code | Integrar o feature engineering à `main` do grupo (PR #5) | Duas formas de juntar: "Só acrescentar" ou enviar a branch sem base comum; CSVs forçados ou fora do git | João escolheu **só acrescentar** e **seguir o `.gitignore` do grupo** (CSVs fora). A IA renumerou as decisões do pipeline para 97 a 137 para não colidir com as do grupo |
| 10 | 12/12 | João | Claude Code | Análise do que falta para a entrega final; planilha do ROI (`roi_plano_retencao.xlsx`, PR #8) | Premissas: "resgate do cupom 50%", "1.500 tokens de entrada e 250 de saída por mensagem", "Claude Haiku 5.5", "câmbio R$ 5,50", "infraestrutura a preencher". A IA também apontou que o deck usa 6,9 pp para o cupom e a planilha 5,7 pp | **[grupo preenche]**: as premissas em amarelo ainda não foram decididas. A IA marcou-as como premissas do grupo, e não como dados, porque o passo a passo proíbe que a IA decida as premissas do ROI |

## Usos que ainda faltam registrar

- **App de mensagens da Tecnologia:** quando existir, registrar o modelo usado, o briefing e uma mensagem gerada com o segmento e o score que entraram no prompt.
- **Outros usos fora do Claude Code** (ChatGPT, Gemini ou o próprio Claude no navegador para redigir texto, revisar slides ou montar os cartões de persona): cada integrante acrescenta os seus.

## Como o grupo conferiu o que a IA produziu

- Números: cada número do deck tem fonte no rodapé (arquivo do repositório ou case v1); a seção 8 de `threshold_esfriando.md` lista o que não bateu.
- Código: os scripts mostram as linhas antes e depois de cada filtro e de cada junção, e conferem que os arquivos brutos não mudaram (SHA-256).
- **Falta:** a revisão por outro integrante, em PR, antes de cada integração. Foi o ponto mais cobrado na devolutiva (1.1).
