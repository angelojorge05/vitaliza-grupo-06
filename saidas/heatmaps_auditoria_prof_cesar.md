# Auditoria dos heatmaps e ganho preditivo — resposta ao prompt do Prof. César

Executado em 05/12/2026 sobre os lotes completos de imagens (12.445 de 31/07 + 13.051 de 30/09) e o data room bruto, nesta ordem: `src/heatmaps_extracao.py` → `heatmaps_zonas.py` → `heatmaps_clusters.py` → `heatmaps_benchmark_ml.py` (+ `heatmaps_valor.py` e `heatmaps_churn_real.py`, da análise de 02/12). Complementa `heatmaps_valor.md`; figura em `heatmaps_valor.png`.

**Posicionamento final: DESCARTAR as imagens na esteira preditiva de churn e reaproveitar os clusters de rota na camada de produto/personalização.** No melhor modelo (XGBoost, AUC 0,848), somar as variáveis visuais não muda nada (Δ −0,002, IC cruza zero); no Random Forest, piora (Δ −0,015, IC inteiro negativo); contra churn real, a imagem sozinha é quase aleatória (AUC 0,517).

---

## PASSO 1 — Os três métodos de extração

**1.1 Contagem heurística de pixels (implementada e rodada nos 2 lotes).** Regra do professor aplicada tal qual: rota = `r>190 & r−b>70 & g<200`; zonas por cor modal da paleta (parque 197,226,175 · água 170,207,230 · avenida 250,236,190 + amarelo vívido · praia/areia 240,228,196) com `scipy.ndimage.binary_dilation` de 2 px. Saída: `pct_rota_parque/avenida/praia/agua` por imagem, a 6 ms/imagem. QA: a regra do professor e a nossa regra anterior (`r≥220, 90≤g≤210, b≤110`) têm IoU mediano de **0,758** — a dele captura tons escurecidos de muita passagem (ex.: RGB 214,150,120) que a nossa perdia; ambas estão versionadas e os resultados abaixo usam a dele. Médias: 42% da rota toca parque, 26% avenida, 4,4% água, 3,3% praia.

**1.2 Embeddings multimodais (OpenCLIP) — conceitual + equivalente executável.** Sem GPU neste ambiente, o pipeline CLIP fica demonstrado em código conceitual:

```python
import open_clip, torch
model, _, prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
emb = torch.stack([model.encode_image(prep(img).unsqueeze(0)).squeeze() for img in imagens])  # 512-d
clusters = KMeans(n_clusters=4, random_state=2026).fit_predict(normalize(emb))
```

Como equivalente executável, o K-Means (k=4, seed 2026, ajustado em 31/07 e aplicado em 30/09) rodou sobre as 9 variáveis visuais — cobertura, intensidade, nº de rotas, dispersão, elongação e as 4 zonas — e **os 4 perfis esperados emergiram**: *Circuitos no parque* (72% da rota em verde), *Orla e praia* (zona litorânea/avenidas costeiras dominante), *Rotas pelas ruas* e *Pouca rota* (tinta ~0). Ressalva honesta: a paleta carrega menos semântica que um embedding — o cluster "Orla e praia" contém também trajetos de avenida sem praia (confirmado na inspeção visual abaixo).

**1.3 Visão por LLM multimodal (demonstrada em amostra).** Classifiquei visualmente 6 imagens estratificadas por cluster quanto ao padrão de traçado (circuito fechado / ida-e-volta / disperso) e confrontei com as variáveis geométricas: a concordância é boa — voltas múltiplas em parque aparecem como `n_componentes` baixo + `share_tinta_forte` alto; ida-e-volta como traço aberto alongado — e o LLM distingue nuances que as variáveis não captam (circuito + ida-e-volta na mesma imagem). O custo, porém, é ordens de magnitude maior que 6 ms/imagem, para uma distinção que **não carrega sinal de churn** (ver Passo 2). Uso recomendado só sob demanda, na camada de mensagem.

## PASSO 2 — As imagens explicam o churn?

**Churn real em 60 dias por cluster visual** (coorte de 31/07, n = 12.426, rótulo = saída até 29/09; IC95% Wilson):

| Perfil visual | n | saídas | churn 60d | IC95% |
|---|---|---|---|---|
| Pouca rota | 1.446 | 194 | **13,4%** | 11,8–15,3% |
| Orla e praia | 2.881 | 278 | 9,7% | 8,6–10,8% |
| Circuitos no parque | 3.214 | 277 | 8,6% | 7,7–9,6% |
| Rotas pelas ruas | 4.885 | 420 | 8,6% | 7,8–9,4% |
| **Média da coorte** | 12.426 | 1.169 | **9,41%** | — |

χ² = 33,6 (gl 3, p < 0,0001): a diferença global é estatisticamente significativa, **mas todo o sinal está em "Pouca rota"** — os três perfis ativos são indistinguíveis entre si (ICs sobrepostos). Tradução: o churn responde ao *quanto* se treina (que já está em `uso_mensal`/`atividades`), não ao *formato* ou *lugar* da rota. É a redundância já medida: cobertura de tinta tem R² 0,30 contra as tabulares e r 0,43 com treinos ao ar livre.

**Incompletude estrutural (missing não-aleatório).** Dos 14.032 ativos em 31/07, 1.606 não têm imagem; em 30/09, 1.706 de 14.753 (e são 87% anuais, mediana de 1 treino/90d — indoor ou inativos). Ter imagem é consequência de treinar outdoor com GPS. Tratamento correto: **flag de indisponibilidade + nenhuma imputação das variáveis visuais** (imputar seria inventar rota para quem não correu); qualquer "ganho" de um modelo que use `tem_imagem` é engajamento disfarçado, não visão computacional.

## PASSO 3 — Baseline × Híbrido (seed 2026, 5 folds estratificados)

Coorte de 31/07 com imagem (n = 12.426; churn 9,41%). Modelo A = especificação do professor (`tenure_meses`, `frequencia_m1`, `minutos_m1`, `plano_mensal`, `recusa_m1`, tudo ≤ 31/07); Modelo B = A + 9 visuais + perfil de rota + `sem_tinta` (19 variáveis). Precisão/recall no teto operacional do CRM (top 15% do score):

| Modelo | AUC | Log-Loss | Precisão top-15% | Recall top-15% | Treino 5 folds |
|---|---|---|---|---|---|
| LogReg · A | 0,7000 | 0,2902 | 0,206 | 0,329 | 0,06 s |
| LogReg · B | 0,7063 | 0,2896 | 0,195 | 0,311 | 0,08 s |
| RandomForest · A | 0,8402 | 0,2347 | 0,312 | 0,497 | 3,6 s |
| RandomForest · B | 0,8254 | 0,2457 | 0,295 | 0,470 | 6,9 s |
| **XGBoost · A** | **0,8478** | **0,2250** | 0,313 | 0,499 | 0,5 s |
| XGBoost · B | 0,8455 | 0,2292 | 0,317 | 0,505 | 0,9 s |

Δ AUC (B − A), IC95% bootstrap 2.000 reamostras: **LogReg +0,006 [+0,001; +0,011] · RF −0,015 [−0,022; −0,008] · XGBoost −0,002 [−0,009; +0,004]**.

Leitura com rigor: o único "ganho" aparece no classificador linear subespecificado — as variáveis visuais funcionam como proxy tosco de não-linearidades que o XGBoost extrai do próprio tabular (0,848 ≫ 0,700). No melhor modelo o ganho é zero com o dobro do tempo de treino; no RF as 14 colunas extras são ruído que dilui os splits. **É sobreajuste/ruído, não informação nova** — convergente com o teste complementar de 02/12 (desenho com 17 tabulares ricas: Δ −0,001; e "só pixel" = 0,517 contra churn real, uma moeda). Limitação: validação out-of-time plena exigiria um segundo lote de imagens com desfecho observável, que não existe (30/09 não tem janela de 60 dias nos dados); aproximação usada = CV estratificada + convergência entre dois desenhos independentes.

## PASSO 4 — Recomendações

**Governança e capital (modelo preditivo): manter a esteira tabular.** Justificativa para o Conselho: ganho de AUC nulo ou negativo medido em dois desenhos independentes, com IC bootstrap; custo de manter visão computacional em produção = pipeline extra, latência, risco do viés de disponibilidade (seção Passo 2) e um ponto a mais de falha de MLOps — contra benefício zero. O modelo tabular leve (XGBoost, 5–17 variáveis, treino < 1 s) entrega AUC 0,85 e, no teto de contato de 15%, captura ~50% das saídas com precisão de 31% — essa é a fila de CRM.

**Pivot estratégico (produto, personalização, JTBD) — onde os clusters pagam.** As variáveis já estão extraídas (custo marginal ~zero: 6 ms/imagem, lotes inteiros em ~3 min) e os perfis de 30/09 segmentam a base ativa em públicos acionáveis: **Rotas pelas ruas 5.173 · Circuitos no parque 3.284 · Orla e praia 3.009 · Pouca rota 1.585**. Usos diretos contra o Strava Premium com IA no Q1/2026:

1. **Personalização in-app por perfil de rota** — desafios de parque para o corredor de circuito, rotas costeiras novas para o de orla, "seu mapa do trimestre" como recompensa visual (o heatmap vira ativo de engajamento, não insumo de modelo);
2. **Camada de mensagem da retenção**: dentro do risco alto (score tabular), "Pouca rota" (13,4% de churn) recebe conversa de recomeço; os perfis ativos recebem valor/pertencimento com o próprio mapa — é o uso prescritivo já quantificado (12 vs 6 treinos/90d na mediana dentro do grupo de risco);
3. **Barreira de troca (JTBD "me mantenha motivado")**: histórico visual de rotas + comunidades por perfil (grupo do parque X, turma da orla) criam custo de troca social que um concorrente com IA não replica no dia 1.

---

### Rastreabilidade
Scripts: `src/heatmaps_{extracao,zonas,clusters,benchmark_ml,valor,churn_real,grafico}.py` · Dados intermediários em `dados/processados/` (fora do Git) · Decisões 89–96 em `decisoes.md` · Benchmarks herdados do pacote V2 (`variaveis_visuais.parquet`, `resultados_heatmaps.json`) auditados em 19/10 com reprodução de diferença zero (`claude/validacao-reproducao-v2.md` no projeto), e conclusão reconfirmada aqui de forma independente (código, variáveis, amostra e desfecho próprios).
