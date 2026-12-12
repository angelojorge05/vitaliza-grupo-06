# Objetivo do onboarding dos ativos · preparação para embeddings (passo 1)

> **Base:** data room de 30/09/2026 (14.753 ativos), que reproduz o case v1 (decisão 138). Gerado por `src/preparar_objetivo_onboarding.py`. Nenhuma conta foi removida: cada uma recebe `objetivo_status`.

## 1. Contagens

| passo | linhas |
|---|---|
| ativos em 30/09 (segmentação de referência) | 14.753 |
| base_conta_onboarding.csv (uma linha por conta) | 64.948 |
| ativos + onboarding (junção esquerda 1:1) | 14.753 |
| ↳ sem_resposta (vazio ou traço) | 1.576 |
| ↳ sem_conteudo (9 respostas sem informação) | 2.865 |
| ↳ com_conteudo (vão para os embeddings) | 10.312 |

- Contas de teste entre os ativos: 0. Sem questionário: 0. Respostas depois do corte: 0.
- Objetivo da base por conta igual ao do `onboarding.csv` bruto em 100,0% das contas.
- Textos diferentes entre os com conteúdo: **4.350** (4.350 ignorando maiúsculas). É o que será transformado em embedding.

## 2. Respostas marcadas como sem conteúdo

Achadas pela contagem de frequência: são as únicas formas curtas (1 a 2 palavras) sem informação entre os ativos. O traço `-` já estava em `objetivo_sem_resposta` (decisão 20).

| resposta | contas |
|---|---|
| `😂` | 345 |
| `x` | 326 |
| `asdf` | 324 |
| `ok` | 323 |
| `sla` | 318 |
| `nada` | 317 |
| `kkkk` | 307 |
| `.` | 306 |
| `nao sei` | 299 |

## 3. Status por persona (o texto falta mais em algum grupo?)

| persona | contas | com conteúdo | sem resposta | sem conteúdo |
|---|---|---|---|---|
| Engajado com relógio | 4.390 | 70,5% | 10,1% | 19,4% |
| Engajado no app | 6.779 | 69,4% | 11,0% | 19,6% |
| Esfriando | 2.824 | 69,5% | 11,2% | 19,4% |
| Parado (anual dormente) | 760 | 72,2% | 9,3% | 18,4% |

## 4. Textos mais frequentes (com conteúdo)

| texto | contas |
|---|---|
| baixar o colesterol | 289 |
| parar de sentir dor nas costas | 279 |
| cuidar da saúde, tô sedentário há anos | 238 |
| ter mais disposição no dia a dia | 223 |
| controlar a pressão | 222 |
| meu médico mandou eu me mexer | 218 |
| treinar com o pessoal do trabalho | 198 |
| ter companhia pra treinar | 186 |
| ter um momento só meu | 182 |
| dormir melhor | 178 |
| achar uma galera pra correr | 177 |
| treinar junto com meu namorado | 176 |
| fazer parte de um grupo | 168 |
| minha amiga me chamou pra gente treinar junto | 162 |
| aliviar a ansiedade | 161 |

## 5. O que não foi mexido

- **Erros de digitação** ("dorimr melhor", "baixaro  colesterol") ficam como estão: o modelo de embedding lida com eles, e corrigir à mão seria suposição.
- **Respostas em inglês** ("stay healthy", "lose weight") ficam: o modelo será multilíngue.
- `objetivo_norm` só tira espaços nas pontas e espaços repetidos.

## 6. Limites

- O objetivo é escrito uma vez, no cadastro, e pode estar antigo.
- Base: data room de 30/09/2026, que reproduz o case v1 (decisão 138).

---
Conferências: `onboarding.csv` inalterado (md5 igual antes e depois).
