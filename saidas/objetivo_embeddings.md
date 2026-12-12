# Objetivo do onboarding · embeddings (passo 2)

> **Base:** data room de 30/09/2026, que reproduz o case v1 (decisão 138). Gerado por `src/embeddings_objetivo_onboarding.py`. Rodou localmente: os textos não saíram da máquina.

## 1. O que foi feito

| item | valor |
|---|---|
| contas com conteúdo (passo 1) | 10.312 |
| textos diferentes transformados em vetor | 4.350 |
| modelo | `intfloat/multilingual-e5-small` (revisão `614241f622f5`) |
| prefixo | `query:` (pedido pelo e5 para agrupamento) |
| dimensões do vetor | 384 |
| normalização | norma 1 (produto escalar = cosseno) |
| tempo de cálculo (CPU) | 66 s |

## 2. Checagem de sanidade: vizinho mais próximo

Referência: entre pares de textos sorteados ao acaso, o cosseno tem mediana 0,866 (5% a 95%: 0,823 a 0,914). O e5 dá cossenos altos para quase tudo; o que importa é **quem é o vizinho**, não o valor absoluto.

| texto | vizinho mais próximo | cosseno | 2º e 3º vizinhos |
|---|---|---|---|
| dorimr melhor | dormri melhor | 0,971 | dorimr melhor 🚴🔥 · dormri melhor 😩 |
| baixar o colestreol | baixar o colestreol 🔥 | 0,980 | baixar o coletserol · baixar o colesetrol |
| lose weight | perder peso | 0,930 | perder peso 💪 · perder peso 🔥 |
| stay healthy | lose weight | 0,870 | cuidard a saúde mental · feel better |
| preciso estar pronta pra meu casamento daqui uns 4 meses | preciso estar pronta pro casamento do meu melhor amigo daqui uns 4 meses | 0,983 | preciso estar pronta pro casamento daqui uns4 meses 🙏😩 · preciso estar pronta pra meu aniversário daqui uns 4 meses |
| definir o corpo. tenho a formatura daqui uns 4 meses | definir o corpo. tenho a formatura daqui 17 semanas | 0,972 | definir o corpo. tenho minha formatura daqui uns 5 meses 😩😂 · definir o corpo até a formatura daqui uns 5 meses |
| achar uma galera pra correr | achar uma galrea pra correr | 0,989 | achar uma galera pra correr ✨ · achar uma galera pra correr ❤️ |
| meu médico mandou eu me mexer | meu medico mandou eu me mexer | 0,997 | meu médico mandou eu me mexer ✨ · meu médico mandou eu me mexer ❤️ |
| aliviar a ansiedade | aliviar a ansiedade ❤️ | 0,978 | aliviar a ansiedade 🥵 · aliviar a ansiedade ✨ |

## 3. Próximo passo

Passo 3: agrupar os vetores por tema, dar nome a cada tema lendo exemplos e levar o tema para cada conta.

---
Conferências: nenhum arquivo de `dados/brutos/` foi lido neste passo.
