# Monitoramento do modelo de saída em 60 dias

> Plano de acompanhamento do modelo congelado em `modelos/modelo_churn.joblib` (decisão 139) e servido pela API (`api/main.py`). Responsável a definir pelo grupo. Nada aqui roda sozinho ainda: é o roteiro do que medir, com que frequência e o que fazer quando um alarme toca.

## 1. O que muda com o tempo e como medir

| o quê | como medir | frequência | alarme |
|---|---|---|---|
| **Entrada do modelo (drift das variáveis)** | PSI (índice de estabilidade populacional) de cada variável numérica em 10 faixas definidas no treino (cortes de 30/04 a 30/06), comparando com a base do dia; nas categóricas, PSI pelas categorias | mensal, no fechamento | PSI ≥ 0,10: olhar; PSI ≥ 0,25 em `renovacao_desligada`, `dias_ate_fim_periodo`, `tenure_dias` ou `mensal` (as 4 que somam 76% da importância): investigar antes do próximo disparo |
| **Saída do modelo (drift do score)** | PSI do score e % da base acima do threshold de 0,2706 | semanal | a fração acima do threshold sair da faixa de 7% a 14% da base (hoje 10,2%) |
| **Acerto (o rótulo chega 60 dias depois)** | AUC e precisão do topo de 10% de cada foto mensal, quando o rótulo de 60 dias fecha (ex.: foto de 30/09 medida a partir de 29/11) | mensal, com 60 dias de atraso | AUC abaixo de 0,85 ou precisão do topo abaixo de 50% (teste limpo: 0,915 e 66%) |
| **Acerto sem o calendário** | AUC só nos mensais | mensal, com 60 dias de atraso | abaixo de 0,68 (teste limpo: 0,73) |
| **Efeito da ação** | saída e desligamento da renovação: contatados × grupo de controle de 10%, por persona | semanal | contatado desligar ≥ 2 p.p. acima do controle em qualquer persona: pausar o disparo (slide 6 do deck) |
| **Lista de não contato** | nenhum Parado ou Esfriando anual na lista de disparo | a cada disparo | 1 ou mais: bloquear o disparo |

Cuidado com a leitura: depois que a ação começa, o modelo passa a ser medido só no grupo de controle, porque o contato muda o desfecho dos contatados.

## 2. Quando treinar de novo

- **Por calendário:** a cada 3 meses, com os 3 últimos cortes mensais cujo rótulo de 60 dias já fechou, sempre com o teste limpo da decisão 139 (treino em cortes cujo rótulo termina antes do corte de teste).
- **Por alarme:** se o acerto cair abaixo do limite em dois meses seguidos, ou se o PSI de uma das 4 variáveis principais passar de 0,25.
- **Por mudança no negócio:** preço, regra de renovação das lojas ou nova campanha em massa sem grupo de controle.

Como: mudar os cortes em `src/13_modelo_final.py`, rodar `python src/13_modelo_final.py` e `python src/14_testar_api.py`, conferir `saidas/modelo_final.md` e registrar a troca no `decisoes.md` (versão, métricas antigas × novas). Só promover o novo `.joblib` se a AUC no teste limpo não cair.

## 3. O que fica registrado

- Versão do modelo, data e threshold: dentro do `.joblib` (chaves `versao`, `decisao`, `threshold`) e expostos em `GET /saude`.
- Cada disparo: data, lista de `user_id`, score, persona, ação e braço (contato ou controle), para medir o efeito depois.
- Sem dados pessoais além do `user_id` nos relatórios.
