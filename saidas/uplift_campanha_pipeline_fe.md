> Relatório de uplift do pipeline de feature engineering (`src/04_uplift_campanha.py`).
> O relatório de uplift do grupo continua em `saidas/uplift_campanha.md`.

# Uplift da campanha de 10/08/2026 por persona · Vitaliza · grupo 06

Código em `src/04_uplift_campanha.py`. As tabelas completas estão em `uplift_por_segmento.csv`,
`uplift_resultado_reais.csv` e `uplift_recomendacao_persona.csv`. O gráfico está em
`uplift_por_persona.png`.

## Como medi

- **Quem entra:** os 14.120 assinantes sorteados em 10/08 em quatro grupos: controle (3.579),
  desafio (3.515), cupom (3.472) e conteúdo (3.554).
- **Desfecho principal:** assinatura expirada entre o envio e o corte, uma janela de 51 dias
  (a data de corte impede usar 60). No total, 1.251 assinantes saíram nesse período.
- **Desfecho antecipado:** renovação automática desligada no mesmo período (1.158
  assinantes). É o primeiro sinal de que a pessoa decidiu sair. No plano anual, a expiração
  só aparece na data de renovação, que na maioria dos casos cai depois do corte.
- **Persona e risco:** vêm da foto de 31/07, anterior ao envio.
  - Os 342 que assinaram entre 01/08 e 10/08 ficam num grupo à parte.
  - Os 7 sorteados que já tinham expirado antes do envio ficam no grupo sorteado, com saída
    igual a 0, para não quebrar o sorteio.
- **Uplift:** saída do controle menos saída do grupo que recebeu a mensagem. Positivo quer
  dizer que a mensagem segurou gente. Os intervalos são de 95%.

**O sorteio funcionou.** Os quatro grupos são parecidos antes do envio:

| | Controle | Desafio | Cupom | Conteúdo |
|---|---:|---:|---:|---:|
| % no plano anual | 59,8% | 58,6% | 59,1% | 58,8% |
| % pagando pela loja | 70% | 70% | 70% | 69% |
| % com renovação desligada em 31/07 | 15,7% | 15,5% | 15,6% | 15,5% |
| Risco previsto pela rede neural | 10,2% | 10,8% | 10,5% | 10,8% |

A distribuição de personas também varia menos de 2 pp entre os grupos. Por isso, a diferença
de saída entre os grupos pode ser atribuída à mensagem.

## Resultado geral e por plano (saída até 30/09)

| Segmento | Desafio | Cupom | Conteúdo |
|---|---:|---:|---:|
| Todos (controle 10,0%) | +1,1 pp (−0,3 a 2,4) | **+1,9 pp (0,6 a 3,2)** | +0,6 pp (−0,8 a 2,0) |
| Mensal (controle 15,0%) | **+3,4 pp (1,0 a 5,8)** | **+5,7 pp (3,4 a 8,1)** | +1,0 pp (−1,6 a 3,5) |
| Anual (controle 7,0%) | −0,4 pp | −0,6 pp | +0,5 pp |

O efeito aparece no plano mensal. No anual não aparece nada, o que é esperado: a maioria
dos anuais só poderia expirar depois do corte.

## Por persona

| Persona | Saída: melhor efeito | Desligamento da renovação | Leitura |
|---|---|---|---|
| **Anual adormecido** | Nenhum; as 3 mensagens com sinal negativo (−1 a −3,4 pp, IC cruza 0) | **Pior com as 3 mensagens:** 3,9% no controle contra 11,6% nos contatados (−7 a −8 pp, significativo) | **Não perturbar.** A mensagem lembra que a pessoa paga por algo que não usa. |
| Novato em aquecimento | Desafio +3,1 pp, cupom +3,8 pp (IC encosta em 0) | **Desafio −7,2 pp de desligamento (3,3 a 11,1)** | O desafio segura o novato, sem custo de oferta. |
| Treina com relógio | Nada significativo | **Desafio −5,0 pp**, cupom −3,8 pp, conteúdo −2,7 pp | O desafio é o mais forte e é gratuito. |
| Treina pelo app | **Cupom +3,5 pp (1,8 a 5,2)** | **Desafio −3,4 pp**, cupom −2,4 pp | O cupom reduz a saída; o desafio reduz o desligamento. |
| Assinou em agosto (sem foto) | Cupom +8,8 pp (1,4 a 16,2) | Nada significativo | Só 82 no controle; o resultado é frágil. |

**Tamanho do efeito "não perturbar":** dos 2.004 anuais adormecidos contatados, cerca de 155
desligaram a renovação a mais do que o controle faria. Cada um deixa cerca de R$ 268 por
ano de receita líquida.
- Isso dá cerca de **R$ 41 mil por ano de receita** que a campanha pode ter empurrado para
  fora.
- O prejuízo se concretiza nas renovações depois de 30/09. Só 25% dos adormecidos renovavam
  antes do corte.

## Em reais (por 1.000 contatados)

Premissa declarada: cada assinante retido vale 6 meses de margem (receita líquida − R$ 4,20).
- **Desafio e conteúdo:** custam R$ 0,01 por envio.
- **Cupom:** custa R$ 35,91 no mensal e R$ 25,00 no anual para cada um que usa o desconto.
  - O arquivo não diz quem resgatou o cupom, então o custo vai de um piso (só quem clicou
    usou) a um teto (todos que ficaram usaram).

| Persona | Desafio | Cupom (piso → teto do custo) | Resgate do cupom que zera o resultado |
|---|---:|---:|---:|
| Anual adormecido | −R$ 3,7 mil | −R$ 5,7 mil → −R$ 22,8 mil | nenhum (efeito negativo) |
| Novato em aquecimento | +R$ 5,0 mil | +R$ 1,0 mil → −R$ 23,4 mil | 21% |
| Treina com relógio | +R$ 2,4 mil | −R$ 3,6 mil → −R$ 26,9 mil | 5% |
| Treina pelo app | +R$ 2,3 mil | +R$ 0,6 mil → −R$ 23,8 mil | 18% |

Nas personas "Treina com relógio" e "Treina pelo app", o valor do desafio usa um efeito na
saída que ainda não é significativo. O efeito significativo dele está no desligamento da
renovação.

## Regra de contato que sai daqui

1. **Anual adormecido: não contatar** com nenhuma das três mensagens. Se for agir, testar
   antes um formato diferente, num grupo pequeno com controle.
2. **Novato em aquecimento, Treina com relógio e Treina pelo app: desafio**, por push e
   e-mail.
   - É o único efeito que se repete nas três personas (reduz o desligamento da renovação).
   - Custa quase nada, então não disputa o orçamento.
3. **Cupom: só no mensal da persona "Treina pelo app"**, onde reduz a saída de forma
   significativa. E só se a taxa de resgate ficar abaixo de cerca de 18%.
   - Num teto de 1.500 WhatsApps, vale mais testar o cupom com um grupo de controle do que
     dar para todos.

## Limites

- A janela de 51 dias pega bem o mensal e mal o anual. Para o anual, o desligamento da
  renovação é o melhor sinal disponível, mas parte de quem desliga religa antes da data.
- Com 460 a 1.460 assinantes por persona e grupo, muitos intervalos cruzam o zero. "Sem efeito
  claro" quer dizer que esta amostra não distingue o efeito de zero, e não que o efeito é zero.
- O valor do retido usa 6 meses de margem, uma premissa minha. Com um horizonte maior, o
  cupom fica mais atraente.
- Esta é uma análise por segmento. Um modelo de uplift por assinante (com dois modelos ou
  árvore de uplift) é o passo seguinte, mas com efeitos desse tamanho tende a ajustar ruído.
