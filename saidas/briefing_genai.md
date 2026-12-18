# Briefing da GenAI · mensagem de retenção do segmento principal

> Insumo do Passo 7 do Board Deck: é o briefing de negócio que a Tecnologia coloca no prompt do app.
> Ele usa o mesmo segmento do Slide 2, o mesmo corte do Slide 4 e a mesma oferta e o mesmo custo do Slide 5
> e da planilha `roi_plano_retencao.xlsx`. Atualizado em 12/12 para a segmentação de referência (decisões 47 e 140)
> e o modelo final (decisão 139); números do corte refeitos em 15/12 com o modelo regravado (decisão 141). Corte, premissas e conteúdo decididos pelo grupo em 17/12: corte entre os contatáveis (D2 opção B, decisão 146), resgate do cupom de 30% e sem contagens por variante (decisão 147).

## 1. Para quem

**Segmento principal: mensal ativo em risco.** É o assinante do plano mensal, de um dos três grupos que
podem ser contatados (Engajado no app, Engajado com relógio, Esfriando), que está entre os 1.500 de maior
risco no score de 60 dias dentre os que podem ser contatados.

| | Valor em 30/09/2026 | Fonte |
|---|---|---|
| Elegíveis | 1.384 (665 Engajado no app, 386 Engajado com relógio, 333 Esfriando) | `score_30set_referencia.csv` (src/13 e src/15) |
| Recebem a mensagem | 1.246, porque 10% ficam no grupo de controle e não recebem nada | planilha, aba ROI, linha 20 |
| Corte no score | risco em 60 dias ≥ 0,2279 (o menor score entre os 1.500 contatáveis de maior risco; modelo XGBoost) | `modelos/modelo_churn.joblib` |
| Canal | WhatsApp (R$ 0,40 por envio, teto de 1.500 por mês) | case v1 |
| Perfil mediano | 2,6 meses de casa; 12% já desligaram a renovação | `base_assinantes_2026-09-30` |
| Pagamento | 61% pela loja (Google Play 41%, App Store 20%), 39% pelo site (cartão 27%, Pix 12%) | `base_assinantes_2026-09-30` |

**Fica fora, e o app deve recusar gerar mensagem:**
- **Parado (anual dormente) e Esfriando anual:** na campanha de agosto, o Parado que recebeu mensagem desligou mais a renovação (35,3% contra 6,7% no controle); no Esfriando anual, indício de piora na saída (decisão 52).
- **Grupo de controle (10%):** sem ele, não há como medir se a mensagem funciona.
- **Qualquer assinante abaixo do corte, ou do plano anual:** a oferta do briefing é a do mensal.

## 2. Objetivo da mensagem

Fazer o assinante **voltar a treinar e ficar mais 3 meses**, com uma oferta do case: **30% de desconto nas
próximas 3 mensalidades** (R$ 27,93 em vez de R$ 39,90). Junto vai um **plano de treino personalizado**,
que não tem custo direto.

Como medir: a saída em 60 dias de quem recebeu, comparada à do controle. A meta da semana 10 do deck é um
uplift ≥ 1,5 pp nas personas ativas. Na campanha de agosto, o cupom reduziu a saída dos mensais em 5,7 pp
(IC 3,4 a 8,1 pp).

## 3. Por que o assinante pode estar saindo, e qual mensagem testar

A mensagem não pode afirmar o motivo, porque o dado não o mostra. Mas os dados dão uma pista diferente
para cada caso, e cada pista vira uma **variante da mensagem**, sorteada dentro do segmento. Esse é o teste
embutido.

| Situação no dado (`meta_situacao`) | Hipótese do grupo | Gancho da mensagem |
|---|---|---|
| A meta do onboarding vence nos próximos 60 dias | O assinante treina para um prazo e pode sair depois dele | Reta final: um plano para chegar à data |
| A meta passou há até 90 dias | O prazo passou e o motivo para pagar acabou | Próximo objetivo: o que vem depois |
| Sem meta com data | O treino esfriou (semanas paradas, queda de minutos) | Voltar ao ritmo, com um plano curto |
| Meta distante ou que passou há mais de 90 dias | Sem gancho de prazo | Mesmo gancho de "sem meta" |

As contagens por variante saíram deste briefing (decisão do grupo, 17/12): dependiam de um arquivo
que não está no projeto. O app calcula a variante de cada assinante a partir dos dados de 30/09 (`src/16`).

Na base, quem tem a meta vencendo nos próximos 60 dias, ou vencida há até 90 dias, sai quase o dobro: 17,5% a
22,6% em 60 dias, contra 9,9% a 11,6% de quem não tem meta com data (`bloco3_hipoteses.md`, fotos de 31/05 e 31/07). Por isso o prazo é o gancho mais forte que o dado oferece.

## 4. Dados que entram no prompt

Só entram categorias e números do comportamento. Ficam fora o texto livre do onboarding, a idade, o sexo,
o e-mail, a cidade e qualquer identificador. O app junta a mensagem ao assinante pelo `assinatura_id`
depois da geração, fora do prompt.

| Campo | O que é | Exemplo | Como a mensagem usa |
|---|---|---|---|
| `persona` | Grupo do Slide 2 | Engajado no app | Escolhe o jeito de falar do treino: pelo app, pelo relógio, voltar ao ritmo (Esfriando) |
| `variante` | Gancho sorteado (seção 3) | proxima_meta | Define o gancho da mensagem |
| `objetivo_cat` | Objetivo declarado, em categoria | estetica | Fala do objetivo com palavras gerais, sem citar o texto da pessoa |
| `evento` | Tipo de evento ligado à meta, se houver | trabalho | Cita o tipo de evento, nunca a data exata |
| `nivel` | Nível declarado | iniciante | Ajusta a intensidade do plano sugerido |
| `dias_pretendidos` | Dias por semana que a pessoa queria treinar | 4 | Base do plano personalizado |
| `dias_ativos_mes` | Dias com treino no último mês | 7 | Mostra quanto já treinou, sem cobrar |
| `treinos_14d` | Treinos nas últimas 2 semanas | 2 | Mesmo uso |
| `semanas_paradas_8s` | Semanas sem treino nas últimas 8 | 2 | Mesmo uso |
| `pct_ar_livre` | % dos treinos ao ar livre | 17% | Sugere treino de rua ou indoor |
| `usa_relogio` | Mais da metade dos treinos vem do relógio | não | Para quem usa relógio, o plano vai para o relógio |
| `renovacao_desligada` | Já desligou a renovação | não | Se sim, o convite é para religar com o desconto |
| `oferta` | Fixa: 30% por 3 meses, R$ 27,93/mês | — | É a única oferta que pode aparecer |

**Não entram no prompt:**
- **O score de risco:** ele decide quem recebe, mas a mensagem não pode dizer que a pessoa "está para sair".
- **O canal de cobrança:** ele muda como aplicar o desconto (ver pendências), não o texto da mensagem.

## 5. Tom, formato e tamanho

- **Tom:** de treinador próximo, positivo e direto. Trata por "você". Sem culpa ("sentimos sua falta",
  "você sumiu") e sem urgência falsa ("só hoje").
- **Formato:** WhatsApp em texto simples. No máximo 2 emojis e nenhum link encurtado. Um único chamado
  para a ação, que leva ao plano personalizado e ao desconto dentro do app.
- **Tamanho:** até 450 caracteres, em 3 partes: (1) reconhecer o que a pessoa já fez ou quer,
  (2) o plano, (3) a oferta e o chamado.
- **Idioma:** português do Brasil.

## 6. Restrições: o que a mensagem não pode fazer

1. **Oferecer qualquer coisa além do desconto de 30% por 3 meses e do plano personalizado.** Nada de mês
   grátis (é oferta do anual), pausa, brinde, desconto maior ou preço diferente de R$ 27,93.
2. **Prometer resultado** de corpo, peso, saúde, tempo de prova ou desempenho ("você vai emagrecer",
   "vai baixar seu tempo").
3. **Falar de saúde ou dar conselho médico**, nem mencionar lesão, doença ou remédio, mesmo que o
   objetivo seja "saúde" ou "mental".
4. **Dizer ou insinuar que a pessoa vai cancelar**, citar o score ou usar a palavra "cancelar".
5. **Citar dado sensível ou que a pessoa não espera** que o app saiba: idade, sexo, cidade, o texto que
   ela escreveu no onboarding, a data exata da meta, pessoas que ela segue ou que saíram.
6. **Inventar números** de treino. Só pode usar os números recebidos e arredondados para baixo.
7. **Mencionar concorrentes** (Strava ou outros).

## 7. Saída que o app espera do modelo

```json
{
  "gerar": true,
  "variante": "proxima_meta",
  "mensagem": "texto de até 450 caracteres",
  "chamado": "texto do botão, até 25 caracteres",
  "oferta": "30% por 3 meses",
  "motivo_recusa": null
}
```

Se a entrada for da persona "Parado (anual dormente)", do plano anual, de alguém marcado como controle ou com
dado faltando, o modelo devolve `"gerar": false` e o motivo da recusa. O app também confere isso antes de
chamar o modelo; a recusa do modelo é uma segunda trava.

## 8. Instrução de sistema sugerida para o app

```text
Você escreve mensagens de WhatsApp da Vitaliza, app de treino por assinatura, para assinantes do plano
mensal. Objetivo: convidar a pessoa a voltar ao ritmo de treino com um plano personalizado e oferecer 30%
de desconto nas próximas 3 mensalidades (R$ 27,93 em vez de R$ 39,90). Essa é a única oferta permitida.

Use só os dados recebidos. Fale como um treinador próximo: positivo, direto, tratando por "você", sem culpa
e sem urgência falsa. Até 450 caracteres, no máximo 2 emojis, um único chamado para a ação.

Nunca: prometa resultado de corpo, peso, saúde ou desempenho; fale de saúde, lesão ou remédio; diga ou
insinue que a pessoa vai cancelar; cite idade, sexo, cidade, a data exata da meta ou o texto que a pessoa
escreveu; invente números; cite concorrentes; ofereça outra coisa além do desconto e do plano.

Siga o gancho da variante: "reta_final" (a meta está chegando), "proxima_meta" (a meta passou: proponha a
próxima) ou "voltar_ao_ritmo" (sem meta com data).

Se a persona for "Parado (anual dormente)", o plano não for mensal ou faltar dado, não escreva: devolva
"gerar": false com o motivo. Responda só com o JSON pedido.
```

Custo: essa instrução mais os dados de um assinante ficam perto de 1.500 tokens de entrada e 250 de saída.
Essa é a premissa da planilha do ROI (Premissas, linhas 29 e 30). Se o app usar outro tamanho, atualize a
planilha.

## 9. Dois assinantes reais para testar o app (30/09/2026)

| | `s_053923` | `s_060134` |
|---|---|---|
| Persona (referência) | Engajado no app | Esfriando |
| Score de risco em 60 dias | 0,118 no modelo final: **fora do corte de 0,2279** (era 0,273 na logística) | 0,323 no modelo final (dentro do corte) |
| Pagamento | site, cartão | site, cartão |
| Tempo de casa | 4,2 meses | 1,2 mês |
| Dias ativos no mês · treinos em 14 dias · semanas paradas em 8 | 7 · 2 · 2 | 3 · 3 · 4 |
| % ao ar livre | 17% | 91% |
| Objetivo · evento · meta | estética · trabalho · passou há até 90 dias | sem texto útil · nenhum · sem meta |
| Nível · dias pretendidos | iniciante · 4 | iniciante · 3 |
| Renovação | ligada | ligada |
| Variante | `proxima_meta` | `voltar_ao_ritmo` |

Fonte: `risco_60d_30set.csv`, `base_assinantes_fotos`, `features_bloco2` e `features_bloco3`, na foto de
30/09. Com o modelo final, só `s_060134` continua elegível: para o segundo teste, use um Engajado mensal do
corte (`saidas/tres_clientes.md` e `score_30set_referencia.csv`). Decisão do grupo (17/12): o deck mostra o
prompt e as regras de conferência do app, que funcionam sem chave; não há captura de mensagem gerada por
chamada real à IA.

## 10. Conferência de alinhamento (Passo 7)

| Item | Slide | Neste briefing | Igual? |
|---|---|---|---|
| Segmento | 2 | Mensais de Engajados e Esfriando | Sim, segmentação de referência (decisão 47) |
| Corte | 4 | Top 1.500 contatáveis do score (≥ 0,2279) | Sim (D2, opção B, decisão 146) |
| Exclusão do Parado e do Esfriando anual | 4 e 6 | O app recusa | Sim |
| Oferta e custo | 5 | 30% por 3 meses, WhatsApp, 1.246 envios, 30% de resgate | Sim (planilha, aba ROI) |
| Custo de IA | 5 | 1.500 + 250 tokens por mensagem | Sim (planilha, Premissas) |
| Teste embutido | 5 e 6 | 3 variantes sorteadas mais controle de 10% | Sim |

## 11. Pendências para o grupo e a Tecnologia

- **Desconto na loja:** 61% do segmento paga pelo Google Play ou pela App Store. A Tecnologia precisa
  dizer se o desconto de 30% pode ser aplicado nesses canais (oferta promocional da loja) ou só no site.
  Se for só no site, o alcance real do cupom cai para cerca de 39% do segmento, e a planilha precisa mudar.
- **Variantes:** o grupo aprova as três variantes da seção 3 ou fica com uma só.
- **Desafio por push e e-mail:** é a outra ação do deck, de custo quase zero. Ganha um briefing próprio
  se o app também gerar essas mensagens.
- **Captura de tela:** decidido em 17/12 que o deck mostra o prompt e as regras de conferência, sem chamada real.
