"""Testa o app de retenção (app/retencao.py e app/app_retencao.py; decisão 142).

Sem custo (padrão): respostas da IA simuladas.
- travas: Parado, anual, fora do corte e grupo de controle não geram; mensal em risco gera;
- privacidade: o prompt não leva user_id, idade, sexo, cidade, e-mail nem o texto do onboarding;
- leitura da resposta: JSON válido passa; recusa do modelo e resposta cortada viram erro claro;
- conferência do briefing: pega tamanho, emojis, termos proibidos, preço, link, variante e número inventado;
- o app Marimo roda de ponta a ponta sem chave da API.
Com custo (só com --real e ANTHROPIC_API_KEY no .env): gera a mensagem de 2 assinantes de verdade e grava
saidas/mensagens_geradas.md (texto, conferência, tokens e custo), que vira a captura do deck.

Uso: python src/17_testar_app.py [--real]
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))
import retencao as rt  # noqa: E402

REAL = "--real" in sys.argv
perfil = rt.carregar_perfil()
print(f"[leitura] perfil de 30/09: {len(perfil):,} linhas")


# ------------------------------------------------------------------------------------------- 1) travas
def caso(rotulo, q):
    r = perfil.query(q).sort_values("score").iloc[0]
    pode, motivo = rt.travas(r, rt.pontuar(r))
    return rotulo, r, pode, motivo


esperado = [
    (caso("Parado no corte", "persona == 'Parado (anual dormente)' and dentro_do_corte == 1"), False),
    (caso("Esfriando anual no corte", "persona == 'Esfriando' and plano_atual == 'anual' and dentro_do_corte == 1"), False),
    (caso("Mensal fora do corte", "plano_atual == 'mensal' and dentro_do_corte == 0 and persona == 'Engajado no app'"), False),
    (caso("Mensal no corte, no controle", "plano_atual == 'mensal' and dentro_do_corte == 1 and grupo_controle and persona != 'Parado (anual dormente)'"), False),
    (caso("Mensal no corte, fora do controle", "plano_atual == 'mensal' and dentro_do_corte == 1 and not grupo_controle and persona == 'Esfriando'"), True),
]
for (rotulo, r, pode, motivo), deve in esperado:
    assert pode == deve, (rotulo, pode, motivo)
    if rotulo == "Mensal fora do corte":  # Engajado abaixo do corte: sem cupom, mas recebe o desafio (decisão 143)
        assert "desafio" in motivo and rt.pontuar(r)["acao"] == rt.ACAO_DESAFIO, motivo
    print(f"[trava] {rotulo}: {'gera' if pode else 'não gera'} · {motivo[:70]}")

# ------------------------------------------------------------------------------------------ 2) privacidade
alvo = esperado[-1][0][1]
entrada = rt.entrada_prompt(alvo)
texto_prompt = rt.SISTEMA + rt.mensagem_usuario(entrada)
for campo in ["user_id", "assinatura_id", "idade", "sexo", "uf", "objetivo_texto", "email"]:
    assert campo not in entrada, campo
for valor in [alvo.user_id, alvo.assinatura_id, str(alvo.uf)]:
    assert valor not in texto_prompt, valor
print(f"[privacidade] prompt sem identificadores nem dados pessoais: ok ({len(entrada)} campos)")


# ------------------------------------------------------------------------------- 3) leitura da resposta (simulada)
def cliente_falso(corpo: dict | None, stop="end_turn", modelo=rt.MODELO_GENAI):
    def create(**kw):
        assert kw["output_config"]["format"]["schema"] == rt.ESQUEMA and kw["system"] == rt.SISTEMA
        assert "user_id" not in kw["messages"][0]["content"]
        conteudo = [SimpleNamespace(type="text", text=json.dumps(corpo, ensure_ascii=False))] if corpo else []
        return SimpleNamespace(stop_reason=stop, stop_details=SimpleNamespace(category="teste"), content=conteudo,
                               usage=SimpleNamespace(input_tokens=1500, output_tokens=250), model=modelo, _request_id="req_teste")
    msgs = SimpleNamespace(create=create)
    return SimpleNamespace(messages=msgs, beta=SimpleNamespace(messages=msgs))


boa = {"gerar": True, "variante": entrada["variante"], "oferta": rt.OFERTA_CUPOM, "motivo_recusa": "",
       "chamado": "Quero meu plano", "mensagem": f"Oi! Vi que você treinou {entrada['treinos_14d']} vezes nas últimas 2 semanas. Montei um plano "
       "curto para você voltar ao ritmo no seu tempo 💪 E nas próximas 3 mensalidades você paga R$ 27,93 com 30% de desconto."}
g = rt.gerar_mensagem(entrada, cliente_falso(boa))
assert rt.conferir(g["resposta"], entrada) == [], rt.conferir(g["resposta"], entrada)
assert abs(g["custo_brl"] - rt.custo_brl(rt.MODELO_GENAI, 1500, 250)) < 1e-12
print(f"[resposta] JSON válido lido e aprovado na conferência · custo simulado R$ {g['custo_brl']:.4f}")
for stop in ["refusal", "max_tokens"]:
    try:
        rt.gerar_mensagem(entrada, cliente_falso(None, stop=stop))
        raise AssertionError(f"{stop} deveria virar erro")
    except RuntimeError as e:
        print(f"[resposta] {stop} vira erro claro: {e}")

# ------------------------------------------------------------------------------------- 4) conferência do briefing
ruins = {
    "longa demais": {"mensagem": boa["mensagem"] + " Bora!" * 80},
    "emojis demais": {"mensagem": boa["mensagem"] + " 🔥🏃✨"},
    "termo proibido": {"mensagem": boa["mensagem"] + " Não vá cancelar!"},
    "preço fora da oferta": {"mensagem": boa["mensagem"].replace("27,93", "19,90")},
    "link": {"mensagem": boa["mensagem"] + " Acesse bit.ly/vitaliza"},
    "variante trocada": {"variante": next(v for v in rt.VARIANTES if v != entrada["variante"])},
    "número inventado": {"mensagem": boa["mensagem"].replace(f"{entrada['treinos_14d']} vezes", "47 vezes")},
    "chamado longo": {"chamado": "Quero meu plano personalizado agora mesmo"},
}
for nome, troca in ruins.items():
    problemas = rt.conferir(rt.Resposta(**{**boa, **troca}), entrada)
    assert problemas, nome
    print(f"[conferência] {nome}: pego ({problemas[0][:60]})")
recusa = rt.Resposta(**{**boa, "gerar": False, "mensagem": "", "chamado": "", "motivo_recusa": "persona Parado"})
assert rt.conferir(recusa, entrada) == []
print("[conferência] recusa com motivo: aceita")

# ------------------------------------------------------------------------------------------ 5) app de ponta a ponta
sys.path.insert(0, str(RAIZ / "app"))
from app_retencao import app  # noqa: E402

_, defs = app.run()
assert defs["linha"].user_id == rt.CASOS[next(iter(rt.CASOS))] and defs["pode"] is True
print(f"[app] roda sem chave: {defs['linha'].user_id} · risco {defs['risco']['probabilidade_saida_60d']:.3f} · pode gerar: {defs['pode']}")
print("[testes] tudo ok, sem custo")

# ----------------------------------------------------------------------------------- 6) chamada real (opcional)
if REAL:
    assert rt.tem_chave(), "falta ANTHROPIC_API_KEY no .env"
    eng = perfil[(perfil.persona == "Engajado no app") & (perfil.plano_atual == "mensal") & (perfil.dentro_do_corte == 1)
                 & ~perfil.grupo_controle].sort_values("score")
    alvos = [("Esfriando · s_060134 (briefing)", rt.achar(perfil, "s_060134")),
             ("Engajado no app mensal no corte (score mediano)", eng.iloc[len(eng) // 2])]
    md = ["# Mensagens de retenção geradas pelo app (30/09/2026)", "",
          f"> Gerado por `src/17_testar_app.py --real` com `{rt.MODELO_GENAI}` (esforço `{rt.ESFORCO_GENAI}`), o prompt de "
          "`app/prompt_sistema.md` e os dados de cada assinante abaixo. Decisão 142.", ""]
    total = 0.0
    for rotulo, r in alvos:
        risco = rt.pontuar(r)
        pode, motivo = rt.travas(r, risco)
        assert pode, (rotulo, motivo)
        ent = rt.entrada_prompt(r)
        g = rt.gerar_mensagem(ent)
        prob = rt.conferir(g["resposta"], ent)
        total += g["custo_brl"]
        print(f"\n[real] {rotulo} · {r.user_id} · risco {risco['probabilidade_saida_60d']:.3f}\n{g['resposta'].mensagem}\n"
              f"  chamado: {g['resposta'].chamado} · conferência: {prob or 'ok'} · {g['tokens_entrada']}+{g['tokens_saida']} tokens · "
              f"R$ {g['custo_brl']:.4f} · {g['segundos']:.1f} s")
        md += [f"## {rotulo}", "",
               f"- Assinante `{r.user_id}` · persona {r.persona} · plano {r.plano_atual} · risco em 60 dias "
               f"{100 * risco['probabilidade_saida_60d']:.1f}% (corte {100 * risco['threshold']:.1f}%) · variante `{ent['variante']}`".replace(".", ","),
               f"- Dados enviados à IA: `{json.dumps(ent, ensure_ascii=False)}`", "",
               "**Mensagem:**", "", "> " + g["resposta"].mensagem.replace("\n", "\n> "), "",
               f"**Botão:** {g['resposta'].chamado}", "",
               f"**Conferência do briefing:** {'passou em todas as regras' if not prob else '; '.join(prob)}", "",
               f"Modelo `{g['modelo']}` · {g['tokens_entrada']} tokens de entrada, {g['tokens_saida']} de saída · "
               f"R$ {g['custo_brl']:.4f} · {g['segundos']:.1f} s".replace(".", ","), ""]
    (RAIZ / "saidas" / "mensagens_geradas.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n[real] custo total R$ {total:.4f} · saidas/mensagens_geradas.md")
