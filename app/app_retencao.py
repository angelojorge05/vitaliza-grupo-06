import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Vitaliza · risco de saída e mensagem de retenção")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo

    _pasta = Path(mo.notebook_dir() or Path.cwd() / "app")
    sys.path.insert(0, str(_pasta))
    import retencao as rt
    return mo, rt


@app.cell
def _(mo, rt):
    mo.md(
        f"""
        # Vitaliza · risco de saída e mensagem de retenção

        Protótipo do plano de retenção (decisões 139 a 142). Para cada assinante ativo em **30/09/2026**:

        1. o **modelo de churn** (XGBoost, AUC 0,915 em dados que não viu) calcula o risco de sair em 60 dias;
        2. a **persona** e o **plano** definem a ação, com as travas do plano (não acordar o Parado, grupo de controle);
        3. a **IA generativa** ({rt.MODELO_GENAI}) escreve a mensagem de WhatsApp a partir do segmento, do risco
           e do comportamento do assinante, seguindo o briefing de negócio (`saidas/briefing_genai.md`).
        """
    )
    return


@app.cell
def _(rt):
    perfil = rt.carregar_perfil()
    _eng = perfil[(perfil.persona == "Engajado no app") & (perfil.plano_atual == "mensal")
                  & (perfil.dentro_do_corte == 1) & ~perfil.grupo_controle].sort_values("score")
    casos = {**rt.CASOS, "Engajado no app mensal dentro do corte (score mediano)": _eng.iloc[len(_eng) // 2].user_id}
    return casos, perfil


@app.cell
def _(mo, perfil):
    modo = mo.ui.radio(options=["Casos do deck", "Buscar na base"], value="Casos do deck", label="Como escolher", inline=True)
    f_persona = mo.ui.dropdown(options=["Todas"] + sorted(perfil.persona.unique()), value="Todas", label="Persona")
    f_plano = mo.ui.dropdown(options=["Todos", "mensal", "anual"], value="mensal", label="Plano")
    f_corte = mo.ui.switch(value=True, label="Só quem está dentro do corte de risco")
    return f_corte, f_persona, f_plano, modo


@app.cell
def _(casos, f_corte, f_persona, f_plano, mo, modo, perfil):
    if modo.value == "Casos do deck":
        escolha = mo.ui.dropdown(options=casos, value=next(iter(casos)), label="Assinante")
        _controles = mo.hstack([modo, escolha], justify="start", gap=2)
    else:
        _q = perfil
        if f_persona.value != "Todas":
            _q = _q[_q.persona == f_persona.value]
        if f_plano.value != "Todos":
            _q = _q[_q.plano_atual == f_plano.value]
        if f_corte.value:
            _q = _q[_q.dentro_do_corte == 1]
        _q = _q.sort_values("score", ascending=False).head(300)
        _ops = {f"{u} · risco {s:.0%} · {p} {pl}": u for u, s, p, pl in zip(_q.user_id, _q.score, _q.persona, _q.plano_atual)}
        escolha = mo.ui.dropdown(options=_ops, value=next(iter(_ops)) if _ops else None,
                                 label=f"Assinante (300 de maior risco entre {len(_q):,} no filtro)".replace(",", "."))
        _controles = mo.vstack([modo, mo.hstack([f_persona, f_plano, f_corte], justify="start", gap=2), escolha])
    _controles
    return (escolha,)


@app.cell
def _(escolha, mo, perfil, rt):
    mo.stop(escolha.value is None, mo.callout("Nenhum assinante neste filtro.", kind="warn"))
    linha = rt.achar(perfil, escolha.value)
    risco = rt.pontuar(linha)
    explicacao = rt.explicar(linha)
    _p = risco["probabilidade_saida_60d"]
    _cor = "danger" if risco["classe"] == "risco" else "success"
    mo.vstack([
        mo.md(f"## 1 · Risco de saída · `{linha.user_id}`"),
        mo.hstack([
            mo.stat(value=f"{_p:.1%}".replace(".", ","), label="Risco de sair em 60 dias",
                    caption=f"corte do plano: {risco['threshold']:.1%}".replace(".", ","), bordered=True),
            mo.stat(value=linha.persona, label="Persona", caption=f"plano {linha.plano_atual}", bordered=True),
            mo.stat(value="dentro do corte" if risco["classe"] == "risco" else "fora do corte", label="Classe",
                    caption="1.500 contatáveis de maior risco em 30/09", bordered=True),
        ], justify="start", gap=1),
        mo.callout(mo.md(f"**Ação do plano:** {risco['acao']}"), kind=_cor),
        mo.md("**Por que este risco:** as 5 variáveis que mais empurram o score deste assinante "
              "(contribuição de cada uma no próprio XGBoost; positivo aumenta o risco)."),
        mo.ui.table(explicacao, selection=None, show_column_summaries=False),
    ])
    return linha, risco


@app.cell
def _(json, linha, mo, risco, rt):
    pode, motivo = rt.travas(linha, risco)
    entrada = rt.entrada_prompt(linha)
    _prompt = mo.accordion({
        "Ver o que vai para a IA (sem nome, idade, cidade, e-mail ou texto livre)": mo.vstack([
            mo.md("**Instrução de sistema** (`app/prompt_sistema.md`, do briefing):"),
            mo.plain_text(rt.SISTEMA),
            mo.md("**Dados do assinante:**"),
            mo.plain_text(json.dumps(entrada, ensure_ascii=False, indent=1)),
        ])
    })
    mo.vstack([
        mo.md("## 2 · Pode receber mensagem?"),
        mo.callout(mo.md(("**Sim.** " if pode else "**Não.** ") + motivo), kind="success" if pode else "warn"),
        _prompt,
    ])
    return entrada, pode


@app.cell
def _():
    import html
    import json
    return html, json


@app.cell
def _(mo, pode, rt):
    _chave = rt.tem_chave()
    botao = mo.ui.run_button(label=f"Gerar mensagem com {rt.MODELO_GENAI}", kind="success", disabled=not (pode and _chave))
    _aviso = (mo.md("") if _chave else mo.callout(mo.md(
        "Geração desligada: falta `ANTHROPIC_API_KEY` no arquivo `.env` da raiz do projeto. "
        "O risco, a ação e o prompt acima funcionam sem ela."), kind="info"))
    mo.vstack([mo.md("## 3 · Mensagem de retenção"), _aviso, botao])
    return (botao,)


@app.cell
def _(botao, entrada, html, linha, mo, rt):
    mo.stop(not botao.value, mo.md("_Clique no botão para gerar a mensagem._"))
    try:
        with mo.status.spinner(title="Escrevendo a mensagem..."):
            _g = rt.gerar_mensagem(entrada)
    except Exception as _e:  # mostra o erro na tela em vez de derrubar o app
        mo.stop(True, mo.callout(mo.md(f"**Não foi possível gerar:** {type(_e).__name__}: {_e}"), kind="danger"))
    _r = _g["resposta"]
    _problemas = rt.conferir(_r, entrada)
    if _r.gerar:
        _bolha = mo.Html(
            "<div style='max-width:420px;background:#dcf8c6;border-radius:10px;padding:12px 14px;"
            "font-family:system-ui;font-size:15px;line-height:1.4;box-shadow:0 1px 1px #0002;white-space:pre-wrap'>"
            f"{html.escape(_r.mensagem)}"
            f"<div style='margin-top:10px;text-align:center;border-top:1px solid #0001;padding-top:8px;color:#128c7e;"
            f"font-weight:600'>{html.escape(_r.chamado)}</div></div>")
    else:
        _bolha = mo.callout(mo.md(f"**A IA recusou gerar:** {_r.motivo_recusa}"), kind="warn")
    _conf = (mo.callout(mo.md("**Conferência do briefing:** passou em todas as regras (tamanho, emojis, termos "
                              "proibidos, preço, link, variante, números)."), kind="success") if not _problemas else
             mo.callout(mo.md("**Conferência do briefing encontrou problemas:**\n\n" +
                              "\n".join(f"- {p}" for p in _problemas)), kind="danger"))
    mo.vstack([
        mo.md(f"**Para:** `{linha.user_id}` · {linha.persona} · variante `{_r.variante}` · {len(_r.mensagem)} caracteres"),
        _bolha,
        _conf,
        mo.md(f"Modelo `{_g['modelo']}` · {_g['tokens_entrada']} tokens de entrada e {_g['tokens_saida']} de saída · "
              f"custo **R$ {_g['custo_brl']:.4f}**".replace(".", ",") + f" · {_g['segundos']:.1f} s".replace(".", ",")),
    ])
    return


if __name__ == "__main__":
    app.run()
