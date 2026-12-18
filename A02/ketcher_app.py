"""Local A02 workbench. Start with python -m streamlit run ketcher_app.py."""
from pathlib import Path

import streamlit as st
from langsmith import tracing_context
from streamlit_ketcher import st_ketcher

from harness import ToolFailure, connection
from langchain_pipeline import build_chain


BASE = Path(__file__).resolve().parent
BACKENDS = {"FastMCP + ChemCrow": "chemcrow", "FastMCP": "fastmcp"}
EXAMPLES = {
    "Уксусная кислота": ("CC(O)=O", "OC(C)=O"),
    "Положение метки ¹³C": ("[13CH3]C(=O)O", "C[13C](=O)O"),
    "Этанол и диметиловый эфир": ("CCO", "COC"),
}
state = st.session_state


def load_pair(pair):
    """Remount both editors, so old canvases cannot override the new pair."""
    state.pair = list(pair)
    state.revision = state.get("revision", 0) + 1
    state.pop("last_result", None)


def input_pair(draw):
    if draw:
        st.caption(
            "Нарисуйте две структуры. После каждого изменения нажмите Apply под "
            "соответствующим рисунком. Сравниваются только строки, показанные ниже."
        )
    else:
        st.caption("Введите по одной строке SMILES в каждое поле. Нажмите Enter для подтверждения.")
    for i, column in enumerate(st.columns(2, gap="medium")):
        field = "AB"[i]
        with column:
            if draw:
                st.markdown(f"**Структура {field}**")
                value = st_ketcher(
                    state.pair[i], height=400, molecule_format="SMILES",
                    key=f"draw_{field}_{state.revision}",
                )
                state.pair[i] = value or ""
                st.code(state.pair[i] or "Нет подтверждённой строки", language=None)
            else:
                state.pair[i] = st.text_input(
                    f"SMILES {field}", value=state.pair[i],
                    key=f"text_{field}_{state.revision}",
                )
    return tuple(state.pair)


def show_result(result):
    if result["label"] == "invalid":
        field = result["invalid_field"].upper()
        st.warning(f"invalid · Некорректная запись в поле {field}. Проверьте SMILES и повторите сравнение.")
    else:
        if result["label"] == "same":
            st.success("same · Полные ключи InChIKey совпадают.")
        else:
            st.info("different · Полные ключи InChIKey различаются.")
        for field, column in zip("ab", st.columns(2)):
            with column:
                st.caption(f"InChIKey {field.upper()}")
                st.code(result[f"key_{field}"], language=None)
        if result.get("tanimoto") is not None:
            st.metric("Сходство по Танимото", f"{result['tanimoto']:.4f}")
            st.caption("Даже при сходстве 1,0000 ключи могут различаться. Метка зависит от полных InChIKey.")
    with st.expander("Журнал действий"):
        st.dataframe(result["events"], hide_index=True)
    with st.expander("Инструменты · JSON для OpenAI function calling"):
        st.caption("Клиент преобразовал описания MCP в StructuredTool и экспортировал их в JSON. Запрос к API не отправлялся.")
        st.json(result["tool_schemas"])


def main():
    st.set_page_config(page_title="A02 · Сравнение молекул", layout="wide")
    st.title("Сравнение молекул")
    st.caption("A02 · LangChain управляет проверкой через FastMCP и RDKit. Языковая модель не требуется.")
    diagram = BASE / "report" / "A02_Pipeline.png"
    if diagram.is_file():
        with st.expander("Как устроен pipeline · LangChain, Harness, Tools и Skills"):
            st.image(str(diagram), width="stretch")
            st.caption(
                "При подключении клиент читает tools/list и создаёт инструменты LangChain. "
                "После сравнения откройте раздел «Инструменты», чтобы посмотреть их JSON."
            )
    if "pair" not in state:
        load_pair(("", ""))

    mode, server, sample, use, clear = st.columns([1.3, 1.45, 1.8, 0.9, 0.85], vertical_alignment="bottom")
    draw = mode.radio("Ввод", ["Ketcher", "SMILES"], horizontal=True) == "Ketcher"
    backend = BACKENDS[server.selectbox("Сервер", list(BACKENDS))]
    example = sample.selectbox("Пример", list(EXAMPLES), index=1)
    use.button("Загрузить", on_click=load_pair, args=(EXAMPLES[example],))
    clear.button("Очистить", on_click=load_pair, args=(("", ""),))

    pair = input_pair(draw)
    inputs = (backend, pair)
    if st.button("Сравнить структуры", type="primary", disabled=not all(pair)):
        state.pop("last_result", None)
        try:
            with st.spinner("Запускаем локальный сервер и проверяем структуры…"):
                with tracing_context(enabled=False), connection(BASE, backend=backend) as client:
                    a, b = pair
                    result = build_chain(client, BASE).invoke({"a": a, "b": b})
            state.last_result = (inputs, result)
        except (ToolFailure, OSError, ValueError):
            st.error("Ошибка локального сервера. Проверьте зависимости и повторите запуск. Метка не присвоена.")

    if state.get("last_result", (None,))[0] == inputs:
        show_result(state.last_result[1])
    else:
        state.pop("last_result", None)


if __name__ == "__main__":
    main()
