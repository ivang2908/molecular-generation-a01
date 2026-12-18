# A02 · Сравнение молекул по SMILES

**Гордиенко Иван Алексеевич · ФИИ МГУ**

**[Отчёт о Ketcher, LangChain, FastMCP и ChemCrow (PDF, 5 страниц)](report/A02_FastMCP.pdf)** · [XeLaTeX](report/A02_FastMCP.tex)

[Первый слайд со схемой pipeline (PDF, 16∶9)](report/A02_Pipeline.pdf) · [Исходник слайда](report/A02_Pipeline.tex) · [Изображение в Ketcher](report/A02_Pipeline.png)

[Локальный эксперимент (PDF)](report/A02_report.pdf) · [Пилот четырёх моделей (PDF)](report/A02_MultiModel_Pilot.pdf)

[Исходный ноутбук](A02_MultiModel.ipynb) · [Ноутбук с FastMCP](A02_FastMCP.ipynb)

Задача агента — по двум строкам SMILES определить, совпадают ли полные стандартные InChIKey. Если хотя бы одна строка не проходит проверку, агент возвращает `invalid`. Для двух корректных строк возможны ответы `same` и `different`. Поиск и загрузка [инструкции](skills/compare/SKILL.md) предшествуют химическим вычислениям на локальном сервере MCP с RDKit.

## Как нарисовать и сравнить две структуры

В [локальном приложении](ketcher_app.py) есть два редактора [Ketcher](https://github.com/epam/ketcher), ручной ввод SMILES и три готовых примера. Для запуска из корня репозитория в отдельном окружении Python выполните

```bash
cd A02
python -m pip install -r requirements-ketcher.txt
python -m streamlit run ketcher_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

1. Выберите **FastMCP + ChemCrow**. В режиме **Ketcher** нарисуйте структуры A и B. Для быстрой проверки выберите **Положение метки ¹³C** и нажмите **Загрузить**.
2. После редактирования нажмите **Apply** под каждым изменённым рисунком. Проверьте SMILES внизу. Клиент сравнивает последние подтверждённые строки.
3. Нажмите **Сравнить структуры**. Для примера с ¹³C ответ будет `different`, хотя сходство равно 1. В журнале видны имена инструментов и порядок действий. Если строка некорректна, приложение укажет поле с ошибкой.

Редактор работает через [streamlit-ketcher](https://pypi.org/project/streamlit-ketcher/0.0.1/). Запросов к языковым моделям нет, ключ не требуется. В проверке через браузер циклогексан и циклопентадиен дали `C1CCCCC1` и `C1C=CC=C1`, ответ `different` и сходство 0,1000. Эта пара не входит в контрольные 30.

## Как устроен harness

```mermaid
flowchart TD
    K["Два рисунка Ketcher"] -->|Apply| S["SMILES A и B"]
    F["Текст или CSV"] --> S
    S --> P["LangChain · validate_pair"]
    P --> H["harness.py · инструкция compare"]
    A["Агент ChemCrow"] -.->|ComparePair| H
    H -.->|Отдельный пилот| L["Модель через ProxyAPI"]
    L -.->|Следующий шаг| H
    H --> C["MCP tools/list → LangChain StructuredTool"]
    C -->|Экспорт описаний| J["OpenAI function calling · tools.json"]
    C -->|Вызовы| R["FastMCP и RDKit · SMILES в InChI"]
    R -->|Ошибка| I["invalid · указать поле"]
    R -->|Успех| B["InChI в InChIKey"]
    B -->|Есть только A| R
    B -->|Есть A и B| D["Сравнить полные ключи"]
    D --> M["same или different"]
    M -->|При включённом ChemCrow| T["Сходство по Танимото"]
    T --> V["LangChain · validate_answer"]
    M -->|Базовый режим| V
    I --> V
```

### LangChain и единый формат инструментов

Оба режима Ketcher используют [цепочку LangChain](langchain_pipeline.py). В `build_chain` объединены три шага LCEL — `validate_pair | compare | validate_answer`. Первый пропускает только поля `a` и `b`, второй выполняет инструкцию через harness, последний сверяет вывод с ключами или сообщением об ошибке. Внешняя трассировка выключена. Варианты с агентом ChemCrow и прежним пилотом ProxyAPI запускаются отдельно.

При подключении [клиент](harness.py) один раз запрашивает каталог `tools/list`. В [mcp_to_langchain](langchain_pipeline.py) проверяются имя инструмента и `inputSchema`. По схеме создаётся строгая модель аргументов Pydantic и вызываемый объект `StructuredTool`. Адаптер поддерживает три локальных инструмента A02 и отклоняет несовместимые схемы. Сами вызовы идут на сервер MCP через `tools/call`.

Для [экспорта описаний](langchain_results/tools.json) используется `convert_to_openai_tool(..., strict=True)`. Это формат массива `tools` для OpenAI Chat Completions. Данные молекул в каталог не попадают. В интерфейсе раскройте **Инструменты · JSON для OpenAI function calling** после сравнения. Чтобы увидеть все три функции, выберите сервер с ChemCrow.

| Поле MCP | В LangChain | В JSON OpenAI |
|---|---|---|
| `name` | `StructuredTool.name` | `function.name` |
| `description` | `StructuredTool.description` | `function.description` |
| `inputSchema` | `StructuredTool.args_schema` | `function.parameters` |

Например, для `smiles_to_inchi` обязателен единственный строковый аргумент `smiles`. Для `chemcrow_similarity` обязательны `a` и `b`. Лишние поля запрещены. Экспорт JSON выполняется локально. Платный пилот из раздела ниже использовал прежний протокол, без этого экспорта.

Для воспроизведения из папки `A02` выполните

```bash
python -m pip install -r requirements-langchain.txt
python -m unittest -v test_tool_conversion
python langchain_pipeline.py --out local_runs/langchain
```

Для каждой пары скрипт запускает один и тот же серверный расчёт напрямую и через LangChain. Совпали все 30 меток, ключи, значения сходства и последовательности из 180 действий на каждый вариант. Время вызовов при сверке не учитывается. На контрольном наборе верны 30 из 30 ответов.

[Метрики](langchain_results/metrics.csv) · [Сравнение по парам](langchain_results/pairs.csv) · [Журнал LangChain](langchain_results/trace.csv) · [Стандартный JSON](langchain_results/tools.json) · [Документация LangChain](https://reference.langchain.com/python/langchain-core/utils/function_calling/convert_to_openai_tool)

### ChemCrow в локальном режиме

[Клиент](harness.py) с параметром `backend="chemcrow"` подключает [расширенный сервер FastMCP](chemcrow_server.py). Он публикует третий инструмент `chemcrow_similarity`. Локально используется [функция tanimoto с лицензией MIT](chemcrow_tanimoto.py) из [ChemCrow 0.3.24](https://pypi.org/project/chemcrow/0.3.24/). RDKit строит отпечатки Моргана радиуса 2 длиной 2048 бит. Сходство остаётся дополнительной характеристикой. Для двух корректных строк без кэширования получается семь действий, для ошибочной строки A или B по-прежнему три или пять.

Для повторения опыта из папки `A02` достаточно окружения FastMCP. Зависимости приложения Ketcher уже включают его.

```bash
python -m pip install -r requirements-fastmcp.txt
python compare_chemcrow.py --out local_runs/chemcrow
```

| Метод | Верно на 20 валидных парах | Верно на всех парах | Макро-F1 |
|---|---:|---:|---:|
| Базовый FastMCP | 20/20 | 30/30 | 1,000 |
| FastMCP с выводом сходства ChemCrow | 20/20 | 30/30 | 1,000 |
| Правило «совпадение при T = 1» | 14/20 | 24/30 | 0,792 |

Все три варианта одинаково обрабатывают 10 некорректных входов. Правило по сходству даёт пять ложных совпадений (A02-02, 07, 09, 12, 22) и одно ложное различие (A02-04). Для двух форм глицина коэффициент равен 0,2353 при одинаковых полных ключах. В расширенной серии выполнено 180 действий, из них 20 расчётов сходства.

[Код опыта](compare_chemcrow.py) · [Сводка](chemcrow_results/metrics.csv) · [Результаты по парам](chemcrow_results/pairs.csv) · [Журнал](chemcrow_results/trace.csv)

### Запуск отдельного агента ChemCrow

[Адаптер](chemcrow_agent.py) подключает класс `chemcrow.agents.ChemCrow` из отдельного окружения Python 3.11. Агент получает единственный инструмент `ComparePair`. Аргумент `pair` указывает на уже выбранную локальную пару. Агент не может менять SMILES и возвращает напрямую результат клиента. При импорте отключён ненужный модуль поиска статей из-за [проблемы с зависимостями ChemCrow](https://github.com/ur-whitelab/chemcrow-public/issues/41).

В Windows из папки `A02` запустите команды в PowerShell. Если основное окружение уже готово, достаточно указать путь к его `python.exe` в параметре `--server-python` и пропустить первые две команды.

```powershell
py -3.13 -m venv .venv-fastmcp
.\.venv-fastmcp\Scripts\python.exe -m pip install -r requirements-fastmcp.txt
py -3.11 -m venv .venv-agent
.\.venv-agent\Scripts\python.exe -m pip install -r requirements-agent.txt
.\.venv-agent\Scripts\python.exe chemcrow_agent.py --check --server-python .\.venv-fastmcp\Scripts\python.exe "[13CH3]C(=O)O" "C[13C](=O)O"
```

В режиме `--check` модель выдаёт заранее заданный вызов, а агент, MCP и RDKit выполняются локально. Так проверены A02-01, A02-02 и A02-03. Режим `--live` отдельно включает платный запрос к OpenAI. Ключ читается из `OPENAI_API_KEY` или через скрытый ввод. В эксперименте этот режим не запускался. Приведённый ниже пилот ProxyAPI относится к исходному серверу.

## Сравнение двух реализаций MCP

[Сервер FastMCP](fastmcp_inchi_server.py) регистрирует две функции из [исходного сервера](mcp_inchi_server.py) через `@mcp.tool`. Клиент вызывает их через стандартные потоки процесса. Оба варианта верно классифицировали 30 из 30 пар. Совпали все 45 рассчитанных ключей и последовательности действий, включая досрочное завершение на некорректном вводе.

| Медиана | Исходный сервер | FastMCP |
|---|---:|---:|
| Старт и подключение, 6 процессов | 0,289 с | 6,425 с |
| Обработка 30 пар после прогрева, 18 серий | 68,7 мс | 245,2 мс |

В этих замерах использован один локальный клиент без запросов к языковым моделям. На этом компьютере основная задержка FastMCP пришлась на запуск. Поэтому один процесс обслуживал всю серию. Время в ноутбуке показано для отдельного демонстрационного запуска. В таблице и [отчёте](report/A02_FastMCP.pdf) использованы повторные измерения из [benchmark.py](benchmark.py).

Для воспроизведения замеров запустите в отдельном окружении Python 3.10+ из корня репозитория

```bash
cd A02
python -m pip install -r requirements-fastmcp.txt
python benchmark.py --out local_runs/comparison
```

В каждом раунде скрипт запускает оба процесса по очереди, меняя порядок между раундами. Он пропускает первый проход при расчёте времени обработки, затем измеряет три серии на 30 парах и сверяет метки, ключи и действия. Исходные измерения находятся в [startup.csv](benchmark_results/startup.csv) и [series.csv](benchmark_results/series.csv). Доступны [сводка](benchmark_results/summary.csv), [ответы](benchmark_results/predictions.csv), [версии пакетов](benchmark_results/environment.json) и [исходник отчёта](report/A02_FastMCP.tex).

Сервер можно подключить к клиенту MCP через команду `python fastmcp_inchi_server.py` из каталога `A02`. В скриптах выбор выполняется через `connection(project, backend="fastmcp")`. По умолчанию `connection(project)` запускает исходный сервер. Новый ноутбук использует отдельное имя серии `fastmcp01` для необязательного платного запуска. Данные прежнего пилота относятся к исходному серверу.

## Локальный эксперимент на 30 парах

В [наборе](data/cases.csv) по десять пар каждого класса. Эталонные метки и пояснения используются только при оценке. Сохранённый [ответ Codex](data/blind.json) получен в одной сессии без инструментов на всех 30 парах сразу.

| Способ сравнения | Верно | Макро-F1 |
|---|---:|---:|
| Полный ключ, загрузка инструкции на каждой паре | 30/30 | 1,000 |
| Полный ключ, загрузка инструкции один раз | 30/30 | 1,000 |
| Один ответ Codex без инструментов | 30/30 | 1,000 |
| Только первые 14 символов ключа | 24/30 | 0,780 |

Кэширование инструкции сократило число действий со 160 до 102. Сокращение самого ключа привело к шести ошибкам на парах с различной стереохимией или изотопными метками.

[Метрики](results/metrics.csv) · [Ответы по парам](results/predictions.csv) · [Число вызовов](results/runs.csv) · [Журнал действий](results/trace.csv)

## Пилот через ProxyAPI на трёх парах

Четыре модели получили одни и те же три пары, по одной каждого класса. Все 12 ответов совпали с разметкой. Всего выполнено 60 вызовов инструментов и 72 HTTP-запроса. Расходы составили 2,94 ₽.

| Модель | Верно | Среднее время на пару, с | Стоимость трёх пар, ₽ |
|---|---:|---:|---:|
| Qwen3.5-9B | 3/3 | 5,397 | 0,2125 |
| Gemini 3.1 Flash-Lite | 3/3 | 5,534 | 0,8919 |
| Kimi K2.5 | 3/3 | 5,965 | 0,8288 |
| GPT-4.1 mini | 3/3 | 7,386 | 1,0054 |

Три пары позволяют проверить выполнение протокола. Для вывода о превосходстве модели по точности этих наблюдений недостаточно. Полная серия из 120 сравнений в результаты пилота не входит.

[Сводка](pilot/summary.csv) · [Попытки и стоимость](pilot/attempts.csv) · [Вызовы инструментов](pilot/trace.csv) · [Параметры](pilot/protocol.json)

## Воспроизведение

Для локального запуска из корня репозитория выполните

```bash
cd A02
python -m pip install -r requirements.txt
python experiment.py
```

Скрипт запускает [сервер](mcp_inchi_server.py) в дочернем процессе, использует [клиент MCP](harness.py) и пересчитывает четыре CSV в `results/`. Время шагов зависит от компьютера. Сохранённые результаты в `pilot/` при этом не меняются. Проверено на Python 3.13 и RDKit 2026.09.1.

Оба ноутбука можно запустить отдельно в Jupyter. Серверы, данные и инструкция встроены в них. По умолчанию `RUN_API = False`, поэтому выполнение всех ячеек не требует ключа. Для платного запуска установите в последней ячейке `RUN_API = True` и введите ключ через скрытое поле. Параметр `N_PAIRS = 3` задаёт пилот, а `N_PAIRS = 30` — полную серию. При одинаковых `RUN_NAME` и рабочей папке ноутбук использует локальный журнал завершённых попыток.

Исходники для XeLaTeX находятся в каталоге [report](report). Для сборки нужны шрифты Libertinus и поддержка русского языка.

```bash
cd report
xelatex A02_report.tex
xelatex A02_MultiModel_Pilot.tex
xelatex A02_FastMCP.tex
xelatex A02_Pipeline.tex
pdftoppm -scale-to 2180 -png -singlefile A02_Pipeline.pdf A02_Pipeline
```

[Перейти к ДЗ №1](../README.md)
