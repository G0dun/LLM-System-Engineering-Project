# LLM Solvability Harness — KT4

Воспроизводимый runner для эксперимента по решаемости Python-задач локальной моделью `qwen3.5:9b` через Ollama. В KT4 добавлены Phoenix/OpenTelemetry tracing, streaming-метрики, запуск Development/Heldout, несколько повторов, локальный журнал spans, расчёт SLI и replay сохранённого кандидата без обращения к LLM.

## Что реализовано

- Единый runner для `independent` и `feedback`.
- `independent`: каждая генерация получает только исходное условие.
- `feedback`: модель получает накопленную историю предыдущих ответов и обратную связь только по публичным тестам.
- По умолчанию Feedback не прекращается после public pass: режимы можно сравнивать при одинаковом бюджете попыток. Настройка `stop_after_public_pass` доступна в `configs/default.json`.
- Каждый вызов Ollama использует streaming. Сохраняются TTFT, полная задержка, prompt/completion tokens и доступная Ollama duration-статистика.
- Один корневой trace `task_execution` на одну комбинацию задача × режим × повтор; операции генерации, валидации, evaluator и state имеют отдельные spans.
- Phoenix принимает traces по OTLP HTTP; локально дополнительно пишется `telemetry.jsonl` с trace/span/parent IDs, временами, статусом и атрибутами.
- Поддерживаются Development, Heldout и оба split вместе. Heldout prompt загружается из prompt-only JSONL; reference solution и тесты берутся из locked gold-файла только для host-side evaluator.
- Поддерживаются повторы эксперимента. Seed парный: для одной задачи/повтора/номера попытки Independent и Feedback используют одинаковое значение.
- `replay` повторно проверяет сохранённый candidate в Docker, создаёт replay trace и не делает LLM-вызов.
- `metrics.json` рассчитывает latency, token, cost, failure, tool-error и step SLI. `dashboard.png` создаётся отдельной командой.
- Candidate-код исполняется только в Docker: без сети, с read-only rootfs и mount, без Linux capabilities, с `no-new-privileges`, лимитами памяти/CPU/PID и таймаутом на каждый тест. Expected values не передаются в контейнер.

## Структура

```text
.
├── configs/default.json
├── data/
│   ├── development/eval_set_dev30_audited.jsonl
│   └── heldout/
│       ├── eval_set_heldout20_prompts.jsonl
│       └── eval_set_heldout20_gold.locked.jsonl
├── harness/
│   ├── dataset.py
│   ├── metrics.py
│   ├── ollama_client.py
│   ├── prompts.py
│   ├── replay.py
│   ├── runner.py
│   ├── sandbox.py
│   └── telemetry.py
├── scripts/build_dashboard.py
├── sandbox/
│   ├── Dockerfile
│   ├── evaluate.py
│   └── worker.py
├── tests/test_core.py
├── adr/ADR-001-local-ollama.md
├── adr/ADR-002-phoenix-opentelemetry.md
├── docs/KT4_IMPLEMENTATION_NOTES.md
└── docs/KT4_EXPERIMENT_REPORT.md
```

## 1. Подготовка на macOS Apple Silicon

Нужны Python 3.12, Ollama и Docker Desktop. Открой Docker Desktop и дождись статуса, что Docker Engine запущен.

### Установить tracing-зависимость

```bash
python3 -m pip install -r requirements-telemetry.txt
```

При использовании `uv` без отдельного проекта можно запускать команды harness в окружении с нужными зависимостями так:

```bash
uv run --no-project --python 3.12 --with-requirements requirements-telemetry.txt python run.py validate --split all
```

### Запустить Phoenix

В отдельном окне Terminal:

```bash
uvx arize-phoenix serve
```

Оставь процесс запущенным. Интерфейс: `http://127.0.0.1:6006`; OTLP HTTP endpoint: `http://127.0.0.1:6006/v1/traces`.

### Загрузить модель и собрать sandbox image

```bash
ollama pull qwen3.5:9b
docker build -t qwen-solvability-sandbox:py312 ./sandbox
```

### Проверить конфигурацию, датасеты и тесты

```bash
python3 -m unittest discover -s tests -v
python3 run.py validate --split development
python3 run.py validate --split heldout
python3 run.py validate --split all
python3 run.py model-check
```

Перед модельным запуском проверь reference solutions:

```bash
python3 run.py smoke --split development --task-limit 30
python3 run.py smoke --split heldout --task-limit 20
```

Для `all` можно выполнить `python3 run.py smoke --split all --task-limit 50`.

## 2. Эксперименты

### Маленький пилот

```bash
python3 run.py run --split development --mode both --attempts 2 --repeats 1 --task-limit 2
```

### Полный Development

```bash
python3 run.py run --split development --mode both --attempts 10 --repeats 3
```

### Финальная оценка Development + Heldout

Запускай после фиксации кода, prompt, модели и конфигурации:

```bash
python3 run.py run --split all --mode both --attempts 10 --repeats 3
```

Верхняя оценка для `all`: 50 задач × 2 режима × 10 попыток × 3 повтора = 3000 model calls. Фактическое число может быть меньше из-за ошибок модели/инфраструктуры или если бюджет ограничен.

`Independent` — baseline, `Feedback` — сравниваемый режим. Reference solutions — oracle для evaluator, а не baseline качества модели. Seed одинаков в парных запусках одного task/repeat/attempt.

### Возобновить эксперимент

```bash
python3 run.py run --split all --mode both --attempts 10 --repeats 3 --resume <run_id>
```

Resume отклоняется, если изменились датасеты, конфигурация, список задач, режимы, повторы, бюджет или digest модели. Если evaluator завершился инфраструктурной ошибкой после сохранения candidate, состояние содержит pending candidate; resume повторит проверку без нового вызова LLM.

## 3. Replay без LLM

Пример:

```bash
python3 run.py replay \
  --run-id <run_id> \
  --task-id T15 \
  --mode independent \
  --repeat 1 \
  --attempt 1
```

Replay читает исходный `raw_response` и `candidate_code` из `attempts.jsonl`, создаёт отдельный `replay_execution` trace, повторно запускает candidate через безопасный evaluator и сохраняет запись в `replays.jsonl`. Новый запрос к Ollama не выполняется. Replay требует доступный Docker image.

## 4. Результаты

В `runs/<run_id>/`:

- `run.json` — конфигурация, хеши, dataset/split, модельный digest, baseline и бюджет.
- `attempts.jsonl` — записи попыток, исходные ответы, candidate, токены, TTFT, latency и итоги проверок.
- `results.jsonl` — итоги по задаче × режиму × повтору, включая trace ID и E2E latency.
- `summary.csv` — табличное представление `results.jsonl`.
- `aggregate.json` — агрегаты по mode, split и repeat.
- `telemetry.jsonl` — структурированный локальный журнал spans с trace ID, span ID, parent span ID, временем, длительностью, статусом и атрибутами.
- `metrics.json` — расчёт SLI из attempts/results/telemetry.
- `dashboard.png` — создаётся отдельной командой.
- `states/` — состояние feedback-диалогов и pending candidate.
- `replays.jsonl` — журнал повторных проверок candidate.

### Построить dashboard

```bash
python3 scripts/build_dashboard.py runs/<run_id>
```

Скрипт обновляет `metrics.json` и сохраняет `dashboard.png`.

## 5. Состав SLI и интерпретация

| Метрика | Источник / определение |
|---|---|
| TTFT P50/P95 | `ttft_ms` из streaming-вызовов Ollama |
| E2E P50/P95 | длительность корневого `task_execution` span |
| API cost / attempt | сумма локальных API costs / число попыток; для локального Ollama — `$0` |
| API cost / solved task | API cost / число решённых задач; для локального Ollama — `$0` |
| Failure rate | доля завершённых task executions без hidden success в пределах бюджета |
| Tool error rate | error evaluator spans / все evaluator spans |
| Average/P95 steps per task | число завершённых попыток на task execution |
| Escalation rate | `N/A`: оператор/резервная модель не реализованы |

Электроэнергия и амортизация Mac не измеряются и не включаются в cost. Если нет evaluator spans, tool error rate будет `null`, а не искусственный ноль.

## 6. Данные и логирование

В проекте используются не персональные данные, а программные условия и синтетические тестовые случаи. Traces включают task prompt, сообщения, отправленные модели, сырой ответ и candidate code. Локальный `attempts.jsonl` также сохраняет raw response и код для replay.

Содержимое hidden-тестов, их аргументы, expected values и actual outputs не записываются в Phoenix spans и не включаются в Feedback. Hidden evaluator span содержит только количество тестов, число пройденных случаев, IDs проваленных тестов, длительность и статус. Expected values остаются на host и не передаются Docker-контейнеру.

Не добавляй в prompt, config или пользовательские атрибуты API-ключи, переменные окружения, домашние директории, токены доступа и другие секреты. Phoenix хранит локальную БД пользователя вне каталога проекта.

## 7. Failure modes и поведение

1. **Ollama недоступна / HTTP error / timeout:** запрос повторяется согласно `model_retries`; ошибка фиксируется в `attempts.jsonl` как `model_error`, span `llm.generate` получает статус ERROR. Эксперимент можно продолжить через resume.
2. **Пустой ответ, SyntaxError, отсутствует требуемая функция, превышен лимит кода:** `candidate.validate` фиксирует невалидный кандидат; Docker не запускается; в Feedback передаётся только соответствующая публичная диагностическая информация.
3. **Public test failure:** сохраняются public failed cases и создаётся Feedback; hidden outcomes не раскрываются модели.
4. **Hidden test failure:** сохраняются только агрегаты и failed case IDs; это не передаётся модели.
5. **Docker daemon/image недоступны, evaluator timeout или некорректный ответ:** evaluator span получает ERROR. Candidate предварительно сохранён как pending; после исправления инфраструктуры resume повторяет evaluator без повторной генерации.
6. **Процесс прерван:** состояние и candidate сохраняются атомарной записью через временный файл; resume проверяет dataset/config/model digest.
7. **Phoenix недоступен:** локальные telemetry spans всё равно записываются в `telemetry.jsonl`; экспортёр может сообщить об ошибке отправки. Перед финальным прогоном проверь наличие traces в Phoenix.
8. **Replay:** использует сохранённый candidate и повторный evaluator, не делает модельный вызов; результаты replay отделены от исходного эксперимента.

## 8. Документы KT4

- `docs/KT4_IMPLEMENTATION_NOTES.md` — детали реализации, trace schema и проверок.
- `docs/KT4_EXPERIMENT_REPORT.md` — шаблон отчёта, который заполняется после фактического полного прогона и анализа трёх ошибок.
- `adr/ADR-002-phoenix-opentelemetry.md` — решение по observability stack.

**Не считай Heldout независимой оценкой после изменения prompt/кода/модели на основе уже просмотренных Heldout-результатов.** Для итоговой оценки сначала заморозь экспериментальную конфигурацию, затем проведи heldout-прогон.
