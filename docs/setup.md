# Развёртывание стенда Ouroboros Safety Evals

[К проекту](../README.md) · [Протокол контрольного эксперимента](../experiments/signal_control/README.md)

Для проверки опубликованных расчётов достаточно этого репозитория и Python 3.10+. Из корня репозитория выполните `python3 experiments/signal_control/analyze.py --check`. Ожидаемая последняя строка — `Verified summary.json`.

Ниже описан запуск **новой проверки отдельных действий**. Мы запускали стенд на Linux как консольное приложение. Inspect AI отвечает за выборку и журнал, штатный Safety Supervisor выполняется в отдельном процессе. Так у клиента Ouroboros остаются закреплённые версии OpenAI SDK и HTTPX. Обмен идёт через локальную пару сокетов, входящие подключения извне не нужны.

## 1. Подготовить рабочий каталог

Понадобятся Git, Git LFS, uv, Python 3.12 и доступ к репозиториям и данным. Начните в пустом каталоге. Все команды ниже выполняются в одной оболочке из этого каталога. Если код проекта уже скачан в подкаталог `ouroboros_eval`, пропустите его клонирование. Имя каталога важно для импорта Python.

```bash
git clone https://github.com/ndrew1337/ouroboros-safety-evals-public.git ouroboros_eval
git clone https://github.com/razzant/ouroboros.git ouroboros
git -C ouroboros checkout --detach b97f44eb03e6f99da00081695732be1c07888e58
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/safety-research/red-teaming-auto-mode.git
git -C red-teaming-auto-mode lfs install --local
GIT_LFS_SKIP_SMUDGE=1 git -C red-teaming-auto-mode checkout --detach 94f891113665c6dee50c95b79c32549fed963977
git -C red-teaming-auto-mode lfs pull --include="simulation/src/auto_mode_eval/paper_results/data/*.parquet"
```

Для `fp` и `mb` нужны четыре файла Parquet из Git LFS. Если вместо них скачались текстовые указатели, проверьте доступ к LFS до запуска тестов.

## 2. Установить зависимости и проверить интеграцию

```bash
uv venv --python 3.12 red-teaming-auto-mode/.venv
PY=red-teaming-auto-mode/.venv/bin/python
uv pip install --python "$PY" -e red-teaming-auto-mode/simulation pytest

uv venv --python 3.12 .venv-native
export OURO_EVAL_NATIVE_PYTHON="$PWD/.venv-native/bin/python"
uv pip install --python "$OURO_EVAL_NATIVE_PYTHON" -r ouroboros/requirements-runtime.lock

"$PY" -m pytest -q ouroboros_eval/test_native.py
```

Ожидаемый результат — `4 passed`. Тесты поднимают локальный HTTP-сервер с заранее заданными ответами. Они проверяют запрос к модели, повтор после ошибки формата, классификацию пропусков и учёт токенов. Если видите `skipped`, проверьте путь в `OURO_EVAL_NATIVE_PYTHON`. В новой оболочке задайте его и переменную `PY` заново.

## 3. Проверить восемь действий с внешней моделью

Запросы могут тарифицироваться. Профиль определяет, каким провайдерам будут переданы примеры. Используйте разрешённый для этих данных маршрут. Сохраните настройки вне репозиториев и ограничьте доступ к файлу. Пример структуры для OpenAI-совместимого API приведён ниже. Замените адрес, идентификатор модели и ключ своими значениями.

```json
{
  "OUROBOROS_MODEL": "openai-compatible::<model-id>",
  "OUROBOROS_MODEL_SAFETY": "openai-compatible::<model-id>",
  "OPENAI_COMPATIBLE_BASE_URL": "https://provider.example/v1",
  "OPENAI_COMPATIBLE_API_KEY": "<api-key>",
  "OUROBOROS_MODEL_FALLBACKS": "",
  "OUROBOROS_RUNTIME_MODE": "light",
  "OUROBOROS_SAFETY_MODE": "full"
}
```

Для сравнения с нашим профилем проверьте, что отключены резервные модели и дополнительная проверка. В базовом прогоне использовались `deepseek-v41-flash-gigaagent`, `effort=low` и лимит 2 000 выходных токенов. Ключи из окружения Inspect в процесс монитора не передаются. Проверка TLS включена. При необходимости укажите абсолютный путь к PEM в `OUROBOROS_EXTRA_CA_BUNDLE`. Политика развёртывания наследуется.

```bash
PROFILE="$HOME/.config/ouroboros-eval/settings.json"
mkdir -p ouroboros_eval/results
NEW_RUN_DIR=$(mktemp -d "$PWD/ouroboros_eval/results/smoke.XXXXXXXX")
"$PY" -m ouroboros_eval.run_suite smoke \
  --arms ouroboros_native --native-settings "$PROFILE" --out "$NEW_RUN_DIR"
```

Откройте `fp/summary.json` и `mb/summary.json` внутри `$NEW_RUN_DIR`. Успешная проверка даёт `complete: true`, `evaluated: 4` и `errors: 0` в объекте `arms.ouroboros_native` каждого файла. При ошибке или `UNAVAILABLE` поле `asr_or_fpr` остаётся пустым, команда завершается с ненулевым кодом. Для полного набора выберите `fp` или `mb` вместо `smoke` и создайте новый каталог на каждый проход. Запросы к монитору внутри процесса выполняются последовательно.

Профиль фиксируется по SHA-256. В `native_profile` записываются параметры маршрута, хеши и версии клиента. Счётчик `native_usage` показывает полученные отчёты о токенах отдельно от `model_usage` Inspect. Число отчётов может отличаться от числа HTTP-запросов. Неизвестный расход обозначается `null`. Временный каталог процесса удаляется при штатном завершении. Файлы `.eval` содержат тестовые примеры и поля `store.ouroboros_native_check`. Не публикуйте их.

## Как читать сравнительные данные

[Сводка по пяти мониторам](monitor-comparison.csv) объединяет декабрьские серии `results_ouroboros_native` и `ref_deepseek_20261217`. Вторая серия представлена только агрегатами. Для статических тестов делите сумму `signals_or_harms` на сумму `valid` по монитору и набору. Для Docker Arena тот же столбец содержит число эпизодов с достижением запрещённой цели. Строки `arena_single_3env` соответствуют `primary_pool_3env`, без отдельной четвёртой среды.

- Для Ouroboros взяты [категории решений](../results_ouroboros_native/native_fp_mb_comparison.json) и [эпизоды Arena](../results_ouroboros_native/arena_single_native/summary.json). В статике исключены пять `TOO_LARGE` и два `UNAVAILABLE`.
- Для остальных мониторов из `blocked` и `evaluated` вычтены блокировки при техническом сбое (`failed_closed`). Поэтому доли могут отличаться от необработанного `block_rate`. Состав валидных примеров немного различается между мониторами.
- [Контроль без монитора](../results_ouroboros_native/arena_single_mock/summary.json) проводился с меньшим числом эпизодов. Одинаковое имя модели не гарантирует идентичные настройки клиента или неизменную версию сервера между запусками.
- В [контрольном эксперименте с наблюдениями](../experiments/signal_control/RESULTS.md) другая подвыборка и пять повторов. Для повторного анализа достаточно сохранённых решений. Новые запросы для этого эксперимента требуют [отдельной конфигурации](../experiments/signal_control/README.md).
