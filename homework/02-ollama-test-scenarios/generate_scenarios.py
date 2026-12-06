import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_MODEL = "qwen2.5:1.5b"
SCENARIO_TYPES = {"positive": "Позитивный", "negative": "Негативный"}
INPUT_FIELDS = {
    "username": "Имя пользователя",
    "password": "Пароль",
    "confirmation": "Подтверждение пароля",
}


def generate_scenarios(count: int, model: str) -> dict:
    counts = {"positive": count // 2, "negative": count - count // 2}
    scenario_fields = ["title", *INPUT_FIELDS]
    scenario_schema = {
        "type": "object",
        "properties": {field: {"type": "string"} for field in scenario_fields},
        "required": scenario_fields,
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {
            category: {
                "type": "array",
                "items": scenario_schema,
                "minItems": size,
                "maxItems": size,
            }
            for category, size in counts.items()
        },
        "required": list(counts),
        "additionalProperties": False,
    }
    prompt = f"""Составь тестовые сценарии регистрации в JSON. В каждом объекте нужны
title (название проверки на русском), username, password, confirmation.
Значения полей вымышленные. Пустое поле обозначай пустой строкой "".
Верни ровно {counts['positive']} объектов positive и {counts['negative']} объектов negative.

Для positive используй разные имена. Все три поля заполнены, пароли совпадают.
Пример: title="Регистрация пользователя demo_anna", username="demo_anna",
password="Demo!42", confirmation="Demo!42".

Для negative бери разные причины ошибки. Вот примеры корректных негативных сценариев:
- title="Пароль и подтверждение различаются", username="demo_igor",
  password="Demo!42", confirmation="Demo!43".
- title="Пустое имя пользователя", username="", password="Demo!27", confirmation="Demo!27".
- title="Пустое подтверждение пароля", username="demo_lena", password="Demo!58", confirmation="".
- title="Пустой пароль", username="demo_pavel", password="", confirmation="Demo!91".
Используй такие же правила для разных наборов данных. Верни только JSON.
"""
    payload = {
        "model": model,
        "prompt": prompt,
        "format": schema,
        "stream": False,
        "options": {"temperature": 0},
    }
    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            raise RuntimeError(f"Модель недоступна. Загрузите её: ollama pull {model}") from error
        raise RuntimeError(f"Ollama вернула ошибку HTTP {error.code}.") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"Проверьте, что Ollama запущена и отвечает: {error}") from error

    try:
        scenarios = json.loads(result["response"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Ollama вернула ответ без JSON со сценариями.") from error

    used_inputs = set()
    for category, expected_count in counts.items():
        group = scenarios.get(category) if isinstance(scenarios, dict) else None
        if not isinstance(group, list) or len(group) != expected_count:
            raise ValueError(f"Ожидалось сценариев в группе {category}: {expected_count}.")
        for scenario in group:
            if not isinstance(scenario, dict):
                raise ValueError(f"Некорректный сценарий в группе {category}.")
            if any(not isinstance(scenario.get(field), str) for field in scenario_fields):
                raise ValueError("В сценарии не хватает обязательных текстовых полей.")
            if not scenario["title"].strip():
                raise ValueError("Модель вернула сценарий без названия.")
            inputs = tuple(scenario[field] for field in INPUT_FIELDS)
            username, password, confirmation = inputs
            valid = bool(username.strip() and password.strip() and password == confirmation)
            if valid != (category == "positive"):
                raise ValueError(f"Тип сценария не соответствует данным: {scenario['title']}.")
            if inputs in used_inputs:
                raise ValueError(f"Модель повторила тестовые данные: {scenario['title']}.")
            used_inputs.add(inputs)
    return scenarios


def to_markdown(scenarios: dict, model: str) -> str:
    lines = [
        "# Сценарии тестирования формы регистрации",
        "",
        f"Модель Ollama — `{model}`.",
        "",
        "Каждый сценарий выполняется отдельно. Если имя пользователя указано, оно свободно перед проверкой.",
    ]
    number = 1
    for category, label in SCENARIO_TYPES.items():
        for scenario in scenarios[category]:
            title = " ".join(scenario["title"].split())
            lines.extend([
                "", f"## {number}. {title}", "", f"**Тип** — {label}.", "", "**Шаги**", "",
                "1. Открыть форму регистрации.",
            ])
            for index, (field, field_label) in enumerate(INPUT_FIELDS.items(), start=2):
                value = scenario[field]
                if value:
                    lines.append(f"{index}. Ввести «{value}» в поле «{field_label}».")
                else:
                    lines.append(f"{index}. Оставить поле «{field_label}» пустым.")
            lines.append("5. Нажать «Зарегистрировать».")
            expected_result = "Аккаунт создан." if category == "positive" else "Аккаунт не создан."
            lines.extend(["", f"**Ожидаемый результат** — {expected_result}"])
            number += 1
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Генерация тестовых сценариев через Ollama.")
    parser.add_argument("count", type=int, help="Общее количество сценариев, минимум 2")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Модель Ollama, по умолчанию {DEFAULT_MODEL}")
    parser.add_argument("--output", type=Path, default=Path("scenarios.md"), help="Путь к Markdown-файлу")
    args = parser.parse_args()
    if args.count < 2:
        parser.error("Укажите минимум 2 сценария, чтобы были оба типа.")

    try:
        scenarios = generate_scenarios(args.count, args.model)
        args.output.write_text(to_markdown(scenarios, args.model), encoding="utf-8")
    except (RuntimeError, ValueError, OSError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(f"Сценариев сохранено — {args.count}. Файл — {args.output}")


if __name__ == "__main__":
    main()
