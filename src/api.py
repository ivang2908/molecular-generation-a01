import base64
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


_API_ROOT = "https://api.proxyapi.ru/v1"
_API_TEMPERATURE = 1.0


class _ApiRedirectsOff(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _ApiIssue(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _api_error_hint(exc):
    # Показываем только известные причины: сервер может повторить часть запроса в сообщении.
    try:
        detail = json.loads(exc.read(8192))
        value = detail.get("error", detail.get("detail", "")) if isinstance(detail, dict) else ""
        if isinstance(value, dict):
            value = " ".join(str(value.get(field) or "") for field in ("code", "type", "param", "message"))
        detail = str(value).casefold()
    except (OSError, HTTPException, ValueError):
        return ""
    for words, hint in [
        (("temperature", "температур"), "Поставщик указал на параметр temperature."),
        (("insufficient_quota", "insufficient balance", "недостаточно средств"), "Поставщик указал на квоту или баланс."),
        (("context_length", "context window"), "Превышено окно контекста модели."),
        (("model_not_found", "model not found", "unknown model"), "Поставщик не распознал идентификатор модели."),
        (("permission", "access", "forbidden", "доступ"), "Поставщик указал на ограничение доступа."),
    ]:
        if any(word in detail for word in words):
            return " " + hint
    return ""


def _api_http(opener, key, route, payload=None):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(_API_ROOT + route, data=data, headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json",
    })
    for attempt in range(2):
        try:
            with opener.open(request, timeout=120) as response:
                return response.read(), response.headers.get("x-request-id")
        except HTTPError as exc:
            status = exc.code
            delay = ((exc.headers or {}).get("Retry-After") or "2").strip()
            hint = _api_error_hint(exc) if status in (400, 402, 403, 404, 422) else ""
            exc.close()
            if status == 429 and attempt == 0 and re.fullmatch(r"[0-9]{1,2}", delay) and int(delay) <= 10:
                time.sleep(int(delay))
                continue
            raise _ApiIssue(f"http_{status}", f"ProxyAPI вернул HTTP {status}." + hint) from None
        except (URLError, OSError, HTTPException, ValueError):
            raise _ApiIssue("no_reply", "Не удалось получить полный ответ ProxyAPI.") from None


def _api_identity(vendor, model, topic, prompt):
    return {
        "protocol": 1, "url": _API_ROOT + "/chat/completions", "vendor": vendor, "topic": topic,
        "payload": {"model": model, "temperature": _API_TEMPERATURE,
                    "messages": [{"role": "user", "content": prompt}]},
    }


def _api_path(directory, identity):
    encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return directory / ("run-" + sha256(encoded).hexdigest() + ".json")


def _api_save_reply(path, checkpoint):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(checkpoint, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _api_decode_reply(checkpoint, identity, path):
    if checkpoint.get("request") != identity:
        raise _ApiIssue("cache_error", "Параметры запроса в файле отличаются от текущих.")
    if checkpoint.get("state") == "started":
        raise _ApiIssue("in_flight", "Запрос выполняется или был прерван. Проверьте историю запросов перед повтором.")
    if checkpoint.get("state") == "uncertain":
        status, message = checkpoint.get("status"), checkpoint.get("message")
        if isinstance(status, str) and isinstance(message, str):
            raise _ApiIssue(status, message)
        raise _ApiIssue("cache_error", "Повреждена запись о прерванном запросе.")
    if checkpoint.get("state") == "reply" and "body_base64" in checkpoint:
        raise _ApiIssue("invalid_envelope", "Ответ получен в некорректной кодировке. Исходные байты сохранены.")
    if checkpoint.get("state") != "reply" or not isinstance(checkpoint.get("body"), str):
        raise _ApiIssue("cache_error", "В файле результата отсутствует тело ответа.")
    payload = identity["payload"]
    run = dict(
        id=path.stem, vendor=identity["vendor"], topic=identity["topic"], model=payload["model"],
        prompt="A", prompt_text=payload["messages"][0]["content"], temperature=payload["temperature"],
        source="ProxyAPI", received_at=checkpoint.get("received_at"), cache_file=str(path),
        request_id=checkpoint.get("request_id"), response_id=None, model_returned=None,
        finish_reason=None, raw_text=None, raw_count=None, usage=None,
    )
    try:
        envelope = json.loads(checkpoint["body"])
        if not isinstance(envelope, dict):
            raise ValueError
        run.update(response_id=envelope.get("id"), model_returned=envelope.get("model"), usage=envelope.get("usage"))
        choice = envelope["choices"][0]
        run["finish_reason"] = choice.get("finish_reason")
        raw = choice["message"]["content"]
        if not isinstance(raw, str):
            raise ValueError
        run["raw_text"] = raw
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None, dict(run, status="invalid_envelope", message="Ответ получен, но текст сообщения недоступен.")
    content = raw.strip()
    fence = re.fullmatch(r"```(?:json\s*)?(.*?)```", content, flags=re.I | re.S)
    try:
        records = json.loads(fence.group(1).strip() if fence else content)
    except ValueError:
        return None, dict(run, status="invalid_json", message="В сообщении модели некорректный JSON.")
    if isinstance(records, dict):
        records = records.get("molecules")
    if not isinstance(records, list):
        return None, dict(run, status="invalid_schema", message="В сообщении модели отсутствует массив молекул.")
    # Оставляем все позиции, включая дубли и строки с пропущенными полями.
    return dict(run, records=records, raw_count=len(records)), None


def collect_api(plan, prompts, cache_dir, get_key):
    """Запрашивает пары поставщик × тема. Возвращает (полученные списки, ошибки)."""
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    runs, errors, pending = [], [], []

    def read_reply(identity, path):
        try:
            checkpoint = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(checkpoint, dict):
                raise ValueError
            run, issue = _api_decode_reply(checkpoint, identity, path)
            if issue is None:
                runs.append(run)
            else:
                errors.append(issue)
        except (OSError, ValueError, _ApiIssue) as exc:
            status = exc.status if isinstance(exc, _ApiIssue) else "cache_error"
            message = str(exc) if isinstance(exc, _ApiIssue) else "Не удалось прочитать файл результата."
            errors.append(dict(vendor=identity["vendor"], topic=identity["topic"], model=identity["payload"]["model"],
                               status=status, message=message, cache_file=str(path)))

    for vendor, candidates in plan.items():
        # При продолжении серии сохраняем выбранную ранее модель поставщика.
        pinned = next((model for model in candidates if any(
            _api_path(directory, _api_identity(vendor, model, topic, prompt)).exists()
            for topic, prompt in prompts.items())), None)
        for topic, prompt in prompts.items():
            identity = _api_identity(vendor, pinned, topic, prompt)
            path = _api_path(directory, identity)
            if pinned is not None and path.exists():
                read_reply(identity, path)
            else:
                pending.append((vendor, candidates, pinned, topic, prompt))
    if not pending:
        return runs, errors

    try:
        token = get_key()
        if not isinstance(token, str) or not re.fullmatch(r"[!-~]+", token.strip()):
            raise _ApiIssue("no_key", "Не указан ключ ProxyAPI.")
        token = token.strip()
        opener = build_opener(_ApiRedirectsOff())
        body, _ = _api_http(opener, token, "/models")
        catalog = json.loads(body)["data"]
        if not isinstance(catalog, list):
            raise ValueError
        available = {item["id"] for item in catalog if isinstance(item, dict) and isinstance(item.get("id"), str)}
    except (OSError, EOFError, KeyError, TypeError, ValueError, _ApiIssue) as exc:
        status = exc.status if isinstance(exc, _ApiIssue) else "catalog_unavailable"
        message = str(exc) if isinstance(exc, _ApiIssue) else "Не удалось получить ключ или прочитать каталог моделей."
        errors.extend(dict(vendor=v, model=m, topic=t, status=status, message=message) for v, _, m, t, _ in pending)
        return runs, errors

    for vendor, candidates, pinned, topic, prompt in pending:
        model = pinned or next((m for m in candidates if m in available), None)
        if model not in available:
            errors.append(dict(vendor=vendor, topic=topic, model=model, status="model_unavailable",
                               message="В каталоге ProxyAPI отсутствует модель из плана для этой серии."))
            continue
        identity = _api_identity(vendor, model, topic, prompt)
        path = _api_path(directory, identity)
        try:
            # Атомарно резервируем запрос, чтобы два ядра не оплатили его дважды.
            with path.open("x", encoding="utf-8") as handle:
                json.dump({"state": "started", "request": identity}, handle, ensure_ascii=False)
        except FileExistsError:
            read_reply(identity, path)
            continue
        try:
            body, request_id = _api_http(opener, token, "/chat/completions", identity["payload"])
        except _ApiIssue as exc:
            if exc.status == "no_reply" or re.fullmatch(r"http_5[0-9][0-9]", exc.status):
                message = str(exc) + " Списание неизвестно. Проверьте историю ProxyAPI перед повтором."
                _api_save_reply(path, dict(state="uncertain", request=identity, status=exc.status, message=message))
                read_reply(identity, path)
            else:
                path.unlink()
                errors.append(dict(vendor=vendor, topic=topic, model=model, status=exc.status, message=str(exc)))
            continue
        # Сохраняем полное тело успешного HTTP-ответа до разбора сообщения модели.
        checkpoint = dict(state="reply", request=identity, request_id=request_id,
                          received_at=datetime.now(timezone.utc).isoformat())
        try:
            checkpoint["body"] = body.decode("utf-8")
        except UnicodeDecodeError:
            checkpoint["body_base64"] = base64.b64encode(body).decode("ascii")
        _api_save_reply(path, checkpoint)
        read_reply(identity, path)
    return runs, errors
