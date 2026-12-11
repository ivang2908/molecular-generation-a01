import hashlib
import json
import re


_RR_MAX_CHARS = 1_000_000
_RR_MAX_ROWS = 2_000
_RR_MAX_DEPTH = 128


def _rr_span(text, start, end):
    raw = text[start:end].encode("utf-8", errors="surrogatepass")
    return {"start": start, "end": end, "sha256": hashlib.sha256(raw).hexdigest()}


def _rr_skip(text, i, end):
    while i < end and text[i] in " \t\r\n":
        i += 1
    return i


def _rr_trim(text, start, end):
    while end > start and text[end - 1] in " \t\r\n":
        end -= 1
    return end


def _rr_unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Повторяющийся ключ объекта")
        obj[key] = value
    return obj


def _rr_list_start(text, start, end):
    if start < end and text[start] == "[":
        return start, False
    if start >= end or text[start] != "{":
        return None, False
    # Допускаем объект-обёртку с полем molecules, как в исходном сборщике.
    cursor = start + 1
    decoder = json.JSONDecoder()
    try:
        for _ in range(128):
            cursor = _rr_skip(text, cursor, end)
            key, cursor = decoder.raw_decode(text, cursor)
            cursor = _rr_skip(text, cursor, end)
            if cursor >= end or text[cursor] != ":":
                break
            cursor = _rr_skip(text, cursor + 1, end)
            if key == "molecules" and cursor < end and text[cursor] == "[":
                return cursor, True
            _, cursor = decoder.raw_decode(text, cursor)
            cursor = _rr_skip(text, cursor, end)
            if cursor >= end or text[cursor] != ",":
                break
            cursor += 1
    except (ValueError, RecursionError):
        pass
    return None, False


def _rr_row_boundary(text, start, end):
    # Ищем запятую или конец массива только вне строк и вложенных объектов.
    stack, ticks = [], []
    quoted = escaped = False
    for i in range(start, end):
        ch = text[i]
        if quoted:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
        elif not stack and ch in ",]":
            return i, "complete", ticks
        elif ch == '"':
            quoted = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
            if len(stack) > _RR_MAX_DEPTH:
                return end, "depth_limit", []
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return end, "mismatched_delimiter", []
        elif ch == "`":
            # Для единственного допустимого артефакта достаточно знать первые две позиции.
            if len(ticks) < 2:
                ticks.append(i)
    return end, "partial" if quoted or stack else "complete", ticks


def _rr_partial_info(text, start, end):
    # Фиксируем имя и длину оборванного строкового поля без дописывания его значения.
    info = {}
    header = re.match(r'\{\s*"name"\s*:\s*', text[start:end])
    if not header:
        return info
    try:
        name, pos = json.JSONDecoder().raw_decode(text, start + header.end())
    except (ValueError, RecursionError):
        return info
    if isinstance(name, str):
        info["closed_name"] = name
    field = re.match(r'\s*,\s*"smiles"\s*:\s*"', text[pos:end])
    if field:
        value_start = pos + field.end()
        try:
            json.JSONDecoder().raw_decode(text, value_start - 1)
        except json.JSONDecodeError as exc:
            if exc.msg == "Unterminated string starting at":
                info.update(open_field="smiles", partial_value_start=value_start, partial_value_chars=end - value_start)
    return info


def recover_message(raw_text, finish_reason=None):
    """Извлекает дословные пары из message.content. Смещения даны в символах, конец исключён."""
    out = dict(records=[], provenance=[], partial_rows=[], skipped_rows=[], text_extras=[],
               row_slots=0, strict_ok=False, strict_count=None, extracted_count=0, duplicate_pairs=0,
               finish_reason=finish_reason, array_closed=False, status="unreadable", termination=None)
    if not isinstance(raw_text, str):
        return out
    out["raw_chars"] = len(raw_text)
    if len(raw_text) > _RR_MAX_CHARS:
        out["status"] = "limit_chars"
        return out
    out["raw_sha256"] = _rr_span(raw_text, 0, len(raw_text))["sha256"]
    # Этот строгий путь повторяет правила сборщика: целое сообщение или одна парная ограда.
    strict_text = raw_text.strip()
    if len(strict_text) >= 6 and strict_text.startswith("```") and strict_text.endswith("```"):
        strict_text = strict_text[3:-3]
        if strict_text[:4].casefold() == "json":
            strict_text = strict_text[4:]
        strict_text = strict_text.strip()
    try:
        value = json.loads(strict_text)
        if isinstance(value, dict):
            value = value.get("molecules")
        if isinstance(value, list):
            out.update(strict_ok=True, strict_count=len(value))
    except (ValueError, RecursionError):
        pass

    end = _rr_trim(raw_text, 0, len(raw_text))
    start = _rr_skip(raw_text, 0, end)
    opener = re.match(r"```(?:json\b)?[ \t]*(?:\r?\n|(?=\[|\{))", raw_text[start:end], re.I)
    if opener:
        opening_span = _rr_span(raw_text, start, start + opener.end())
        start = _rr_skip(raw_text, start + opener.end(), end)
    if raw_text[start:end].endswith("```"):
        if not opener:
            out["text_extras"].append(dict(kind="stray_closing_fence", **_rr_span(raw_text, end - 3, end)))
        end = _rr_trim(raw_text, start, end - 3)
    elif opener:
        out["text_extras"].append(dict(kind="unclosed_opening_fence", **opening_span))
    left, wrapped = _rr_list_start(raw_text, start, end)
    if left is None:
        return out

    first_position = {}
    cursor = left + 1
    while cursor <= end:
        cursor = _rr_skip(raw_text, cursor, end)
        if cursor == end:
            out["termination"] = "array_end_missing"
            break
        if raw_text[cursor] == "]":
            out["array_closed"] = True
            out["termination"] = "array_closed"
            tail = _rr_skip(raw_text, cursor + 1, end)
            if wrapped and tail < end and raw_text[tail] == "}":
                tail = _rr_skip(raw_text, tail + 1, end)
            if tail < end and not (wrapped and out["strict_ok"]):
                out["text_extras"].append(dict(kind="after_array", **_rr_span(raw_text, tail, end)))
            break
        if out["row_slots"] >= _RR_MAX_ROWS:
            out["status"] = "limit_rows"
            out["termination"] = "limit_rows"
            break
        out["row_slots"] += 1
        position = out["row_slots"]
        boundary, shape, ticks = _rr_row_boundary(raw_text, cursor, end)
        right = _rr_trim(raw_text, cursor, boundary) if shape == "complete" else boundary
        span = dict(position=position, **_rr_span(raw_text, cursor, right))
        if shape == "partial":
            out["partial_rows"].append(dict(span, **_rr_partial_info(raw_text, cursor, right)))
            out["termination"] = "cutoff_in_row" if finish_reason == "length" else "unclosed_row"
            break
        if shape != "complete":
            out["skipped_rows"].append(dict(span, reason=shape))
            out["termination"] = shape
            break
        item = raw_text[cursor:right]
        method = "json_object"
        try:
            # Единственная обработка токена внутри записи: лишний ` после закрытой
            # строки перед }. Символ находится вне кавычек, оба значения сохраняются.
            if (len(ticks) == 1 and raw_text[cursor:ticks[0]].rstrip().endswith('"')
                    and raw_text[ticks[0] + 1:right].strip() == "}"):
                tick = ticks[0]
                item = raw_text[cursor:tick] + raw_text[tick + 1:right]
                method = "stray_backtick_after_value"
                span["ignored_token"] = _rr_span(raw_text, tick, tick + 1)
            obj = json.loads(item, object_pairs_hook=_rr_unique_keys)
            if not isinstance(obj, dict) or not all(isinstance(obj.get(k), str) for k in ("name", "smiles")):
                raise ValueError
            pair = (obj["name"], obj["smiles"])
            if pair in first_position:
                span["duplicate_of_position"] = first_position[pair]
                out["duplicate_pairs"] += 1
            else:
                first_position[pair] = position
            out["records"].append({"name": obj["name"], "smiles": obj["smiles"]})
            out["provenance"].append(dict(span, method=method))
        except (ValueError, RecursionError):
            out["skipped_rows"].append(dict(span, reason="invalid_or_ambiguous_object"))
        cursor = boundary
        if cursor < end and raw_text[cursor] == ",":
            cursor += 1
    out["extracted_count"] = len(out["records"])
    if out["status"] != "limit_rows":
        out["status"] = "strict" if out["strict_ok"] else "recovered" if out["records"] else "unreadable"
    return out
