"""JSON response formats at the HTTP boundary: prompt once, validate before delivery.

The native engine has no grammar decoder. Failed generations are errors, never
silently retried or returned as successful structured output.

`jsonschema` is optional (no new hard dependency of the server): json_object needs only the standard library, and
json_schema is checked against its schema when the package is installed - without it, only that the answer is one
JSON object, and the server says so once.  A request with "strict": true is checked without the package too, for the
common keywords (_Subset); a keyword that check does not know is refused.
"""
import json
import threading


class StructuredOutputError(RuntimeError):
    pass


class _ObjectOnly:
    """The validator for json_object, and for json_schema without jsonschema: one JSON object."""

    def iter_errors(self, value):
        if not isinstance(value, dict):
            yield _ObjectError()


class _ObjectError:
    absolute_path = ()
    message = "the answer is not a JSON object"


# What the built-in check below reads.  It runs only for "strict": true without jsonschema; any other keyword in
# such a schema is a 400, so a rule is never skipped in silence.
_ANNOTATIONS = {"title", "description", "default", "examples", "$schema", "$comment"}
_TYPES = {"object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list),
          "string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
          "null": lambda v: v is None,
          "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
          "integer": lambda v: not isinstance(v, bool) and (isinstance(v, int) or
                                                            (isinstance(v, float) and v.is_integer()))}
_SIZES = {"minLength": (str, False), "maxLength": (str, True), "minItems": (list, False), "maxItems": (list, True)}
_BOUNDS = {"minimum": (lambda v, n: v >= n, "at least"), "maximum": (lambda v, n: v <= n, "at most"),
           "exclusiveMinimum": (lambda v, n: v > n, "more than"),
           "exclusiveMaximum": (lambda v, n: v < n, "less than")}


def _resolve(root, ref):
    """The schema a local JSON-pointer `ref` ("#" or "#/a/b") names; KeyError when there is none."""
    if not isinstance(ref, str) or (ref != "#" and not ref.startswith("#/")):
        raise KeyError(ref)
    node = root
    for part in ref.split("/")[1:]:
        if not isinstance(node, dict):
            raise KeyError(ref)
        node = node[part.replace("~1", "/").replace("~0", "~")]
    if not isinstance(node, (dict, bool)):
        raise KeyError(ref)
    return node


def _same(a, b):
    """JSON equality: true is not 1, at any depth."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, dict) or isinstance(b, dict):
        return (isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys()
                and all(_same(a[k], b[k]) for k in a))
    return a == b


def _check_subset(root, node, seen):
    """ValueError when `node` holds something the built-in check cannot enforce."""
    if isinstance(node, bool):
        return
    if not isinstance(node, dict):
        raise ValueError("invalid response_format schema: a schema must be an object or a boolean")
    if id(node) in seen:
        return
    seen.add(id(node))

    def bad(key):
        raise ValueError(f"invalid response_format schema: {key!r} has a value of the wrong kind")

    for key, value in node.items():
        if key in _ANNOTATIONS or key == "const":
            continue
        if key == "type":
            names = value if isinstance(value, list) else [value]
            if not names or not all(isinstance(n, str) and n in _TYPES for n in names):
                bad(key)
        elif key == "enum":
            if not isinstance(value, list):
                bad(key)
        elif key == "required":
            if not isinstance(value, list) or not all(isinstance(n, str) for n in value):
                bad(key)
        elif key in ("properties", "$defs", "definitions"):
            if not isinstance(value, dict):
                bad(key)
            for sub in value.values():
                _check_subset(root, sub, seen)
        elif key in ("items", "additionalProperties"):
            _check_subset(root, value, seen)
        elif key in ("anyOf", "oneOf", "allOf"):
            if not isinstance(value, list) or not value:
                bad(key)
            for sub in value:
                _check_subset(root, sub, seen)
        elif key == "$ref":
            try:
                target = _resolve(root, value)
            except KeyError:
                bad(key)
            _check_subset(root, target, seen)
        elif key in _SIZES:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                bad(key)
        elif key in _BOUNDS:
            if not _TYPES["number"](value):
                bad(key)
        else:
            raise ValueError(f'response_format "strict": true cannot check the schema keyword {key!r} without the '
                             'Python package jsonschema (python -m pip install "jsonschema>=4.23,<5")')


class _SchemaMismatch:
    def __init__(self, path, message):
        self.absolute_path, self.message = path, message


class _Subset:
    """The validator for "strict": true when jsonschema is not installed: the common keywords, checked here."""

    def __init__(self, schema):
        _check_subset(schema, schema, set())
        self.schema = schema

    def iter_errors(self, value):
        return self._errors(self.schema, value, ())

    def _errors(self, node, value, path):
        if isinstance(node, bool):
            if not node:
                yield _SchemaMismatch(path, "no value is allowed here")
            return
        if "$ref" in node:
            yield from self._errors(_resolve(self.schema, node["$ref"]), value, path)
        if "type" in node:
            names = node["type"] if isinstance(node["type"], list) else [node["type"]]
            if not any(_TYPES[n](value) for n in names):
                yield _SchemaMismatch(path, f"the value is not of type {' or '.join(names)}")
                return
        if "enum" in node and not any(_same(value, option) for option in node["enum"]):
            yield _SchemaMismatch(path, f"{value!r} is not one of {node['enum']!r}")
        if "const" in node and not _same(value, node["const"]):
            yield _SchemaMismatch(path, f"{node['const']!r} was expected")
        for sub in node.get("allOf", ()):
            yield from self._errors(sub, value, path)
        for key in ("anyOf", "oneOf"):
            if key in node:
                matches = sum(next(self._errors(sub, value, path), None) is None for sub in node[key])
                if matches == 0 or (key == "oneOf" and matches > 1):
                    yield _SchemaMismatch(path, f"the value matches {matches} of the {key} schemas")
        for key, (kind, upper) in _SIZES.items():
            if key in node and isinstance(value, kind) and \
                    (len(value) > node[key] if upper else len(value) < node[key]):
                yield _SchemaMismatch(path, f"the length {len(value)} breaks {key} {node[key]}")
        for key, (holds, words) in _BOUNDS.items():
            if key in node and _TYPES["number"](value) and not holds(value, node[key]):
                yield _SchemaMismatch(path, f"{value!r} is not {words} {node[key]!r}")
        if isinstance(value, dict):
            properties = node.get("properties", {})
            for name in node.get("required", ()):
                if name not in value:
                    yield _SchemaMismatch(path, f"{name!r} is a required property")
            for name, item in value.items():
                if name in properties:
                    yield from self._errors(properties[name], item, path + (name,))
                elif node.get("additionalProperties") is False:
                    yield _SchemaMismatch(path, f"additional property {name!r} is not allowed")
                elif "additionalProperties" in node:
                    yield from self._errors(node["additionalProperties"], item, path + (name,))
        if isinstance(value, list) and "items" in node:
            for i, item in enumerate(value):
                yield from self._errors(node["items"], item, path + (i,))


class _Repairing:
    """A validator that also tells validated_json to retry once, after a strict parse failed, with the backslashes that
    are not valid JSON escapes doubled (response_format "repair_latex_escapes": true, #2893)."""
    repair_escapes = True

    def __init__(self, inner):
        self.inner = inner

    def iter_errors(self, value):
        return self.inner.iter_errors(value)


_HEX = "0123456789abcdefABCDEF"


def repair_latex_escapes(text: str) -> str:
    r"""Double every backslash that does not start a valid JSON escape, so \alpha and \gamma read as text.
    The valid escapes (\b \f \n \r \t \/ \" and a well-formed \uXXXX) stay as they are: a model cannot be told
    from LaTeX there, so a \beta next to a \alpha comes back with a backspace. Pairs of backslashes are skipped."""
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1] if i + 1 < n else ""
        if nxt in ("\\", '"', "/", "b", "f", "n", "r", "t"):
            out.append(ch + nxt)
            i += 2
        elif nxt == "u" and len(text) >= i + 6 and all(c in _HEX for c in text[i + 2:i + 6]):
            out.append(text[i:i + 6])
            i += 6
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)


_jsonschema = None                     # (validators, SchemaError, Registry, NoSuchResource), False when not installed
_jsonschema_lock = threading.Lock()


def jsonschema_modules():
    """jsonschema, imported on first use; None when it is not installed (said once, in the server window)."""
    global _jsonschema
    with _jsonschema_lock:
        if _jsonschema is None:
            try:
                from jsonschema import validators
                from jsonschema.exceptions import SchemaError
                from referencing import Registry
                from referencing.exceptions import NoSuchResource
                _jsonschema = (validators, SchemaError, Registry, NoSuchResource)
            except ImportError:
                _jsonschema = False
                print('[strata] response_format json_schema: the Python package jsonschema is not installed, so '
                      'answers are only checked to be one JSON object (python -m pip install "jsonschema>=4.23,<5")',
                      flush=True)
        return _jsonschema or None


def _only_objects(node, root, refs=()):
    """True when every value `node` accepts is a JSON object, so "return one JSON object" stays true.

    `type: object`, an anyOf/oneOf whose branches all qualify (e.g. a root union of object shapes, which llama.cpp's
    grammar path accepts and apps send), an allOf with a qualifying member, or a local `$ref` to one of these.
    Anything that can also be an array, string, number, boolean or null (including `type: ["object", "null"]`) is
    not, and a `$ref` cycle never qualifies.
    """
    if not isinstance(node, dict):
        return False
    if node.get("type") == "object":
        return True
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#") and ref not in refs:
        target = root
        for part in ref[1:].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                return False
            target = target[part]
        return _only_objects(target, root, refs + (ref,))
    for key in ("anyOf", "oneOf"):
        branches = node.get(key)
        if isinstance(branches, list) and branches and all(_only_objects(b, root, refs) for b in branches):
            return True
    branches = node.get("allOf")
    return isinstance(branches, list) and any(_only_objects(b, root, refs) for b in branches)


def prepare_format(response_format, messages, with_tools=False):
    if response_format is None:
        return messages, None
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be an object")
    kind = response_format.get("type")
    if kind == "text":
        return messages, None
    if kind == "json_object":
        schema = {"type": "object"}
        modules = None                 # the standard library is enough for "one JSON object"
    elif kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("response_format.json_schema needs a schema object")
        if not isinstance(spec.get("name"), str) or not spec["name"]:
            raise ValueError("response_format.json_schema needs a name")
        if "strict" in spec and not isinstance(spec["strict"], bool):
            raise ValueError("response_format.json_schema.strict must be boolean")
        schema = spec["schema"]
        if not _only_objects(schema, schema):
            raise ValueError("response_format schema must accept only JSON objects at its root "
                             "(type object, or anyOf/oneOf of object schemas)")
        modules = jsonschema_modules()
    else:
        raise ValueError("response_format.type must be text, json_object or json_schema")

    def check_refs(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("$ref", "$dynamicRef") and isinstance(value, str) and not value.startswith("#"):
                    raise ValueError("response_format supports only local schema references (#...)")
                check_refs(value)
        elif isinstance(node, list):
            for value in node:
                check_refs(value)
    check_refs(schema)
    if modules is None:
        # "strict": true asks for the schema to hold: check it here rather than only "one JSON object"
        strict = kind == "json_schema" and response_format["json_schema"].get("strict") is True
        validator = _Subset(schema) if strict else _ObjectOnly()
    else:
        validators, SchemaError, Registry, NoSuchResource = modules

        def no_remote(uri):
            raise NoSuchResource(ref=uri)

        try:
            cls = validators.validator_for(schema)
            cls.check_schema(schema)
            validator = cls(schema, registry=Registry(retrieve=no_remote))
        except SchemaError as exc:
            raise ValueError(f"invalid response_format schema: {exc.message}") from exc
    directive = ("OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. "
                 "No Markdown, headings, code fences, commentary, or text outside the JSON. "
                 "Use every required field, correct types, and only allowed fields. "
                 "Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n" +
                 json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    if with_tools:
        # /v1/responses (#782): the schema is for the final answer; a turn that calls a tool is not an answer
        directive += ("\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is "
                      "what you write once you are done with the tools.")
    if response_format.get("repair_latex_escapes") is True:
        validator = _Repairing(validator)
    messages = [dict(message) for message in messages]
    if messages and messages[0].get("role") == "system":
        content = messages[0].get("content") or ""
        if isinstance(content, list):
            messages[0]["content"] = content + [{"type": "text", "text": directive}]
        else:
            messages[0]["content"] = content + "\n\n" + directive
    else:
        messages.insert(0, {"role": "system", "content": directive})
    return messages, validator


def extract_json(text: str) -> str:
    """The first JSON object in `text`: a ```-fenced block's inside when there is one, else the text
    from its first `{`.  Empty when there is nothing to take.  The server's json_schema logprobs
    alignment reads the model's own JSON form with it."""
    s = (text or "").strip()
    if not s:
        return ""
    if s.startswith("```"):
        first = s.find("\n")
        if first != -1:
            end = s.find("```", first + 1)
            if end != -1:
                s = s[first + 1:end].strip()
    start = s.find("{")
    if start == -1:
        return s
    for i, ch in enumerate(s[:start]):
        if ch != "[":
            continue
        if not s[i + 1:start].replace("[", "").strip():
            return s[i:]
        try:
            value, end = json.JSONDecoder().raw_decode(s, i)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, list) and end > start:
            return s[i:end]
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "\"":
                in_str = False
        else:
            if ch == "\"":
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start:i + 1]
    return s[start:]


def validated_json(text, validator, finish):
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key}")
            obj[key] = value
        return obj

    def constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    if finish != "stop":
        raise StructuredOutputError(f"structured output was incomplete (finish_reason={finish}); increase the output budget")
    try:
        value = json.loads(extract_json(text), object_pairs_hook=pairs, parse_constant=constant)
        canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError) as exc:
        value = None
        if getattr(validator, "repair_escapes", False):      # opt-in (#2893); only after the strict parse failed
            try:
                value = json.loads(repair_latex_escapes(extract_json(text)), object_pairs_hook=pairs,
                                   parse_constant=constant)
                canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                print("[strata] structured output: repaired backslashes that were not valid JSON escapes", flush=True)
            except (ValueError, TypeError):
                value = None
        if value is None:
            raise StructuredOutputError(f"model did not return valid JSON: {exc}") from exc
    try:
        error = next(validator.iter_errors(value), None)
    except Exception as exc:
        raise StructuredOutputError(f"could not validate structured output: {exc}") from exc
    if error is not None:
        path = "/" + "/".join(str(part) for part in error.absolute_path)
        raise StructuredOutputError(f"model output failed the JSON Schema at {path}: {error.message}")
    return canonical
