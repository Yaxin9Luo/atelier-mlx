"""Resolve local request template controls without mutating model or session defaults."""

from collections.abc import Mapping


class InvalidMode(ValueError):
    pass


EFFORT = ("low", "medium", "xhigh")


def mode_for(payload, default):
    if default not in (*EFFORT, "off"):
        raise InvalidMode("invalid service default")
    if not isinstance(payload, Mapping):
        raise InvalidMode("request must be an object")
    kw = payload.get("chat_template_kwargs", {})
    if not isinstance(kw, Mapping):
        raise InvalidMode("chat_template_kwargs must be an object")

    def pick(key):
        found = [obj[key] for obj in (payload, kw) if key in obj]
        if not found:
            return None
        if len(found) > 1 and (type(found[0]) is not type(found[1]) or found[0] != found[1]):
            raise InvalidMode("conflicting " + key + " controls")
        if found[0] is None:
            raise InvalidMode(key + " cannot be null")
        return found[0]

    flag = pick("enable_thinking")
    effort = pick("reasoning_effort")
    if flag is not None and type(flag) is not bool:
        raise InvalidMode("enable_thinking must be boolean")
    if effort is not None and (type(effort) is not str or effort not in EFFORT):
        raise InvalidMode("reasoning_effort must be low, medium or xhigh")
    if flag is False:
        if effort is not None:
            raise InvalidMode("remove reasoning_effort when disabling thinking")
        return "off"
    if effort is not None:
        return effort
    if flag is True and default == "off":
        return "medium"
    return default
