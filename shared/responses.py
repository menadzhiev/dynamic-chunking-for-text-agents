"""The experiment's model-independent reasoning/action response protocol."""

import re

from .prompts.actions import ACTION_NAMES


def parse_response(text, allow_format_repair=False):
    """Validate XML and optionally repair narrowly defined closing-tag errors.

    Model-specific reasoning blocks must be removed by the model implementation first.
    The original final response and any normalized version are both returned.
    """
    final_response = text.strip()
    normalized = final_response
    repairs = []
    if allow_format_repair:
        # Some replies close <reasoning> with </reason>. Accept only the
        # complete two-field envelope and one already valid, unchanged action.
        alias = re.fullmatch(
            r"<reasoning>(.*?)</reason>\s*<action>([A-Z][A-Z_]*)(?:</action>|>|</action)?",
            normalized,
            flags=re.DOTALL,
        )
        if (
            alias
            and alias.group(2) in ACTION_NAMES
            and not re.search(r"</?(?:reasoning|reason|action)>", alias.group(1))
        ):
            normalized = normalized.replace("</reason>", "</reasoning>", 1)
            repairs.append("corrected_reasoning_closing_tag")
        malformed = re.fullmatch(
            r"<reasoning>(.*?)</reasoning>\s*<action>([A-Z][A-Z_]*)(?:>|</action)?",
            normalized,
            flags=re.DOTALL,
        )
        if malformed and malformed.group(2) in ACTION_NAMES:
            normalized = (
                f"<reasoning>{malformed.group(1)}</reasoning><action>{malformed.group(2)}</action>"
            )
            repairs.append("completed_action_closing_tag")
    repair = "+".join(repairs) or None
    match = re.fullmatch(
        r"\s*<reasoning>(.*?)</reasoning>\s*<action>([^<>]*)</action>\s*",
        normalized,
        flags=re.DOTALL,
    )
    reasoning_match = re.search(r"<reasoning>(.*?)</reasoning>", normalized, re.DOTALL)
    action_match = re.search(r"<action>(.*?)</action>", normalized, re.DOTALL)
    # Validate the complete envelope, including any extra closing tags captured
    # between the first reasoning block and the final action.
    reasoning = match.group(1).strip() if match else (reasoning_match.group(1).strip() if reasoning_match else None)
    action = match.group(2).strip() if match else (action_match.group(1).strip() if action_match else None)
    error = None
    if match is None or (reasoning and re.search(r"</?(?:reasoning|action)>", reasoning)):
        error = "Expected exactly two tags: reasoning, then action."
    elif not reasoning:
        error = "Reasoning is missing."
    elif action not in ACTION_NAMES:
        error = f"Unknown action: {action!r}."
    return {
        "valid": error is None,
        "final_response": final_response,
        "normalized_final_response": normalized,
        "format_repaired": repair is not None and error is None,
        "format_repair": repair if error is None else None,
        "reasoning": reasoning,
        "predicted_action": action,
        "error": error,
    }


def parse_generated_response(generated, enable_thinking=False, allow_format_repair=False):
    """The model adapter separates thinking from final content before parsing.

    Never inspect reasoning for an executable action, or invent a closing
    </think> tag when the model did not return any final content.
    """
    content = generated["response"]
    parsed = parse_response(content, allow_format_repair=allow_format_repair)
    parsed["thinking"] = generated.get("thinking")
    if enable_thinking and not content.strip():
        parsed.update(
            valid=False,
            predicted_action=None,
            format_repaired=False,
            format_repair=None,
            error="The model returned no final answer after thinking. No action is executed.",
        )
    return parsed
