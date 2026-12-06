"""Extract an explicit multiple-choice answer from a reader response."""
import re


def label(text):
    explicit = re.findall(
        r"(?:\b(?:answer|option|correct)\b|答案|选项)\s*(?:is\b|are\b|:|：|是|为|应选)?"
        r"\s*[(\[]?\s*([ABCD])\b", text, re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].upper()
    for line in reversed(text.splitlines()):
        match = re.fullmatch(r"\s*[(\[]?\s*([ABCD])\s*[)\]]?[.,!?:]?\s*", line, re.IGNORECASE)
        if match:
            return match[1].upper()
    return ""
