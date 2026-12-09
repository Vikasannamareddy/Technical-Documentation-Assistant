import re
def clean_text(text: str) -> str:
    if not text:
        return ""
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove unwanted control characters
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
        "",
        text
    )
    # Remove standalone permalink symbols
    text = re.sub(r"(?m)^[ \t]*¶[ \t]*$", "", text)
    # Normalize whitespace
    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.split("\n")
    ]
    # Remove empty lines
    lines = [line for line in lines if line]

    return "\n".join(lines).strip()