import re
def clean_text(text: str) -> str:
    if not text:
        return ""
    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    # Remove unwanted control characters
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
        "",
        text
    )
    # Remove standalone permalink symbols
    text = re.sub(
        r"(?m)^[ \t]*¶[ \t]*$",
        "",
        text
    )
    # Remove trailing whitespace
    lines = [
        line.rstrip()
        for line in text.split("\n")
    ]
    text = "\n".join(lines)
    # Normalize excessive blank lines
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )
    return text.strip("\n")