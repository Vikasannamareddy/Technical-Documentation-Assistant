import re
import unicodedata
def clean_text(text:str)->str:
    if not text:
        return ""
    text=unicodedata.normalize("NFC",text)
    text=text.replace("\r\n","\n")
    text=text.replace("\r","\n")
    text=text.replace("\u00a0"," ")
    text=text.replace("\u200b","")
    text=text.replace("\ufeff","")
    text=re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]","",text)
    text=re.sub(r"(?m)^[ \t]*¶[ \t]*$","",text)
    lines=[line.rstrip() for line in text.split("\n")]
    text="\n".join(lines)
    text=re.sub(r"\n{3,}","\n\n",text)
    return text.strip("\n")
