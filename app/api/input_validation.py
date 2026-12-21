import unicodedata
ALLOWED_QUERY_CONTROL_CHARACTERS=frozenset({"\n","\r","\t"})
def validate_query_characters(value:str)->str:
    if not isinstance(value,str):
        raise TypeError("Query must be a string")
    for character in value:
        category=unicodedata.category(character)
        if category=="Cs":
            raise ValueError("Query contains an invalid Unicode character")
        if category=="Cc" and character not in ALLOWED_QUERY_CONTROL_CHARACTERS:
            raise ValueError("Query contains an unsupported control character")
    return value
def validate_source_characters(value:str)->str:
    if not isinstance(value,str):
        raise TypeError("Source must be a string")
    for character in value:
        category=unicodedata.category(character)
        if category=="Cs":
            raise ValueError("Source contains an invalid Unicode character")
        if category=="Cc":
            raise ValueError("Source contains an unsupported control character")
    return value