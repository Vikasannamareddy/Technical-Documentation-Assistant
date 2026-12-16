import re
import unicodedata
class TechnicalTokenizer:
    TOKEN_PATTERN=re.compile(r"[A-Za-z0-9_]+")
    ACRONYM_PATTERN=re.compile(r"([A-Z]+)([A-Z][a-z])")
    CAMEL_CASE_PATTERN=re.compile(r"([a-z0-9])([A-Z])")
    LETTER_NUMBER_PATTERN=re.compile(r"([A-Za-z])([0-9])")
    NUMBER_LETTER_PATTERN=re.compile(r"([0-9])([A-Za-z])")
    def __init__(self,expand_identifiers:bool=True):
        self.expand_identifiers=expand_identifiers
    def normalize_text(self,text:str)->str:
        if not isinstance(text,str):
            raise TypeError("Input text must be a string")
        return unicodedata.normalize("NFKC",text)
    def split_identifier(self,identifier:str)->list[str]:
        identifier=identifier.strip("_")
        if not identifier:
            return []
        identifier=self.ACRONYM_PATTERN.sub(r"\1 \2",identifier)
        identifier=self.CAMEL_CASE_PATTERN.sub(r"\1 \2",identifier)
        identifier=self.LETTER_NUMBER_PATTERN.sub(r"\1 \2",identifier)
        identifier=self.NUMBER_LETTER_PATTERN.sub(r"\1 \2",identifier)
        identifier=identifier.replace("_"," ")
        return [part.lower() for part in identifier.split() if part]
    def tokenize(self,text:str)->list[str]:
        normalized_text=self.normalize_text(text)
        raw_tokens=self.TOKEN_PATTERN.findall(normalized_text)
        tokens=[]
        for raw_token in raw_tokens:
            if not any(character.isalnum() for character in raw_token):
                continue
            normalized_token=raw_token.lower()
            tokens.append(normalized_token)
            if self.expand_identifiers:
                seen={normalized_token}
                for part in self.split_identifier(raw_token):
                    if part not in seen:
                        tokens.append(part)
                        seen.add(part)
        return tokens
    
    def tokenize_documents(self,documents:list[str])->list[list[str]]:
        if not isinstance(documents,list):
            raise TypeError("Documents must be a list")
        return [self.tokenize(document) for document in documents]
