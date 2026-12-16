class HybridRetrievalError(RuntimeError):
    def __init__(self,message:str,failed_methods:tuple[str,...]=()):
        super().__init__(message)
        self.failed_methods=failed_methods
class AllRetrieversFailedError(HybridRetrievalError):
    pass