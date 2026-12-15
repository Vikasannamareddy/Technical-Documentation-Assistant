
from dataclasses import dataclass
@dataclass(frozen=True)
class DocumentationSource:
    url:str
    framework:str
    topic:str
    version:str
PYTHON_BASE_URL="https://docs.python.org/3.11"
FASTAPI_BASE_URL="https://fastapi.tiangolo.com"
PYTHON_SOURCES=[
    DocumentationSource(f"{PYTHON_BASE_URL}/tutorial/introduction.html","python","introduction","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/tutorial/controlflow.html","python","control_flow_and_functions","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/tutorial/datastructures.html","python","data_structures","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/tutorial/modules.html","python","modules","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/tutorial/inputoutput.html","python","input_output","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/tutorial/errors.html","python","exceptions","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/tutorial/classes.html","python","object_oriented_programming","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/tutorial/stdlib.html","python","standard_library","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/tutorial/stdlib2.html","python","advanced_standard_library","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/tutorial/venv.html","python","virtual_environments","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/library/collections.html","python","collections","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/library/itertools.html","python","iterators","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/library/functools.html","python","higher_order_functions","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/library/asyncio.html","python","asynchronous_programming","3.11"),
    DocumentationSource(f"{PYTHON_BASE_URL}/library/logging.html","python","logging","3.11")
]
FASTAPI_SOURCES=[
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/first-steps/","fastapi","getting_started","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/path-params/","fastapi","path_parameters","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/query-params/","fastapi","query_parameters","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/body/","fastapi","request_body","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/body-fields/","fastapi","field_validation","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/response-model/","fastapi","response_models","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/handling-errors/","fastapi","error_handling","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/dependencies/","fastapi","dependency_injection","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/security/first-steps/","fastapi","authentication","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/middleware/","fastapi","middleware","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/cors/","fastapi","cors","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/background-tasks/","fastapi","background_tasks","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/testing/","fastapi","testing","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/bigger-applications/","fastapi","application_structure","latest"),
    DocumentationSource(f"{FASTAPI_BASE_URL}/tutorial/body-nested-models/","fastapi","nested_models","latest")
]
DOCUMENTATION_SOURCES=tuple(PYTHON_SOURCES+FASTAPI_SOURCES)
def get_sources(framework:str|None=None)->list[DocumentationSource]:
    if framework is None:
        return list(DOCUMENTATION_SOURCES)
    normalized_framework=framework.strip().lower()
    return [source for source in DOCUMENTATION_SOURCES if source.framework==normalized_framework]
def get_source_urls(framework:str|None=None)->list[str]:
    return [source.url for source in get_sources(framework)]
