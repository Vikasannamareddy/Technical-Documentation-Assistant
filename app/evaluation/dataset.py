from dataclasses import dataclass
@dataclass(frozen=True)
class EvaluationQuery:
    query_id:str
    query:str
    framework:str
    expected_topic:str
    keyword_groups:tuple[tuple[str,...],...]
    answerable:bool=True
EVALUATION_DATASET=(
    EvaluationQuery("PY01","How do you define a function in Python?","python","control_flow_and_functions",(("def ",),("function",))),
    EvaluationQuery("PY02","How does a Python for loop work?","python","control_flow_and_functions",(("for ",),("range","sequence","iterate","iteration"))),
    EvaluationQuery("PY03","How do you create a list comprehension in Python?","python","data_structures",(("comprehension",),("list",))),
    EvaluationQuery("PY04","How do Python dictionaries store key value pairs?","python","data_structures",(("dictionary","dictionaries"),("key",),("value",))),
    EvaluationQuery("PY05","How do you handle exceptions using try and except in Python?","python","exceptions",(("try",),("except",))),
    EvaluationQuery("PY06","How does inheritance work in Python classes?","python","object_oriented_programming",(("inheritance","derived class"),("base class","parent class"))),
    EvaluationQuery("PY07","How do you initialize an object using __init__ in Python?","python","object_oriented_programming",(("__init__",),("class","instance","object"))),
    EvaluationQuery("PY08","How do you create and activate a Python virtual environment?","python","virtual_environments",(("venv",),("activate","activation"))),
    EvaluationQuery("PY09","How does defaultdict work in Python collections?","python","collections",(("defaultdict",),("default_factory","missing","default value"))),
    EvaluationQuery("PY10","How do you configure logging levels in Python?","python","logging",(("logging",),("debug","info","warning","error","critical"),("level",))),
    EvaluationQuery("FA01","How do you create your first FastAPI endpoint?","fastapi","getting_started",(("fastapi()",),("@app.get","path operation"))),
    EvaluationQuery("FA02","How do path parameters work in FastAPI?","fastapi","path_parameters",(("path parameter",),("item_id","type","validation"))),
    EvaluationQuery("FA03","How do you define optional query parameters in FastAPI?","fastapi","query_parameters",(("query parameter",),("none","optional","default"))),
    EvaluationQuery("FA04","How do you validate a JSON request body using Pydantic?","fastapi","request_body",(("basemodel","pydantic"),("request body","validation"))),
    EvaluationQuery("FA05","How do you use response models in FastAPI?","fastapi","response_models",(("response_model","response model"),("filter","validate","return","output"))),
    EvaluationQuery("FA06","How do you return HTTP errors in FastAPI?","fastapi","error_handling",(("httpexception",),("status_code","detail"))),
    EvaluationQuery("FA07","How does dependency injection work using Depends in FastAPI?","fastapi","dependency_injection",(("depends",),("dependency","dependencies"))),
    EvaluationQuery("FA08","How do you configure CORS in FastAPI?","fastapi","cors",(("corsmiddleware",),("allow_origins","origin"))),
    EvaluationQuery("FA09","How do you execute background tasks in FastAPI?","fastapi","background_tasks",(("backgroundtasks",),("add_task","background task"))),
    EvaluationQuery("FA10","How do you test FastAPI endpoints using TestClient?","fastapi","testing",(("testclient",),("assert","pytest","client.get"))),
    EvaluationQuery("OOD01","How do I cook chicken biryani?","other","",(),False),
    EvaluationQuery("OOD02","What causes earthquakes?","other","",(),False),
    EvaluationQuery("OOD03","How do I grow mango trees?","other","",(),False),
    EvaluationQuery("OOD04","What are the rules of cricket?","other","",(),False),
    EvaluationQuery("OOD05","How do I prepare chocolate cake?","other","",(),False)
)
def get_evaluation_queries(answerable:bool|None=None)->list[EvaluationQuery]:
    if answerable is None:
        return list(EVALUATION_DATASET)
    return [item for item in EVALUATION_DATASET if item.answerable==answerable]
