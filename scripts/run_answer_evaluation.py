import argparse
import json
from contextlib import ExitStack
from datetime import datetime,timezone
from pathlib import Path
from app.api.lifecycle import build_rag_service
from app.core.config import get_settings
from app.evaluation.answer_evaluator import summarize_answers
EVALUATION_QUERIES=[
    {
        "query_id":"AE01",
        "query":"How do you create a list comprehension in Python?",
        "answerable":True,
        "expected_facts":[
            "Uses square brackets",
            "Contains an expression and a for clause",
            "Can include an optional filtering condition"
        ]
    },
    {
        "query_id":"AE02",
        "query":"How does the finally clause work in Python exception handling?",
        "answerable":True,
        "expected_facts":[
            "Executes during completion of the try statement whether an exception occurs or not",
            "Commonly used for cleanup"
        ]
    },
    {
        "query_id":"AE03",
        "query":"What is the purpose of the __init__ method in Python classes?",
        "answerable":True,
        "expected_facts":[
            "Initializes instances",
            "Receives self as the instance argument",
            "Can initialize instance attributes"
        ]
    },
    {
        "query_id":"AE04",
        "query":"How do default arguments work in Python functions?",
        "answerable":True,
        "expected_facts":[
            "Allows parameters to have default values",
            "Arguments can be omitted when defaults exist",
            "Default values are evaluated when the function is defined"
        ]
    },
    {
        "query_id":"AE05",
        "query":"How do you validate a JSON request body using Pydantic in FastAPI?",
        "answerable":True,
        "expected_facts":[
            "Define a Pydantic BaseModel",
            "Declare model fields with type annotations",
            "Use the model as an endpoint parameter",
            "FastAPI validates incoming request data"
        ]
    },
    {
        "query_id":"AE06",
        "query":"How do you return an HTTP 404 error in FastAPI?",
        "answerable":True,
        "expected_facts":[
            "Import HTTPException",
            "Raise HTTPException",
            "Set status_code to 404",
            "Provide an optional detail message"
        ]
    },
    {
        "query_id":"AE07",
        "query":"How does FastAPI validate integer path parameters?",
        "answerable":True,
        "expected_facts":[
            "Declare the path parameter using an int annotation",
            "FastAPI converts valid integer strings",
            "Invalid values produce validation errors"
        ]
    },
    {
        "query_id":"AE08",
        "query":"What is the purpose of response_model in FastAPI?",
        "answerable":True,
        "expected_facts":[
            "Defines the response data model",
            "Validates and serializes response data",
            "Can filter response fields",
            "Contributes to API documentation"
        ]
    },
    {
        "query_id":"AE09",
        "query":"How do I cook chicken biryani?",
        "answerable":False,
        "expected_facts":[
            "Return insufficient evidence"
        ]
    },
    {
        "query_id":"AE10",
        "query":"What causes earthquakes?",
        "answerable":False,
        "expected_facts":[
            "Return insufficient evidence"
        ]
    },
    {
        "query_id":"AE11",
        "query":"How do you configure routes in Ruby on Rails?",
        "answerable":False,
        "expected_facts":[
            "Return insufficient evidence"
        ]
    },
    {
        "query_id":"AE12",
        "query":"How do you create a React component using JSX?",
        "answerable":False,
        "expected_facts":[
            "Return insufficient evidence"
        ]
    }
]
def save_report(path:Path,report:dict)->None:
    report["summary"]=summarize_answers(
        report["cases"]
    )
    temporary_path=path.with_suffix(".tmp")
    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False
        )
    temporary_path.replace(path)
def collect_citations(result)->list[dict]:
    citations=[]
    for citation in result.citations:
        content=getattr(citation,"content",None)
        if not isinstance(content,str):
            content=getattr(
                citation,
                "page_content",
                None
            )
        if not isinstance(content,str):
            content=None
        citations.append({
            "citation_id":citation.citation_id,
            "chunk_id":citation.chunk_id,
            "source":citation.source,
            "title":citation.title,
            "content":content
        })
    return citations
def evaluate_query(service,case:dict,top_k:int)->dict:
    row=dict(case)
    row["review"]=None
    try:
        result=service.ask(
            query=case["query"],
            top_k=top_k
        )
        generation=result.answer_result.diagnostics
        context=result.context_diagnostics
        row.update({
            "status":result.status,
            "answer":result.answer,
            "citations":collect_citations(result),
            "api_called":generation.api_called,
            "model":generation.model,
            "generation_attempts":generation.generation_attempts,
            "repair_attempts":generation.repair_attempts,
            "total_tokens":generation.usage.total_tokens,
            "retrieved_documents":context.retrieved_document_count,
            "selected_documents":context.selected_document_count,
            "latency_ms":result.total_latency_ms,
            "retrieval_latency_ms":context.retrieval_latency_ms,
            "llm_latency_ms":generation.llm_latency_ms
        })
    except Exception as exc:
        row.update({
            "status":"error",
            "error_type":type(exc).__name__,
            "api_called":None,
            "total_tokens":None,
            "citations":[]
        })
    return row
def run_evaluation(top_k:int)->Path:
    settings=get_settings()
    timestamp=datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")
    directory=Path(
        "data/processed/reports"
    )
    directory.mkdir(
        parents=True,
        exist_ok=True
    )
    path=directory/(
        f"answer_evaluation_{timestamp}.json"
    )
    report={
        "created_at":datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset":"answer-evaluation-v1",
        "planned_query_count":len(EVALUATION_QUERIES),
        "collection_name":getattr(
            settings,
            "QDRANT_COLLECTION_NAME",
            None
        ),
        "top_k":top_k,
        "relevance_gate_enabled":settings.RELEVANCE_GATE_ENABLED,
        "relevance_gate_min_score":settings.RELEVANCE_GATE_MIN_SCORE,
        "answer_cache_used":False,
        "cases":[]
    }
    save_report(path,report)
    print("="*80)
    print("RAG ANSWER QUALITY EVALUATION")
    print("="*80)
    with ExitStack() as resources:
        service=build_rag_service(resources)
        for index,case in enumerate(
            EVALUATION_QUERIES,
            start=1
        ):
            print(
                f"[{index}/{len(EVALUATION_QUERIES)}] "
                f"{case['query']}"
            )
            row=evaluate_query(
                service,
                case,
                top_k
            )
            report["cases"].append(row)
            save_report(
                path,
                report
            )
            print(
                f"Status: {row['status']} | "
                f"Tokens: {row.get('total_tokens')} | "
                f"Latency: {row.get('latency_ms')} ms"
            )
    print(json.dumps(
        report["summary"],
        indent=2
    ))
    print(f"Report saved: {path}")
    return path
def read_grade(metric:str)->int:
    while True:
        value=input(
            f"{metric} (0/1/2 or q to quit): "
        ).strip().lower()
        if value=="q":
            raise SystemExit(
                "Review stopped. Completed reviews are saved."
            )
        if value in {"0","1","2"}:
            return int(value)
        print("Enter 0, 1, 2 or q")
def review_report(path:Path)->None:
    with path.open(
        encoding="utf-8-sig"
    ) as file:
        report=json.load(file)
    for case in report["cases"]:
        if case["status"]=="error":
            continue
        if case.get("review") is not None:
            continue
        print("="*80)
        print(f"Query ID: {case['query_id']}")
        print(f"Question: {case['query']}")
        print(f"Answerable: {case['answerable']}")
        print("EXPECTED FACTS")
        for fact in case["expected_facts"]:
            print(f"- {fact}")
        print("GENERATED ANSWER")
        print(case["answer"])
        print(f"Status: {case['status']}")
        print("CITED EVIDENCE")
        for citation in case["citations"]:
            print("-"*60)
            print(f"Citation: {citation['citation_id']}")
            print(f"Source: {citation['source']}")
            print(citation["content"] or "Content unavailable")
        review={
            "correctness":read_grade(
                "Answer correctness"
            ),
            "faithfulness":None,
            "citation_support":None,
            "evidence_relevance":None
        }
        if case["status"]=="answered":
            citations=case["citations"]
            complete_evidence=(
                bool(citations)
                and all(
                    citation.get("content")
                    for citation in citations
                )
            )
            if complete_evidence:
                review["faithfulness"]=read_grade(
                    "Cited-evidence faithfulness"
                )
                review["citation_support"]=read_grade(
                    "Citation support"
                )
                review["evidence_relevance"]=read_grade(
                    "Cited-evidence relevance"
                )
            elif not citations:
                review["citation_support"]=0
                print("No citations available")
            else:
                print(
                    "Some citation text is unavailable. "
                    "Evidence metrics will remain unreviewed."
                )
        case["review"]=review
        save_report(
            path,
            report
        )
        print("Review saved")
    print(json.dumps(
        report["summary"],
        indent=2
    ))
def print_summary(path:Path)->None:
    with path.open(
        encoding="utf-8-sig"
    ) as file:
        report=json.load(file)
    print(json.dumps(
        summarize_answers(report["cases"]),
        indent=2
    ))
def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--review",type=Path)
    group.add_argument("--summary",type=Path)
    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )
    args=parser.parse_args()
    if not 1<=args.top_k<=50:
        parser.error("--top-k must be between 1 and 50")
    if args.review:
        review_report(args.review)
    elif args.summary:
        print_summary(args.summary)
    else:
        run_evaluation(args.top_k)
if __name__=="__main__":
    main()