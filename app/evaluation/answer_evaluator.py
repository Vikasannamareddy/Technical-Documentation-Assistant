from statistics import mean
HUMAN_METRICS=(
    "correctness",
    "faithfulness",
    "citation_support",
    "evidence_relevance"
)
def safe_ratio(numerator:int,denominator:int)->float|None:
    return numerator/denominator if denominator else None
def expected_status(answerable:bool)->str:
    return (
        "answered"
        if answerable
        else "insufficient_evidence"
    )
def evaluate_status(case:dict)->bool:
    return case["status"]==expected_status(
        case["answerable"]
    )
def summarize_human_scores(cases:list[dict])->dict:
    summary={}
    for metric in HUMAN_METRICS:
        values=[
            case["review"][metric]
            for case in cases
            if case.get("review") is not None
            and case["review"].get(metric) is not None
        ]
        summary[metric]={
            "reviewed_count":len(values),
            "mean_score":mean(values) if values else None,
            "normalized_score":(
                mean(values)/2
                if values else None
            )
        }
    return summary
def summarize_answers(cases:list[dict])->dict:
    total=len(cases)
    completed=[
        case for case in cases
        if case["status"]!="error"
    ]
    errors=[
        case for case in cases
        if case["status"]=="error"
    ]
    answerable=[
        case for case in cases
        if case["answerable"]
    ]
    unanswerable=[
        case for case in cases
        if not case["answerable"]
    ]
    answered=[
        case for case in completed
        if case["status"]=="answered"
    ]
    abstained=[
        case for case in completed
        if case["status"]=="insufficient_evidence"
    ]
    correct_status=sum(
        evaluate_status(case)
        for case in cases
    )
    correctly_answered=sum(
        case["status"]=="answered"
        for case in answerable
    )
    correctly_rejected=sum(
        case["status"]=="insufficient_evidence"
        for case in unanswerable
    )
    avoided_llm=sum(
        case["status"]=="insufficient_evidence"
        and case.get("api_called") is False
        for case in unanswerable
    )
    cited_answers=sum(
        bool(case.get("citations"))
        for case in answered
    )
    latency_values=[
        case["latency_ms"]
        for case in completed
        if case.get("latency_ms") is not None
    ]
    token_values=[
        case["total_tokens"]
        for case in completed
        if case.get("total_tokens") is not None
    ]
    reviewed_count=sum(
        case.get("review") is not None
        for case in completed
    )
    return {
        "total_queries":total,
        "completed_queries":len(completed),
        "failed_queries":len(errors),
        "answerable_queries":len(answerable),
        "unanswerable_queries":len(unanswerable),
        "answered_queries":len(answered),
        "abstained_queries":len(abstained),
        "correct_status_count":correct_status,
        "status_accuracy":safe_ratio(
            correct_status,
            total
        ),
        "in_scope_answer_rate":safe_ratio(
            correctly_answered,
            len(answerable)
        ),
        "out_of_scope_abstention_rate":safe_ratio(
            correctly_rejected,
            len(unanswerable)
        ),
        "out_of_scope_llm_avoidance_rate":safe_ratio(
            avoided_llm,
            len(unanswerable)
        ),
        "citation_presence_rate":safe_ratio(
            cited_answers,
            len(answered)
        ),
        "mean_latency_ms":(
            mean(latency_values)
            if latency_values else None
        ),
        "reported_total_tokens":sum(token_values),
        "token_usage_available_count":len(token_values),
        "human_reviewed_count":reviewed_count,
        "human_metrics":summarize_human_scores(
            completed
        )
    }