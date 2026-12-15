
import math
from statistics import mean
from dataclasses import dataclass
def validate_k(k:int)->None:
    if type(k) is not int or k<=0:
        raise ValueError("K must be a positive integer")
def validate_grades(grades:list[int])->None:
    for grade in grades:
        if type(grade) is not int or grade not in (0,1,2,3):
            raise ValueError("Relevance grades must be integers between 0 and 3")
def validate_relevance_map(relevance_map:dict[str,int])->None:
    validate_grades(list(relevance_map.values()))
def validate_min_grade(min_grade:int)->None:
    if type(min_grade) is not int or min_grade not in (1,2,3):
        raise ValueError("Minimum relevance grade must be between 1 and 3")
def validate_retrieved_ids(retrieved_ids:list[str])->None:
    if len(retrieved_ids)!=len(set(retrieved_ids)):
        raise ValueError("Duplicate retrieved chunk IDs")
def get_ranked_grades(retrieved_ids:list[str],relevance_map:dict[str,int],k:int=5)->list[int]:
    validate_k(k)
    validate_relevance_map(relevance_map)
    validate_retrieved_ids(retrieved_ids)
    return [relevance_map.get(chunk_id,0) for chunk_id in retrieved_ids[:k]]
def get_binary_relevance(retrieved_ids:list[str],relevance_map:dict[str,int],k:int=5,min_grade:int=2)->list[bool]:
    validate_min_grade(min_grade)
    grades=get_ranked_grades(retrieved_ids,relevance_map,k)
    return [grade>=min_grade for grade in grades]
def hit_at_k(retrieved_ids:list[str],relevance_map:dict[str,int],k:int=5,min_grade:int=2)->float:
    relevance=get_binary_relevance(retrieved_ids,relevance_map,k,min_grade)
    return float(any(relevance))
def precision_at_k(retrieved_ids:list[str],relevance_map:dict[str,int],k:int=5,min_grade:int=2)->float:
    relevance=get_binary_relevance(retrieved_ids,relevance_map,k,min_grade)
    return sum(relevance)/k
def recall_at_k(retrieved_ids:list[str],relevance_map:dict[str,int],k:int=5,min_grade:int=2)->float:
    relevance=get_binary_relevance(retrieved_ids,relevance_map,k,min_grade)
    total_relevant=sum(grade>=min_grade for grade in relevance_map.values())
    if total_relevant==0:
        return 0.0
    return sum(relevance)/total_relevant
def reciprocal_rank_at_k(retrieved_ids:list[str],relevance_map:dict[str,int],k:int=5,min_grade:int=2)->float:
    relevance=get_binary_relevance(retrieved_ids,relevance_map,k,min_grade)
    for rank,is_relevant in enumerate(relevance,start=1):
        if is_relevant:
            return 1.0/rank
    return 0.0
def dcg_at_k(grades:list[int],k:int=5)->float:
    validate_k(k)
    validate_grades(grades)
    return sum(
        (2**grade-1)/math.log2(rank+1)
        for rank,grade in enumerate(grades[:k],start=1)
    )
def idcg_at_k(relevance_map:dict[str,int],k:int=5)->float:
    validate_k(k)
    validate_relevance_map(relevance_map)
    ideal_grades=sorted(relevance_map.values(),reverse=True)
    return dcg_at_k(ideal_grades,k)
def ndcg_at_k(retrieved_ids:list[str],relevance_map:dict[str,int],k:int=5)->float:
    grades=get_ranked_grades(retrieved_ids,relevance_map,k)
    dcg=dcg_at_k(grades,k)
    idcg=idcg_at_k(relevance_map,k)
    if idcg==0:
        return 0.0
    return dcg/idcg
def average_precision_at_k(retrieved_ids:list[str],relevance_map:dict[str,int],k:int=5,min_grade:int=2)->float:
    relevance=get_binary_relevance(retrieved_ids,relevance_map,k,min_grade)
    total_relevant=sum(grade>=min_grade for grade in relevance_map.values())
    if total_relevant==0:
        return 0.0
    relevant_retrieved=0
    precision_sum=0.0
    for rank,is_relevant in enumerate(relevance,start=1):
        if is_relevant:
            relevant_retrieved+=1
            precision_sum+=relevant_retrieved/rank
    return precision_sum/min(total_relevant,k)
def judgment_coverage_at_k(retrieved_ids:list[str],relevance_map:dict[str,int],k:int=5)->float:
    validate_k(k)
    validate_relevance_map(relevance_map)
    validate_retrieved_ids(retrieved_ids)
    judged_count=sum(chunk_id in relevance_map for chunk_id in retrieved_ids[:k])
    return judged_count/k
@dataclass(frozen=True)
class RankingMetrics:
    k:int
    hit:float
    precision:float
    recall:float
    reciprocal_rank:float
    ndcg:float
    average_precision:float
    judgment_coverage:float
    retrieved_count:int
    judged_count:int
    known_relevant_count:int
def calculate_ranking_metrics(retrieved_ids:list[str],relevance_map:dict[str,int],k:int=5,min_grade:int=2)->RankingMetrics:
    validate_k(k)
    validate_min_grade(min_grade)
    validate_relevance_map(relevance_map)
    validate_retrieved_ids(retrieved_ids)
    return RankingMetrics(
        k=k,
        hit=hit_at_k(retrieved_ids,relevance_map,k,min_grade),
        precision=precision_at_k(retrieved_ids,relevance_map,k,min_grade),
        recall=recall_at_k(retrieved_ids,relevance_map,k,min_grade),
        reciprocal_rank=reciprocal_rank_at_k(retrieved_ids,relevance_map,k,min_grade),
        ndcg=ndcg_at_k(retrieved_ids,relevance_map,k),
        average_precision=average_precision_at_k(retrieved_ids,relevance_map,k,min_grade),
        judgment_coverage=judgment_coverage_at_k(retrieved_ids,relevance_map,k),
        retrieved_count=len(retrieved_ids[:k]),
        judged_count=sum(chunk_id in relevance_map for chunk_id in retrieved_ids[:k]),
        known_relevant_count=sum(grade>=min_grade for grade in relevance_map.values())
    )
def aggregate_ranking_metrics(results:list[RankingMetrics])->dict:
    if not results:
        raise ValueError("Cannot aggregate empty ranking results")
    k=results[0].k
    if any(result.k!=k for result in results):
        raise ValueError("Cannot aggregate results with different K values")
    return {
        "k":k,
        "total_queries":len(results),
        "hit_rate":mean(result.hit for result in results),
        "mean_precision":mean(result.precision for result in results),
        "mean_recall":mean(result.recall for result in results),
        "mrr":mean(result.reciprocal_rank for result in results),
        "mean_ndcg":mean(result.ndcg for result in results),
        "map":mean(result.average_precision for result in results),
        "mean_judgment_coverage":mean(result.judgment_coverage for result in results)
    }
