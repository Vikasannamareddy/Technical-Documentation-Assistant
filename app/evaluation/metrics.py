import math
from statistics import mean
def hit_at_k(relevance:list[bool],k:int)->float:
    if k<=0:
        raise ValueError("k must be greater than zero")
    return float(any(relevance[:k]))
def precision_at_k(relevance:list[bool],k:int)->float:
    if k<=0:
        raise ValueError("k must be greater than zero")
    return sum(relevance[:k])/k
def reciprocal_rank(relevance:list[bool],k:int=5)->float:
    if k<=0:
        raise ValueError("k must be greater than zero")
    for rank,is_relevant in enumerate(relevance[:k],start=1):
        if is_relevant:
            return 1.0/rank
    return 0.0
def mean_reciprocal_rank(relevance_lists:list[list[bool]],k:int=5)->float:
    if k<=0:
        raise ValueError("k must be greater than zero")
    if not relevance_lists:
        return 0.0
    return mean(reciprocal_rank(relevance,k) for relevance in relevance_lists)
def hit_rate_at_k(relevance_lists:list[list[bool]],k:int)->float:
    if k<=0:
        raise ValueError("k must be greater than zero")
    if not relevance_lists:
        return 0.0
    return mean(hit_at_k(relevance,k) for relevance in relevance_lists)
def mean_precision_at_k(relevance_lists:list[list[bool]],k:int)->float:
    if k<=0:
        raise ValueError("k must be greater than zero")
    if not relevance_lists:
        return 0.0
    return mean(precision_at_k(relevance,k) for relevance in relevance_lists)
def percentile(values:list[float],p:float)->float:
    if not 0<=p<=100:
        raise ValueError("Percentile must be between 0 and 100")
    if not values:
        return 0.0
    sorted_values=sorted(values)
    position=(len(sorted_values)-1)*p/100
    lower=math.floor(position)
    upper=math.ceil(position)
    if lower==upper:
        return sorted_values[lower]
    return sorted_values[lower]+(sorted_values[upper]-sorted_values[lower])*(position-lower)
