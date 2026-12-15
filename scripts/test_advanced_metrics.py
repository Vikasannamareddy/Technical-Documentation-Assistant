
from dataclasses import asdict
from app.evaluation.advanced_metrics import calculate_ranking_metrics,aggregate_ranking_metrics,dcg_at_k,idcg_at_k,get_ranked_grades
def print_metrics(name:str,result)->None:
    print("="*75)
    print(name)
    print("="*75)
    for key,value in asdict(result).items():
        if isinstance(value,float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
def main():
    relevance_map={
        "chunk_1":3,
        "chunk_2":3,
        "chunk_3":2,
        "chunk_4":1,
        "chunk_5":0,
        "chunk_6":2
    }
    good_ranking=[
        "chunk_1",
        "chunk_2",
        "chunk_3",
        "chunk_6",
        "chunk_4"
    ]
    poor_ranking=[
        "chunk_5",
        "chunk_4",
        "chunk_3",
        "chunk_2",
        "chunk_1"
    ]
    incomplete_ranking=[
        "chunk_1",
        "unknown_chunk_1",
        "chunk_3",
        "unknown_chunk_2",
        "chunk_5"
    ]
    good_result=calculate_ranking_metrics(good_ranking,relevance_map,k=5)
    poor_result=calculate_ranking_metrics(poor_ranking,relevance_map,k=5)
    incomplete_result=calculate_ranking_metrics(incomplete_ranking,relevance_map,k=5)
    print_metrics("GOOD RANKING",good_result)
    print_metrics("POOR RANKING",poor_result)
    print_metrics("PARTIALLY JUDGED RANKING",incomplete_result)
    print("="*75)
    print("DCG AND IDCG VALIDATION")
    print("="*75)
    good_grades=get_ranked_grades(good_ranking,relevance_map,k=5)
    print(f"Ranked grades: {good_grades}")
    print(f"DCG@5: {dcg_at_k(good_grades,5):.4f}")
    print(f"IDCG@5: {idcg_at_k(relevance_map,5):.4f}")
    assert good_result.hit==1.0
    assert good_result.precision==0.8
    assert good_result.recall==1.0
    assert good_result.reciprocal_rank==1.0
    assert good_result.ndcg==1.0
    assert good_result.average_precision==1.0
    assert good_result.judgment_coverage==1.0
    assert good_result.ndcg>poor_result.ndcg
    assert good_result.average_precision>poor_result.average_precision
    assert incomplete_result.judgment_coverage==0.6
    assert incomplete_result.judged_count==3
    print("="*75)
    print("AGGREGATION TEST")
    print("="*75)
    aggregated=aggregate_ranking_metrics([
        good_result,
        poor_result,
        incomplete_result
    ])
    for key,value in aggregated.items():
        if isinstance(value,float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    print("="*75)
    print("All advanced metric validations passed successfully.")
if __name__=="__main__":
    main()
