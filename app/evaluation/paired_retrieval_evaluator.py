from app.evaluation.comparative_evaluator import ComparativeEvaluator
class PairedRetrievalEvaluator(ComparativeEvaluator):
    REQUIRED_METHODS={
        "semantic",
        "bm25",
        "hybrid",
        "reranked"
    }
    def __init__(
        self,
        retrievers:dict,
        k_values:list[int]|None=None,
        allow_partial:bool=False
    ):
        super().__init__(
            retrievers=retrievers,
            k_values=k_values,
            allow_partial=allow_partial
        )
        if set(retrievers)!=self.REQUIRED_METHODS:
            raise ValueError(
                "Paired evaluation requires semantic, bm25, hybrid and reranked methods"
            )
    @staticmethod
    def validate_candidate_sets(
        hybrid_ids:list[str],
        reranked_ids:list[str]
    )->None:
        if len(hybrid_ids)!=len(set(hybrid_ids)):
            raise ValueError(
                "Hybrid ranking contains duplicate IDs"
            )
        if len(reranked_ids)!=len(set(reranked_ids)):
            raise ValueError(
                "Reranked ranking contains duplicate IDs"
            )
        if len(hybrid_ids)!=len(reranked_ids):
            raise ValueError(
                "Hybrid and reranked candidate counts differ"
            )
        if set(hybrid_ids)!=set(reranked_ids):
            missing=set(hybrid_ids)-set(reranked_ids)
            unexpected=set(reranked_ids)-set(hybrid_ids)
            raise ValueError(
                f"Candidate sets differ. Missing={sorted(missing)}, "
                f"Unexpected={sorted(unexpected)}"
            )
    @staticmethod
    def calculate_rank_movements(
        hybrid_ids:list[str],
        reranked_ids:list[str]
    )->list[dict]:
        PairedRetrievalEvaluator.validate_candidate_sets(
            hybrid_ids,
            reranked_ids
        )
        original_ranks={
            chunk_id:rank
            for rank,chunk_id in enumerate(
                hybrid_ids,
                start=1
            )
        }
        movements=[]
        for rank,chunk_id in enumerate(
            reranked_ids,
            start=1
        ):
            original_rank=original_ranks[chunk_id]
            movements.append({
                "chunk_id":chunk_id,
                "original_rank":original_rank,
                "reranked_rank":rank,
                "rank_change":original_rank-rank
            })
        return movements
    @staticmethod
    def calculate_top_k_changes(
        hybrid_ids:list[str],
        reranked_ids:list[str],
        k:int
    )->dict:
        if type(k) is not int or k<=0:
            raise ValueError("k must be a positive integer")
        PairedRetrievalEvaluator.validate_candidate_sets(
            hybrid_ids,
            reranked_ids
        )
        original_top_k=hybrid_ids[:k]
        reranked_top_k=reranked_ids[:k]
        original_set=set(original_top_k)
        reranked_set=set(reranked_top_k)
        promoted=[
            chunk_id
            for chunk_id in reranked_top_k
            if chunk_id not in original_set
        ]
        removed=[
            chunk_id
            for chunk_id in original_top_k
            if chunk_id not in reranked_set
        ]
        union=original_set|reranked_set
        intersection=original_set&reranked_set
        return {
            "k":k,
            "promoted_ids":promoted,
            "removed_ids":removed,
            "promoted_count":len(promoted),
            "removed_count":len(removed),
            "overlap_count":len(intersection),
            "jaccard_similarity":(
                len(intersection)/len(union)
                if union
                else 1.0
            ),
            "exact_order_match":original_top_k==reranked_top_k
        }
    @staticmethod
    def calculate_metric_delta(
        before:float,
        after:float
    )->dict:
        absolute_change=after-before
        return {
            "before":before,
            "after":after,
            "absolute_change":absolute_change,
            "relative_change_percent":(
                absolute_change/before*100
                if before!=0
                else None
            )
        }
    @staticmethod
    def get_ranked_ids(method_result:dict)->list[str]:
        for key in (
            "retrieved_ids",
            "retrieved_chunk_ids",
            "chunk_ids"
        ):
            if key in method_result:
                ids=method_result[key]
                if not isinstance(ids,list):
                    raise TypeError(
                        "Retrieved IDs must be a list"
                    )
                return ids
        raise KeyError(
            "Retrieved document IDs not found in method result"
        )
    def add_paired_analysis(self,report:dict)->dict:
        results=report["results"]
        query_analysis=[]
        for entry in results:
            hybrid=entry["methods"]["hybrid"]
            reranked=entry["methods"]["reranked"]
            hybrid_ids=self.get_ranked_ids(hybrid)
            reranked_ids=self.get_ranked_ids(reranked)
            self.validate_candidate_sets(
                hybrid_ids,
                reranked_ids
            )
            analysis={
                "query_id":entry["query_id"],
                "query":entry["query"],
                "answerable":entry["answerable"],
                "candidate_sets_equal":True,
                "candidate_count":len(hybrid_ids),
                "rank_movements":self.calculate_rank_movements(
                    hybrid_ids,
                    reranked_ids
                ),
                "top_k_changes":{
                    str(k):self.calculate_top_k_changes(
                        hybrid_ids,
                        reranked_ids,
                        k
                    )
                    for k in self.k_values
                }
            }
            query_analysis.append(analysis)
        report["paired_analysis"]={
            "all_candidate_sets_equal":True,
            "validated_queries":len(query_analysis),
            "queries":query_analysis
        }
        return report
    def evaluate(self,*args,**kwargs)->dict:
        report=super().evaluate(
            *args,
            **kwargs
        )
        return self.add_paired_analysis(report)
