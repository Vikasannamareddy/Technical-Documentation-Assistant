import json
from pathlib import Path
from dataclasses import asdict
from datetime import datetime,timezone
from app.evaluation.ground_truth import QueryGroundTruth,RelevanceJudgment
class AnnotationStore:
    def __init__(self,path:str="data/evaluation/ground_truth.json",collection_name:str="technical_documentation_v2",collection_fingerprint:str|None=None):
        self.path=Path(path)
        self.collection_name=collection_name
        self.collection_fingerprint=collection_fingerprint
    def save(self,ground_truth:list[QueryGroundTruth])->None:
        query_ids=[item.query_id for item in ground_truth]
        if len(query_ids)!=len(set(query_ids)):
            raise ValueError("Duplicate ground truth query IDs")
        self.path.parent.mkdir(parents=True,exist_ok=True)
        payload={
            "schema_version":1,
            "collection_name":self.collection_name,
            "collection_fingerprint":self.collection_fingerprint,
            "updated_at":datetime.now(timezone.utc).isoformat(),
            "queries":[asdict(item) for item in ground_truth]
        }
        temporary_path=self.path.with_suffix(".tmp")
        with temporary_path.open("w",encoding="utf-8") as file:
            json.dump(payload,file,indent=4,ensure_ascii=False)
        temporary_path.replace(self.path)
    
    def load(self)->list[QueryGroundTruth]:
        if not self.path.exists():
            return []
        content=self.path.read_text(encoding="utf-8")
        if not content.strip():
            return []
        try:
            payload=json.loads(content)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid annotation JSON file: {self.path}") from error
        if not isinstance(payload,dict):
            raise ValueError("Annotation file must contain a JSON object")
        if payload.get("schema_version")!=1:
            raise ValueError("Unsupported annotation schema version")
        if payload.get("collection_name")!=self.collection_name:
            raise ValueError("Annotation collection mismatch")
        if self.collection_fingerprint is not None:
            if payload.get("collection_fingerprint")!=self.collection_fingerprint:
                raise ValueError("Annotation collection fingerprint mismatch")
        ground_truth=[]
        query_ids=set()
        for item in payload["queries"]:
            judgments=[
                RelevanceJudgment(**judgment)
                for judgment in item["judgments"]
            ]
            query=QueryGroundTruth(
                query_id=item["query_id"],
                query=item["query"],
                answerable=item["answerable"],
                judgments=judgments
            )
            if query.query_id in query_ids:
                raise ValueError("Duplicate ground truth query IDs")
            query_ids.add(query.query_id)
            ground_truth.append(query)
        return ground_truth

    def get_query(self,query_id:str)->QueryGroundTruth|None:
        for query in self.load():
            if query.query_id==query_id:
                return query
        return None
    def upsert_query(self,query:QueryGroundTruth)->None:
        ground_truth=self.load()
        for index,existing in enumerate(ground_truth):
            if existing.query_id==query.query_id:
                ground_truth[index]=query
                self.save(ground_truth)
                return
        ground_truth.append(query)
        self.save(ground_truth)
