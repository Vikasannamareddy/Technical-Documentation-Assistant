import hashlib
import json
import math
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Callable,Generic,TypeVar
T=TypeVar("T")
@dataclass(frozen=True)
class CacheStats:
    hits:int
    misses:int
    evictions:int
    expirations:int
    size:int
    max_entries:int
    @property
    def hit_rate(self)->float:
        total=self.hits+self.misses
        return self.hits/total if total else 0.0
def generate_cache_key(
    query:str,
    top_k:int,
    source:str|None,
    namespace:str
)->str:
    payload={
        "query":query,
        "top_k":top_k,
        "source":source,
        "namespace":namespace
    }
    serialized=json.dumps(
        payload,
        sort_keys=True,
        separators=(",",":")
    )
    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()
class TTLCache(Generic[T]):
    def __init__(
        self,
        max_entries:int=256,
        ttl_seconds:float=900,
        clock:Callable[[],float]=monotonic
    ):
        if max_entries<=0:
            raise ValueError(
                "max_entries must be positive"
            )
        if not math.isfinite(ttl_seconds) or ttl_seconds<=0:
            raise ValueError(
                "ttl_seconds must be positive and finite"
            )
        self.max_entries=max_entries
        self.ttl_seconds=ttl_seconds
        self._clock=clock
        self._entries:OrderedDict[str,tuple[float,T]]=OrderedDict()
        self._lock=Lock()
        self._hits=0
        self._misses=0
        self._evictions=0
        self._expirations=0
    def _remove_expired(self,now:float)->None:
        expired_keys=[
            key
            for key,(expires_at,_) in self._entries.items()
            if expires_at<=now
        ]
        for key in expired_keys:
            del self._entries[key]
            self._expirations+=1
    def get(self,key:str)->T|None:
        with self._lock:
            entry=self._entries.get(key)
            if entry is None:
                self._misses+=1
                return None
            expires_at,value=entry
            if expires_at<=self._clock():
                del self._entries[key]
                self._expirations+=1
                self._misses+=1
                return None
            self._entries.move_to_end(key)
            self._hits+=1
            return deepcopy(value)
    def put(self,key:str,value:T)->None:
        with self._lock:
            now=self._clock()
            self._remove_expired(now)
            self._entries[key]=(
                now+self.ttl_seconds,
                deepcopy(value)
            )
            self._entries.move_to_end(key)
            while len(self._entries)>self.max_entries:
                self._entries.popitem(last=False)
                self._evictions+=1
    def delete(self,key:str)->bool:
        with self._lock:
            if key not in self._entries:
                return False
            del self._entries[key]
            return True
    def clear(self)->None:
        with self._lock:
            self._entries.clear()
            self._hits=0
            self._misses=0
            self._evictions=0
            self._expirations=0
    def get_stats(self)->CacheStats:
        with self._lock:
            self._remove_expired(
                self._clock()
            )
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                size=len(self._entries),
                max_entries=self.max_entries
            )