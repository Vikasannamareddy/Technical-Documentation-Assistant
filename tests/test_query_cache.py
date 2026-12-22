from concurrent.futures import ThreadPoolExecutor
import pytest
from app.api.query_cache import (
    TTLCache,
    generate_cache_key
)
class FakeClock:
    def __init__(self):
        self.current=0.0
    def __call__(self):
        return self.current
    def advance(self,seconds):
        self.current+=seconds
@pytest.fixture
def clock():
    return FakeClock()
@pytest.fixture
def cache(clock):
    return TTLCache(
        max_entries=3,
        ttl_seconds=10,
        clock=clock
    )
def test_cache_miss(cache):
    assert cache.get("missing") is None
    assert cache.get_stats().misses==1
def test_cache_hit(cache):
    cache.put("key","value")
    assert cache.get("key")=="value"
    assert cache.get_stats().hits==1
def test_cache_update(cache):
    cache.put("key","old")
    cache.put("key","new")
    assert cache.get("key")=="new"
    assert cache.get_stats().size==1
def test_cache_expiration(cache,clock):
    cache.put("key","value")
    clock.advance(10)
    assert cache.get("key") is None
    assert cache.get_stats().expirations==1
def test_cache_valid_before_expiration(cache,clock):
    cache.put("key","value")
    clock.advance(9)
    assert cache.get("key")=="value"
def test_cache_hit_does_not_extend_ttl(cache,clock):
    cache.put("key","value")
    clock.advance(5)
    assert cache.get("key")=="value"
    clock.advance(5)
    assert cache.get("key") is None
def test_lru_eviction(cache):
    cache.put("A",1)
    cache.put("B",2)
    cache.put("C",3)
    cache.put("D",4)
    assert cache.get("A") is None
    assert cache.get("B")==2
    assert cache.get("D")==4
    assert cache.get_stats().evictions==1
def test_access_updates_lru_order(cache):
    cache.put("A",1)
    cache.put("B",2)
    cache.put("C",3)
    cache.get("A")
    cache.put("D",4)
    assert cache.get("B") is None
    assert cache.get("A")==1
def test_expired_entries_removed_before_eviction(cache,clock):
    cache.put("A",1)
    cache.put("B",2)
    cache.put("C",3)
    clock.advance(10)
    cache.put("D",4)
    stats=cache.get_stats()
    assert stats.size==1
    assert stats.expirations==3
    assert stats.evictions==0
def test_cache_delete(cache):
    cache.put("key","value")
    assert cache.delete("key")
    assert cache.get("key") is None
def test_delete_missing_key(cache):
    assert not cache.delete("missing")
def test_cache_clear(cache):
    cache.put("A",1)
    cache.get("A")
    cache.get("missing")
    cache.clear()
    stats=cache.get_stats()
    assert stats.size==0
    assert stats.hits==0
    assert stats.misses==0
def test_cache_hit_rate(cache):
    cache.put("key","value")
    cache.get("key")
    cache.get("key")
    cache.get("missing")
    assert cache.get_stats().hit_rate==pytest.approx(2/3)
def test_empty_cache_hit_rate(cache):
    assert cache.get_stats().hit_rate==0
def test_cache_insert_protects_original_value(cache):
    value={"items":[1,2]}
    cache.put("key",value)
    value["items"].append(3)
    assert cache.get("key")=={"items":[1,2]}
def test_cache_return_value_is_independent(cache):
    cache.put("key",{"items":[1,2]})
    value=cache.get("key")
    value["items"].append(3)
    assert cache.get("key")=={"items":[1,2]}
@pytest.mark.parametrize("max_entries",[0,-1])
def test_invalid_cache_capacity(max_entries):
    with pytest.raises(ValueError):
        TTLCache(max_entries=max_entries)
@pytest.mark.parametrize(
    "ttl",
    [0,-1,float("inf"),float("nan")]
)
def test_invalid_ttl(ttl):
    with pytest.raises(ValueError):
        TTLCache(ttl_seconds=ttl)
def test_cache_key_is_deterministic():
    first=generate_cache_key("Python",5,None,"v1")
    second=generate_cache_key("Python",5,None,"v1")
    assert first==second
    assert len(first)==64
@pytest.mark.parametrize(
    "query,top_k,source,namespace",
    [
        ("FastAPI",5,None,"v1"),
        ("Python",10,None,"v1"),
        ("Python",5,"python.html","v1"),
        ("Python",5,None,"v2"),
        ("python",5,None,"v1")
    ]
)
def test_cache_key_changes(
    query,
    top_k,
    source,
    namespace
):
    original=generate_cache_key("Python",5,None,"v1")
    updated=generate_cache_key(
        query,
        top_k,
        source,
        namespace
    )
    assert original!=updated
def test_cache_thread_safety():
    cache=TTLCache(
        max_entries=100,
        ttl_seconds=60
    )
    def worker(index):
        key=f"key-{index}"
        cache.put(key,index)
        return cache.get(key)
    with ThreadPoolExecutor(max_workers=8) as executor:
        results=list(
            executor.map(worker,range(100))
        )
    assert results==list(range(100))
    assert cache.get_stats().size==100
    assert cache.get_stats().hits==100