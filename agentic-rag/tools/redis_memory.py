
import os
import redis


def get_redis():
    return redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        decode_responses=True,
        socket_connect_timeout=5,
    )


def save_memory(session_id, key, value):
    client = get_redis()
    client.hset(
        f"agent:memory:{session_id}",
        key,
        value,
    )


def get_memories(session_id):
    client = get_redis()
    data = client.hgetall(
        f"agent:memory:{session_id}"
    )
    return list(data.items())
