"""Measure local Basalt chat throughput. Print aggregate counts and times only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from time import perf_counter

TOPICS = (
    ("the history of bridges", "다리의 역사"),
    ("how tides work", "밀물과 썰물의 원리"),
    ("a day in a harbour town", "항구 마을의 하루"),
    ("why bread rises", "빵이 부푸는 이유"),
    ("the rules of chess", "체스 규칙"),
    ("caring for houseplants", "화분 관리법"),
    ("how glaciers move", "빙하가 움직이는 방식"),
    ("planning a small garden", "작은 텃밭 계획"),
    ("how radios work", "라디오의 원리"),
    ("the life of a bee", "꿀벌의 일생"),
    ("learning to swim", "수영 배우기"),
    ("how maps are made", "지도를 만드는 방법"),
    ("the water cycle", "물의 순환"),
    ("repairing a bicycle", "자전거 수리"),
    ("how clocks keep time", "시계가 시간을 맞추는 법"),
    ("the uses of copper", "구리의 쓰임새"),
)


def api(port, route, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    try:
        body = None if payload is None else json.dumps(payload)
        conn.request("GET" if body is None else "POST", "/v1/" + route, body,
                     {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise SystemExit(f"Local server returned HTTP {res.status} for {route}")
        return json.load(res)
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--slots", type=int, choices=[16, 32], default=16)
    args = parser.parse_args()
    models = api(args.port, "models")["data"]
    if len(models) != 1:
        parser.error("Start the server with exactly one pack.")

    def complete(text, limit=200):
        result = api(args.port, "chat/completions", {
            "model": models[0]["id"],
            "messages": [{"role": "user", "content": text}],
            "temperature": 0, "reasoning_effort": "none", "max_tokens": limit,
        })
        tokens = result["usage"]["completion_tokens"]
        if tokens <= 0:
            raise SystemExit("Empty completion")
        return tokens

    english = [f"Explain {topic} in about 400 words." for topic, _ in TOPICS]
    korean = [f"{topic}에 대해 600자 정도로 설명해 줘." for _, topic in TOPICS]
    complete("hi", 20)
    complete(english[-1], 40)
    for n in ([32] if args.slots == 32 else [1, 4, 8, 16]):
        for language, prompts, suffix in (("en", english, " Use examples."), ("ko", korean, " 예를 들어 줘.")):
            batch = (prompts + [p + suffix for p in prompts])[:n]
            start = perf_counter()
            with ThreadPoolExecutor(max_workers=n) as pool:
                total = sum(pool.map(complete, batch))
            seconds = perf_counter() - start
            print(json.dumps({"requests": n, "language": language, "tokens": total,
                              "seconds": round(seconds, 4), "tok_s": round(total / seconds, 2)}), flush=True)


if __name__ == "__main__":
    main()
