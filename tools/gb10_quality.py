"""Run 32 short public answer checks on a local server. Only print scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import unicodedata

from gb10_load import api

# English and Korean use different questions, with eight items per group.
CHECKS = (
    ("en", "math", "17 + 25", "42"),
    ("en", "math", "18 * 14", "252"),
    ("en", "math", "15% of 240", "36"),
    ("en", "math", "Median of 11, 4, 8, 2, 10", "8"),
    ("en", "math", "Largest prime below 40", "37"),
    ("en", "math", "How many minutes are in 2.5 hours?", "150"),
    ("en", "math", "Solve for x: 3x + 8 = 35", "9"),
    ("en", "math", "What does Python print? print(sum(range(2, 11, 2)))", "30"),
    ("en", "text", "What is the capital of Canada?", "Ottawa"),
    ("en", "text", "Chemical symbol for gold", "Au"),
    ("en", "text", "Return the value of id in {\"id\":\"R73\",\"n\":5}", "R73"),
    ("en", "text", "Reverse the string 'cloud'", "duolc"),
    ("en", "text", "Which is a mammal: trout, dolphin, eagle?", "dolphin"),
    ("en", "text", "Which weekday follows Wednesday?", "Thursday"),
    ("en", "text", "Write the initials of North East West", "NEW"),
    ("en", "text", "Translate '사과' (fruit) to English", "apple"),
    ("ko", "math", "83 - 27", "56"),
    ("ko", "math", "13 곱하기 17", "221"),
    ("ko", "math", "450의 12%는?", "54"),
    ("ko", "math", "3, 7, 1, 9, 6의 중앙값은?", "6"),
    ("ko", "math", "50보다 작은 가장 큰 소수는?", "47"),
    ("ko", "math", "3시간 15분은 몇 분인가?", "195"),
    ("ko", "math", "5x - 7 = 28일 때 x는?", "7"),
    ("ko", "math", "파이썬 출력값은? print(len('가나다라마'))", "5"),
    ("ko", "text", "대한민국의 수도는?", "서울"),
    ("ko", "text", "산소의 원소 기호는?", "O"),
    ("ko", "text", "코드 A31, 수량 10인 주문에서 코드만 추출해 줘.", "A31"),
    ("ko", "text", "'도서관'을 거꾸로 써 줘.", "관서도"),
    ("ko", "text", "사과, 당근, 포도 중 뿌리채소는?", "당근"),
    ("ko", "text", "화요일에서 이틀 뒤는 무슨 요일인가?", "목요일"),
    ("ko", "text", "봄, 여름, 가을, 겨울 중 세 번째 단어는?", "가을"),
    ("ko", "text", "'library'를 한국어로 번역해 줘.", "도서관"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    model, = api(args.port, "models")["data"]

    def ask(check):
        lang, _, query, _ = check
        instruction = ("Return only the answer, without units, punctuation or explanation. Use digits for numbers."
                       if lang == "en" else "단위, 문장부호, 설명 없이 정답만 써 줘. 숫자는 아라비아 숫자로 써 줘.")
        reply = api(args.port, "chat/completions", {
            "model": model["id"], "temperature": 0, "reasoning_effort": "none", "max_tokens": 32,
            "messages": [{"role": "user", "content": instruction + "\n" + query}],
        })
        return reply["choices"][0]["message"]["content"] or ""

    single = list(map(ask, CHECKS))
    with ThreadPoolExecutor(max_workers=16) as pool:
        batch = list(pool.map(ask, CHECKS[:16])) + list(pool.map(ask, CHECKS[16:]))
    for lang in ("en", "ko"):
        for group in ("math", "text"):
            indices = [i for i, row in enumerate(CHECKS) if row[:2] == (lang, group)]
            stats = {"language": lang, "group": group, "total": len(indices),
                     "identical": sum(single[i] == batch[i] for i in indices)}
            for label, replies in (("single", single), ("batch", batch)):
                stats[label] = sum(unicodedata.normalize("NFC", replies[i].strip()).casefold()
                                   == CHECKS[i][3].casefold() for i in indices)
            print(json.dumps(stats))


if __name__ == "__main__":
    main()
