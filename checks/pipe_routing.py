"""선박 배관 배치 기준선: 배관을 하나씩 가장 짧은 길로 이으면 배관이 늘수록 얼마나 막히는가.
자료: 공개된 기관실 도면이 없어 장비 상자를 무작위로 놓은 방을 만들어 쓴다. 칸 하나에는 배관이 하나만 지나간다.
실행: python3 pipe_routing.py
"""
import heapq
import random
from concurrent.futures import ProcessPoolExecutor

SIZE, BOXES, ROOMS, BEND = (24, 16, 10), 10, 40, 2  # 방 크기(칸), 장비 수, 배관 수마다 만드는 방의 수, 한 번 꺾는 값
WAYS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def room(rng, pipes):
    boxes, tries = [], 0
    while len(boxes) < BOXES and (tries := tries + 1) < 400:
        w, d, h = rng.randint(3, 6), rng.randint(3, 5), rng.randint(3, 7)
        x, y = rng.randint(1, SIZE[0] - w - 1), rng.randint(1, SIZE[1] - d - 1)
        if not any(x < a + c + 2 and a < x + w + 2 and y < b + e + 2 and b < y + d + 2 for a, b, c, e, _ in boxes):
            boxes.append((x, y, w, d, h))
    solid = {(i, j, k) for x, y, w, d, h in boxes for i in range(x, x + w) for j in range(y, y + d) for k in range(h)}
    used = set()

    def nozzle(box):
        x, y, w, d, h = box
        while True:
            i, j, k = rng.randrange(x, x + w), rng.randrange(y, y + d), rng.randrange(h)
            p = rng.choice([(x - 1, j, k), (x + w, j, k), (i, y - 1, k), (i, y + d, k), (i, j, h)])
            if p not in used:
                used.add(p)
                return p

    return solid, [tuple(map(nozzle, rng.sample(boxes, 2))) for _ in range(pipes)]


def route(blocked, a, b):
    """길이와 꺾는 횟수를 합쳐 가장 싼 길을 찾는다(A*). 길이 없으면 None."""
    left = lambda p: sum(abs(u - v) for u, v in zip(p, b))
    queue, best, came = [(left(a), 0, a, -1)], {(a, -1): 0}, {}
    while queue:
        _, cost, p, way = heapq.heappop(queue)
        if p == b:
            path, state = [a], (p, way)
            while state in came:
                path.append(state[0])
                state = came[state]
            return cost, path
        if best[p, way] < cost:
            continue
        for turn, step in enumerate(WAYS):
            q = tuple(u + v for u, v in zip(p, step))
            if all(0 <= u < n for u, n in zip(q, SIZE)) and q not in blocked:
                new = cost + 1 + BEND * (way not in (-1, turn))
                if new < best.get((q, turn), 1e9):
                    best[q, turn], came[q, turn] = new, (p, way)
                    heapq.heappush(queue, (new + left(q), new, q, turn))


def lay(job):
    pipes, seed = job
    rng = random.Random(seed)
    alone = [None]
    while None in alone:  # 이음구가 처음부터 막혀 버린 방은 버리고 다시 만든다
        solid, ends = room(rng, pipes)
        taken = solid | {p for e in ends for p in e}
        alone = [route(taken - set(e), *e) for e in ends]
    alone = [found[0] for found in alone]  # 다른 배관이 없다고 볼 때의 값

    def one_by_one(order):
        filled, stuck, cost = set(taken), 0, 0
        for i in order:
            if found := route(filled - set(ends[i]), *ends[i]):
                cost += found[0]
                filled |= set(found[1])
            else:
                stuck += 1
        return stuck, cost / sum(alone) - 1

    tries = [one_by_one(rng.sample(range(pipes), pipes)) for _ in range(5)]
    return tries[0], one_by_one(sorted(range(pipes), key=alone.__getitem__)), min(tries)


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        for pipes in (10, 30, 50):
            rooms = list(pool.map(lay, [(pipes, seed) for seed in range(ROOMS)]))
            print(f"배관 {pipes}개, 방 {ROOMS}개")
            for how, got in zip(("아무 순서로", "짧은 것부터", "다섯 순서 중 가장 나은 것"), zip(*rooms)):
                whole = [extra for stuck, extra in got if not stuck]
                print(f"  {how}: 못 이은 배관이 있는 방 {1 - len(whole) / ROOMS:.0%}, 방마다 못 이은 배관 {sum(s for s, _ in got) / ROOMS:.1f}개"
                      + (f", 모두 이은 방은 혼자일 때보다 {sum(whole) / len(whole):.0%} 더 돌아감" if whole else ""))
