"""해기사 시험 기준선: 3급 항해사(상선) 기출문제를 공개된 언어모델에 풀린다. 보기 네 개 중 확률이 가장 큰 기호를 답으로 본다.
자료: https://lems.seaman.or.kr/ExamOpen/SQAPInfo/selectSQAPInfoView.do 의 기출문제와 답안 PDF. 저작권이 있으므로 다시 배포하지 않는다.
실행: uv run --with torch,transformers officer_exam.py 3급항해사_문제.pdf 답안.pdf Qwen/Qwen2.5-0.5B-Instruct [문항수=500]   (pdftotext가 깔려 있어야 한다)
"""
import random
import re
import subprocess
import sys
import time
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

paper, answers, name = sys.argv[1:4]
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else 500  # 모델 크기가 달라도 동일한 문항 수로 공정 비교한다
MARKS = "가나사아"  # 답안의 보기 기호 ㉮㉯㉴㉵
run = lambda *a: subprocess.run(a, capture_output=True, text=True, check=True).stdout
tidy = lambda s: re.sub(r"\s+", " ", s).strip()

info = run("pdfinfo", paper)
pages, (wide, tall) = int(re.search(r"Pages:\s+(\d+)", info)[1]), map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info).groups())
half = str(int(wide / 2))
text = "\n".join(run("pdftotext", "-layout", "-f", str(p), "-l", str(p), "-x", x, "-y", "0", "-W", half, "-H", str(int(tall)), paper, "-")
                 for p in range(1, pages + 1) for x in ("0", half))  # 두 단으로 짜인 쪽을 왼쪽, 오른쪽 순서로 읽는다

key, job, turn = {}, None, None
for line in run("pdftotext", "-layout", answers, "-").splitlines():
    if m := re.search(r"<(.+?) ?답안>", line):
        job = m[1]
    if m := re.search(r"제 ?(\d)회", line):
        turn = int(m[1])
    if job == "3급항해사(상선)" and (m := re.match(r"\s*(\S+)((?:\s+[가나사아전](?:[,/]?[가나사아])*){25})\s*$", line)):
        key[turn, m[1]] = m[2].split()

asked, turn, subject = [], 0, None
for part in re.split(r"(\[제 ?\d ?과목 ?: ?[^\]]+\])", text):
    if m := re.match(r"\[제 ?\d ?과목 ?: ?([^\]]+)\]", part):
        subject = re.sub(r"\s", "", m[1])
        continue
    for item in re.split(r"\n\s*(?=\d{1,2}\. )", part) if subject else []:
        if m := re.match(r"\s*(\d{1,2})\. (.+?)㉮(.+?)㉯(.+?)㉴(.+?)㉵(.+)", item, re.S):
            turn += subject == "항해" and m[1] == "1"  # 회차마다 항해 1번으로 시작한다
            right = key[turn, subject][int(m[1]) - 1]
            if right in MARKS:  # 답이 둘이거나 모두 정답인 문제는 뺀다
                asked.append((subject, tidy(m[2]), [tidy(a) for a in m.groups()[2:]], MARKS.index(right)))

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
words = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()
letters = [words.encode(c, add_special_tokens=False)[0] for c in "ABCD"]
assert len(set(letters)) == 4, "A~D 토큰 ID가 서로 달라야 한다"
right, began = defaultdict(list), time.time()
random.Random(0).shuffle(asked)  # 고정 시드로 섞어 모든 모델이 같은 문항 집합을 풀게 한다
target = asked[:LIMIT] if LIMIT > 0 else asked
for subject, question, choices, answer in target:
    ask = [{"role": "system", "content": "당신은 한국 해기사 시험을 푸는 항해사입니다. 보기 기호 하나만 답하세요."},
           {"role": "user", "content": question + "\n" + "\n".join(f"{c}. {a}" for c, a in zip("ABCD", choices)) + "\n정답:"}]
    with torch.no_grad():
        guess = model(**words(words.apply_chat_template(ask, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(device)).logits[0, -1, letters]
    right[subject].append(int(guess.argmax()) == answer)
elapsed = time.time() - began
every = sum(right.values(), [])
print(f"{name}: 전체 {len(asked)}문제 가운데 고정 {len(every)}문제를 풀어 {sum(every) / len(every):.1%} 맞힘 (찍으면 25%, {elapsed:.1f}초)")
print("  " + ", ".join(f"{s} {sum(v) / len(v):.1%} ({len(v)}문제)" for s, v in sorted(right.items())))
