// 오리엔탈정공 카탈로그 6·7쪽의 같은 5개 항목에서 OCR 행 연결만 검산한다.
import Foundation
import Vision

struct Line {
    let text: String
    let box: CGRect
}

func rightOf(_ label: Line, in lines: [Line]) -> Line? {
    let row = lines.filter {
        $0.box.minX > label.box.maxX && abs($0.box.midY - label.box.midY) < label.box.height / 2
    }
    return row.min { $0.box.minX < $1.box.minX }
}

let label = Line(text: "label", box: CGRect(x: 0, y: 10, width: 4, height: 2))
let value = Line(text: "value", box: CGRect(x: 6, y: 10, width: 4, height: 2))
assert(rightOf(label, in: [label, value])?.text == "value")
assert(rightOf(label, in: [label]) == nil)

let pages = CommandLine.arguments.dropFirst()
guard pages.count == 2 else {
    print("swift check_spec_rows.swift <6쪽.png> <7쪽.png>")
    exit(2)
}
for (index, page) in pages.enumerated() {
    // 값 칸 식별용 앞부분이다. 숫자·단위의 완전 일치나 제품 적합성을 채점하지 않는다.
    let fields = [
        ("Hoisting capacities", index == 0 ? "Main - SWL 20" : "SWL 1"),
        ("Max. working radius", index == 0 ? "Main - 3.7m" : "10m"),
        ("Hoisting speed", "10m/min"),
        ("Ambient temperature", "-10°C"),
        ("Power unit", "Self-contained")
    ]
    let request = VNRecognizeTextRequest()
    request.revision = VNRecognizeTextRequestRevision3
    request.recognitionLanguages = ["en-US"]
    request.usesLanguageCorrection = false
    request.recognitionLevel = .accurate
    try VNImageRequestHandler(url: URL(fileURLWithPath: page), options: [:]).perform([request])
    let lines: [Line] = (request.results ?? []).compactMap { item in
        item.topCandidates(1).first.map { Line(text: $0.string, box: item.boundingBox) }
    }
    var adjacent = 0, aligned = 0
    for (field, prefix) in fields {
        guard let i = lines.firstIndex(where: { $0.text == field }) else {
            print(field, "항목 미검출")
            continue
        }
        let next = lines.dropFirst(i + 1).first?.text ?? ""
        let right = rightOf(lines[i], in: lines)?.text ?? ""
        print(field, "|", next, "|", right)
        if next.hasPrefix(prefix) { adjacent += 1 }
        if right.hasPrefix(prefix) { aligned += 1 }
    }
    print("\(index + 6)쪽  다음 블록 \(adjacent)/5  같은 행 \(aligned)/5")
}
