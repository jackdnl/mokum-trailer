// letters.swift items.json outdir : lettering as white-on-clear pictures, set by CoreText with the fonts the game's page asks for
import AppKit
struct Item: Decodable { let key: String; let text: String; let font: String; let size: Double; let kern: Double; let from: Int?; let to: Int? }
let items = try JSONDecoder().decode([Item].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
var facts: [String: [Double]] = [:]
for it in items {
    guard let font = NSFont(name: it.font, size: it.size) else { fatalError("no font \(it.font)") }
    let s = NSMutableAttributedString(string: it.text, attributes: [.font: font, .kern: it.kern * it.size, .foregroundColor: NSColor.white])
    if let a = it.from, let b = it.to { // the whole word is set, a part of it is shown
        if a > 0 { s.addAttribute(.foregroundColor, value: NSColor.clear, range: NSRange(location: 0, length: a)) }
        if b < s.length { s.addAttribute(.foregroundColor, value: NSColor.clear, range: NSRange(location: b, length: s.length - b)) }
    }
    let line = CTLineCreateWithAttributedString(s), pad = it.size * 0.35
    let w = CTLineGetTypographicBounds(line, nil, nil, nil), W = Int(w + 2 * pad), H = Int(it.size * 1.6), base = it.size * 0.45
    let c = CGContext(data: nil, width: W, height: H, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    c.setShouldSmoothFonts(false); c.textPosition = CGPoint(x: pad, y: base); CTLineDraw(line, c)
    let rep = NSBitmapImageRep(cgImage: c.makeImage()!)
    try rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: CommandLine.arguments[2] + "/" + it.key + ".png"))
    facts[it.key] = [pad, Double(H) - base, it.size] + (0...it.text.utf16.count).map { Double(CTLineGetOffsetForStringIndex(line, $0, nil)) }
}
try JSONEncoder().encode(facts).write(to: URL(fileURLWithPath: CommandLine.arguments[2] + "/letters.json"))
