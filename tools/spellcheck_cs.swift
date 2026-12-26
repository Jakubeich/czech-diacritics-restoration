// Česká kontrola pravopisu z macOS (NSSpellChecker): čte slova po řádcích ze stdin,
// na každý řádek vypíše 1 (slovo je správně) nebo 0. Používá src/tolerant.py.
import AppKit
let sc = NSSpellChecker.shared
guard sc.setLanguage("cs") else { FileHandle.standardError.write("čeština není k dispozici\n".data(using: .utf8)!); exit(1) }
while let w = readLine() {
    let r = sc.checkSpelling(of: w, startingAt: 0, language: "cs", wrap: false, inSpellDocumentWithTag: 0, wordCount: nil)
    print(r.location == NSNotFound ? "1" : "0")
}
