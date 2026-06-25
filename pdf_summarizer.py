#!/usr/bin/env python3
"""
pdf_summarizer.py
=================

A self-contained PDF reading & summarization tool.

WHY THIS EXISTS
---------------
You analyze different PDFs every day. This script automates the boring part:
it opens any PDF, extracts the real text (even when the PDF uses subset/CID
fonts with custom encodings), and prints a structured "short notes" summary
covering metadata, statistics, detected sections/headings, key figures and
an extractive summary of the most important sentences.

KEY FEATURE
-----------
It is written using ONLY the Python standard library (re, zlib, json, ...).
No pip install, no internet, no PyMuPDF/pdfplumber required. That makes it
portable to locked-down machines and CI sandboxes.

It correctly decodes text by reading each font's embedded /ToUnicode CMap,
which is what lets it recover real words from fonts whose glyph codes are
offset/custom (a very common reason naive extractors output gibberish).

USAGE
-----
    python pdf_summarizer.py path/to/file.pdf
    python pdf_summarizer.py file.pdf --out summary.md      # write markdown report
    python pdf_summarizer.py file.pdf --json out.json       # machine-readable
    python pdf_summarizer.py file.pdf --text raw.txt        # dump extracted text
    python pdf_summarizer.py file.pdf --sentences 12        # # of summary sentences

LIMITATIONS
-----------
* Plain-text extraction only (images / scanned pages are not OCR'd).
* Layout (columns/tables) is approximated, not perfectly reconstructed.
* Summarization is extractive (it selects important sentences); it does not
  paraphrase. For an abstractive summary, feed the extracted text to an LLM.
"""

import re
import sys
import json
import zlib
import argparse
from collections import Counter

# --------------------------------------------------------------------------- #
#  Low-level PDF parsing
# --------------------------------------------------------------------------- #
class PDFParser:
    """Minimal PDF reader: objects, page tree, streams, fonts/ToUnicode."""

    def __init__(self, path):
        with open(path, "rb") as fh:
            self.data = fh.read()
        self.objs = {}                 # (num, gen) -> raw object body bytes
        self._font_cache = {}          # obj-key -> decoded {code: unicode-str}
        self._parse_objects()

    # ---- object table -------------------------------------------------- #
    def _parse_objects(self):
        for m in re.finditer(rb"(\d+)\s+(\d+)\s+obj\b", self.data):
            num, gen = int(m.group(1)), int(m.group(2))
            start = m.end()
            end = self.data.find(b"endobj", start)
            if end == -1:
                end = len(self.data)
            # keep the first definition we encounter for a given number
            self.objs.setdefault((num, gen), self.data[start:end])

    def get(self, num, gen=0):
        return self.objs.get((num, gen)) or self.objs.get((num, 0))

    # ---- streams ------------------------------------------------------- #
    def stream_bytes(self, raw):
        """Return decoded stream bytes of an object body (FlateDecode aware)."""
        if raw is None:
            return None
        sm = re.search(rb"stream\r?\n", raw)
        if not sm:
            return None
        start = sm.end()
        end = raw.find(b"endstream", start)
        sdata = raw[start:end]
        if sdata.endswith(b"\r\n"):
            sdata = sdata[:-2]
        elif sdata.endswith((b"\n", b"\r")):
            sdata = sdata[:-1]
        header = raw[:sm.start()]
        if b"FlateDecode" in header:
            try:
                return zlib.decompress(sdata)
            except Exception:
                try:
                    return zlib.decompressobj().decompress(sdata)
                except Exception:
                    return None
        return sdata

    # ---- page tree ----------------------------------------------------- #
    def _root(self):
        m = re.search(rb"/Root\s+(\d+)\s+(\d+)\s+R", self.data)
        if m:
            return (int(m.group(1)), int(m.group(2)))
        for key, raw in self.objs.items():
            if b"/Catalog" in raw:
                return key
        return None

    def pages_in_order(self):
        pages = []
        root = self._root()
        if root:
            raw = self.get(*root)
            m = re.search(rb"/Pages\s+(\d+)\s+(\d+)\s+R", raw or b"")
            if m:
                self._walk_pages(int(m.group(1)), pages, set(), None)
        if not pages:  # fallback: scan for /Type /Page
            for key in sorted(self.objs):
                raw = self.objs[key]
                if re.search(rb"/Type\s*/Page\b", raw) and not re.search(rb"/Type\s*/Pages\b", raw):
                    pages.append((key, self._resources_of(raw)))
        return pages

    def _walk_pages(self, num, pages, seen, inherited_res):
        if (num, 0) in seen:
            return
        seen.add((num, 0))
        raw = self.get(num)
        if raw is None:
            return
        res = self._resources_of(raw) or inherited_res
        if re.search(rb"/Type\s*/Pages\b", raw):
            kids = re.search(rb"/Kids\s*\[(.*?)\]", raw, re.S)
            if kids:
                for km in re.finditer(rb"(\d+)\s+(\d+)\s+R", kids.group(1)):
                    self._walk_pages(int(km.group(1)), pages, seen, res)
        elif re.search(rb"/Type\s*/Page\b", raw):
            pages.append(((num, 0), res))

    def _resources_of(self, raw):
        """Return the /Font name->objkey mapping reachable from a page object."""
        # /Resources can be inline << >> or a reference
        ref = re.search(rb"/Resources\s+(\d+)\s+(\d+)\s+R", raw)
        if ref:
            raw_res = self.get(int(ref.group(1)))
        else:
            rm = re.search(rb"/Resources\s*<<", raw)
            raw_res = raw[rm.start():] if rm else None
        if not raw_res:
            return {}
        # locate /Font << ... >>  (or a reference)
        fref = re.search(rb"/Font\s+(\d+)\s+(\d+)\s+R", raw_res)
        if fref:
            font_dict = self.get(int(fref.group(1))) or b""
        else:
            fm = re.search(rb"/Font\s*<<", raw_res)
            if not fm:
                return {}
            font_dict = self._balanced_dict(raw_res, fm.end())
        fonts = {}
        for fm in re.finditer(rb"/([A-Za-z0-9_.+-]+)\s+(\d+)\s+(\d+)\s+R", font_dict):
            fonts[fm.group(1).decode("latin-1")] = (int(fm.group(2)), int(fm.group(3)))
        return fonts

    @staticmethod
    def _balanced_dict(data, start):
        """Return substring of a << >> dict starting just after the opening <<."""
        depth = 1
        i = start
        while i < len(data) - 1 and depth > 0:
            if data[i:i + 2] == b"<<":
                depth += 1; i += 2
            elif data[i:i + 2] == b">>":
                depth -= 1; i += 2
            else:
                i += 1
        return data[start:i]

    # ---- font ToUnicode ------------------------------------------------ #
    def font_cmap(self, font_key):
        """Return (code_to_unicode dict, code_byte_width) for a font object."""
        if font_key in self._font_cache:
            return self._font_cache[font_key]
        raw = self.get(*font_key)
        result = ({}, 1)
        if raw:
            is_type0 = bool(re.search(rb"/Subtype\s*/Type0", raw))
            width = 2 if is_type0 else 1
            tu = re.search(rb"/ToUnicode\s+(\d+)\s+(\d+)\s+R", raw)
            mapping = {}
            if tu:
                cmap_bytes = self.stream_bytes(self.get(int(tu.group(1))))
                if cmap_bytes:
                    mapping, w = self._parse_tounicode(cmap_bytes)
                    if w:
                        width = w
            result = (mapping, width)
        self._font_cache[font_key] = result
        return result

    @staticmethod
    def _hex_to_str(h):
        """Convert a hex string of UTF-16BE code units to a python str."""
        h = h.strip()
        if len(h) % 4 != 0 and len(h) % 2 == 0:
            # pad odd 2-char groups (rare)
            pass
        try:
            b = bytes.fromhex(h)
            if len(b) % 2:
                b += b"\x00"
            return b.decode("utf-16-be", errors="replace")
        except Exception:
            return ""

    def _parse_tounicode(self, cmap):
        txt = cmap.decode("latin-1", errors="replace")
        mapping = {}
        width = 1
        cs = re.search(r"begincodespacerange(.*?)endcodespacerange", txt, re.S)
        if cs:
            hexpair = re.search(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", cs.group(1))
            if hexpair:
                width = max(1, len(hexpair.group(1)) // 2)
        # bfchar
        for blk in re.findall(r"beginbfchar(.*?)endbfchar", txt, re.S):
            for m in re.finditer(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", blk):
                mapping[int(m.group(1), 16)] = self._hex_to_str(m.group(2))
        # bfrange
        for blk in re.findall(r"beginbfrange(.*?)endbfrange", txt, re.S):
            # form: <lo> <hi> <dst>   OR   <lo> <hi> [<d1> <d2> ...]
            for m in re.finditer(
                r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(\[[^\]]*\]|<[0-9A-Fa-f]+>)",
                blk, re.S):
                lo = int(m.group(1), 16)
                hi = int(m.group(2), 16)
                dst = m.group(3)
                if dst.startswith("["):
                    items = re.findall(r"<([0-9A-Fa-f]+)>", dst)
                    for i, it in enumerate(items):
                        mapping[lo + i] = self._hex_to_str(it)
                else:
                    base_hex = dst.strip("<>")
                    base = int(base_hex, 16)
                    for i in range(hi - lo + 1):
                        mapping[lo + i] = chr(base + i) if base + i < 0x110000 else ""
        return mapping, width

    # ---- document /Info metadata -------------------------------------- #
    def metadata(self):
        info = {}
        m = re.search(rb"/Info\s+(\d+)\s+(\d+)\s+R", self.data)
        raw = self.get(int(m.group(1))) if m else None
        if not raw:
            return info
        for field in (b"Title", b"Author", b"Subject", b"Keywords",
                      b"Creator", b"Producer", b"CreationDate", b"ModDate"):
            fm = re.search(rb"/" + field + rb"\s*\((.*?)\)", raw, re.S)
            if not fm:
                fm = re.search(rb"/" + field + rb"\s*<([0-9A-Fa-f]+)>", raw)
                if fm:
                    try:
                        val = bytes.fromhex(fm.group(1).decode()).decode("utf-16-be",
                                                                          errors="replace")
                        info[field.decode()] = val.strip()
                    except Exception:
                        pass
                continue
            val = fm.group(1)
            val = re.sub(rb"\\([()\\])", rb"\1", val)
            info[field.decode()] = val.decode("latin-1", errors="replace").strip()
        return info


# --------------------------------------------------------------------------- #
#  Content-stream text extraction
# --------------------------------------------------------------------------- #
def _content_of_page(pdf, page_key):
    raw = pdf.get(*page_key)
    refs = []
    cm = re.search(rb"/Contents\s+(\d+)\s+(\d+)\s+R", raw)
    if cm:
        refs.append((int(cm.group(1)), int(cm.group(2))))
    else:
        arr = re.search(rb"/Contents\s*\[(.*?)\]", raw, re.S)
        if arr:
            for km in re.finditer(rb"(\d+)\s+(\d+)\s+R", arr.group(1)):
                refs.append((int(km.group(1)), int(km.group(2))))
    parts = []
    for r in refs:
        sb = pdf.stream_bytes(pdf.get(*r))
        if sb:
            parts.append(sb)
    return b"\n".join(parts)


def _tokenize_content(content):
    """Yield (kind, value) tokens from a content stream."""
    n = len(content)
    i = 0

    def read_literal(j):
        buf = bytearray()
        depth = 1
        esc = {0x6e: 0x0a, 0x72: 0x0d, 0x74: 0x09, 0x62: 0x08, 0x66: 0x0c,
               0x28: 0x28, 0x29: 0x29, 0x5c: 0x5c}
        while j < n and depth > 0:
            c = content[j]
            if c == 0x5c:                      # backslash escape
                nxt = content[j + 1] if j + 1 < n else 0
                if nxt in esc:
                    buf.append(esc[nxt]); j += 2; continue
                mo = re.match(rb"[0-7]{1,3}", content[j + 1:j + 4])
                if mo:
                    buf.append(int(mo.group(0), 8) & 0xFF)
                    j += 1 + len(mo.group(0)); continue
                if nxt in (0x0a, 0x0d):        # line continuation
                    j += 2; continue
                j += 2; continue
            if c == 0x28:
                depth += 1; buf.append(c); j += 1
            elif c == 0x29:
                depth -= 1
                if depth > 0:
                    buf.append(c)
                j += 1
            else:
                buf.append(c); j += 1
        return bytes(buf), j

    tokens = []
    while i < n:
        c = content[i]
        if c == 0x28:                                   # ( literal string )
            s, i = read_literal(i + 1)
            tokens.append(("str", s))
        elif c == 0x3c and content[i + 1:i + 2] != b"<":   # <hex string>
            j = content.find(b">", i)
            if j == -1:
                break
            hexs = re.sub(rb"\s", b"", content[i + 1:j])
            if len(hexs) % 2:
                hexs += b"0"
            try:
                tokens.append(("hex", bytes.fromhex(hexs.decode("ascii", "ignore"))))
            except Exception:
                tokens.append(("hex", b""))
            i = j + 1
        elif c == 0x3c and content[i + 1:i + 2] == b"<":   # << dict >> - skip marker
            tokens.append(("op", b"<<")); i += 2
        elif c == 0x5b:
            tokens.append(("[", None)); i += 1
        elif c == 0x5d:
            tokens.append(("]", None)); i += 1
        elif c in b"-+.0123456789":
            mnum = re.match(rb"[-+]?\d*\.?\d+", content[i:])
            if mnum:
                tokens.append(("num", float(mnum.group(0)))); i += len(mnum.group(0))
            else:
                i += 1
        elif c == 0x2f:                                  # /Name
            mn = re.match(rb"/[^\s/\[\]<>(){}]+", content[i:])
            tokens.append(("name", mn.group(0)[1:].decode("latin-1"))); i += len(mn.group(0))
        elif (0x41 <= c <= 0x5a) or (0x61 <= c <= 0x7a) or c in b"'\"*":
            mop = re.match(rb"[A-Za-z'\"*0-9]+", content[i:])
            tokens.append(("op", mop.group(0))); i += len(mop.group(0))
        else:
            i += 1
    return tokens


def _decode_string(raw_bytes, cmap, width):
    """Decode a PDF string using the font ToUnicode mapping."""
    out = []
    if width == 2:
        for k in range(0, len(raw_bytes) - 1, 2):
            code = (raw_bytes[k] << 8) | raw_bytes[k + 1]
            out.append(cmap.get(code, _fallback(code)))
    else:
        for b in raw_bytes:
            out.append(cmap.get(b, _fallback(b)))
    return "".join(out)


def _fallback(code):
    """If no ToUnicode entry, use the code as latin-1 when printable."""
    if 32 <= code <= 126:
        return chr(code)
    if code in (0x2018, 0x2019):
        return "'"
    return ""


def extract_page_text(pdf, page_key, fonts):
    content = _content_of_page(pdf, page_key)
    tokens = _tokenize_content(content)
    cur_cmap, cur_width = {}, 1
    out_lines = []
    line = []

    def flush():
        if line:
            out_lines.append("".join(line))
            line.clear()

    pending_array = []
    in_array = False
    for kind, val in tokens:
        if kind == "op":
            if val == b"Tf":
                pass  # handled via preceding name token below
            elif val in (b"Td", b"TD", b"T*", b"'", b'"'):
                flush()
            elif val in (b"Tj",) and pending_array:
                pass
            elif val == b"TJ":
                pass
        if kind == "name":
            last_name = val
            # remember; the actual Tf set happens when op==Tf follows
        # set font when we see: /Name size Tf
        if kind == "op" and val == b"Tf":
            # look back for the most recent name token
            cur_cmap, cur_width = _last_font_cmap
        # collect strings
        if kind in ("str", "hex"):
            if in_array:
                pending_array.append(("s", val))
            else:
                line.append(_decode_string(val, cur_cmap, cur_width))
        elif kind == "num" and in_array:
            pending_array.append(("n", val))
        elif kind == "[":
            in_array = True
            pending_array = []
        elif kind == "]":
            in_array = False
            for t, v in pending_array:
                if t == "s":
                    line.append(_decode_string(v, cur_cmap, cur_width))
                elif t == "n" and v < -120:   # large negative kerning => space
                    line.append(" ")
            pending_array = []
    flush()
    return "\n".join(out_lines)


# The above function references a closure that we set per page; implement a
# cleaner version that resolves fonts properly:
def extract_page_text(pdf, page_key, fonts):          # noqa: F811 (intentional override)
    content = _content_of_page(pdf, page_key)
    tokens = _tokenize_content(content)
    cur_cmap, cur_width = {}, 1
    last_name = None
    out_lines, line = [], []
    in_array, pending = False, []

    def flush():
        if line:
            out_lines.append("".join(line)); line.clear()

    for kind, val in tokens:
        if kind == "name":
            last_name = val
        elif kind == "op" and val == b"Tf":
            fk = fonts.get(last_name)
            if fk:
                cur_cmap, cur_width = pdf.font_cmap(fk)
            else:
                cur_cmap, cur_width = {}, 1
        elif kind == "op" and val in (b"Td", b"TD", b"T*", b"'", b'"'):
            flush()
        elif kind == "[":
            in_array, pending = True, []
        elif kind == "]":
            in_array = False
            for t, v in pending:
                if t == "s":
                    line.append(_decode_string(v, cur_cmap, cur_width))
                elif t == "n" and v < -120:
                    line.append(" ")
            pending = []
        elif kind in ("str", "hex"):
            if in_array:
                pending.append(("s", val))
            else:
                line.append(_decode_string(val, cur_cmap, cur_width))
        elif kind == "num" and in_array:
            pending.append(("n", val))
    flush()
    return "\n".join(out_lines)


def extract_document(pdf):
    """Return (full_text, list_of_page_texts)."""
    pages = pdf.pages_in_order()
    page_texts = []
    for page_key, fonts in pages:
        try:
            txt = extract_page_text(pdf, page_key, fonts)
        except Exception:
            txt = ""
        page_texts.append(txt)
    return page_texts


# --------------------------------------------------------------------------- #
#  Text cleanup + analysis
# --------------------------------------------------------------------------- #
STOPWORDS = set("""
a an the and or but if then else for to of in on at by with from into over under
again further once is are was were be been being have has had do does did doing
this that these those i you he she it we they them his her its our your their
as not no nor so than too very can will just should now also more most such only
own same s t about above after before between during through up down out off
""".split())


def normalize_text(text):
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text):
    flat = re.sub(r"\s+", " ", text)
    # split on sentence enders followed by capital/quote/number
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\u201c\"])", flat)
    return [p.strip() for p in parts if len(p.strip()) > 30]


def keyword_counts(text, top=25):
    words = re.findall(r"[A-Za-z][A-Za-z\-']{2,}", text.lower())
    words = [w for w in words if w not in STOPWORDS and not w.isdigit()]
    return Counter(words).most_common(top)


def extractive_summary(text, n_sentences=8):
    sentences = split_sentences(text)
    if not sentences:
        return []
    freqs = dict(keyword_counts(text, top=120))
    if not freqs:
        return sentences[:n_sentences]
    maxf = max(freqs.values())
    scored = []
    for idx, s in enumerate(sentences):
        words = re.findall(r"[A-Za-z][A-Za-z\-']{2,}", s.lower())
        if not words:
            continue
        score = sum(freqs.get(w, 0) for w in words) / (len(words) ** 0.5)
        # gentle boost for earlier sentences (intros matter)
        score *= 1.0 + max(0, (40 - idx)) / 200.0
        scored.append((score, idx, s))
    scored.sort(reverse=True)
    chosen = sorted(scored[:n_sentences], key=lambda x: x[1])
    return [s for _, _, s in chosen]


HEADING_RE = re.compile(r"^[\sA-Z0-9][A-Za-z0-9 &/,'\-:()]{2,70}$")


def detect_headings(page_texts, limit=40):
    """Heuristic: short standalone lines in Title/UPPER case look like headings."""
    headings = []
    seen = set()
    for pno, txt in enumerate(page_texts, 1):
        for line in txt.split("\n"):
            s = line.strip()
            if not (3 <= len(s) <= 70):
                continue
            words = s.split()
            if not (1 <= len(words) <= 9):
                continue
            if s.endswith((".", ",", ";")):
                continue
            letters = [c for c in s if c.isalpha()]
            if not letters:
                continue
            up_ratio = sum(c.isupper() for c in letters) / len(letters)
            titlecase = all(w[0].isupper() for w in words if w and w[0].isalpha())
            if up_ratio > 0.6 or (titlecase and len(words) <= 7):
                key = s.lower()
                if key not in seen:
                    seen.add(key)
                    headings.append((pno, s))
    return headings[:limit]


def find_figures(text, limit=30):
    """Pull out lines/snippets that carry numbers, money, %, dates - the 'facts'."""
    facts = []
    for m in re.finditer(
        r"[^.\n]{0,60}(?:(?:Rs\.?|INR|₹|\$|USD|EUR)\s?[\d,]+(?:\.\d+)?|"
        r"\b\d[\d,]*(?:\.\d+)?\s?(?:%|percent|crore|lakh|million|billion|"
        r"people|cities|states|projects|households|beneficiaries|wards|"
        r"trainings?|workshops?|participants?)\b)[^.\n]{0,60}", text, re.I):
        snippet = re.sub(r"\s+", " ", m.group(0)).strip(" -|")
        if len(snippet) > 8:
            facts.append(snippet)
    # de-dup keeping order
    out, seen = [], set()
    for f in facts:
        if f.lower() not in seen:
            seen.add(f.lower()); out.append(f)
    return out[:limit]


# --------------------------------------------------------------------------- #
#  Report building
# --------------------------------------------------------------------------- #
def build_report(path, pdf, page_texts, n_sentences):
    full = normalize_text("\n\n".join(page_texts))
    meta = pdf.metadata()
    word_count = len(re.findall(r"[A-Za-z0-9']+", full))
    char_count = len(full)
    headings = detect_headings(page_texts)
    keywords = keyword_counts(full, top=20)
    summary = extractive_summary(full, n_sentences)
    facts = find_figures(full)

    report = {
        "file": path,
        "metadata": meta,
        "stats": {
            "pages": len(page_texts),
            "words": word_count,
            "characters": char_count,
            "avg_words_per_page": round(word_count / max(1, len(page_texts)), 1),
        },
        "headings": [{"page": p, "text": t} for p, t in headings],
        "top_keywords": [{"term": w, "count": c} for w, c in keywords],
        "key_figures": facts,
        "summary_sentences": summary,
    }
    return report, full


def render_markdown(report):
    L = []
    L.append(f"# PDF Summary: {report['file']}\n")
    meta = report["metadata"]
    if meta:
        L.append("## Document Metadata")
        for k in ("Title", "Author", "Subject", "Keywords", "Creator",
                  "Producer", "CreationDate", "ModDate"):
            if meta.get(k):
                L.append(f"- **{k}:** {meta[k]}")
        L.append("")
    s = report["stats"]
    L.append("## Document Statistics")
    L.append(f"- **Pages:** {s['pages']}")
    L.append(f"- **Words:** {s['words']:,}")
    L.append(f"- **Characters:** {s['characters']:,}")
    L.append(f"- **Avg words/page:** {s['avg_words_per_page']}")
    L.append("")
    if report["headings"]:
        L.append("## Detected Sections / Headings")
        for h in report["headings"]:
            L.append(f"- (p.{h['page']}) {h['text']}")
        L.append("")
    if report["key_figures"]:
        L.append("## Key Figures & Facts (auto-detected)")
        for f in report["key_figures"]:
            L.append(f"- {f}")
        L.append("")
    if report["top_keywords"]:
        L.append("## Top Keywords")
        kws = ", ".join(f"{k['term']} ({k['count']})" for k in report["top_keywords"])
        L.append(kws)
        L.append("")
    L.append("## Extractive Summary (key sentences)")
    for sent in report["summary_sentences"]:
        L.append(f"- {sent}")
    L.append("")
    return "\n".join(L)


def render_console(report):
    md = render_markdown(report)
    # plain-ish console output
    return md.replace("**", "").replace("# ", "").replace("## ", "\n")


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description="Summarize a PDF into short notes.")
    ap.add_argument("pdf", help="Path to the PDF file")
    ap.add_argument("--out", help="Write the markdown report to this file")
    ap.add_argument("--json", help="Write a JSON report to this file")
    ap.add_argument("--text", help="Dump the raw extracted text to this file")
    ap.add_argument("--sentences", type=int, default=8,
                    help="Number of summary sentences (default 8)")
    args = ap.parse_args(argv)

    pdf = PDFParser(args.pdf)
    page_texts = extract_document(pdf)
    report, full = build_report(args.pdf, pdf, page_texts, args.sentences)

    if args.text:
        with open(args.text, "w", encoding="utf-8") as fh:
            fh.write(full)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
    md = render_markdown(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"Wrote markdown report -> {args.out}")
    print(render_console(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
