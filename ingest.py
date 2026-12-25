import re
import json
from collections import Counter

DOC_ID = "Amazon 8-K 2026-12-04"
MAX_CHARS = 1200
TOC_THRESHOLD = 12  # une page avec plus de titres que ça = table des matières

re_article = re.compile(r"^ARTICLE\s+(\d+)\s*$")
re_section = re.compile(r"^Section\s+(\d+)\.(\d+)\.\s*(.*)$")
re_item = re.compile(r"^ITEM\s+(\d+\.\d+)\.?\s*(.*)$")
re_head_loose = re.compile(r"^(ARTICLE\s+\d+\s*$|Section\s+\d+\.\d+\.)")


def clean(line):
    line = line.replace("\u200e", "").replace("\u200f", "")
    line = re.sub(r"\s+", " ", line).strip()  # normalise espaces insécables et doubles espaces
    if not line or line.lower() == "table of contents" or re.fullmatch(r"\d{1,3}", line):
        return None
    return line


def zone_change(line, zone):
    """Retourne (nouvelle_zone, étiquette) si la ligne ouvre une nouvelle zone du fichier."""
    if re.fullmatch(r"Exhibit 4\.1", line, re.I) and zone == "8k":
        return "indenture", "Exhibit 4.1 - Indenture (préambule)"
    if zone == "indenture" and line.startswith("IN WITNESS WHEREOF, the parties hereto"):
        return "signatures", "Indenture - Signatures"
    if zone in ("indenture", "signatures") and line == "EXHIBIT A":
        return "exhibit_a", "Exhibit A - Form of Note"
    if zone in ("signatures", "exhibit_a") and re.fullmatch(r"Exhibit 99\.1", line, re.I):
        return "press1", "Exhibit 99.1 - Communiqué de presse (lancement)"
    if zone == "press1" and re.fullmatch(r"Exhibit 99\.2", line, re.I):
        return "press2", "Exhibit 99.2 - Communiqué de presse (prix)"
    return None


def main(argv=None):
    """Traite le PDF Amazon indiqué en argument et écrit le JSONL des chunks."""
    import argparse

    parser = argparse.ArgumentParser(description="Découpe le PDF Amazon Form 8-K en chunks structurés.")
    parser.add_argument("pdf", help="chemin vers le PDF à traiter")
    parser.add_argument("--output", default="chunks.jsonl", help="fichier JSONL de sortie")
    args = parser.parse_args(argv)
    import pymupdf

    chunks = []
    buffer = []  # liste de (page, ligne)
    state = {"zone": "8k", "article": "", "art_n": None, "section": "8-K - Préambule"}
    pending_title = False
    skipped_pages = []

    def emit(lines, pages):
        cid = f"c{len(chunks):04d}"
        context = " | ".join(x for x in (DOC_ID, state["article"], state["section"]) if x)
        chunks.append({
            "id": cid,
            "document": DOC_ID,
            "zone": state["zone"],
            "article": state["article"],
            "section": state["section"],
            "page_start": min(pages),
            "page_end": max(pages),
            "context": context,
            "text": " ".join(lines),
        })

    def flush():
        nonlocal buffer
        cur, cur_len, pages = [], 0, []
        for page, line in buffer:
            if cur_len + len(line) > MAX_CHARS and cur:
                emit(cur, pages)
                cur, cur_len, pages = [], 0, []
            cur.append(line)
            pages.append(page)
            cur_len += len(line) + 1
        if cur:
            emit(cur, pages)
        buffer = []

    with pymupdf.open(args.pdf) as doc:
        for page in doc:
            pno = page.number + 1  # numéro de page du fichier PDF (1 = première page)
            lines = [clean(row) for row in page.get_text().split("\n")]
            lines = [line for line in lines if line]

            # Pages de table des matières : on les ignore
            n_head = sum(1 for line in lines if re_head_loose.match(line))
            if n_head > TOC_THRESHOLD:
                skipped_pages.append(pno)
                continue

            for line in lines:
                zc = zone_change(line, state["zone"])
                if zc:
                    flush()
                    state["zone"], state["section"] = zc
                    state["article"], state["art_n"] = "", None
                    pending_title = False
                    buffer.append((pno, line))
                    continue

                if state["zone"] == "8k":
                    m = re_item.match(line)
                    if m:
                        flush()
                        state["section"] = f"Item {m.group(1)}"
                    elif line == "SIGNATURES":
                        flush()
                        state["section"] = "8-K - Signatures"

                elif state["zone"] == "indenture":
                    m_art = re_article.match(line)
                    m_sec = re_section.match(line)
                    if m_art:
                        flush()
                        n = int(m_art.group(1))
                        state["article"] = f"Article {n}"
                        state["art_n"] = n
                        state["section"] = f"Article {n} (introduction)"
                        pending_title = True
                        buffer.append((pno, line))
                        continue
                    if pending_title:
                        if line.isupper():
                            state["article"] += " - " + line.title()
                        pending_title = False
                    if m_sec and (state["art_n"] is None or int(m_sec.group(1)) == state["art_n"]):
                        flush()
                        state["section"] = f"Section {m_sec.group(1)}.{m_sec.group(2)}"

                buffer.append((pno, line))

    flush()

    with open(args.output, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"{len(chunks)} chunks écrits dans {args.output}")
    print(f"Pages de table des matières ignorées : {skipped_pages}")
    print("Chunks par zone :", dict(Counter(chunk["zone"] for chunk in chunks)))

    # Vérification : sections distinctes par article dans le contrat
    par_article = {}
    for chunk in chunks:
        if chunk["zone"] == "indenture":
            par_article.setdefault(chunk["article"], set()).add(chunk["section"])
    print("\nSections par article :")
    for article, sections in par_article.items():
        print(f"  {article or '(avant Article 1)'} : {len(sections)} sections")

    print("\nExemples :")
    for chunk in chunks[:: max(1, len(chunks) // 8)]:
        print(f"\n[{chunk['id']}] p.{chunk['page_start']}-{chunk['page_end']} | {chunk['context']}")
        print(chunk["text"][:250])


if __name__ == "__main__":
    main()
