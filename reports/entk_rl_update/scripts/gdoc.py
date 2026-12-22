# /// script
# dependencies = ["google-api-python-client", "google-auth-oauthlib"]
# ///
import json
import re
import struct
import sys
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

ROOT = Path(__file__).resolve().parents[1]
CONTENT = ROOT / "content"  # title.txt and one folder per chapter: <nn>_<Chapter_name>/chapter.md
CREDS = ROOT / "scripts" / "gdoc_credentials.json"
TOKEN = ROOT / "scripts" / ".gdoc_token.json"
DOC_ID_FILE = ROOT / "scripts" / "gdoc_doc_id.txt"
IMAGES = ROOT / "scripts" / "gdoc_images.json"  # uploaded figures: {path relative to the report folder: [mtime, Drive file id]}
PAGE_WIDTH = 451  # pt: text width of the Doc
SCOPES = ["https://www.googleapis.com/auth/drive.file"]
def chapters():
    dirs = sorted(d for d in CONTENT.iterdir() if (d / "chapter.md").exists())
    return [(d, re.sub(r"^\d+_", "", d.name).replace("_", " ")) for d in dirs]
FONT = "Inter"
INK = {"color": {"rgbColor": {"red": 0.13, "green": 0.13, "blue": 0.15}}}
# style -> (font size, font weight, space above, space below)
LOOK = {"TITLE": (24, 700, 0, 14), "HEADING_1": (17, 600, 26, 6), "HEADING_2": (13, 600, 18, 4), "HEADING_3": (11, 600, 12, 2),
        "NORMAL_TEXT": (11, 400, 0, 8), "BULLET": (11, 400, 0, 4), "QUOTE": (10, 400, 0, 6)}
GREY = {"color": {"rgbColor": {"red": 0.93, "green": 0.93, "blue": 0.94}}}
EDGE = {"color": GREY, "width": {"magnitude": 1, "unit": "PT"}, "padding": {"magnitude": 7, "unit": "PT"}, "dashStyle": "SOLID"}
# a line starting with "> " is a transcript box: grey background, indented, smaller type
BOX = {"shading": {"backgroundColor": GREY}, "indentStart": {"magnitude": 18, "unit": "PT"}, "indentFirstLine": {"magnitude": 18, "unit": "PT"},
       "indentEnd": {"magnitude": 18, "unit": "PT"}, "borderTop": EDGE, "borderBottom": EDGE, "borderLeft": EDGE, "borderRight": EDGE}
INLINE = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*|\[([^\]]+)\]\(([^)\s]+)\)|<(https?://[^>\s]+)>")


def creds():
    c = Credentials.from_authorized_user_file(TOKEN, SCOPES) if TOKEN.exists() else None
    if not c or not c.valid:
        if c and c.expired and c.refresh_token:
            c.refresh(Request())
        else:
            c = InstalledAppFlow.from_client_secrets_file(CREDS, SCOPES).run_local_server(port=0)
        TOKEN.write_text(c.to_json())
    return c


def u16(s):
    return len(s.encode("utf-16-le")) // 2


def unescape(s):
    return re.sub(r"\\([\\`*_{}\[\]()#+.!<>\"'-])", r"\1", s)


def tokens(line):
    out, pos = [], 0
    for m in INLINE.finditer(line):
        if m.start() > pos:
            out.append((unescape(line[pos:m.start()]), {}))
        if m.group(1) is not None:
            out.append((unescape(m.group(1)), {"bold": True}))
        elif m.group(2) is not None:
            out.append((unescape(m.group(2)), {"italic": True}))
        elif m.group(3) is not None:
            out.append((unescape(m.group(3)), {"link": {"url": m.group(4)}}))
        else:
            out.append((m.group(5), {"link": {"url": m.group(5)}}))
        pos = m.end()
    if pos < len(line):
        out.append((unescape(line[pos:]), {}))
    return [t for t in out if t[0]]


def image_uri(c, path):
    """A figure of the post as a link-readable Drive file (the Docs API fetches inline images by URL); re-uploaded when the file changed."""
    known = json.loads(IMAGES.read_text()) if IMAGES.exists() else {}
    key, mtime = str(path.relative_to(ROOT)), path.stat().st_mtime
    if key not in known or known[key][0] != mtime:
        drive = build("drive", "v3", credentials=c)
        fid = drive.files().create(body={"name": path.name}, media_body=MediaFileUpload(str(path), mimetype="image/png"), fields="id").execute()["id"]
        drive.permissions().create(fileId=fid, body={"type": "anyone", "role": "reader"}).execute()
        known[key] = [mtime, fid]
        IMAGES.write_text(json.dumps(known, indent=1))
    return f"https://drive.google.com/uc?export=view&id={known[key][1]}"


def content_requests(tab_id, md, c):
    blocks = []
    for line in md.splitlines():
        if not line.strip() or re.match(r"\s*</?div", line):
            continue
        img = re.fullmatch(r"\s*!\[[^\]]*\]\(([^)\s]+)\)\s*", line)
        if img:  # a line that is only an image: path relative to the report folder
            blocks.append(("IMAGE", ROOT / img.group(1), False))
            continue
        h = re.match(r"(#{1,6})\s+(.*)", line)
        b = re.match(r"\s*[-*+]\s+(.*)", line)
        q = re.match(r"\s*>\s?(.*)", line)
        if line.startswith("TITLE: "):
            blocks.append(("TITLE", tokens(line[7:]), False))
        elif q:
            blocks.append(("QUOTE", tokens(q.group(1)), False))
        elif h:
            blocks.append((f"HEADING_{len(h.group(1))}", tokens(h.group(2)), False))
        elif b:
            blocks.append(("NORMAL_TEXT", tokens(b.group(1)), True))
        else:
            blocks.append(("NORMAL_TEXT", tokens(line.strip()), False))
    if not blocks:
        return []
    text, styles, para_styles, bullet_runs, images, cursor = "", [], [], [], [], 1
    for style, toks, bullet in blocks:
        start = cursor
        if style == "IMAGE":  # an empty paragraph now; the image is inserted into it after the text (last image first: earlier indices stay valid)
            w, h = struct.unpack(">II", toks.read_bytes()[16:24])
            images.append({"insertInlineImage": {"location": {"tabId": tab_id, "index": start}, "uri": image_uri(c, toks),
                                                 "objectSize": {"width": {"magnitude": PAGE_WIDTH, "unit": "PT"}, "height": {"magnitude": PAGE_WIDTH * h / w, "unit": "PT"}}}})
            text += "\n"
            cursor += 1
            continue
        size, weight, above, below = LOOK.get("BULLET" if bullet else style, LOOK["HEADING_3"])
        plen = sum(u16(t) for t, _ in toks)
        if plen:
            styles.append({"updateTextStyle": {
                "range": {"tabId": tab_id, "startIndex": start, "endIndex": start + plen},
                "textStyle": {"weightedFontFamily": {"fontFamily": FONT, "weight": weight},
                              "fontSize": {"magnitude": size, "unit": "PT"}, "foregroundColor": INK,
                              "bold": False, "italic": False},
                "fields": "weightedFontFamily,fontSize,foregroundColor,bold,italic",
            }})
        inline = []
        for t, fmt in toks:
            if fmt:
                ts = dict(fmt)
                inline.append({"updateTextStyle": {
                    "range": {"tabId": tab_id, "startIndex": cursor, "endIndex": cursor + u16(t)},
                    "textStyle": ts, "fields": ",".join(ts),
                }})
            cursor += u16(t)
            text += t
        text += "\n"
        cursor += 1
        styles += inline
        para_styles.append({"updateParagraphStyle": {
            "range": {"tabId": tab_id, "startIndex": start, "endIndex": cursor},
            "paragraphStyle": {"namedStyleType": "NORMAL_TEXT" if style == "QUOTE" else style, "lineSpacing": 130,
                               "spaceAbove": {"magnitude": above, "unit": "PT"},
                               "spaceBelow": {"magnitude": below, "unit": "PT"}, **(BOX if style == "QUOTE" else {})},
            "fields": "namedStyleType,lineSpacing,spaceAbove,spaceBelow" + ("," + ",".join(BOX) if style == "QUOTE" else ""),
        }})
        if bullet:
            if bullet_runs and bullet_runs[-1][1] == start:
                bullet_runs[-1][1] = cursor
            else:
                bullet_runs.append([start, cursor])
    reqs = [{"insertText": {"location": {"tabId": tab_id, "index": 1}, "text": text}}] + para_styles + styles
    reqs += [{"createParagraphBullets": {
        "range": {"tabId": tab_id, "startIndex": s, "endIndex": e},
        "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE",
    }} for s, e in bullet_runs]
    return reqs + images[::-1]


def push(c):
    """The whole report in ONE tab: the title, then every chapter under a level-1 heading (the folder name), its own headings one level
    below. Any other tab is deleted."""
    docs = build("docs", "v1", credentials=c)
    doc_id, title = DOC_ID_FILE.read_text().strip(), (CONTENT / "title.txt").read_text().strip()
    build("drive", "v3", credentials=c).files().update(fileId=doc_id, body={"name": title}).execute()
    doc = docs.documents().get(documentId=doc_id, includeTabsContent=True).execute()
    tab, extra = doc["tabs"][0], doc["tabs"][1:]
    tab_id = tab["tabProperties"]["tabId"]
    md = f"TITLE: {title}\n\n" + "\n\n".join(f"# {name}\n\n" + re.sub(r"^#", "##", (d / "chapter.md").read_text(), flags=re.M) for d, name in chapters())
    end = tab["documentTab"]["body"]["content"][-1]["endIndex"]
    for t in extra:  # one call each
        docs.documents().batchUpdate(documentId=doc_id, body={"requests": [{"deleteTab": {"tabId": t["tabProperties"]["tabId"]}}]}).execute()
    reqs = [{"deleteContentRange": {"range": {"tabId": tab_id, "startIndex": 1, "endIndex": end - 1}}}] if end > 2 else []
    docs.documents().batchUpdate(documentId=doc_id, body={"requests": reqs + content_requests(tab_id, md, c)}).execute()
    print(f"pushed: {', '.join(name for _, name in chapters())}")
    print(f"https://docs.google.com/document/d/{doc_id}/edit")


def create(c):
    doc = build("docs", "v1", credentials=c).documents().create(body={"title": sys.argv[2]}).execute()
    DOC_ID_FILE.write_text(doc["documentId"])
    print(f"https://docs.google.com/document/d/{doc['documentId']}/edit")


def pull(c):
    svc = build("drive", "v3", credentials=c)
    doc_id = DOC_ID_FILE.read_text().strip()
    comments, token = [], None
    while True:
        resp = svc.comments().list(fileId=doc_id, fields="*", pageSize=100, pageToken=token).execute()
        comments += resp.get("comments", [])
        token = resp.get("nextPageToken")
        if not token:
            break
    lines = ["# Google Doc comments\n"]
    for cm in comments:
        status = "resolved" if cm.get("resolved") else "open"
        lines.append(f"## {cm['author']['displayName']} ({cm['createdTime'][:10]}, {status})")
        quoted = cm.get("quotedFileContent", {}).get("value")
        if quoted:
            lines.append(f"> {quoted}")
        lines.append(cm.get("content", ""))
        lines += [f"- **{r['author']['displayName']}:** {r.get('content', '')}" for r in cm.get("replies", [])]
        lines.append("")
    dest = ROOT / "feedback" / "comments.md"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("\n".join(lines))
    print(f"{len(comments)} comments -> {dest}")


def pull_edits(c):
    svc = build("drive", "v3", credentials=c)
    doc_id = DOC_ID_FILE.read_text().strip()
    data = svc.files().export(fileId=doc_id, mimeType="text/markdown").execute()
    dest = ROOT / "feedback" / "gdoc_export.md"
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(data)
    print(dest)


if __name__ == "__main__":
    {"create": create, "push": push, "pull": pull, "pull-edits": pull_edits}[sys.argv[1]](creds())
