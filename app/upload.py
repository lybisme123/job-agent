"""简历文件解析：docx（标准库 zip+xml）/ pdf（pypdf）/ txt·md（多编码兜底）。
只提取纯文本，不落盘保存上传文件。"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile

MAX_BYTES = 10 * 1024 * 1024
_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def _docx_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    paras = []
    for p in root.iter(f"{{{_NS['w']}}}p"):
        line = "".join(t.text or "" for t in p.iter(f"{{{_NS['w']}}}t"))
        if line.strip():
            paras.append(line.strip())
    return "\n".join(paras)


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [(pg.extract_text() or "").strip() for pg in reader.pages]
    return "\n".join(p for p in pages if p)


def _plain_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def extract_resume_text(filename: str, data: bytes) -> dict:
    """返回 {filename, format, text, char_len}；不支持的格式抛 ValueError。"""
    if len(data) > MAX_BYTES:
        raise ValueError(f"文件超过 {MAX_BYTES // 1024 // 1024}MB 上限")
    name = (filename or "").lower()
    if name.endswith(".docx"):
        fmt, text = "docx", _docx_text(data)
    elif name.endswith(".pdf"):
        fmt, text = "pdf", _pdf_text(data)
    elif name.endswith((".txt", ".md")):
        fmt, text = "txt", _plain_text(data)
    else:
        raise ValueError("仅支持 .docx / .pdf / .txt / .md 简历文件")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < 20:
        raise ValueError("未能从文件中提取到足够文本（可能是扫描版 PDF）")
    return {"filename": filename, "format": fmt, "text": text, "char_len": len(text)}
