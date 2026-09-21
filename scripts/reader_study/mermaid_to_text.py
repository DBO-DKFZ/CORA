"""
Convert a MinerU-extracted Mermaid flowchart into a plain-text representation
readable by a physician reader (no Mermaid syntax knowledge required).

Handles: graph TD/LR, ["..."] and {...} node labels (quoted or bare),
edge labels (-->|Yes|), bidirectional edges (<-->), multi-line labels (\n),
multiple disconnected roots, and DAGs with reconvergent nodes (which would
blow up under naive recursive-tree printing).
"""
import re
import html
from collections import defaultdict

EDGE_RE = re.compile(
    r'^\s*'
    r'([A-Za-z0-9_]+)(\[\[?"?[^"\]]*"?\]\]?|\{"?[^"}]*"?\})?'
    r'\s*(<-->|-->|-\.->|==>)\s*'
    r'(?:\|"?([^|]*?)"?\|\s*)?'
    r'([A-Za-z0-9_]+)(\[\[?"?[^"\]]*"?\]\]?|\{"?[^"}]*"?\})?'
    r'\s*$'
)

_BULLET_RE = re.compile(r'^\s*[•*\-]\s+|^\s*\d+[.)]\s+')


def _extract_label(bracket_text):
    """Returns (title, bullets) where bullets is a list of sub-items (usually
    empty). \\n inside a Mermaid label is normally just box word-wrap, so
    plain multi-line labels get rejoined into one phrase; but when any
    segment is a genuine bullet ('• ...', '1. ...'), the intro segment(s)
    before the first bullet become the title and the rest become bullets,
    with non-bullet segments folded into the preceding bullet as its
    line-wrap continuation rather than being lost or misfired as new items.
    """
    if not bracket_text:
        return None, []
    inner = bracket_text
    for open_b, close_b in (('[[', ']]'), ('[', ']'), ('{', '}')):
        if inner.startswith(open_b) and inner.endswith(close_b):
            inner = inner[len(open_b):-len(close_b)]
            break
    inner = inner.strip().strip('"')
    inner = html.unescape(inner)

    parts = [p.strip() for p in inner.split('\\n') if p.strip()]
    if not any(_BULLET_RE.match(p) for p in parts):
        return ' '.join(parts), []

    title_parts, bullets = [], []
    for p in parts:
        if _BULLET_RE.match(p):
            bullets.append(_BULLET_RE.sub('', p, count=1).strip())
        elif bullets:
            bullets[-1] = bullets[-1] + ' ' + p   # wrapped continuation
        else:
            title_parts.append(p)
    if not title_parts:
        # no intro text to hang the bullets under (e.g. a short "1. X\n2. Y"
        # enumerated-alternatives label, not a real description+list) -- a
        # node's own id would otherwise leak through as a fake title, so
        # fall back to one plain phrase, markers and all
        return ' '.join(parts), []
    return ' '.join(title_parts), bullets


class ParseError(Exception):
    pass


_MD_LEADING_RE = re.compile(r'^(\s*)([>#*+`_~]|\d+)([.)]?)')


def _md_escape_leading(text: str) -> str:
    """A label is about to be placed right after our own '- '/'* ' marker in
    generated Markdown. If the label itself starts with a character that
    Markdown treats as block/inline syntax (>, #, *, a digit+'.' ordered-list
    marker, ...) it gets misinterpreted -- e.g. a literal node label "> 10 mm"
    renders as a blockquote, and "1. X 2. Y" renders as a nested ordered list
    that silently drops "2. Y" into the first item's text. Backslash-escaping
    handles the punctuation chars; a leading digit before a '.'/')' needs the
    period itself defused with an HTML entity since Markdown doesn't support
    escaping digits directly.
    """
    m = _MD_LEADING_RE.match(text)
    if not m:
        return text
    indent, ch, dot = m.groups()
    if ch.isdigit():
        if not dot:
            return text
        return text[:m.end() - 1] + ('&#46;' if dot == '.' else '&#41;') + text[m.end():]
    return text[:len(indent)] + '\\' + text[len(indent):]


def _join_wrapped_lines(src: str):
    """MinerU occasionally emits a node label that wraps across two physical
    lines (unescaped newline instead of \\n inside the label). Join any line
    whose brackets aren't yet balanced onto the next line before parsing."""
    lines = src.splitlines()
    joined = []
    buf = None
    for line in lines:
        buf = line if buf is None else buf + ' ' + line.strip()
        depth = 0
        for ch in buf:
            if ch in '[{':
                depth += 1
            elif ch in ']}':
                depth -= 1
        if depth <= 0:
            joined.append(buf)
            buf = None
    if buf is not None:
        joined.append(buf)
    return joined


def mermaid_to_text(src: str) -> str:
    """Raises ParseError if a line can't be parsed as a node/edge — callers
    should fall back to their existing (e.g. strip-the-block) behavior rather
    than risk rendering a partial or misleading transcription."""
    labels = {}
    children = defaultdict(list)   # tree edges (-->)
    pairs = []                     # bidirectional edges (<-->)
    edge_labels = {}                # (src,dst) -> label
    all_ids = []
    unparsed = []

    for raw_line in _join_wrapped_lines(src):
        line = raw_line.strip()
        if not line or line.startswith(('graph', 'style', '%%', 'classDef', 'class ')):
            continue
        m = EDGE_RE.match(line)
        if not m:
            unparsed.append(line)
            continue
        src_id, src_lbl, arrow, elabel, dst_id, dst_lbl = m.groups()
        for nid in (src_id, dst_id):
            if nid not in all_ids:
                all_ids.append(nid)
        if src_lbl:
            title, bullets = _extract_label(src_lbl)
            if title or bullets:
                labels[src_id] = (title, bullets)
        if dst_lbl:
            title, bullets = _extract_label(dst_lbl)
            if title or bullets:
                labels[dst_id] = (title, bullets)
        if arrow == '<-->':
            pairs.append((src_id, dst_id))
        else:
            children[src_id].append(dst_id)
            if elabel:
                edge_labels[(src_id, dst_id)] = elabel.strip()

    if unparsed:
        raise ParseError(f"{len(unparsed)} unparsed line(s): {unparsed[:3]}")

    def title_bullets_of(nid):
        title, bullets = labels.get(nid, (None, []))
        return _md_escape_leading(title or nid), [_md_escape_leading(b) for b in bullets]

    def compact_label(nid):
        title, bullets = title_bullets_of(nid)
        if not bullets:
            return title
        sep = ' ' if title.endswith(':') else ': '
        return f"{title}{sep}{'; '.join(bullets)}"

    in_degree = defaultdict(int)
    for src_id, kids in children.items():
        for k in kids:
            in_degree[k] += 1

    is_tree = all(in_degree[n] <= 1 for n in all_ids)

    out = []

    if pairs:
        out.append("Associations:")
        for a, b in pairs:
            out.append(f"  - {compact_label(a)} <-> {compact_label(b)}")

    if is_tree:
        targets = {c for kids in children.values() for c in kids}
        roots = [n for n in all_ids if n not in targets and n in children]

        def walk(nid, depth, path):
            if nid in path:
                out.append('    ' * depth + f"- {compact_label(nid)} [cycle, stopping]")
                return
            title, bullets = title_bullets_of(nid)
            out.append('    ' * depth + f"- {title}")
            for b in bullets:
                out.append('    ' * (depth + 1) + f"* {b}")
            for c in children.get(nid, []):
                elabel = edge_labels.get((nid, c))
                if elabel:
                    out.append('    ' * (depth + 1) + f"- if {elabel}:")
                    walk(c, depth + 2, path | {nid})
                else:
                    walk(c, depth + 1, path | {nid})

        for r in roots:
            walk(r, 0, set())
    else:
        # DAG with reconvergent nodes: flat "step -> next step(s)" list,
        # each node's outgoing edges printed exactly once (no recursive
        # re-expansion), so size stays linear regardless of graph shape.
        out.append("Decision steps:")
        for nid in all_ids:
            kids = children.get(nid, [])
            if not kids:
                continue
            parts = []
            for c in kids:
                elabel = edge_labels.get((nid, c))
                parts.append(f"[if {elabel}] {compact_label(c)}" if elabel else compact_label(c))
            out.append(f"  - {compact_label(nid)} --> {'; '.join(parts)}")

    return '\n'.join(out)
