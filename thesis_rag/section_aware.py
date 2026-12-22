"""HS-S v1: source-only, section-bounded windows and neighbour expansion.

No references, relevance labels or experimental model inference are used here.
The original sources/retrieval implementation remains unchanged.
"""
import json
import re

from thesis_rag.sources import digest

POLICY = 'hs-s-section-boundaries-v1'
ATX = re.compile(r'^ {0,3}(#{1,6})[ \t]+(.+?)\s*$')
WIKI = re.compile(r'^ {0,3}h([1-6])\.[ \t]+(.+?)\s*$')
SETEXT = re.compile(r'^ {0,3}(=+|-+)[ \t]*$')
FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$')


def sections(text):
    """Partition exact characters, excluding heading-like text inside code fences."""
    if not text:
        return []
    lines = text.splitlines(keepends=True)
    offsets = []; cursor = 0
    for line in lines:
        offsets.append(cursor);cursor += len(line)
    headings = []; fence = None
    for i, line in enumerate(lines):
        raw = line.rstrip('\r\n')
        f = FENCE.match(raw)
        if fence:
            if f and f[1][0] == fence[0] and len(f[1]) >= fence[1] and not f[2].strip():
                fence = None
            continue
        if f:
            fence = (f[1][0], len(f[1]));continue
        m = ATX.match(raw)
        if m:
            headings.append((offsets[i], len(m[1]), re.sub(r'[ \t]+#+[ \t]*$', '', m[2])))
            continue
        m = WIKI.match(raw)
        if m:
            headings.append((offsets[i], int(m[1]), m[2]));continue
        m = SETEXT.match(raw)
        if m and i and lines[i-1].strip() and not FENCE.match(lines[i-1]):
            previous = lines[i-1].strip()
            if not ATX.match(lines[i-1]) and not WIKI.match(lines[i-1]) and not SETEXT.match(previous):
                headings.append((offsets[i-1], 1 if m[1][0] == '=' else 2, previous))
    headings = sorted(set(headings))
    if not headings:
        return [dict(start=0, end=len(text), path=[], fallback=True)]
    result = []; stack = []
    if headings[0][0]:
        result.append(dict(start=0, end=headings[0][0], path=[], fallback=False))
    for i, (start, level, title) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        end = headings[i+1][0] if i+1 < len(headings) else len(text)
        if end > start:
            result.append(dict(start=start, end=end, path=[v[1] for v in stack], fallback=False))
    return result


def prefix(source, path):
    return f"Source type: {source['source_type']}\nTitle: {source['title']}\nSection: {' > '.join(path)}\n"


def count(tokenizer, text, special=False):
    return len(tokenizer.encode(text, add_special_tokens=special))


def make_section_chunks(sources, tokenizer, settings):
    cap, overlap, embedding_cap = (settings[k] for k in ('body_tokens', 'overlap_tokens', 'embedding_max_tokens'))
    if type(cap) is not int or type(overlap) is not int or not 0 <= overlap < cap:
        raise ValueError('Require 0 <= overlap < positive body limit')
    rows = []
    for source in sources:
        text = source['text']
        if digest(text.encode()) != source['sha256']:
            raise ValueError('Source hash mismatch')
        for section in sections(text):
            part = text[section['start']:section['end']]
            metadata = prefix(source, section['path'])
            if count(tokenizer, metadata, True) > embedding_cap:
                raise ValueError('Full metadata exceeds embedding limit; no truncation permitted')
            offsets = tokenizer(part, add_special_tokens=False, return_offsets_mapping=True, truncation=False)['offset_mapping']
            cursor = 0
            while True:
                stop = min(cursor + cap, len(offsets))
                lo = 0 if cursor == 0 else offsets[cursor][0]
                while True:
                    hi = offsets[stop][0] if stop < len(offsets) else len(part)
                    body = part[lo:hi]
                    if count(tokenizer, body) <= cap and count(tokenizer, metadata + body, True) <= embedding_cap:
                        break
                    stop -= 1
                    if stop <= cursor:
                        raise ValueError('Cannot retain source bytes and full metadata within token limits')
                start, end = section['start'] + lo, section['start'] + hi
                section_id = digest(f"{source['source_id']}:{section['start']}:{section['end']}".encode())
                row = dict(chunk_id=digest(f"{source['source_id']}:{start}:{end}:{POLICY}".encode()),
                    source_id=source['source_id'], archive_path=source['archive_path'], source_sha256=source['sha256'],
                    start=start, end=end, body_sha256=digest(body.encode()), text=metadata + body,
                    representation='structured', section_id=section_id, section_start=section['start'], section_end=section['end'],
                    section_path=section['path'], heading_fallback=section['fallback'], section_policy=POLICY,
                    metadata_prefix=metadata, body_tokens=count(tokenizer, body), embedding_tokens=count(tokenizer, metadata + body, True),
                    derived=source.get('derived', False))
                rows.append(row)
                if stop == len(offsets):
                    break
                next_cursor = max(cursor + 1, stop - overlap)
                while next_cursor < stop and count(tokenizer, part[offsets[next_cursor][0]:hi]) > overlap:
                    next_cursor += 1
                cursor = next_cursor
    validate_section_chunks(sources, rows, tokenizer, settings)
    return rows


def validate_section_chunks(sources, rows, tokenizer, settings):
    originals = {s['source_id']: s for s in sources}
    grouped = {k: [] for k in originals}
    identities = set()
    for row in rows:
        if row['chunk_id'] in identities:
            raise ValueError('Duplicate chunk identity')
        identities.add(row['chunk_id'])
        source = originals[row['source_id']]
        if row['source_sha256'] != source['sha256'] or digest(source['text'].encode()) != source['sha256']:
            raise ValueError('Changed source identity')
        if not 0 <= row['section_start'] <= row['start'] < row['end'] <= row['section_end'] <= len(source['text']):
            raise ValueError('Source or section boundary violation')
        body = source['text'][row['start']:row['end']]
        if digest(body.encode()) != row['body_sha256'] or row['text'] != prefix(source, row['section_path']) + body:
            raise ValueError('Body bytes or metadata mismatch')
        if count(tokenizer, body) > settings['body_tokens'] or count(tokenizer, row['text'], True) > settings['embedding_max_tokens']:
            raise ValueError('Token limit violation')
        grouped[source['source_id']].append(row)
    for sid, chunks in grouped.items():
        cursor = 0; previous = None
        for row in sorted(chunks, key=lambda x: (x['start'], x['end'])):
            if row['start'] > cursor:
                raise ValueError('Source bytes omitted')
            if previous and previous['section_id'] == row['section_id']:
                overlap = originals[sid]['text'][row['start']:min(previous['end'], row['end'])]
                if count(tokenizer, overlap) > settings['overlap_tokens']:
                    raise ValueError('Overlap limit violation')
            cursor = max(cursor, row['end']);previous = row
        if cursor != len(originals[sid]['text']):
            raise ValueError('Incomplete source coverage')
    return True


def expand_section_context(selected, chunks, sources, neighbor_chunks=1):
    """Expand only inside the ranked parent's section; expanded text is not embedded."""
    if type(neighbor_chunks) is not int or neighbor_chunks < 0:
        raise ValueError('Neighbour count must be nonnegative')
    by_source = {s['source_id']: s for s in sources};groups = {}
    for row in chunks:
        groups.setdefault((row['source_id'], row['section_id']), []).append(row)
    for values in groups.values():values.sort(key=lambda r: (r['start'], r['end']))
    result = []
    for row in selected:
        values = groups[row['source_id'], row['section_id']]
        at = next(i for i, r in enumerate(values) if r['chunk_id'] == row['chunk_id'])
        neighbours = values[max(0, at-neighbor_chunks):at+neighbor_chunks+1]
        lo, hi = min(r['start'] for r in neighbours), max(r['end'] for r in neighbours)
        source = by_source[row['source_id']]
        item = next((p for p in result if p['source_id'] == row['source_id'] and p['section_id'] == row['section_id'] and p['start'] <= hi and lo <= p['end']), None)
        if item:
            lo, hi = min(lo, item['start']), max(hi, item['end'])
            parents = item['retrieval_parent_chunk_ids'] + [row['chunk_id']]
        else:
            item = dict(row);parents = [row['chunk_id']];result.append(item)
        body = source['text'][lo:hi]
        item.update(start=lo, end=hi, body_sha256=digest(body.encode()), text=prefix(source, row['section_path'])+body,
                    chunk_id=digest(f"{source['source_id']}:{lo}:{hi}:{POLICY}:expanded".encode()),
                    retrieval_parent_chunk_ids=list(dict.fromkeys(parents)), expansion_scope='section-bounded contiguous source context')
        item.pop('embedding_tokens', None);item.pop('body_tokens', None)
    return [dict(r, citation_id=f'S{i}') for i, r in enumerate(result, 1)]
