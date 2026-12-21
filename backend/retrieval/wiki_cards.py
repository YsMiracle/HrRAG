from __future__ import annotations

import math
import re
from collections import Counter

from retrieval.wiki_contracts import Annotation, Evidence, WikiCard, WikiError, digest, materials
from retrieval.wiki_store import source_digest


def evidence_text(kind, item):
    if kind == "clause":
        return (str(item.get("title", "")) + "\n" + str(item.get("text", ""))).strip()
    columns = " | ".join(str(column.get("name", "")) for column in item.get("columns", []))
    return (str(item.get("title", "")) + "\n" + columns + "\n"
            + "\n".join(str(note) for note in item.get("notes", []))).strip()


def build_card(document, previous=None):
    code = document["standard_code"]
    evidence, annotations, warnings = [], [], []
    clauses = document.get("clauses", {})
    ordered = sorted(clauses.items(), key=lambda pair: (
        0 if re.search(r"范围|材料|原料|封面|分类", pair[1].get("title", "")) else 1,
        str(pair[0])))
    for kind, entries in (("clause", ordered), ("table", document.get("tables", {}).items())):
        for ref, item in entries:
            text = evidence_text(kind, item)
            if not text:
                continue
            pointer = Evidence(id=f"{kind}:{ref}", kind=kind, ref=ref,
                               title=item.get("title", ""), quote=text[:1200],
                               page_num=item.get("page_num", 0), page_label=item.get("page_label", ""),
                               source_hash=digest(item))
            evidence.append(pointer)
            title = item.get("title", "")
            if kind == "clause" and re.search(r"范围|材料|原料|分类", title):
                annotations.append(Annotation(kind="scope", text=text[:500], evidence_ids=[pointer.id]))
            elif kind == "table" and title:
                annotations.append(Annotation(kind="attribute", text=title[:500], evidence_ids=[pointer.id]))
    table_ids = set(document.get("tables", {}))
    referenced = {ref for clause in clauses.values() for ref in clause.get("related_tables", [])}
    missing = sorted(referenced - table_ids)
    if missing:
        warnings.append("missing_tables:" + ",".join(missing))
    if not table_ids:
        warnings.append("no_parsed_tables")
    if not any(item.kind == "scope" for item in annotations):
        warnings.append("scope_not_verified")
    source_hash = source_digest(document)
    card = WikiCard(code=code, title=document.get("title") or code,
                    source_file=document.get("source_file", ""), source_hash=source_hash,
                    evidence=evidence, automatic=annotations, quality_warnings=warnings)
    if previous:
        card.overrides = previous.overrides
        card.review_required = previous.review_required or (
            previous.source_hash != source_hash and bool(previous.overrides))
        if card.review_required:
            card.quality_warnings.append("manual_overrides_need_review")
    return card


def validate_annotations(card, annotations):
    pointers = {item.id: item for item in card.evidence}
    for item in annotations:
        if any(ref not in pointers for ref in item.evidence_ids):
            raise WikiError("wiki_invalid_evidence", 422)
        quotes = "\n".join(pointers[ref].quote for ref in item.evidence_ids)
        if item.kind != "alias" and item.text not in quotes:
            raise WikiError("wiki_annotation_not_in_source", 422)
    return annotations


# 全半角标点等价类：模型转写常在全/半角间漂移，匹配允许等价，
# 但最终文本一律回 snap 到原文连续 span（保逐字口径）
_CHAR_EQUIV = {}
for _group in (",，、", ".。．", "(（", ")）", ":：", ";；", "-－—–", "%％", '"“”', "'‘’"):
    for _char in _group:
        _CHAR_EQUIV[_char] = _group


def _source_span_pattern(text):
    """构造 whitespace 容忍＋标点等价的原文 span 匹配正则；全空白文本返回 None。"""
    pieces = []
    for char in text:
        if char.isspace():
            continue
        group = _CHAR_EQUIV.get(char)
        pieces.append("[" + re.escape(group) + "]" if group else re.escape(char))
    return re.compile(r"\s*".join(pieces)) if pieces else None


def salvage_annotations(card, annotations):
    """模型标注容忍 salvage：空格/全半角漂移回 snap 原文 span；仍不匹配的逐条丢弃
    （返回丢弃计数），不再抛错使整单失败、文件永久 pending。
    人工编辑路径仍走 validate_annotations 严格校验。"""
    pointers = {item.id: item for item in card.evidence}
    valid, discarded = [], 0
    for item in annotations:
        if any(ref not in pointers for ref in item.evidence_ids):
            discarded += 1
            continue
        if item.kind == "alias":
            valid.append(item)
            continue
        quotes = "\n".join(pointers[ref].quote for ref in item.evidence_ids)
        if item.text in quotes:
            valid.append(item)
            continue
        pattern = _source_span_pattern(item.text)
        match = pattern.search(quotes) if pattern else None
        if match is None:
            discarded += 1
            continue
        # Annotation.text 上限 500：截断后仍是原文连续片段
        valid.append(item.model_copy(update={"text": match.group(0)[:500]}))
    return valid, discarded


def effective_annotations(card):
    overrides = [] if card.review_required else card.overrides
    replaced = {item.kind for item in overrides}
    return [item for item in card.automatic if item.kind not in replaced] + overrides


def card_title(card):
    return next((item.text for item in effective_annotations(card) if item.kind == "title"), card.title)


def card_materials(card):
    pointers = {item.id: item for item in card.evidence}
    texts = []
    for annotation in effective_annotations(card):
        if annotation.kind not in ("scope", "material"):
            continue
        for ref in annotation.evidence_ids:
            pointer = pointers.get(ref)
            if pointer and re.search(r"范围|材料|原料|分类", pointer.title):
                texts.append(re.sub(r"(?:不适用|不包括|不包含|排除)[^。；;\n]*", "", annotation.text))
    return materials("\n".join(texts))


def incompatible(card, intent):
    known = set(card_materials(card))
    required = set(intent["materials"])
    excluded = {material for item in effective_annotations(card) if item.kind == "exclude"
                for material in materials(item.text)}
    return bool(required.intersection(excluded) or (known and required and known.isdisjoint(required)))


def card_text(card):
    return "\n".join([card.code, card_title(card)] + [item.text for item in effective_annotations(card)])[:6000]


def tokenize(text):
    latin = re.findall(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", text.lower())
    chinese = re.findall(r"[\u4e00-\u9fff]+", text)
    return latin + [run[index:index + 2] for run in chinese for index in range(max(1, len(run) - 1))]


def rank_cards(query, intent, cards, vector=None, embed_model=""):
    eligible = [card for card in cards if not incompatible(card, intent)]
    if not eligible:
        return []
    documents = [Counter(tokenize(card_text(card))) for card in eligible]
    query_tokens = set(tokenize(query))
    average = sum(sum(document.values()) for document in documents) / len(documents) or 1
    frequency = Counter(token for document in documents for token in document)
    lexical = []
    dense = []
    for card, document in zip(eligible, documents):
        score = 0.0
        for token in query_tokens:
            count = document[token]
            if count:
                inverse = math.log(1 + (len(documents) - frequency[token] + .5) / (frequency[token] + .5))
                score += inverse * count * 2.2 / (count + 1.2 * (.25 + .75 * sum(document.values()) / average))
        if score > 0:
            lexical.append((score, card.code))
        if vector and card.embed_model == embed_model and len(card.vector) == len(vector):
            norm = math.sqrt(sum(value * value for value in vector) * sum(value * value for value in card.vector))
            similarity = sum(left * right for left, right in zip(vector, card.vector)) / norm if norm else 0
            if similarity > 0:
                dense.append((similarity, card.code))
    fused = Counter()
    for ranking in (sorted(lexical, reverse=True)[:20], sorted(dense, reverse=True)[:20]):
        for position, (_, code) in enumerate(ranking, 1):
            fused[code] += 1 / (60 + position)
    by_code = {card.code: card for card in eligible}
    return [by_code[code] for code, _ in fused.most_common(12)]


def decision_cards(cards, limit=8500):
    output = []
    for card in cards:
        important = {ref for item in effective_annotations(card) if item.kind in ("scope", "material", "exclude")
                     for ref in item.evidence_ids}
        pointers = sorted(card.evidence, key=lambda item: (item.id not in important, item.kind == "table"))[:4]
        pointer_ids = {item.id for item in pointers}
        annotations = [item.model_dump() for item in effective_annotations(card)
                       if set(item.evidence_ids).issubset(pointer_ids)][:8]
        output.append({"code": card.code, "title": card_title(card)[:100],
                       "materials": card_materials(card), "annotations": annotations,
                       "evidence": [{"id": item.id, "quote": item.quote[:500]} for item in pointers],
                       "warnings": card.quality_warnings})
    import json
    while output and len(json.dumps(output, ensure_ascii=False)) > limit:
        output.pop()
    return output
