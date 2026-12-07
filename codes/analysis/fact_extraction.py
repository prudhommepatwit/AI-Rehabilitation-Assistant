"""Small, transparent baseline for extracting symptoms and functional limits.

This is a rule-based research baseline, not a diagnostic tool. It keeps negated
mentions explicitly marked as absent and associates nearby anatomy/laterality
with each extracted fact. Run with --demo to see a small synthetic example set,
or import ``extract_facts`` from another script.
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any


LEXICON = {
    "symptom": {
        "pain": ["painful", "pains", "pain", "backpain", "backache", "aches", "ache", "aching", "achy", "sore", "soreness", "hurt", "hurts", "hurting"],
        "numbness": ["numbness", "numb"],
        "tingling": ["tingling", "tingle", "tingles", "tingly", "pins and needles"],
        "burning": ["burning sensation", "burning pain", "burning", "burns"],
        "weakness": ["weakness", "weak", "loss of strength"],
        "stiffness": ["stiffness", "stiff"],
        "swelling": ["swelling", "swollen", "edema", "oedema"],
        "breathlessness": ["shortness of breath", "trouble breathing", "difficulty breathing",
                           "struggle to breathe", "struggling to breathe", "struggle to breath",
                           "struggling to breath", "barely breathe", "hardly breathe",
                           "can't breathe", "cant breathe", "cannot breathe", "can not breathe",
                           "breathlessness", "breathless", "dyspnea", "dyspnoea"],
        "dizziness": ["dizziness", "dizzy"],
        "cough": ["coughing", "cough"],
        "vomiting": ["vomiting", "vomit", "throw up", "threw up"],
    },
    "body_site": {
        "lower back": ["lower back", "low back", "lower backpain"],
        "upper back": ["upper back", "upper backpain"],
        "back": ["back", "backpain", "backache"],
        "whole body": ["whole body", "entire body", "all over my body"],
        "abdomen": ["abdomen", "abdominal", "tummy", "belly"],
        "stomach": ["stomach"], "chest": ["chest"],
        "neck": ["neck"], "shoulder": ["shoulder", "shoulders"],
        "arm": ["arm", "arms"], "elbow": ["elbow", "elbows"],
        "wrist": ["wrist", "wrists"], "hand": ["hand", "hands"],
        "finger": ["finger", "fingers"], "hip": ["hip", "hips"],
        "knee": ["knee", "knees"], "leg": ["leg", "legs"],
        "ankle": ["ankle", "ankles"], "foot": ["foot", "feet"],
        "heel": ["heel", "heels", "heal"], "spine": ["spine"],
        "breast": ["breast", "breasts"], "pelvis": ["pelvis", "pelvic"],
        "groin": ["groin"], "rib": ["rib", "ribs", "rib cage"],
        "mouth": ["mouth"], "face": ["face"], "head": ["head"],
        "toe": ["toe", "toes"], "tooth": ["tooth", "teeth"],
        "armpit": ["armpit", "armpits"], "scrotum": ["scrotum"],
        "testicle": ["testicle", "testis", "testes"],
        "throat": ["throat"], "tongue": ["tongue"], "lip": ["lip", "lips"],
        "jaw": ["jaw"], "anus": ["anus"], "vagina": ["vagina", "vaginal"],
        "calf": ["calf", "calves"],
    },
}

# Keep laterality separate from positional/surface descriptors. These are
# modifiers of a body site, not standalone affected-side facts.
SIDE_TERMS = {"left": "left", "right": "right"}
LOCATION_MODIFIERS = {
    "inner": "inner", "inside": "inner", "medial": "inner",
    "outer": "outer", "outside": "outer", "lateral": "outer",
    "upper": "upper", "top": "upper", "lower": "lower", "bottom": "lower",
    "front": "front", "anterior": "front", "back of": "back",
    "rear": "back", "posterior": "back",
}

ACTIVITIES = {
    "walking": ["walking", "walk"], "standing": ["standing", "stand"],
    "sitting": ["sitting", "sit"], "stairs": ["climbing stairs", "stairs"],
    "riding": ["riding", "ride"], "driving": ["driving", "drive"],
    "lifting": ["lifting", "lift"], "bending": ["bending", "bend"],
    "sleeping": ["sleeping", "sleep"], "running": ["running", "run"],
    "reaching": ["reaching", "reach"], "grasping": ["grasping", "grasp"],
}
LIMITATION_CUES = [
    "difficulty", "difficulties", "trouble", "unable to", "cannot", "can't", "cant", "can t", "can not",
    "unable", "not able to", "limited", "limitation", "limits my", "hard to", "hardly", "barely",
    "struggle to", "struggling to", "difficult to",
    "pain when", "pain with", "pain during", "hurts when", "hurts with",
    "ache when", "aches when", "sore when", "worse with", "worse when",
    "with help of", "with the help of", "with the help of a stick", "need help to", "needs help to",
]
NEGATION_CUES = [
    "no", "denies", "deny", "without", "negative for",
    "doesn't have", "does not have", "don't have", "do not have", "don't", "dont", "hasn't", "have not",
    "not have", "not feel", "not feeling", "not experience", "not experiencing", "not report",
    "isn't", "is not", "aren't", "are not", "wasn't", "was not", "weren't", "were not", "never", "never had",
    "not", "free of", "no evidence of",
]
UNCERTAINTY_CUES = ["possible", "possibly", "maybe", "might", "may be", "unclear", "i think", "i believe"]


def _pattern(terms: list[str]) -> re.Pattern[str]:
    return re.compile(r"(?<!\w)(?:" + "|".join(sorted(map(re.escape, terms), key=len, reverse=True)) + r")(?!\w)", re.I)


def _mentions(text: str, mapping: dict[str, list[str]]) -> list[dict[str, Any]]:
    found = []
    for label, terms in mapping.items():
        for match in _pattern(terms).finditer(text):
            if label == "breast" and re.match(r"\s+bone\b", text[match.end():match.end() + 12], re.I):
                continue
            found.append({"label": label, "start": match.start(), "end": match.end(), "text": match.group()})
    return sorted(found, key=lambda m: (m["start"], -(m["end"] - m["start"])))


def _clause(text: str, start: int, end: int) -> tuple[int, int]:
    """Bound scope at sentence punctuation and contrastive conjunctions."""
    left = max((text.rfind(mark, 0, start) for mark in ".!?;\n"), default=-1) + 1
    right_candidates = [p for mark in ".!?;\n" if (p := text.find(mark, end)) >= 0]
    right = min(right_candidates, default=len(text))
    clause = text[left:right]
    # A contrast commonly changes polarity; only use the local side of it.
    for match in re.finditer(r"\b(?:but|however|although|yet)\b", clause, re.I):
        cut = left + match.start()
        if cut < start:
            left = cut + match.end() - match.start()
        elif cut >= end:
            right = cut
            break
    return left, right


def _nearby_location(text: str, start: int, end: int, sites: list[dict[str, Any]]) -> tuple[str | None, str | None, list[str]]:
    if not sites:
        return None, None, []
    def score(site: dict[str, Any]) -> tuple[int, int, int]:
        distance = min(abs(site["start"] - end), abs(start - site["end"]))
        gap = text[end:site["start"]] if site["start"] >= end else text[site["end"]:start]
        if site["start"] >= end:
            if re.search(r"\b(?:tightness|pressure|fullness)\b", gap, re.I):
                return 10_000 + distance, distance, 32
            intervening = _mentions(gap, LEXICON["symptom"])
            if intervening:
                first, last = intervening[0], intervening[-1]
                prefix = gap[:first["start"]]
                middle = gap[first["end"]:last["start"]]
                tail = gap[last["end"]:]
                coordinated_findings = (
                    len(intervening) == 1 and re.fullmatch(r"\s*(?:,\s*|and\s+)", prefix, re.I)
                    and len(middle.split()) <= 3 and len(tail.split()) <= 4
                )
                if not coordinated_findings:
                    return 10_000 + distance, distance, 32
        explicit = site["start"] >= end and bool(re.search(
            r"\b(?:in|on|at|over|under|beneath|below|above|around|along|down|behind|of|because|when|with)\s+"
            r"(?:(?:my|the|his|her|their|left|right|inner|outer|upper|lower|front|back|bottom|top|both|either|opposite|side|joint)\s+){0,4}$",
            gap, re.I,
        ))
        explicit = explicit or bool(re.fullmatch(
            r"\s+(?:mainly\s+)?(?:in\s+)?(?:the\s+)?joint\s+(?:of\s+)?(?:(?:my|the|left|right)\s+){0,3}",
            gap, re.I,
        ))
        # A body part named only as the destination of a movement is not the
        # site of the symptom ("bending my leg toward my chest hurts").
        if re.search(r"\b(?:toward|towards|bringing|bring|moving|move|raising|raise|lifting|lift|bending|bend)\b", gap, re.I):
            explicit = False
        # A nearby site can be explicitly excluded as the location of a
        # symptom ("the pain when swallowing is not in my throat").
        if re.search(r"\b(?:not|isn't|is not|wasn't|was not)\s+(?:located\s+)?(?:in|on|at)\s+(?:(?:my|the|his|her|their)\s+)?$", gap, re.I):
            explicit = False
        if site["end"] <= start:
            pronoun_reference = bool(re.search(
                r"\b(?:it|they|these|those)\s+(?:is|are|was|were)\s+(?:(?:so\s+)?very\s+|so\s+|really\s+|extremely\s+|quite\s+)?$",
                gap, re.I
            )) and not any(other["start"] > site["end"] and other["end"] < start
                           for other in sites if other is not site)
            direct = bool(re.fullmatch(
                r"\s*(?:(?:the|my|his|her|their|left|right|inner|outer|upper|lower|front|back)\s+)*"
                r"(?:(?:is|are|was|were|has|have|has been|have been|feels?|felt|reports?|hurts?|aches?)"
                r"(?:\s+(?:in|over))?(?:\s+(?:numb|numbness|swollen|sore)\s+and)?(?:\s+when)?\s+)?"
                r"(?:(?:area|region|part),?\s+(?:(?:this|that|the)\s+)?)?\s*", gap, re.I
            )) or pronoun_reference
            if pronoun_reference:
                return (max(0, distance - 24), distance, 100)
        else:
            direct = bool(re.fullmatch(r"\s*(?:(?:the|my|his|her|their|left|right|inner|outer|upper|lower|front|back)\s+)*", gap, re.I))
        valid = explicit or (direct and distance <= 16)
        return (max(0, distance - (24 if explicit else 0)) if valid else 10_000 + distance,
                distance, 64 if explicit else 32)
    site = min(sites, key=score)
    distance = score(site)[1]
    if score(site)[0] >= 10_000 or distance > score(site)[2]:
        return None, None, []
    lo, hi = min(start, site["start"]), max(end, site["end"])
    context = text[max(0, lo - 24):min(len(text), hi + 24)]
    side = None
    site_terms = LEXICON["body_site"].get(site["label"], [site["label"]]) if isinstance(site, dict) else []
    # A side must modify the selected site ("left arm", "back on the right
    # side"). Words such as "right in the middle" are not laterality.
    site_alt = "(?:" + "|".join(sorted(map(re.escape, site_terms), key=len, reverse=True)) + ")"
    for term, canonical in SIDE_TERMS.items():
        before_site = rf"(?<!\w){term}\s+(?:side\s+(?:of|in|on|at)\s+(?:(?:my|the|his|her|their)\s+)?)?(?:(?:my|the|his|her|their)\s+)?(?:lower\s+|upper\s+)?{site_alt}(?!\w)"
        after_site = rf"(?<!\w){site_alt}(?!\w)[^.!?;\n]{{0,14}}\b{term}\s+side\b"
        if re.search(before_site, context, re.I) or re.search(after_site, context, re.I):
            side = canonical
            break
    modifiers = []
    for term, canonical in LOCATION_MODIFIERS.items():
        if canonical == "back" and site["label"] == "back":
            continue
        if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", context, re.I) and canonical not in modifiers:
            modifiers.append(canonical)
    return site["label"], side, modifiers


def _is_negated_before(text: str, target_start: int, cues: re.Pattern[str]) -> bool:
    """A negation cue applies only when the mention follows within six words."""
    prior = text[:target_start]
    for match in cues.finditer(prior):
        cue_words = match.group().split()
        gap = len(prior[match.end():].split())
        if cue_words == ["without"] and re.search(
            r"\b(?:can't|cannot|unable to|not able to)\b[^.!?;]{0,40}$", prior[:match.start()], re.I
        ):
            # "Unable to lift without pain" reports pain with the activity;
            # it is not a general denial of pain.
            continue
        if cue_words == ["not"] and re.match(
            r"\s+(?:stop|help|relieve|reduce|cause|make|worsen|prevent|due\s+to|because\s+of|related\s+to|associated\s+with|considered)\b", prior[match.end():] + text[target_start:], re.I
        ):
            continue
        # Keep longer constructions such as "do not have" close to the finding;
        # otherwise their object (for example, periods) can wrongly negate a
        # later symptom in the same sentence.
        if cue_words == ["not"]:
            max_gap = 0  # bare "not" is only safe when it directly modifies the finding
        elif cue_words in (["is", "not"], ["are", "not"], ["was", "not"], ["were", "not"]):
            max_gap = 0  # "not severe pain" is not an absent pain report
        else:
            max_gap = 2 if cue_words in (["do", "not", "have"], ["does", "not", "have"], ["not", "have"], ["don't", "have"], ["dont", "have"]) else 4
        if gap <= max_gap:
            return True
    return False


def _is_negated_after(text: str, target_end: int) -> bool:
    """Catch compact postposed denials such as "chest pain none"."""
    tail = text[target_end:]
    match = re.match(r"(?:\W+\w+){0,2}\W*(?:none|absent|negative|ruled out)\b", tail, re.I)
    return bool(match)


def _is_uncertain_near(text: str, start: int, end: int, cues: re.Pattern[str]) -> bool:
    """Uncertainty is local to a mention, not inherited from the whole clause."""
    for match in cues.finditer(text):
        if match.group().lower() in {"possible", "possibly"}:
            following = text[match.end():start if match.end() <= start else end]
            if re.search(r"\b(?:medication|treatment|remedy|cause|reason|diagnosis)\b", following, re.I):
                continue
        if match.end() <= start and len(text[match.end():start].split()) <= 4:
            return True
        if match.start() >= end and len(text[end:match.start()].split()) <= 3:
            return True
    return False


def extract_facts(text: str) -> list[dict[str, Any]]:
    """Extract symptom and activity limitation mentions from one patient text."""
    # Normalize curly apostrophes used in conversational text; character count
    # stays unchanged, so evidence offsets still point into the original input.
    text = text.replace("’", "'").replace("‘", "'")
    sites = _mentions(text, LEXICON["body_site"])
    symptom_mentions = _mentions(text, LEXICON["symptom"])
    facts: list[dict[str, Any]] = []
    cues = _pattern(NEGATION_CUES)
    uncertainty = _pattern(UNCERTAINTY_CUES)

    for item in symptom_mentions:
        # A bare "burning" can be an action rather than a sensation (for
        # example, "burning it off" in a treatment description).
        if item["label"] == "burning" and re.match(r"\s+(?:it|off)\b", text[item["end"]:], re.I):
            continue
        if item["label"] == "numbness" and re.match(r"\s+(?:the|my|your)?\s+pain\b", text[item["end"]:], re.I):
            continue
        if item["label"] == "pain" and item["text"].lower() in {"sore", "soreness"} and re.search(
            r"\b(?:canker|cold)\s+sore\b", text[max(0, item["start"] - 16):item["end"] + 8], re.I
        ):
            continue
        if item["label"] == "pain" and re.search(r"\bwithout\s+the\s+typical\s+pain\s+associated\b", text[max(0, item["start"] - 24):item["end"] + 36], re.I):
            continue
        idiom_context = text[max(0, item["start"] - 12):min(len(text), item["end"] + 20)]
        if item["label"] == "pain" and re.search(r"\b(?:be|being|is|was)\s+(?:such\s+)?a pain\s+(?:to|for)\b", idiom_context, re.I):
            continue
        lo, hi = _clause(text, item["start"], item["end"])
        clause = text[lo:hi]
        negated = (_is_negated_before(clause, item["start"] - lo, cues) or
                   _is_negated_after(clause, item["end"] - lo))
        uncertain = _is_uncertain_near(clause, item["start"] - lo, item["end"] - lo, uncertainty)
        clause_sites = [s for s in sites if lo <= s["start"] < hi]
        site, side, modifiers = _nearby_location(text, item["start"], item["end"], clause_sites)
        linked_sites = [site] if site else []
        # In coordinated anatomy phrases ("pain down in my back and legs"),
        # attach the mention to both sites rather than only the nearest one.
        if site:
            chosen = next((s for s in clause_sites if s["label"] == site and
                           abs(s["start"] - item["start"]) <= 64), None)
            if chosen:
                previous = chosen
                for other in (s for s in clause_sites if s["start"] > chosen["start"]):
                    if re.match(r"\s+(?:tightness|pressure|fullness)\b", text[other["end"]:], re.I):
                        continue
                    if other["label"] in linked_sites:
                        previous = other
                        continue
                    between = text[previous["end"]:other["start"]]
                    # Allow short explanatory asides inside a site list,
                    # such as "wrist, which is my dominant hand, ankles".
                    between_for_list = re.sub(r"\s+which\b[^,]{0,48},", " ", between, flags=re.I)
                    list_connector = re.fullmatch(
                        r"\s*(?:(?:,\s*and|,|and|or|to)\s+)?(?:(?:go(?:es)?\s+)?(?:all\s+the\s+way\s+down\s+to|down\s+to)\s+)?"
                        r"(?:(?:both|either|the|my|his|her|their|left|right|upper|lower|bottom|top|inner|outer|of|side)\s+)*,?\s*",
                        between_for_list, re.I,
                    )
                    if other["start"] - previous["end"] <= 55 and list_connector:
                        linked_sites.append(other["label"])
                        previous = other
        if not linked_sites:
            linked_sites = [None]
        for linked_site in linked_sites:
            linked_side, linked_modifiers = side, modifiers
            linked_mentions = [s for s in clause_sites if s["label"] == linked_site]
            if linked_site != site:
                _, linked_side, linked_modifiers = _nearby_location(text, item["start"], item["end"],
                                                                      linked_mentions)
            # In an explicit anatomy chain, carry a stated side to a distal
            # site ("left arm all the way down to my fingers"). Do not carry
            # sides across ordinary conjunctions, where they may differ.
            if linked_site and linked_side is None:
                target = next((s for s in linked_mentions
                               if abs(s["start"] - item["start"]) <= 120), None)
                if target:
                    for prior in (s for s in clause_sites if s["end"] < target["start"]):
                        chain = text[prior["end"]:target["start"]]
                        if not re.search(r"\b(?:all\s+the\s+way\s+down\s+to|down\s+to|extending\s+to|radiating\s+to)\b", chain, re.I):
                            continue
                        prior_terms = LEXICON["body_site"].get(prior["label"], [prior["label"]])
                        prior_alt = "(?:" + "|".join(sorted(map(re.escape, prior_terms), key=len, reverse=True)) + ")"
                        prior_context = text[max(lo, prior["start"] - 18):prior["end"]]
                        side_match = re.search(rf"\b(left|right)\s+(?:(?:upper|lower)\s+)?{prior_alt}\b", prior_context, re.I)
                        if side_match:
                            linked_side = side_match.group(1).lower()
                            break
            bilateral = False
            for linked_mention in linked_mentions:
                near_site = text[max(lo, linked_mention["start"] - 20):min(hi, linked_mention["end"] + 20)]
                site_alt = "(?:" + "|".join(sorted(
                    map(re.escape, LEXICON["body_site"][linked_site]), key=len, reverse=True
                )) + ")"
                bilateral_pattern = (
                    rf"\b(?:both|either)\s+(?:sides?\s+of\s+)?(?:(?:my|the|his|her|their)\s+)?"
                    rf"(?:lower\s+|upper\s+)?{site_alt}\b|"
                    rf"\b{site_alt}\b[^.!?;]{{0,12}}\b(?:both|either)\s+sides?\b"
                )
                if re.search(bilateral_pattern, near_site, re.I):
                    bilateral = True
                    break
            sides = ["left", "right"] if bilateral else [linked_side]
            for fact_side in sides:
                facts.append({"type": "symptom", "value": item["label"], "status": "absent" if negated else ("uncertain" if uncertain else "present"),
                              "body_site": linked_site, "affected_side": fact_side, "site_modifiers": linked_modifiers,
                              "evidence": text[item["start"]:item["end"]]})

    # Activity is reported as a limitation only when a limitation cue is nearby.
    activity_map = {k: v for k, v in ACTIVITIES.items()}
    activity_mentions = _mentions(text, activity_map)
    limit_pattern = _pattern(LIMITATION_CUES)
    for activity in activity_mentions:
        lo, hi = _clause(text, activity["start"], activity["end"])
        clause = text[lo:hi]
        limit_matches = list(limit_pattern.finditer(clause))
        if not limit_matches:
            continue
        # Use the nearest cue: an earlier, unrelated activity cue in the same
        # sentence should not hide a closer limitation statement.
        limit_match = min(limit_matches, key=lambda match: abs(activity["start"] - (lo + match.start())))
        if abs(activity["start"] - (lo + limit_match.start())) > 50:
            continue
        sites_in_clause = [s for s in sites if lo <= s["start"] < hi]
        site, side, modifiers = _nearby_location(text, activity["start"], activity["end"], sites_in_clause)
        if site and side is None:
            # A message title may state the side while the narrative repeats
            # the same unqualified site after a line break.
            site_mentions = [s for s in sites if s["label"] == site]
            stated_sides = set()
            for mention in site_mentions:
                terms = LEXICON["body_site"].get(site, [site])
                site_alt = "(?:" + "|".join(sorted(map(re.escape, terms), key=len, reverse=True)) + ")"
                context = text[max(0, mention["start"] - 18):mention["end"]]
                side_match = re.search(rf"\b(left|right)\s+(?:(?:upper|lower)\s+)?{site_alt}\b", context, re.I)
                if side_match:
                    stated_sides.add(side_match.group(1).lower())
            if len(stated_sides) == 1:
                side = next(iter(stated_sides))
        # Negate a limitation only when a denial precedes the limitation cue.
        # Thus "cannot walk" / "not able to walk" are limitations, while
        # "no difficulty walking" is an explicitly absent limitation.
        negated = _is_negated_before(clause, limit_match.start(), cues)
        facts.append({"type": "function_limitation", "value": activity["label"], "status": "absent" if negated else "present",
                      "body_site": site, "affected_side": side, "site_modifiers": modifiers,
                      "evidence": text[lo + min(limit_match.start(), activity["start"]-lo):activity["end"]]})
    # Collapse repeated mentions of the same fact within a message. When that
    # fact has exactly one stated side across its mentions, carry the side onto
    # otherwise identical mentions that omitted it (common in title + body).
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for fact in facts:
        key = (fact["type"], fact["value"], fact["status"], fact["body_site"])
        groups.setdefault(key, []).append(fact)
    deduped: list[dict[str, Any]] = []
    for group in groups.values():
        sides = {item["affected_side"] for item in group if item["affected_side"]}
        if len(sides) == 1:
            side = next(iter(sides))
            representative = next((item for item in group if item["affected_side"] == side), group[0]).copy()
            representative["affected_side"] = side
        else:
            # If there are two stated sides, preserve them as separate facts.
            seen_sides: set[str | None] = set()
            if {"left", "right"}.issubset(sides):
                group = [item for item in group if item["affected_side"] is not None]
            for item in group:
                if item["affected_side"] not in seen_sides:
                    deduped.append(item)
                    seen_sides.add(item["affected_side"])
            continue
        modifiers = []
        for item in group:
            for modifier in item["site_modifiers"]:
                if modifier not in modifiers:
                    modifiers.append(modifier)
        representative["site_modifiers"] = modifiers
        deduped.append(representative)
    # A site-free repeat adds no information when the same symptom/polarity is
    # already grounded to one or more sites elsewhere in the message.
    located = {(f["type"], f["value"], f["status"]) for f in deduped if f["body_site"]}
    deduped = [f for f in deduped if f["body_site"] or
               (f["type"], f["value"], f["status"]) not in located]
    specific_back = {(f["type"], f["value"], f["status"], f["affected_side"])
                     for f in deduped if f["body_site"] in {"lower back", "upper back"}}
    deduped = [f for f in deduped if not (
        f["body_site"] == "back" and
        (f["type"], f["value"], f["status"], f["affected_side"]) in specific_back)]
    return deduped


DEMO_CASES = [
    ("No pain in my left foot.", [("symptom", "pain", "absent", "foot", "left")]),
    ("I have pain in my right knee.", [("symptom", "pain", "present", "knee", "right")]),
    ("I have difficulty walking because my left ankle hurts.", [("symptom", "pain", "present", "ankle", "left"), ("function_limitation", "walking", "present", "ankle", "left")]),
    ("My knee hurts when walking.", [("symptom", "pain", "present", "knee", None), ("function_limitation", "walking", "present", "knee", None)]),
    ("I can walk, but I have difficulty sleeping.", [("function_limitation", "sleeping", "present", None, None)]),
    ("I cannot walk because of my left foot pain.", [("symptom", "pain", "present", "foot", "left"), ("function_limitation", "walking", "present", "foot", "left")]),
    ("I am not able to lift my right arm.", [("function_limitation", "lifting", "present", "arm", "right")]),
    ("No numbness, but I have tingling in my right hand.", [("symptom", "numbness", "absent", None, None), ("symptom", "tingling", "present", "hand", "right")]),
    ("My left shoulder has pain on the outer side.", [("symptom", "pain", "present", "shoulder", "left")]),
    ("Walking helps and I have no pain.", [("symptom", "pain", "absent", None, None)]),
    ("I have knee pain but no difficulty walking.", [("symptom", "pain", "present", "knee", None), ("function_limitation", "walking", "absent", None, None)]),
]


def run_demo() -> int:
    errors = 0
    for text, expected in DEMO_CASES:
        actual = extract_facts(text)
        simplified = [(f["type"], f["value"], f["status"], f["body_site"], f["affected_side"]) for f in actual]
        ok = all(want in simplified for want in expected) and len(simplified) == len(expected)
        print(json.dumps({"text": text, "facts": actual, "case_pass": ok}, ensure_ascii=False))
        errors += not ok
    print(f"demo_cases={len(DEMO_CASES)} passed={len(DEMO_CASES) - errors} failed={errors}")
    return int(bool(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="Patient text to extract (avoid passing identifiable information).")
    parser.add_argument("--demo", action="store_true", help="Run the synthetic example set.")
    args = parser.parse_args()
    if args.demo:
        raise SystemExit(run_demo())
    if args.text is None:
        parser.error("provide --text or --demo")
    print(json.dumps(extract_facts(args.text), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
