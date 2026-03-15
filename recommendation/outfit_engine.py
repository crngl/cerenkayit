import json
import os
from recommendation.color_harmony import color_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TREND_FILE = os.path.join(BASE_DIR, "..", "fashion_trends.json")

with open(TREND_FILE, "r", encoding="utf-8") as f:
    trends = json.load(f)

def get_trend_bonus(items):

    score = 0

    for item in items:
        color = item["color"]
        category = item["category"]

        if category in trends and color in trends[category]:
            score += 0.3

    return score

TOPS = {"shirt", "tshirt", "blouse"}
BOTTOMS = {"pants", "skirt"}
DRESSES = {"dress"}
OUTERWEAR = {"jacket", "coat", "blazer", "cardigan"}
SHOES = {"shoes", "sneakers", "boots"}
ACCESSORIES = {"bag", "hat", "scarf"}

def role_structure_score(categories):

    score = 0

    if any(c in ["shirt","tshirt","blouse"] for c in categories):
        score += 1

    if any(c in ["pants","skirt"] for c in categories):
        score += 1

    if any(c in ["jacket","coat","blazer","cardigan"] for c in categories):
        score += 1

    if any(c in ["shoes","sneakers","boots"] for c in categories):
        score += 0.5

    if any(c in ["bag","hat","scarf"] for c in categories):
        score += 0.3

    return score

def neutral_base_bonus(colors):

    neutral_colors = ["black", "white", "gray", "beige"]

    for c in colors:
        if c in neutral_colors:
            return 0.5

    return 0

def color_harmony_bonus(colors):

    good_pairs = [
        ("pink", "black"),
        ("blue", "white"),
        ("blue", "black"),
        ("beige", "white"),
        ("gray", "white")
    ]

    score = 0

    for c1 in colors:
        for c2 in colors:
            if (c1, c2) in good_pairs or (c2, c1) in good_pairs:
                score += 0.4

    return score

def tone_on_tone_bonus(colors):

    if len(set(colors)) == 1:
        return 0.6

    return 0

def outerwear_color_bonus(items):

    for item in items:
        if item["category"] in ["jacket", "coat"]:
            if item["color"] in ["black", "beige", "gray"]:
                return 0.3

    return 0

def strong_color_penalty(colors):

    strong = ["red", "orange", "yellow"]

    count = sum(c in strong for c in colors)

    if count >= 2:
        return 0.6

    return 0

def clash_penalty(colors):

    clashes = [
        ("red", "pink"),
        ("green", "red"),
        ("orange", "pink")
    ]

    for c1 in colors:
        for c2 in colors:
            if (c1, c2) in clashes or (c2, c1) in clashes:
                return 0.7

    return 0

def score_item_combination(items, temperature, condition):
    score = 0.0

    categories = [item["category"] for item in items]
    colors = [item["color"] for item in items]
    # AI color harmony scoring
    for i in range(len(colors)):
        for j in range(i + 1, len(colors)):
            score += color_score(colors[i], colors[j])

    structure_score = role_structure_score(categories)
    if structure_score == -1:
        return -1

    score += structure_score
    score += neutral_base_bonus(colors)
    score += color_harmony_bonus(colors)
    score += tone_on_tone_bonus(colors)
    score += outerwear_color_bonus(items)

    score -= strong_color_penalty(colors)
    score -= clash_penalty(colors)

    if temperature < 10 and any(c in OUTERWEAR for c in categories):
        score += 0.70

    if temperature > 25 and any(c in OUTERWEAR for c in categories):
        score -= 0.40

    if condition.lower() == "rain" and any(c in OUTERWEAR for c in categories):
        score += 0.30

    score += get_trend_bonus(items)

    # ⭐ AI CONFIDENCE BONUS (NEW)
    confidences = [item.get("confidence", 0.5) for item in items]

    if len(confidences) > 0:
        confidence_bonus = sum(confidences) / len(confidences)
        score += confidence_bonus * 0.5

    return round(score, 2)


def generate_best_combination(items, temperature, condition):
    best_score = -1
    best_combination = []

    n = len(items)

    for i in range(n):
        for j in range(i + 1, n):
            combo = [items[i], items[j]]
            score = score_item_combination(combo, temperature, condition)

            if score > best_score:
                best_score = score
                best_combination = combo

    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                combo = [items[i], items[j], items[k]]
                score = score_item_combination(combo, temperature, condition)

                if score > best_score:
                    best_score = score
                    best_combination = combo

    return best_combination, best_score

def generate_top_combinations(items, temperature, condition, top_n=3):

    combinations = []

    n = len(items)

    # 2'li kombinler
    for i in range(n):
        for j in range(i + 1, n):

            combo = [items[i], items[j]]

            score = score_item_combination(
                combo,
                temperature,
                condition
            )

            if score > 0:
                combinations.append({
                    "items": combo,
                    "score": score
                })

    # 3'lü kombinler
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):

                combo = [items[i], items[j], items[k]]

                score = score_item_combination(
                    combo,
                    temperature,
                    condition
                )

                if score > 0:
                    combinations.append({
                        "items": combo,
                        "score": score
                    })

    # 4'lü kombinler
    for i in range(n):
        for j in range(i+1,n):
            for k in range(j+1,n):
                for l in range(k+1,n):

                    combo = [items[i], items[j], items[k], items[l]]

                    score = score_item_combination(
                        combo,
                        temperature,
                        condition
                    )

                    if score > 0:
                        combinations.append({
                            "items": combo,
                            "score": score
                        })

    # skora göre sırala
    combinations = sorted(
        combinations,
        key=lambda x: x["score"],
        reverse=True
    )

    return combinations[:top_n]