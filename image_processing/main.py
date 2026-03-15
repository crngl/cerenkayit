import os
import json
import cv2
import numpy as np
import joblib
import requests
from sklearn.cluster import KMeans
from fastapi import FastAPI, UploadFile, File, Form, Body
from typing import List
from recommendation.stylist_explanation import generate_outfit_explanation
from recommendation.outfit_engine import generate_top_combinations

app = FastAPI()

OPENWEATHER_API_KEY = "e08b36b8e77b2ec4f18d02efeb9e66f4"
STYLE_PROFILE_FILE = "style_profile.json"
MODEL_PATH = "model/clothing_model.pkl"
TREND_CONFIG_FILE = "../fashion_trends.json"
TREND_API_URL = os.getenv("TREND_API_URL", "")

model = joblib.load(MODEL_PATH)

COLOR_GROUPS = {
    "red": "red",
    "pink": "red",
    "burgundy": "red",
    "maroon": "red",

    "blue": "blue",
    "navy": "blue",
    "denim": "blue",
    "cobalt": "blue",
    "skyblue": "blue",

    "green": "green",
    "olive": "green",

    "yellow": "yellow",
    "mustard": "yellow",

    "purple": "purple",
    "lilac": "purple",

    "brown": "brown",
    "camel": "brown",

    "black": "neutral",
    "white": "neutral",
    "gray": "neutral",
    "grey": "neutral",
    "beige": "neutral",
    "cream": "neutral"
}

NEUTRALS = {"black", "white", "gray", "grey", "beige", "cream"}

TOPS = {"shirt", "tshirt", "blouse"}
BOTTOMS = {"pants", "skirt"}
DRESSES = {"dress"}
OUTERWEAR = {"jacket", "coat", "trench"}
SHOES = {"shoes", "sneakers", "boots"}
ACCESSORIES = {"bag", "hat", "scarf", "watch"}

DEFAULT_TRENDS = {
    "colors": ["pink", "red", "blue", "yellow", "chartreuse"],
    "categories": ["jacket", "trench"],
    "color_pairs": [
        ["black", "pink"],
        ["white", "pink"],
        ["black", "red"],
        ["white", "blue"],
        ["black", "yellow"]
    ]
}


def load_style_profile():
    if not os.path.exists(STYLE_PROFILE_FILE):
        return {}

    with open(STYLE_PROFILE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_style_profile(profile):
    with open(STYLE_PROFILE_FILE, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=4, ensure_ascii=False)


def load_trend_data():
    if TREND_API_URL:
        try:
            response = requests.get(TREND_API_URL, timeout=8)
            if response.status_code == 200:
                data = response.json()
                return {
                    "colors": data.get("colors", DEFAULT_TRENDS["colors"]),
                    "categories": data.get("categories", DEFAULT_TRENDS["categories"]),
                    "color_pairs": data.get("color_pairs", DEFAULT_TRENDS["color_pairs"])
                }
        except Exception as e:
            print("Trend API failed:", str(e))

    if os.path.exists(TREND_CONFIG_FILE):
        try:
            with open(TREND_CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return {
                    "colors": data.get("colors", DEFAULT_TRENDS["colors"]),
                    "categories": data.get("categories", DEFAULT_TRENDS["categories"]),
                    "color_pairs": data.get("color_pairs", DEFAULT_TRENDS["color_pairs"])
                }
        except Exception as e:
            print("Trend file read failed:", str(e))

    return DEFAULT_TRENDS


def get_weather(city: str, country_code: str = "TR"):
    fallback_temperature = 20
    fallback_condition = "Unknown"
    fallback_source = "fallback"

    url = (
        f"https://api.openweathermap.org/data/2.5/weather"
        f"?q={city},{country_code}&appid={OPENWEATHER_API_KEY}&units=metric"
    )

    try:
        response = requests.get(url, timeout=10)

        if response.status_code == 200:
            data = response.json()
            temperature = data["main"]["temp"]
            condition = data["weather"][0]["main"]
            return temperature, condition, "openweather"

        print("Weather API failed:", response.text)
        return fallback_temperature, fallback_condition, fallback_source

    except Exception as e:
        print("Weather request exception:", str(e))
        return fallback_temperature, fallback_condition, fallback_source


def predict_clothing(image_path: str):

    image = cv2.imread(image_path)

    if image is None:
        return "unknown", 0.0

    # resize
    image = cv2.resize(image, (100, 100))

    # normalize
    image = image / 255.0

    # flatten
    image = image.flatten().reshape(1, -1)

    # predict
    prediction = model.predict(image)[0]

    # probability
    probability = max(model.predict_proba(image)[0])

    return prediction, float(probability)


import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("clothing_model.h5")

classes = ['dress','jacket','pants','shirt','shoes','skirt']

def classify_clothing_from_image(image_path):

    img = tf.keras.utils.load_img(image_path, target_size=(100,100))
    img_array = tf.keras.utils.img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)

    index = int(np.argmax(predictions[0]))
    confidence = float(np.max(predictions[0]))

    category = classes[index]

    return category, confidence


def detect_color(image_path):

    img = cv2.imread(image_path)

    if img is None:
        return "unknown"

    img = cv2.resize(img,(200,200))

    # ortadaki kıyafet bölgesi
    center = img[60:140,60:140]

    pixels = center.reshape((-1,3))

    avg = np.mean(pixels, axis=0)

    b,g,r = avg

    # siyah
    if r < 50 and g < 50 and b < 50:
        return "black"

    # beyaz
    if r > 200 and g > 200 and b > 200:
        return "white"

    # gri
    if abs(r-g) < 20 and abs(r-b) < 20:
        return "gray"

    # kırmızı
    if r > 150 and g < 100 and b < 100:
        return "red"

    # mavi
    if b > 150 and r < 100:
        return "blue"

    # yeşil
    if g > 150 and r < 100:
        return "green"

    # pembe
    if r > 200 and b > 150:
        return "pink"

    return "unknown"


def recommend_outfit(category, color):
    if category == "shirt" and color == "pink":
        return [
            {"outfit": "Wear with black pants", "score": 0.95},
            {"outfit": "Wear with white jeans", "score": 0.90},
            {"outfit": "Wear with a black jacket", "score": 0.88}
        ]

    if category == "shirt" and color == "white":
        return [
            {"outfit": "Wear with black pants", "score": 0.94},
            {"outfit": "Wear with blue jeans", "score": 0.89},
            {"outfit": "Wear with a black jacket", "score": 0.90}
        ]

    if category == "dress":
        return [
            {"outfit": "Wear with white shoes", "score": 0.93},
            {"outfit": "Wear with a light jacket", "score": 0.84},
            {"outfit": "Wear with a handbag", "score": 0.79}
        ]

    if category == "pants":
        return [
            {"outfit": "Wear with a light top", "score": 0.90},
            {"outfit": "Wear with a white shirt", "score": 0.85},
            {"outfit": "Wear with sneakers", "score": 0.78}
        ]

    if category == "jacket":
        return [
            {"outfit": "Wear with jeans", "score": 0.90},
            {"outfit": "Wear with black pants", "score": 0.86},
            {"outfit": "Layer over a light shirt", "score": 0.84}
        ]

    if category == "skirt":
        return [
            {"outfit": "Wear with a fitted top", "score": 0.89},
            {"outfit": "Wear with sneakers", "score": 0.83},
            {"outfit": "Wear with a light blouse", "score": 0.85}
        ]

    return [
        {"outfit": "No recommendation available", "score": 0.50}
    ]


def color_group(color: str) -> str:
    return COLOR_GROUPS.get(color, "other")


def neutral_base_bonus(colors):
    bonus = 0.0

    if "black" in colors and "white" in colors:
        bonus += 0.40

    if "black" in colors and "pink" in colors:
        bonus += 0.35

    if "white" in colors and "pink" in colors:
        bonus += 0.30

    if "black" in colors and "blue" in colors:
        bonus += 0.20

    if "white" in colors and "blue" in colors:
        bonus += 0.25

    return bonus


def tone_on_tone_bonus(colors):
    groups = [color_group(c) for c in colors if color_group(c) not in ("neutral", "other")]
    bonus = 0.0

    if len(groups) >= 2:
        for g in set(groups):
            if groups.count(g) >= 2:
                bonus += 0.35

    return bonus


def strong_color_penalty(colors):
    strong = [c for c in colors if c not in NEUTRALS]
    if len(strong) > 2:
        return 0.60
    return 0.0


def color_harmony_bonus(colors):
    bonus = 0.0
    pairs = {tuple(sorted(pair)) for pair in [
        ("black", "white"),
        ("black", "pink"),
        ("white", "pink"),
        ("black", "red"),
        ("white", "blue"),
        ("black", "blue"),
        ("beige", "brown"),
        ("gray", "white")
    ]}

    unique_colors = list(set(colors))

    for i in range(len(unique_colors)):
        for j in range(i + 1, len(unique_colors)):
            pair = tuple(sorted((unique_colors[i], unique_colors[j])))
            if pair in pairs:
                bonus += 0.25

    return bonus


def clash_penalty(colors):
    penalty = 0.0

    if "pink" in colors and "blue" in colors:
        penalty += 0.80

    if "yellow" in colors and "red" in colors:
        penalty += 0.50

    if "green" in colors and "pink" in colors:
        penalty += 0.80

    if "red" in colors and "green" in colors:
        penalty += 0.70

    return penalty


def outerwear_color_bonus(items):
    bonus = 0.0

    tops = [item for item in items if item["category"] in TOPS]
    outers = [item for item in items if item["category"] in OUTERWEAR]

    if not tops or not outers:
        return 0.0

    top_color = tops[0]["color"]
    outer_color = outers[0]["color"]

    if outer_color in NEUTRALS:
        bonus += 0.40

    if color_group(top_color) == color_group(outer_color) and color_group(top_color) not in ("neutral", "other"):
        bonus += 0.25

    if top_color == "pink" and outer_color == "blue":
        bonus -= 0.70

    return bonus


def role_structure_score(categories):
    score = 0.0

    top_count = sum(1 for c in categories if c in TOPS)
    bottom_count = sum(1 for c in categories if c in BOTTOMS)
    dress_count = sum(1 for c in categories if c in DRESSES)
    outer_count = sum(1 for c in categories if c in OUTERWEAR)

    if dress_count > 1:
        return -1
    if top_count > 1:
        return -1
    if bottom_count > 1:
        return -1
    if outer_count > 1:
        return -1

    if dress_count == 1 and (top_count > 0 or bottom_count > 0):
        return -1

    if dress_count == 1:
        score += 1.30
        if outer_count <= 1:
            score += 0.30
        return score

    if top_count == 1 and bottom_count == 1:
        score += 1.60
        if outer_count <= 1:
            score += 0.30
        return score

    return -1


def get_trend_bonus(items):
    trend_data = load_trend_data()
    trend_colors = set(trend_data["colors"])
    trend_categories = set(trend_data["categories"])
    trend_pairs = {tuple(sorted(pair)) for pair in trend_data["color_pairs"]}

    bonus = 0.0

    colors = [item["color"] for item in items]
    categories = [item["category"] for item in items]

    for color in colors:
        if color in trend_colors:
            bonus += 0.10

    for category in categories:
        if category in trend_categories:
            bonus += 0.12

    unique_colors = list(set(colors))
    for i in range(len(unique_colors)):
        for j in range(i + 1, len(unique_colors)):
            pair = tuple(sorted((unique_colors[i], unique_colors[j])))
            if pair in trend_pairs:
                bonus += 0.12

    if ("black" in colors or "white" in colors) and any(c in trend_colors for c in colors):
        bonus += 0.15

    return round(bonus, 2)


def filter_by_weather(recommendations, temperature, condition):
    updated = recommendations.copy()

    if temperature > 25:
        updated = [
            r for r in updated
            if "jacket" not in r["outfit"].lower()
        ]

    if temperature < 10:
        updated.append({
            "outfit": "Add a jacket",
            "score": 0.91
        })

    if condition.lower() == "rain":
        updated.append({
            "outfit": "Wear waterproof shoes",
            "score": 0.89
        })

    if condition.lower() == "snow":
        updated.append({
            "outfit": "Wear a coat and boots",
            "score": 0.94
        })

    if condition.lower() == "clear" and temperature > 22:
        updated.append({
            "outfit": "Choose light fabric pieces",
            "score": 0.87
        })

    updated = sorted(updated, key=lambda x: x["score"], reverse=True)
    return updated


def apply_style_profile(recommendations):
    profile = load_style_profile()
    updated = []

    for item in recommendations:
        outfit = item["outfit"]
        extra = profile.get(outfit, 0)
        new_score = round(item["score"] + extra, 2)

        updated.append({
            "outfit": outfit,
            "score": new_score
        })

    updated = sorted(updated, key=lambda x: x["score"], reverse=True)
    return updated


def get_best_outfit(recommendations):
    if not recommendations:
        return None

    return max(recommendations, key=lambda x: x["score"])


def generate_reason(best_outfit, weather, recommendations):

    if not best_outfit:
        return "No suitable outfit could be generated."

    reasons = []

    temperature = weather.get("temperature", 20)
    condition = weather.get("condition", "").lower()

    # items güvenli çekme
    items = best_outfit.get("items", [])

    # kategori isimlerini birleştir
    outfit_name = " ".join([item.get("category", "") for item in items]).lower()

    # hava durumu
    if temperature < 10:
        reasons.append("it is suitable for cold weather")
    elif temperature > 25:
        reasons.append("it is suitable for warm weather")
    else:
        reasons.append("it matches the current weather conditions")

    # hava koşulu
    if condition == "rain":
        reasons.append("it considers rainy weather conditions")
    elif condition == "snow":
        reasons.append("it is appropriate for snowy weather")
    elif condition == "clouds":
        reasons.append("it works well for cloudy weather")

    # nötr renk kontrolü
    if "black" in outfit_name or "white" in outfit_name:
        reasons.append("it includes versatile neutral styling")

    # outerwear kontrolü
    if "jacket" in outfit_name:
        reasons.append("it includes a trend-relevant outerwear piece")

    # score güvenli çekme
    score = best_outfit.get("score", 0)

    if score >= 0.9:
        reasons.append("it received a high recommendation score")

    if not reasons:
        return "This outfit was selected based on category, color, weather, and trend compatibility."

    return "This outfit was selected because " + ", ".join(reasons) + "."





@app.post("/feedback")
async def feedback(
    outfit: str = Form(...),
    liked: bool = Form(...)
):
    profile = load_style_profile()

    if outfit not in profile:
        profile[outfit] = 0

    if liked:
        profile[outfit] += 0.05
    else:
        profile[outfit] -= 0.05

    save_style_profile(profile)

    return {
        "message": "Feedback saved",
        "profile": profile
    }


@app.get("/")
def root():
    return {"message": "AI Outfit Recommendation API running"}


@app.post("/detect-upload")
async def detect_upload(
    city: str = Form(...),
    file: UploadFile = File(...)
):
    temp_path = f"temp_{file.filename}"

    try:
        with open(temp_path, "wb") as f:
            f.write(await file.read())

        category, confidence = classify_clothing_from_image(temp_path)

        color = detect_color(temp_path)

        recommendations = recommend_outfit(category, color)

        temperature, condition, weather_source = get_weather(city)

        recommendations = filter_by_weather(
            recommendations,
            temperature,
            condition
        )

        recommendations = apply_style_profile(recommendations)

        best_outfit = get_best_outfit(recommendations)

        weather_info = {
            "city": city,
            "temperature": temperature,
            "condition": condition,
            "source": weather_source
        }

        reason = generate_reason(best_outfit, weather_info, recommendations)

        result = {
            "filename": file.filename,
            "item": {
                "category": category,
                "color": color,
                "confidence": confidence
            },
            "weather": weather_info,
            "best_outfit": best_outfit,
            "reason": reason,
            "recommendations": recommendations
        }

        return result

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/generate-outfit")
async def generate_outfit(
    city: str = Body(...),
    items: List[dict] = Body(...)
):

    parsed_items = items

    if not isinstance(parsed_items, list):
        return {"error": "Items must be a list"}

    cleaned_items = []

    for item in parsed_items:
        if not isinstance(item, dict):
            continue

        category = item.get("category")
        color = item.get("color")
        confidence = item.get("confidence", 0.5)

        if category and color:
            cleaned_items.append({
                "category": category,
                "color": color,
                "confidence": confidence
            })

    if len(cleaned_items) == 0:
        return {"error": "No valid clothing items provided"}

    # weather
    temperature, condition, weather_source = get_weather(city)

    # kombin üret
    top_outfits = generate_top_combinations(
        cleaned_items,
        temperature,
        condition
    )

    # en iyi kombin
    best_outfit = top_outfits[0]["items"] if top_outfits else []

    weather_info = {
        "city": city,
        "temperature": temperature,
        "condition": condition,
        "source": weather_source
    }

    # açıklama
    reason = generate_reason(
        {"items": best_outfit},
        weather_info,
        top_outfits
    )

    # stylist explanation
    explanation = generate_outfit_explanation(
        best_outfit,
        {
            "temperature": temperature,
            "condition": condition
        }
    )

    return {
        "weather": {
            "city": city,
            "temperature": temperature,
            "condition": condition,
            "source": weather_source
        },
        "items_received": cleaned_items,
        "top_outfits": top_outfits,
        "reason": reason,
        "stylist_explanation": explanation
    }