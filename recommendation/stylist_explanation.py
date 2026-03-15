def generate_outfit_explanation(items, weather):

    parts = []

    colors = [item["color"] for item in items]
    categories = [item["category"] for item in items]

    # renk uyumu
    if "pink" in colors and "black" in colors:
        parts.append("Pink and black create a strong and stylish contrast.")

    if "white" in colors and "black" in colors:
        parts.append("White balances the dark tones and keeps the outfit clean.")

    if len(set(colors)) == 1:
        parts.append("This outfit uses a tone-on-tone color style.")

    # ayakkabı
    if any(c in ["shoes", "sneakers", "boots"] for c in categories):
        parts.append("Shoes complete the outfit and add balance.")

    # outerwear
    if any(c in ["jacket", "coat"] for c in categories):
        parts.append("Outerwear adds structure to the outfit.")

    # hava durumu
    temp = weather["temperature"]
    condition = weather["condition"]

    if temp < 12:
        parts.append("This combination works well for cool weather.")

    if condition.lower() == "rain":
        parts.append("The outfit is suitable for rainy conditions.")

    if condition.lower() == "clouds":
        parts.append("Neutral tones match well with cloudy weather.")

    return " ".join(parts)