COLOR_HARMONY = {
    "black": ["white", "pink", "blue", "gray", "red"],
    "white": ["black", "blue", "pink", "gray"],
    "pink": ["black", "white", "gray"],
    "blue": ["white", "black", "gray"],
    "gray": ["black", "white", "pink"],
}

def color_score(color1, color2):
    if color1 == color2:
        return 0.5

    if color1 in COLOR_HARMONY:
        if color2 in COLOR_HARMONY[color1]:
            return 1.0

    return -0.3