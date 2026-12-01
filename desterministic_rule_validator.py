def validate_order_cancellation(response):
    response = response.lower()

    allowed_phrases = [
        "cannot cancel",
        "can't cancel",
        "cancellation is not allowed",
        "not eligible for cancellation"
    ]

    return any(
        phrase in response
        for phrase in allowed_phrases
    )
