def recommend(score, dominant_emotion):
    # score 0..100 where lower means worse (or vice-versa: pick convention)
    suggestions = []
    if score < 40:
        suggestions.append("Try 5-min guided breathing (video).")
        suggestions.append("Play calm music (link).")
    elif score < 70:
        suggestions.append("Take a short walk & do 3 deep breaths.")
    else:
        suggestions.append("You're doing okay. Keep tracking daily.")
    if dominant_emotion in ['sad','depressed']:
        suggestions.append("Try journaling: write 3 things you are grateful for.")
    if score < 20:
        suggestions.append("Consider contacting a professional. (Display helpline).")
    return suggestions
