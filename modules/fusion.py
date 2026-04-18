# modules/fusion.py
def fuse_results(face_prob, voice_prob, text_prob, weights=(0.4,0.3,0.3)):
    # face_prob, voice_prob, text_prob are dicts {label:prob}
    # convert to 'stress' score or to class probabilities vector aligned to classes
    # Here we compute a simple stress score [0..1] each and weighted average
    return weights[0]*face_prob + weights[1]*voice_prob + weights[2]*text_prob
