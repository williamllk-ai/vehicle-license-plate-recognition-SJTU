"""Blue-plate CTC alternatives. No external-test labels enter decoding."""
import math
import numpy as np
from modules import decode
from plate_system import TOKENS, PROVINCES, ALPHANUM, plate_color

LETTERS = ALPHANUM[10:]
FORMAT = [tuple(TOKENS.index(c) for c in chars) for chars in
          [PROVINCES, LETTERS] + [ALPHANUM] * 5]
OPTIONS = {'beam': (1., True), 'blend': (.65, False), 'blend_beam': (.65, True)}


def logadd(a, b):
    if a < b:
        a,b = b,a
    return a if b == -math.inf else a + math.log1p(math.exp(b-a))


def plate_beam(probs, width=10):
    """CTC prefix beam with blank and nonblank masses tracked separately."""
    logp = np.log(np.clip(probs, 1e-12, 1))
    beams = {(): (0., -math.inf)}
    for row in logp:
        best = [sorted(group, key=lambda i: row[i], reverse=True)[:4] for group in FORMAT]
        next_beams = {}

        def add(prefix, value, state):
            if value == -math.inf:
                return
            pair = next_beams.setdefault(prefix, [-math.inf,-math.inf])
            pair[state] = logadd(pair[state], value)

        for prefix,(blank, nonblank) in beams.items():
            total = logadd(blank,nonblank)
            add(prefix,total + row[0],0)
            if prefix:
                add(prefix,nonblank + row[prefix[-1]],1)
            if len(prefix) < len(FORMAT):
                for char in best[len(prefix)]:
                    score = blank if prefix and char == prefix[-1] else total
                    add(prefix+(char,),score + row[char],1)
        beams = dict(sorted(next_beams.items(),key=lambda item:logadd(*item[1]),
                            reverse=True)[:width])
    possible = [(logadd(*s),p) for p,s in beams.items() if len(p) == len(FORMAT)]
    if not possible:
        return None
    score, prefix = max(possible)
    return ''.join(TOKENS[i] for i in prefix), score


def refine(base, adapted, is_blue, option):
    text, confidence = decode(adapted)
    if not is_blue:
        return text, confidence
    weight, beam = OPTIONS[option]
    prob = weight * adapted + (1-weight) * base
    greedy, confidence = decode(prob)
    if not beam:
        return greedy, confidence
    # Keep unrestricted recognition for blue-looking nonstandard plates.
    if not (5 <= len(greedy) <= 9 and greedy[0] in PROVINCES and
            all(c in ALPHANUM for c in greedy[1:])):
        return greedy, confidence
    result = plate_beam(prob)
    greedy_path = np.log(np.clip(prob.max(axis=1),1e-12,1)).sum()
    if result and result[1] >= greedy_path - 2.5:
        return result[0],confidence
    return greedy, confidence


class RefinedOCR:
    def __init__(self, adapter, option):
        self.adapter, self.option = adapter, option

    def __call__(self, crop):
        base = self.adapter.original.scores(crop)
        adapted = self.adapter.scores(crop, base)
        return refine(base, adapted, plate_color(crop) == '蓝色', self.option)
