import csv
import re
import sys
from collections import Counter, defaultdict
from math import log1p
from pathlib import Path


def features(text):
    words = re.findall(r'[^\W\d_]+', text.lower())
    s = ' ' + ' '.join(words) + ' '
    grams = [s[i:i+n] for n in range(2, 6) for i in range(len(s)-n+1)]
    return grams + ['#' + w for w in words]


data = Path.home() / 'data/langid'


def train(exclude=()):
    model = defaultdict(Counter)
    with (data / 'Language_Detection.csv').open(encoding='utf-8', newline='') as f:
        rows = csv.reader(f)
        next(rows)
        for text, language in rows:
            if text not in exclude:
                model[language].update(features(text))

    for counts in model.values():
        scale = 1_000_000 / sum(counts.values())
        for g, count in counts.items():
            counts[g] = log1p(count * scale) * (10 if g.startswith('#') else 1)

    codes = dict(zip(sorted(model), 'ar da nl en fr de el hi it kn ml pt ru es sv ta tr'.split()))
    return {codes[lang]: counts for lang, counts in model.items()}


def detect(text, model):
    # The CSV lacks CJK. Check Hangul and kana before shared Han characters.
    if re.search('[가-힣ㄱ-ㅣ]', text):
        return 'ko'
    if re.search('[ぁ-ヿｦ-ﾟ]', text):
        return 'ja'
    if re.search('[㐀-鿿]', text):
        return 'zh'
    grams = features(text)
    return max(model, key=lambda lang: sum(model[lang][g] for g in grams))


if __name__ == '__main__':
    print(detect(' '.join(sys.argv[1:]), train()))
