import numpy as np
from PIL import Image
def sufficiently_lit(sample):
    for eye in ('left', 'right'):
        with Image.open(sample / f'{eye}.png') as image:
            rgb = np.asarray(image.convert('RGB'))
            if np.median(rgb @ np.array([.2126, .7152, .0722])) < 40:
                return False
    return True

