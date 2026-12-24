# Adapted from Martyna Plomecka's Kaggle Drex Max starter (Apache-2.0).
# See starters/NOTICE.md. This cell is for use inside a Kaggle notebook only.
from gga.protocol import Action
from PIL import Image

REPLY_SECONDS = 1.25  # every reply goes out this long after its screenshot came in (0: as soon as it is ready)
KEYS = [['Space'], ['Enter'], ['ArrowLeft'], ['ArrowRight'], ['ArrowUp'], ['ArrowDown'], ['w'], ['a'], ['s'], ['d'],
        ['Shift'], ['Control'], ['Escape'], ['Tab'], ['Backspace'], *[[k] for k in 'bcefghijklmnopqrtuvxyz0123456789'],
        *[[v, h] for v in ['ArrowUp', 'ArrowDown'] for h in ['ArrowLeft', 'ArrowRight']],
        *[[v, h] for v in 'ws' for h in 'ad'], *[[k, 'Space'] for k in ['ArrowLeft', 'ArrowRight', 'a', 'd']]]
GRID = 15, 13         # columns and rows of clicks: 1 wait + 59 keys + 195 clicks fill Drex's 255 options

CELLS = [((c + 0.5) / GRID[0], (r + 0.5) / GRID[1]) for r in range(GRID[1]) for c in range(GRID[0])]
OPTIONS = {'wait': None,
           **{'hold ' + ' and '.join(keys): keys for keys in KEYS},
           **{f'click {x:.0%} {y:.0%}': (x, y) for x, y in CELLS}}
QUESTION = {'type': 'choice', 'criteria': dict.fromkeys(OPTIONS), 'instructions': (
    'You are playing the video game in the image. Choose the input that best makes progress in the game. '
    'hold X holds key X until your next choice, and choosing it again presses it again. '
    'click X% Y% clicks X% across and Y% down the screen. wait lets go of every key and button.')}


class Agent:
    def __init__(self):
        self.last_action = 'none'
        self.probability = 0
        self.thought_s = 0

    def step(self, obs, tools):
        start = time.time()
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        frame.thumbnail((768, 768))
        state = (f"Brief: {obs.info['description']}\nControls: {obs.info['controls']}\n"
                 f"Previous action: {self.last_action}")
        probabilities = model.predict([{'state': state, 'question': QUESTION, 'images': [frame]}])[0]
        best = max(range(len(OPTIONS)), key=probabilities.__getitem__)
        self.last_action, target = list(OPTIONS.items())[best]
        self.probability = probabilities[best]
        self.thought_s = time.time() - start
        time.sleep(max(0, REPLY_SECONDS - self.thought_s))
        if target is None:
            return Action('wait', {'duration_ms': 1, 'release_inputs': True})
        if isinstance(target[0], str):   # keys: let go of everything for a frame, then hold these until the next turn
            return Action('sequence', {'steps': [{'keys': [], 'duration_ms': 50}, {'keys': target, 'duration_ms': 0}]})
        x, y = target
        return Action('click', {'x': round(x * (obs.info['width'] - 1)), 'y': round(y * (obs.info['height'] - 1))})
