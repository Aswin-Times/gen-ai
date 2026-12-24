# Adapted from Martyna Plomecka's Kaggle Gemma 4 31B starter (Apache-2.0).
# See starters/NOTICE.md. This cell is for use inside a Kaggle notebook only.
from gga.protocol import Action
from PIL import Image

REPLY_SECONDS = 1.25   # every reply goes out this long after its screenshot came in (0: as soon as it is ready)
START = '{"tool":"'    # the reply's first characters, written by the agent

RULES = '''You play a real-time browser game from screenshots. The game keeps running while you decide.
Goal: the highest score described in the brief. Reply with one JSON action:

{"tool":"click","params":{"x":500,"y":500}}
    left click at x, y
{"tool":"move","params":{"x":500,"y":500}}
    move the pointer to x, y without clicking
{"tool":"press_key","params":{"key":"Space"}}
    press a key once
{"tool":"sequence","params":{"steps":[{"keys":["w","a"],"buttons":["left"],"x":500,"y":500,"duration_ms":0}]}}
    keep these keys and the left mouse button down, with the pointer at x, y, until your next action
    (keys or buttons may be empty lists)

Coordinates are on a 0-999 grid over the image: x from 0 (left edge) to 999 (right edge), y from 0 (top edge)
to 999 (bottom edge). If a menu or game-over screen shows, start the game the way the brief or the screen says.'''


def to_pixels(params, width, height):
    for target in [params, *params.get('steps', [])]:
        if 'x' in target:
            target['x'] = min(max(int(target['x']), 0), 999) * (width - 1) // 999
            target['y'] = min(max(int(target['y']), 0), 999) * (height - 1) // 999
    return params


class Agent:
    def __init__(self):
        self.last_action = 'none'
        self.last_elapsed = float('inf')
        self.thought_s = 0

    def step(self, obs, tools):
        start = time.time()
        if obs.elapsed_s < self.last_elapsed:   # the clock started again: a new game, so forget the last game's action
            self.last_action = 'none'
        self.last_elapsed = obs.elapsed_s
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        frame.thumbnail((768, 768))
        brief = (
            f"Brief: {obs.info['description']} Controls: {obs.info['controls']}\n"
            f"Previous action: {self.last_action}. Your action:"
        )
        messages = [
            {'role': 'system', 'content': [{'type': 'text', 'text': RULES}]},
            {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': brief}]},
        ]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True) + START
        inputs = processor(text=prompt, images=[frame], return_tensors='pt').to(model.device)
        reply = model.generate(**inputs, max_new_tokens=64, do_sample=False, prompt_lookup_num_tokens=20)
        self.last_action = START + processor.decode(reply[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        self.thought_s = time.time() - start
        time.sleep(max(0, REPLY_SECONDS - self.thought_s))
        try:
            choice = json.JSONDecoder().raw_decode(self.last_action)[0]
            return Action(choice['tool'], to_pixels(choice['params'], obs.info['width'], obs.info['height']))
        except (ValueError, TypeError, KeyError, AttributeError):
            return Action('skip')
