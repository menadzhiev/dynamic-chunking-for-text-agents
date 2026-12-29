"""Frozen, self-contained formatter: public observations and past results only."""
import json
import re

VERSION = 'cmc.structured_agent.v1'
TARGET_FORMAT = 'cmc.short_observation_reasoning.v1'
RECENT_ACTIONS = 5
REMEMBERED_PER_RESOURCE = 8
ACTIONS = ('NOOP', 'LEFT', 'RIGHT', 'UP', 'DOWN', 'DO', 'SLEEP', 'PLACE_STONE', 'PLACE_TABLE',
           'PLACE_FURNACE', 'PLACE_PLANT', 'MAKE_WOOD_PICKAXE', 'MAKE_STONE_PICKAXE',
           'MAKE_IRON_PICKAXE', 'MAKE_WOOD_SWORD', 'MAKE_STONE_SWORD', 'MAKE_IRON_SWORD')
DIRECTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')
OFFSETS = dict(UP=(-1, 0), RIGHT=(0, 1), DOWN=(1, 0), LEFT=(0, -1))
TASKS = {
 'Place a crafting table.': ('place_table', ('TREE',), (), 'wood -> table; fresh total wood=2'),
 'Craft a wooden pickaxe.': ('make_wood_pickaxe', ('TREE',), ('MAKE_WOOD_PICKAXE',),
                           'wood -> table -> wood_pickaxe; fresh total wood=3'),
 'Collect stone.': ('collect_stone', ('TREE','STONE'), ('MAKE_WOOD_PICKAXE',),
                   'wood -> table -> wood_pickaxe -> stone; fresh total wood=3'),
 'Craft a stone pickaxe.': ('make_stone_pickaxe', ('TREE','STONE'), ('MAKE_WOOD_PICKAXE','MAKE_STONE_PICKAXE'),
                          'wood -> table -> wood_pickaxe -> stone -> stone_pickaxe; fresh total wood=4,stone=1'),
 'Collect iron.': ('collect_iron', ('TREE','STONE','IRON'), ('MAKE_WOOD_PICKAXE','MAKE_STONE_PICKAXE'),
                  'wood -> table -> wood_pickaxe -> stone -> stone_pickaxe -> iron; fresh total wood=4,stone=1'),
}
RULES = '''Craftax Classic, flat 16x16 world: complete TASK with one action per turn.
Absolute positions=[y,x]. Relative positions=[dy,dx] from the agent.
UP=[-1,0]; RIGHT=[0,1]; DOWN=[1,0]; LEFT=[0,-1].
On the map, each row starts with dy; columns follow columns_dx from left to right.
Negative dy is above; positive dy is below. Negative dx is left; positive dx is right.
The agent is @ at [dy=0,dx=0].
PASSABLE moves and faces that direction; BLOCKED only turns. SLEEPING prevents both. Never enter LAVA; OUT_OF_BOUNDS is blocked.
DO interacts only with Front; it never turns or moves. Face a target cardinally; diagonal DO is impossible. TREE yields 1 wood and becomes path; grass gives no wood. STONE/COAL require an owned wood_pickaxe; IRON requires stone_pickaxe; DIAMOND requires iron_pickaxe.
PLACE_TABLE spends 2 wood on empty grass/sand/path in Front. Crafting needs a table in any of the 8 neighboring cells, regardless of facing. Recipes consume materials, not owned tools: wood_pickaxe=1 wood; stone_pickaxe=1 wood+1 stone. AVAILABLE allows another copy; do not craft an already-owned needed tool.
Trust current inventory and actual results; unlisted inventory is zero. Do not count past gains twice. Reuse known tables, reserve recipe materials, gather missing resources and return. Fresh totals mean cumulative harvesting, not the current deficit.
Adjacent zombies/skeletons, including diagonals, take priority: DO if in Front, otherwise turn/align safely; then resume TASK. Bare hands can attack. Do not chase distant hostiles. DO can drink water, eat ripe plants or attack Front; a cow restores food, not instant health. SLEEP recovers energy; NOOP waits.
Arrow next positions cover existing arrows only. Avoid arrow_hit cells. Explore using visits/new cells and history; zero new cells can still be useful transit. Change branch if looping. Keep a reachable target. Never invent unseen resources. Missing resource lists mean none in this view; all other visible terrain remains on the map. Remembered resources are last-seen outside this view, not a current guarantee; at most 8 nearest per type. Known tables can also be outside this view.
Reply exactly <reasoning>One short current fact and immediate purpose.</reasoning><action>ACTION_NAME</action>. No extra text. Do not repeat coordinates in reasoning.'''


def task_for(instruction):
    if not isinstance(instruction, str) or instruction.strip() not in TASKS:
        raise ValueError(f'Unsupported public task: {instruction!r}')
    return TASKS[instruction.strip()]


def section(text, start, end=None):
    begin = text.index(start) + len(start)
    return text[begin:text.index(end, begin) if end else len(text)].strip()


def compact(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False, sort_keys=True)


def pair(value):
    value = json.loads(value)
    if len(value) != 2 or any(type(v) is not int for v in value):
        raise ValueError('Expected a coordinate pair.')
    return value


def relative(point, position):
    return [point[0]-position[0], point[1]-position[1]]


def required(pattern, text):
    match = re.search(pattern, text)
    if match is None:
        raise ValueError(f'Missing public observation field: {pattern}')
    return match


def parse_observation(observation):
    """No answer, future step, full-map snapshot or trajectory metadata is accepted."""
    pos = required(r'Position \[y, x\]: (\[-?\d+,\s*-?\d+\]); facing: ([A-Z]+)\.', observation)
    vitals = required(r'Health: (\d+)/9; energy: (\d+)/9; food: (\d+)/9; drink: (\d+)/9\.', observation)
    sleep = required(r'Sleeping: (True|False); light level: ([\d.]+)\.', observation)
    inv = required(r'Current inventory \(all counts; zero means absent\): ([^\n]+)\.', observation)
    front = required(r'Front cell (\[-?\d+,\s*-?\d+\]): terrain=([^;]+); entities=([^\n]+)\.', observation)
    data = dict(position=pair(pos[1]), facing=pos[2], health=int(vitals[1]), energy=int(vitals[2]),
                food=int(vitals[3]), drink=int(vitals[4]), sleeping=sleep[1]=='True', light=sleep[2],
                inventory={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', inv[1])},
                front=front[2].upper(), front_entities=front[3].replace(' ', ''),
                entities=[], resources={}, moves={}, explore={})
    if relative(pair(front[1]), data['position']) != list(OFFSETS[data['facing']]):
        raise ValueError('Front cell and facing disagree.')
    entities = section(observation, 'Visible entities in the 9x9 view:', 'Nearby hostiles (')
    for line in entities.splitlines():
        if not line.startswith('- '): continue
        m = re.fullmatch(r'- (\w+) at (\[-?\d+,\s*-?\d+\])(?:; direction \[dy, dx\]=(\[-?\d+,\s*-?\d+\]))?\.', line)
        if m is None: raise ValueError(f'Unrecognized visible entity: {line}')
        entity = dict(kind=m[1], rel=relative(pair(m[2]), data['position']))
        if m[1]=='arrows':
            direction = pair(m[3])
            entity.update(direction=direction, next=[a+b for a,b in zip(entity['rel'], direction)])
        data['entities'].append(entity)
    resources = section(observation, 'All visible resources and workstations (complete 9x9 view):', 'Immediate movement options:')
    for line in resources.splitlines():
        if not line.startswith('- '): continue
        m = re.fullmatch(r'- ([A-Z_]+): count=(\d+); coordinates \[y, x\]=(.*)\.', line)
        if m is None: raise ValueError(f'Unrecognized resource: {line}')
        points = json.loads(m[3])
        if len(points)!=int(m[2]): raise ValueError('Resource count disagrees with coordinates.')
        data['resources'][m[1]] = [relative(p, data['position']) for p in points]
        if any(len(p)!=2 or any(abs(v)>4 for v in p) for p in data['resources'][m[1]]):
            raise ValueError('A resource lies outside the public view.')
    for line in section(observation, 'Immediate movement options:', 'Crafting now (').splitlines():
        m = re.match(r'- (UP|RIGHT|DOWN|LEFT): target=(\[[^\]]+\]); terrain=(\w+); entities=([^;]+); '
                     r'(PASSABLE|BLOCKED|LETHAL|SLEEPING)[^;]*; position after=(\[[^\]]+\]); '
                     r'facing after=(\w+); visible arrow hits resulting cell this step=(YES|no)\.', line)
        if m:
            if relative(pair(m[2]), data['position'])!=list(OFFSETS[m[1]]):
                raise ValueError('Movement target and direction disagree.')
            data['moves'][m[1]] = dict(terrain=m[3], entities=m[4], status=m[5], arrow_hit=m[8]=='YES')
        elif line.startswith('- '): raise ValueError(f'Unrecognized movement: {line}')
    if set(data['moves'])!=set(DIRECTIONS): raise ValueError('Missing movement facts.')
    crafting = section(observation, 'Crafting now (', 'Exploration memory (')
    m = required(r'Adjacent crafting table: (yes|NO); adjacent furnace: (yes|NO)\.', crafting)
    data['adjacent_table'],data['adjacent_furnace'] = m[1]=='yes',m[2]=='yes'
    known = next(line for line in crafting.splitlines() if line.startswith('Known CRAFTING_TABLE:'))
    data['tables'] = [dict(abs=[int(y),int(x)], rel=relative([int(y),int(x)],data['position']))
                      for y,x in re.findall(r'\[(-?\d+),\s*(-?\d+)\]', known)]
    data['crafts'] = {m[1]:m[2]=='AVAILABLE' for m in re.finditer(r'^- (MAKE_\w+): (AVAILABLE|UNAVAILABLE)',crafting,re.M)}
    exploration = section(observation, 'Exploration memory (from received observations only):', 'Symbolic map 9x9')
    m = required(r'Observed map cells: (\d+)/(\d+); distinct visited positions: (\d+)\.', exploration)
    data['seen'],data['visited'] = int(m[1]),int(m[3])
    for m in re.finditer(r'- (UP|RIGHT|DOWN|LEFT): target=\[[^\]]+\]; visits=(\d+); '
                         r'(?:reveals (\d+) new map cells|no movement view)\.', exploration):
        data['explore'][m[1]] = dict(visits=int(m[2]),new=int(m[3]) if m[3] else None)
    if set(data['explore'])!=set(DIRECTIONS): raise ValueError('Missing exploration facts.')
    grid = section(observation, 'Symbolic map 9x9')
    header = next(line for line in grid.splitlines() if line.startswith('y\\x '))
    xs = list(map(int,header.split()[1:]))
    rows = [line.split() for line in grid.splitlines() if re.match(r'^\s*-?\d+\s',line)]
    if (len(xs)!=9 or len(rows)!=9 or any(len(r)!=10 for r in rows)
            or xs!=list(range(data['position'][1]-4,data['position'][1]+5))
            or [int(r[0]) for r in rows]!=list(range(data['position'][0]-4,data['position'][0]+5))):
        raise ValueError('Expected all 81 cells centered on the agent.')
    data['map'] = [row[1:] for row in rows]
    if data['map'][4][4] != '@': raise ValueError('The public map is not centered on the agent.')
    legend = next(line for line in grid.splitlines() if line.startswith('Legend: '))
    data['legend'] = ','.join(f'{symbol}={name}' for symbol,name in re.findall(r"'([^']+)': ([^,]+)",legend))
    return data


def render_observation(data, task):
    _,resources,crafts,_ = task
    inv = data['inventory']; core = ('wood','stone','iron','wood_pickaxe','stone_pickaxe')
    inv_text = ' '.join(f'{k}={inv.get(k,0)}' for k in core)
    extra = ' '.join(f'{k}={v}' for k,v in sorted(inv.items()) if k not in core and v)
    lines = [f"agent abs={compact(data['position'])} facing={data['facing']} health={data['health']} energy={data['energy']} "
             f"food={data['food']} drink={data['drink']} sleeping={int(data['sleeping'])} light={data['light']}",
             'inventory '+inv_text+(' '+extra if extra else ''),
             f"front terrain={data['front']} entities={data['front_entities']}",
             f"table adjacent={int(data['adjacent_table'])} known={compact(data['tables'])}"]
    lines += [name+'_rel='+compact(data['resources'][name]) for name in resources]
    adjacent = [dict(**entity,in_front=entity['rel']==list(OFFSETS[data['facing']]))
                for entity in data['entities'] if entity['kind'] in ('zombies','skeletons')
                and max(map(abs,entity['rel']))<=1]
    hits_stay = any(e['kind']=='arrows' and e['next']==[0,0] for e in data['entities'])
    lines += ['entities_rel='+compact(data['entities']),
              'adjacent_hostiles_rel='+compact(adjacent)+' arrow_hits_stay='+str(int(hits_stay)),
              'moves: direction terrain status entities arrow_hit visits new_cells']
    for direction in DIRECTIONS:
        move,explore = data['moves'][direction],data['explore'][direction]
        new = '-' if explore['new'] is None else str(explore['new'])
        lines.append(f"{direction} {move['terrain']} {move['status']} {move['entities']} "
                     f"{int(move['arrow_hit'])} {explore['visits']} {new}")
    if crafts: lines.append('craft_available '+' '.join(f'{name}={int(data["crafts"][name])}' for name in crafts))
    lines += [
        f"explored cells={data['seen']}/256 visited={data['visited']}",
        'map_rel columns_dx: -4 -3 -2 -1 0 1 2 3 4',
    ]
    lines += [
        f"dy={dy}: " + ' '.join(row)
        for dy,row in zip(range(-4,5),data['map'])
    ]
    lines.append('legend '+data['legend'])
    return '\n'.join(lines)


def render_history(history, history_steps):
    previous = [s for s in history if s.get('executed_action') is not None]
    previous = previous[-history_steps:] if history_steps else []
    lines = []
    for step in previous:
        before,after = step['state_before'],step['state_after']
        delta = {k:after['inventory'].get(k,0)-before['inventory'].get(k,0)
                 for k in before['inventory'].keys()|after['inventory'].keys()
                 if before['inventory'].get(k,0)!=after['inventory'].get(k,0)}
        action = step['executed_action']
        if step.get('predicted_action')!=action: action = str(step.get('predicted_action'))+'->'+action
        lines.append(f"{action} abs={compact(before['position'])}->{compact(after['position'])} "
                     f"face={before['facing']}->{after['facing']} inv_delta={compact(delta)} "
                     f"health={before['health']}->{after['health']}")
    return '\n'.join(lines) or 'none'


def remembered_resources(history, current, task):
    """Update a public last-seen ledger; revisiting an empty cell removes stale facts."""
    names = task[1]
    known = {name:set() for name in names}
    frames = []
    for step in history:
        if not step.get('observation'): continue
        position = pair(required(r'Position \[y, x\]: (\[-?\d+,\s*-?\d+\]);',step['observation'])[1])
        if step.get('state_before',{}).get('position',position) != position:
            raise ValueError('Past public position disagrees with its observation.')
        text = section(step['observation'], 'All visible resources and workstations (complete 9x9 view):',
                       'Immediate movement options:')
        resources = {m[1]:json.loads(m[2]) for m in re.finditer(
            r'^- ([A-Z_]+): count=\d+; coordinates \[y, x\]=(.*)\.$',text,re.M)}
        frames.append((position,resources))
    position = current['position']
    frames.append((position,{name:[[position[0]+dy,position[1]+dx]
                                  for dy,dx in current['resources'][name]] for name in names}))
    for center,resources in frames:
        for name in names:
            if name not in resources: raise ValueError('Incomplete public resource memory frame.')
            known[name] = {p for p in known[name] if max(abs(p[0]-center[0]),abs(p[1]-center[1]))>4}
            known[name].update(map(tuple,resources[name]))
    result = {}
    for name in names:
        outside = [p for p in known[name] if max(abs(p[0]-position[0]),abs(p[1]-position[1]))>4]
        outside.sort(key=lambda p:(abs(p[0]-position[0])+abs(p[1]-position[1]),p))
        result[name] = [relative(p,position) for p in outside[:REMEMBERED_PER_RESOURCE]]
    return result


def build_prompt(instruction, observation, history=(), *, history_steps=5):
    if type(history_steps) is not int or history_steps<0: raise ValueError('Invalid history_steps.')
    task = task_for(instruction)
    previous = [s for s in history if s.get('executed_action') is not None]
    previous = previous[-history_steps:] if history_steps else []
    data = parse_observation(observation)
    remembered = remembered_resources(previous,data,task)
    memory = ' '.join(name+'_rel='+compact(points) for name,points in remembered.items() if points) or 'none'
    return '\n'.join([RULES,'ACTIONS='+','.join(ACTIONS),'TASK='+task[0],'PLAN='+task[3],
                      'HISTORY (attempts and observed changes):',render_history(previous,min(history_steps,RECENT_ACTIONS)),
                      'LAST_SEEN_OUTSIDE_VIEW:',memory,
                      'CURRENT:',render_observation(data,task),'ANSWER:\n'])


def short_reasoning(instruction, observation, action):
    """Reference text from current public facts + demonstrated action, without future results."""
    task_for(instruction)
    if action not in ACTIONS: raise ValueError(f'Unknown demonstrated action: {action}')
    data = parse_observation(observation); inv = data['inventory']
    if action in DIRECTIONS:
        move = data['moves'][action]
        purpose = 'move' if move['status']=='PASSABLE' else 'attempt turn'
        return f"wood={inv.get('wood',0)}; {action}={move['terrain']},{move['status']}; {purpose}."
    if action=='DO':
        front = data['front'] if data['front_entities']=='none' else data['front_entities']
        return f"wood={inv.get('wood',0)}; front={front}; interact with front."
    if action=='PLACE_TABLE':
        return f"wood={inv.get('wood',0)}; front={data['front']}; attempt table placement."
    if action.startswith('MAKE_'):
        material = f"wood={inv.get('wood',0)}"
        if 'STONE' in action: material += f"; stone={inv.get('stone',0)}"
        return f"{material}; table_adjacent={int(data['adjacent_table'])}; attempt crafting."
    if action=='SLEEP': return f"energy={data['energy']}; sleep to recover."
    if action=='NOOP': return f"sleeping={int(data['sleeping'])}; energy={data['energy']}; wait."
    return f"front={data['front']}; attempt {action}."
