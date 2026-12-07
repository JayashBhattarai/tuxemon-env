"""Derive battle-level profiles from pinned shapes and complete learnsets."""
from copy import deepcopy
from .stat_calculator import calculate_stats


def at_level(record, level):
    if type(level) is not int or level not in (50, 100):
        raise ValueError('Battle level must be 50 or 100')
    if record.get('level', 50) == level:
        return deepcopy(record)
    result = deepcopy(record)
    profile = result.get('stat_profile', {})
    result['stats'] = calculate_stats(result['shape_stats'], level,
                                     ivs=profile.get('ivs'),
                                     training_points=profile.get('training_points'))
    eligible = [entry['technique'] for entry in result['moveset']
                if entry.get('learning_method', 'level_up') == 'level_up'
                and entry['level_learned'] <= level
                and entry.get('evolution_stage_learned', result['stage']) in (None, result['stage'])]
    selected = list(dict.fromkeys(eligible))[-4:]
    result['uses_fallback_only'] = not selected
    if not selected:
        selected = [entry['technique'] for entry in result['moveset']
                    if entry.get('learning_method') == 'fallback'][:4]
    if not selected:
        raise ValueError('No moves for ' + result['slug'])
    result['level'], result['moves'] = level, selected
    result[f'eligible_moves_at_level_{level}'] = eligible
    result[f'official_default_moves_at_level_{level}'] = eligible[-4:]
    return result
