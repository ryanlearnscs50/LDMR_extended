"""Explicit per-stage exposure; scalar schedules remain backward compatible."""
import ast


def original_sun_passes(stage_setting):
    from .sunrgbd import policy_source
    tree = ast.parse(policy_source(stage_setting).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'epoch_map' for t in node.targets):
            epochs = ast.literal_eval(node.value)
            if list(epochs) != list(range(1, len(epochs)+1)):
                raise ValueError('SUN stage epoch map must be contiguous')
            return [15*epochs[s] for s in epochs]
    raise ValueError('SUN reference lacks an explicit stage epoch map')


def stage_epochs(arguments, stage):
    values = arguments.get('stage_epochs')
    if values is None:
        return arguments['epochs']
    from .protocol import class_protocol
    if (not isinstance(values, list) or len(values) != len(class_protocol(arguments['stage_setting']).stages)
            or any(type(v) is not int or v < 1 for v in values)
            or arguments['epochs'] != values[0]):
        raise ValueError('invalid per-stage epoch schedule')
    if not 1 <= stage <= len(values):
        raise ValueError('stage outside epoch schedule')
    return values[stage-1]


def stage_ld_epochs(arguments, stage):
    if arguments.get('stage_epochs') is not None and arguments.get('reviewing'):
        from .reviewing import review_boundaries
        return review_boundaries(stage_epochs(arguments, stage), arguments['stage_setting'])
    return arguments.get('ld_epochs')
