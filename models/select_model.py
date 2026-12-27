def define_Model(opt, device=None):
    model = opt['model']

    if model == 'plain':
        from models.model_plain import ModelPlain as M

    else:
        raise NotImplementedError('Model [{}] is not supported.'.format(model))

    m = M(opt, device)

    return m
